import argparse
import json
import sys

from adafai.detector import analyze


def _read(args) -> str:
    if args.text is not None:
        return args.text
    if args.file == "-":
        return sys.stdin.read()
    with open(args.file, encoding="utf-8") as fh:
        return fh.read()


def _cmd_detect(args) -> None:
    text = _read(args)
    if not text.strip():
        sys.exit("no text to analyze")
    try:
        result = analyze(text, use_models=args.models, profile=args.profile, peer_dir=args.peer_dir)
    except (ValueError, ImportError) as exc:
        sys.exit(str(exc))

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print(f"verdict : {result['verdict']}")
    if result["score"] is not None:
        kind = {"general": "heuristic", "hc3": "HC3 Q&A", "abstracts": "RAID abstracts"}[args.profile]
        print(f"score   : {result['score']}  ({kind} index, not a probability)")
    print(f"words   : {result['word_count']}")
    for flag in result.get("provenance_flags", []):
        print(f"  ! {flag}")
    details = result.get("profile_details")
    if details:
        if "peer_index" in details:
            print(f"HC3     : {details['hc3_index']}  peer: {details['peer_index']:.4f}")
        print(f"\n{kind} contributions (logit units; intercept {details['intercept']:+.4f}):")
        for name, value in details["logit_contributions"].items():
            print(f"  {name}: {value:+.4f}")
        print("\ndescriptive signals (component scores are not used as weights):")
    else:
        print("\nsignals:")
    for name, sig in result["signals"].items():
        if name == "binoculars":
            raw = sig["raw_score"]
            shown = "unavailable" if raw is None else f"{raw:.6f}"
            print(f"  {name:12} {shown}  (raw ratio, no calibrated cutoff)")
            continue
        if name == "perplexity":
            print(f"  {name:12} {sig['perplexity']}  (burstiness: {sig['burstiness']}, diagnostic only)")
            continue
        suffix = "  (formatting only)" if name == "unicode" else ""
        print(f"  {name:12} {sig['score']}{suffix}")
    print(f"\n{result['note']}")

    if args.spans and result["score"] is not None:
        from adafai.spans import analyze_spans

        spans = analyze_spans(text)
        top = sorted(
            (s for s in spans["sentences"] if not s["low_confidence"]),
            key=lambda s: s["score"], reverse=True,
        )[:5]
        print("\nmost AI-like sentences:")
        if not top:
            print("  (none above the noise floor)")
        for s in top:
            preview = s["text"][:90] + ("..." if len(s["text"]) > 90 else "")
            print(f"  [{s['score']:.2f}] {preview}")
            print(f"         -> {s['reasons'][0]}")


def _cmd_watermark(args) -> None:
    from transformers import AutoTokenizer

    from adafai.watermark import detect_green_red

    text = _read(args)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ids = tok(text, return_tensors="pt")["input_ids"][0]
    result = detect_green_red(
        ids,
        hash_key=args.key,
        vocab_size=len(tok) if args.vocab_size is None else args.vocab_size,
        gamma=args.gamma,
        seeding_scheme=args.scheme,
        context_width=args.context_width,
    )
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="adafai",
        description="Detect AI-generated text via stylometry, LM statistics, and watermarks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("detect", help="score text for AI authorship")
    src = d.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", help="path to a text file, or - for stdin")
    src.add_argument("--text", help="text to analyze")
    d.add_argument("--profile", choices=("general", "hc3", "abstracts"), default="general",
                   help="general heuristics (default) or fitted English Q&A or research abstracts")
    d.add_argument("--peer-dir", help="verified local RoBERTa files for --profile hc3 only")
    d.add_argument("--models", action="store_true",
                   help="report perplexity + Binoculars diagnostics, without changing the verdict")
    d.add_argument("--spans", action="store_true",
                   help="also list the most AI-like sentences and why")
    d.add_argument("--json", action="store_true", help="emit raw JSON")
    d.set_defaults(func=_cmd_detect)

    w = sub.add_parser("watermark", help="test for a Kirchenbauer green-list watermark")
    wsrc = w.add_mutually_exclusive_group(required=True)
    wsrc.add_argument("--file", help="path to a text file, or - for stdin")
    wsrc.add_argument("--text", help="text to analyze")
    w.add_argument("--tokenizer", default="gpt2", help="tokenizer used at generation")
    w.add_argument("--vocab-size", type=int, help="generation logits vocabulary size (default: tokenizer size)")
    w.add_argument("--key", type=int, default=15485863, help="generation-time hash key")
    w.add_argument("--gamma", type=float, default=0.25, help="green-list fraction")
    w.add_argument("--scheme", default="lefthash", choices=["lefthash", "selfhash"])
    w.add_argument("--context-width", type=int, default=1)
    w.set_defaults(func=_cmd_watermark)

    args = parser.parse_args()
    if args.command == "detect" and args.profile != "general" and (args.models or args.spans):
        d.error(f"--profile {args.profile} is a document model; omit --models and --spans")
    args.func(args)


if __name__ == "__main__":
    main()
