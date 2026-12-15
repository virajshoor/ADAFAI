<div align="center">

# ADAFAI

### Automated Detection Algorithm For Artificial Intelligence

**An open-source, multi-signal toolkit for detecting AI-generated text — and for checking compatible watermarks when you know the generation settings.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)](#honest-limitations)

</div>

---

## Why another detector

Most AI detectors are a black box that returns a percentage. That percentage gets
used to accuse students of cheating, and nobody — including the vendor — can
explain where it came from.

ADAFAI takes the opposite stance:

- **Every signal is separable and inspectable.** You get each component score, not just a verdict.
- **Watermark checks stay separate.** A keyed green-list test measures statistical evidence under specific assumptions. It is not cryptographic proof or a provider identifier.
- **It can abstain.** Under 150 words, with mostly repetitive text, or with too little Latin script, the verdict is `insufficient evidence` and the document score is `null`.
- **The limitations are in the README, not buried.** [Read them](#honest-limitations) before you use this on a real person.

---

## Quick start

```bash
git clone https://github.com/virajshoor/ADAFAI.git
cd ADAFAI
pip install -e .
```

The core signals are **standard library only** — no dependencies, no model downloads:

```bash
adafai detect --file tests/fixtures/ai_essay_original.txt
```

```
verdict : uncertain
score   : 0.3999  (heuristic index, not a probability)
words   : 960

signals:
  stylometry   0.1643
  unicode      0.0  (formatting only)
  discourse    0.6019

Heuristic ensemble with unfitted weights - triage signal, not proof.
```

For long English **question answers similar to HC3**, select the fitted profile in the browser, call `analyze(text, profile="hc3")`, or run:

```bash
adafai detect --profile hc3 --file answer.txt
```

It explains each feature contribution. Its conservative uncertainty band is fitted for this narrow use case, not essays or current models. It is a document model, so do not combine it with `--models` or `--spans`. The general heuristic remains the default.

For a second opinion on similar Q&A, Python users can supply a [verified local RoBERTa detector](benchmarks/README.md#optional-external-detector-comparison) via `--profile hc3 --peer-dir /path/to/files` or `analyze(text, profile="hc3", peer_dir="/path/to/files")`. It never uploads text. If the two indices disagree about direction, ADAFAI returns uncertain. On a 128-pair subset the combination beat HC3 alone at ranking but not standalone RoBERTa. This option requires the separately downloaded file set and `.[models]`.

For **English research abstracts**, select `Research abstracts only (RAID)` in the browser, `--profile abstracts` on the CLI or `analyze(text, profile="abstracts")` in Python. This profile was fitted on original and paraphrased abstracts. On 357 held-out source groups, including rewrites in training increased rewritten machine-source flags from 104 to 139 and human-source flags from 4 to 5; it also missed more original machine answers. [Read the full benchmark and tradeoffs](benchmarks/README.md#research-abstracts-robustness-to-paraphrasing). Neither fitted profile is intended for general essays.

Add optional language-model diagnostics to the general profile. They download model weights on first use. Neither diagnostic changes the document verdict: the shipped model pair has no validated cutoff for your text.

```bash
pip install -e ".[models]"
adafai detect --file essay.txt --models
```

Binoculars reports the raw [reference loss ratio](https://github.com/ahans30/Binoculars/tree/main/binoculars) over at most 512 tokens. `analyze_binoculars(text, threshold=...)` compares the unrounded ratio against a positive, finite cutoff you have validated on the same models and domain. Otherwise `threshold`, `below_threshold` and the legacy `score` are null. A lower ratio is not a probability. Perplexity covers up to 1,024 input tokens and up to 1,024 tokens per sentence for burstiness.

As a library:

```python
from adafai import analyze

result = analyze(open("essay.txt").read(), use_models=True)
print(result["verdict"], result["score"])
print(result["signals"]["binoculars"])
```

---

## Web UI

**[https://virajshoor.github.io/ADAFAI/](https://virajshoor.github.io/ADAFAI/)** — paste any amount
of text and get descriptive metrics. In general mode, when there is enough evidence, you also get a verdict and a sentence-by-sentence
heatmap where clicking a sentence shows exactly *why* it scored what it did
(named tell-phrases, invisible characters, local diversity, repetition).

The UI is a zero-dependency static site in `docs/`: the core signals are ported
to JavaScript and run entirely in your browser, so **nothing is uploaded and
there is no length limit**. The torch-based signals (perplexity, Binoculars,
watermarks) can't run in a browser and remain Python-only.

It deploys via `.github/workflows/pages.yml` on every push to `main` that
touches `docs/`. One-time setup: **Settings → Pages → Source → GitHub Actions**.

---

## What it detects

| Signal | What it measures | Deps | Status |
|---|---|:--:|:--:|
| **Stylometry** | Lexical diversity (MATTR), sentence-length variance, punctuation entropy, self-repetition, and density of overused AI-tell phrases (*delve, underscore, tapestry, pivotal…*) | none | ✅ |
| **Unicode forensics** | Formatting diagnostics only. Mixed-script lookalikes are reported within words, not for standalone Greek or Cyrillic text. Formatting is not a vote on authorship. | none | ✅ |
| **Discourse structure** | Patterns that may or may not survive a rewrite: negation pivots (*not merely X… but rather Y*), rule-of-three lists, self-answered questions (*Slightly creepy? Sure.*), per-paragraph punch-line cadence, paragraph-length uniformity | none | ✅ |
| **Perplexity + burstiness** | How predictable the text is under the chosen model, and how that varies between sentences | torch | ✅ |
| **Binoculars** | Performer next-token loss divided by observer-to-performer cross-entropy ([Hans et al., ICML 2024](https://arxiv.org/abs/2401.12070)) | torch | ✅ |
| **Green-list watermark** | Kirchenbauer et al. approximate z-test for compatible green lists; tested on CPU with Transformers | torch | ✅ |
| **Fast-DetectGPT** | Conditional probability curvature ([Bao et al.](https://arxiv.org/abs/2310.05130)) | torch | 🚧 |
| **GLTR rank buckets** | Token-rank histogram ([Gehrmann et al.](https://arxiv.org/abs/1906.04043)) | torch | 🚧 |

---

## Watermarking: supported checks

ADAFAI does not provide a production watermark detector for ChatGPT, Claude or Gemini. It does not infer deployment status from text. The legacy `check_claude(..., api_endpoint=...)` helper sends text to the URL you provide, not a built-in provider service. Only supply a trusted endpoint and authorized text.

For a generation pipeline you control, the tokenizer and token stream, full model output vocabulary size, key, scheme, context width, green ratio and random-number implementation must match. Omit any prompt or special tokens that were not present in the generation context. The example assumes a matching GPT-2 setup. A publicly known default key cannot establish attribution.

```python
from adafai.watermark import detect_green_red
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
ids = tok(suspect_text, return_tensors="pt")["input_ids"][0]

print(detect_green_red(ids, hash_key=15485863, vocab_size=len(tok)))
```

```bash
adafai watermark --file output.txt --tokenizer gpt2 --key 15485863
```

The Python green-list check requires `vocab_size` for nonempty input. The CLI uses the tokenizer size unless you give `--vocab-size`. Never infer the full vocabulary from the largest observed token. The test uses the integer green-list fraction (`effective_gamma`). If fewer than five green or red outcomes are expected, the z-score and p-value are null: `is_watermarked: false` is **not** evidence of absence. The one-sided normal approximation assumes chance green hits; correlations can invalidate it.

Tests compare full-sequence counts at multiple widths to [Transformers' reference implementation](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/watermarking.py) on CPU. Selfhash includes the current candidate in the seed window; lefthash uses the preceding token. This does not imply compatibility with arbitrary hardware or providers.

For SynthID, `adafai.watermark.synthid.detect_synthid` requires the matching keys, n-gram length, tokenizer with EOS, and a compatible trained Bayesian detector. It uses Transformers' default processor settings for other options. Tests compare the wrapper to a locally initialized reference detector, not a deployed provider or a validated detection rate.

---

## Honest limitations

> **Never use ADAFAI as sole evidence in an academic-integrity or disciplinary decision.**
> No detector on the market — this one included — is accurate enough to justify that.

- **Narrow benchmark, not a guarantee.** The [reproducible English HC3 check](benchmarks/README.md) covers 1,116 held-out question pairs. On the 2,133 scored answers the fitted profile raised AUROC from 0.801 to 0.963. It flagged 456 of 1,116 machine answers and 4 of 1,116 human answers, with 1,186 uncertain results and 99 abstentions. This is not 96% accuracy. Do not treat a low score as proof of human writing.
- **Rewriting changes scores.** A paraphrase can change style and structure. The research-abstract profile includes paraphrased machine and human controls, but it cannot identify a particular rewriting service or recover original authorship. Do not use it to judge an individual.
- **Scope matters.** The rules target English prose, not code, poetry or other languages. As conservative guardrails, the tool abstains below 150 words, below 80% Latin letters or at 80% repeated trigrams. This is not language identification. Abstentions have no document score and skip model downloads. Metrics remain available for inspection.
- **Non-native English writers get false positives.** Stylometric and perplexity signals systematically misfire on ESL writing across every tool in this space. If you deploy this in an educational setting without accounting for that, you will disproportionately harm the students least able to contest it.
- **Formatting cannot identify an author.** The Unicode diagnostic and legacy `provenance_flags` field describe characters, including ordinary emoji joiners and smart quotes. They do not directly raise a document or sentence score. Phrases count once per nonoverlapping match, preferring the longest complete phrase. Apostrophes inside contractions do not split words.
- **Per-sentence scores are navigation hints, not mini-verdicts.** They exist to show *where* the document-level signals concentrate. A flagged sentence is a reason to look closer, not evidence about that sentence.

---

## Roadmap

- [x] [Paired HC3 evaluation](benchmarks/README.md) with AUROC, coverage and per-source verdict counts
- [x] Evaluate on [paired RAID abstracts](benchmarks/README.md#research-abstracts-robustness-to-paraphrasing) and their published paraphrases
- [ ] Expand to more domains and M4, with enough human examples for low false-positive-rate estimates
- [x] **Fitted Q&A profile** with development cutoffs and inspectable contributions
- [ ] **Calibrated thresholds** — publish validated cutoffs for specific model pairs and domains. Until then, report raw ratios only
- [ ] Fast-DetectGPT and GLTR over a shared forward pass
- [x] Per-sentence scoring for mixed human/AI documents (`adafai.spans`, powers the web UI heatmap)

---

## Project layout

```
adafai/
├── stylometry.py          # lexical + statistical features (no deps)
├── unicode_forensics.py   # character-level provenance (no deps)
├── discourse.py           # rhetorical-scaffold features, robust to rewriting (no deps)
├── spans.py               # per-sentence localization + reasons (no deps)
├── perplexity.py          # perplexity + burstiness
├── binoculars.py          # cross-model loss ratio
├── detector.py            # ensemble → score + verdict
├── cli.py                 # adafai detect [--spans] / adafai watermark
└── watermark/
    ├── kirchenbauer.py    # green/red-list z-test (reference-interoperable)
    ├── synthid.py         # SynthID-Text detector wrapper
    └── providers.py       # available provider integrations
docs/                      # web UI (zero-dependency JS port of the core signals)
tests/                     # assert-based, no framework required
tests/fixtures/            # real false-negative report texts, shared by the Python and JS checks
```

Run the checks:

```bash
python tests/test_stylometry.py && python tests/test_unicode_forensics.py && python tests/test_kirchenbauer.py
python tests/test_spans.py && python tests/test_discourse.py && python tests/test_evidence.py
python tests/test_evaluation.py && python tests/test_hc3.py && python tests/test_peer.py
python tests/test_abstracts.py
python tests/test_watermark_checks.py  # requires torch + Transformers
python tests/test_model_signals.py  # optional dependencies enable tensor tests
node tests/test_web_ui.mjs   # browser-port parity behaviors
```

`adafai detect --spans` additionally lists the most AI-like sentences and the
reason for each — useful for mixed human/AI documents.

---

## Contributing

Issues and PRs welcome — particularly labeled evaluation data, which is the
single thing most blocking real accuracy numbers.

Please don't submit PRs that add accuracy claims without measurement to back them.

## License

[MIT](LICENSE) © 2026 Viraj Shoor for the software. The two generated HC3 coefficient files are [CC BY-SA 4.0, derived from Guo et al.](benchmarks/README.md#opt-in-fitted-qa-profile).
