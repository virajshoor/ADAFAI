"""Perplexity and burstiness diagnostics. Both depend on the model and domain.

The legacy component index is descriptive only, not an ensemble vote.
"""
import math
import statistics

from adafai.stylometry import _sentences

_model_cache: dict[str, tuple] = {}


def _load(model_name: str):
    if model_name in _model_cache:
        return _model_cache[model_name]
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise ImportError(
            "perplexity scoring needs torch + transformers: "
            "pip install torch transformers"
        ) from e
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    _model_cache[model_name] = (tokenizer, model, torch)
    return _model_cache[model_name]


def _text_perplexity(text: str, tokenizer, model, torch) -> float:
    if not text.strip():
        return float("nan")
    ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    input_ids = ids["input_ids"]
    if input_ids.shape[1] < 2:
        return float("nan")
    with torch.no_grad():
        out = model(input_ids, labels=input_ids)
    try:
        value = math.exp(out.loss.item())
    except OverflowError:
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def analyze_perplexity(text: str, model_name: str = "distilgpt2") -> dict:
    """First 1,024 tokens of the text and up to 1,024 per sentence."""
    tokenizer, model, torch = _load(model_name)

    whole_ppl = _text_perplexity(text, tokenizer, model, torch)

    sentences = _sentences(text)
    sent_ppls = [_text_perplexity(s, tokenizer, model, torch) for s in sentences]
    sent_ppls = [p for p in sent_ppls if not math.isnan(p)]

    if len(sent_ppls) >= 2:
        burstiness = statistics.pstdev(sent_ppls)
    else:
        burstiness = float("nan")

    # Heuristic mapping into [0, 1]; low perplexity/burstiness -> AI-like.
    # Centered on typical distilgpt2 ranges for natural English prose.
    ppl_term = 1.0 - min(whole_ppl, 100.0) / 100.0 if not math.isnan(whole_ppl) else 0.5
    burst_term = 1.0 - min(burstiness, 60.0) / 60.0 if not math.isnan(burstiness) else 0.5
    score = 0.5 * ppl_term + 0.5 * burst_term

    return {
        "model": model_name,
        "max_tokens_per_input": 1024,
        "perplexity": round(whole_ppl, 2) if not math.isnan(whole_ppl) else None,
        "burstiness": round(burstiness, 2) if not math.isnan(burstiness) else None,
        "score": round(min(max(score, 0.0), 1.0), 4),
    }
