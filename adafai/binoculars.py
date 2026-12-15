"""Binoculars ratio of losses, not a ratio of exponentiated losses.

See Hans et al. and the reference metrics and detector:
https://github.com/ahans30/Binoculars/tree/main/binoculars
A cutoff is specific to the model pair, tokenizer, window and evaluation
domain. There is no validated cutoff here for DistilGPT2/GPT2.
"""
import math

_pair_cache: dict[tuple, tuple] = {}
DEFAULT_THRESHOLD = None
MAX_TOKENS = 512


def _load_pair(observer_name: str, performer_name: str):
    key = (observer_name, performer_name)
    if key in _pair_cache:
        return _pair_cache[key]
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise ImportError("Binoculars needs torch + transformers") from e
    tokenizer = AutoTokenizer.from_pretrained(observer_name)
    other = AutoTokenizer.from_pretrained(performer_name)
    if tokenizer.get_vocab() != other.get_vocab():
        raise ValueError("Binoculars requires matching token-to-ID vocabularies")
    observer = AutoModelForCausalLM.from_pretrained(observer_name).eval()
    performer = AutoModelForCausalLM.from_pretrained(performer_name).eval()
    _pair_cache[key] = (tokenizer, observer, performer, torch)
    return _pair_cache[key]


def _loss_ratio(observer, performer, ids, torch):
    """Single unpadded sequence. The denominator includes the last position."""
    if observer.shape != performer.shape or observer.shape[:2] != ids.shape:
        raise ValueError("The two models must produce matching token and vocabulary dimensions")
    if ids.shape[1] < 2:
        return None
    log_q = torch.log_softmax(performer.float(), dim=-1)
    actual = ids[:, 1:].unsqueeze(-1)
    surprise = -log_q[:, :-1].gather(-1, actual).mean().item()
    p = torch.softmax(observer.float(), dim=-1)
    cross_entropy = -(p * log_q).sum(dim=-1).mean().item()
    if not math.isfinite(surprise) or not math.isfinite(cross_entropy) or cross_entropy <= 0:
        return None
    ratio = surprise / cross_entropy
    return ratio if math.isfinite(ratio) else None


def binoculars_score(
    text: str,
    observer_name: str = "distilgpt2",
    performer_name: str = "gpt2",
) -> float | None:
    """Return the raw ratio on up to 512 tokens, or None for unusable data."""
    if not text.strip():
        return None
    tokenizer, observer, performer, torch = _load_pair(observer_name, performer_name)
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS,
                    padding=False, return_token_type_ids=False)
    ids = enc["input_ids"]
    if ids.shape[1] < 2:
        return None

    with torch.inference_mode():
        return _loss_ratio(observer(**enc).logits, performer(**enc).logits, ids, torch)


def analyze_binoculars(
    text: str,
    observer_name: str = "distilgpt2",
    performer_name: str = "gpt2",
    threshold: float | None = DEFAULT_THRESHOLD,
) -> dict:
    """Optionally compare against a user-calibrated cutoff; no pseudo-probability."""
    if threshold is not None and (not math.isfinite(threshold) or threshold <= 0):
        raise ValueError("threshold must be finite and positive")
    raw = binoculars_score(text, observer_name, performer_name)
    below = None if raw is None or threshold is None else raw < threshold
    return {
        "observer": observer_name,
        "performer": performer_name,
        "max_tokens": MAX_TOKENS,
        "raw_score": raw,
        "threshold": threshold,
        "below_threshold": below,
        "score": None,  # No calibrated probability or default ensemble vote.
    }
