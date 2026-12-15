"""Google DeepMind SynthID-Text detector, via Hugging Face `transformers`.

SynthID-Text (Dathathri et al., Nature 2024) biases sampling with
"Tournament Sampling": each position's token competes across k rounds
of pseudorandom scoring functions seeded by the secret keys + preceding
n-gram. Detection is a Bayesian classifier over how often the observed
tokens win their tournaments versus chance.

This wraps transformers>=4.46's official SynthIDTextWatermarkDetector.
It requires:
  1. the same `keys` / `ngram_len` used at generation time, and
  2. a BayesianDetectorModel calibrated on watermarked vs. unwatermarked
     samples from that same model+keys (see transformers'
     examples/research_projects/synthid_text/detector_training.py).

Usable for self-hosted open-weight models you watermark yourself (e.g.
Gemma via SynthIDTextWatermarkingConfig). This does not provide a production-provider
detector - see watermark/providers.py.
"""


def detect_synthid(
    text: str,
    tokenizer_name: str,
    detector_model_path: str,
    keys: list[int],
    ngram_len: int = 5,
) -> dict:
    import math
    if not keys or ngram_len < 2:
        raise ValueError("Provide the generation keys and an ngram_len of at least 2")
    try:
        import torch
        from transformers import (
            AutoTokenizer,
            BayesianDetectorModel,
            SynthIDTextWatermarkDetector,
            SynthIDTextWatermarkingConfig,
        )
    except ImportError as e:
        raise ImportError(
            "SynthID detection needs a recent transformers: "
            "pip install -U transformers"
        ) from e

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.eos_token_id is None:
        raise ValueError("SynthID requires a tokenizer with an EOS token")
    ids = tokenizer([text], return_tensors="pt", padding=False)["input_ids"]
    if ids.shape[1] < ngram_len:
        return {"watermark_probability": None, "is_watermarked": False,
                "reason": "insufficient tokens for a SynthID n-gram"}
    detector_model = BayesianDetectorModel.from_pretrained(detector_model_path).eval()
    if detector_model.config.watermarking_depth != len(keys):
        raise ValueError("Key count must match the trained detector depth")
    config = SynthIDTextWatermarkingConfig(keys=keys, ngram_len=ngram_len)
    processor = config.construct_processor(vocab_size=len(tokenizer), device=detector_model.device)
    detector = SynthIDTextWatermarkDetector(
        detector_module=detector_model, logits_processor=processor, tokenizer=tokenizer,
    )
    with torch.inference_mode():
        output = detector(ids.to(detector_model.device))
    posterior = getattr(output, "posterior_probabilities", None)
    if posterior is None:
        posterior = output[0]
    prob = posterior.item()
    if not math.isfinite(prob) or not 0 <= prob <= 1:
        raise ValueError("Invalid Bayesian detector output")
    return {"watermark_probability": round(prob, 4), "is_watermarked": prob > 0.5}
