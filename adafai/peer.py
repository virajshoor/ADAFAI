"""Local comparison with a pinned MIT-licensed GPT-2 output detector.

No downloads. Only use the verified model files described in benchmarks/README.md.
"""
import hashlib
import math
from functools import lru_cache
from pathlib import Path

REPO = "openai-community/roberta-base-openai-detector"
REVISION = "6cba99c003b711c7fe94f8a3aa2be35a792cb6fa"
# From benchmarks.peer; obtained from a separate development sample.
CUTOFFS = {"ai_above": 0.75, "human_below": 0.25}
CHECKSUMS = {
    "config.json": "bd2b40605e167659786107548562d94a87a3cb50c084ccc386d7177ccfb1d268",
    "tokenizer.json": "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
    "tokenizer_config.json": "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "vocab.json": "9e7f63c2d15d666b52e21d250d2e513b87c9b713cfa6987a82ed89e5e6e50655",
    "model.safetensors": "3abd6d2b005f5876b945cb5b68ddde04f6e28fbd9c5d6dc5adfb06ba647e0546",
}


@lru_cache(maxsize=1)
def load(directory):
    root = Path(directory)
    for name, expected in CHECKSUMS.items():
        path = root / name
        digest = hashlib.sha256()
        if not path.is_file():
            raise ValueError(f"Missing peer file {name}; see benchmarks/README.md")
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {name}; see benchmarks/README.md")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        root, local_files_only=True, use_safetensors=True, trust_remote_code=False).eval()
    if model.config.label2id != {"Fake": 0, "Real": 1}:
        raise ValueError("Unexpected RoBERTa label mapping")
    return tokenizer, model, torch


def scores(texts, directory):
    tokenizer, model, torch = load(directory)
    with torch.inference_mode():
        inputs = tokenizer(texts, padding=True, max_length=512, truncation=True, return_tensors="pt")
        values = model(**inputs).logits.softmax(dim=-1)[:, 0].tolist()
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Invalid peer score")
    return values


def combine(hc3, peer):
    """Fixed equal weighting. Opposing directions cannot produce a firm call."""
    if (hc3 - 0.5) * (peer - 0.5) <= 0:
        return 0.5
    return round((hc3 + peer) / 2, 4)


def add_comparison(result, text, directory):
    from adafai.hc3 import verdict

    raw = scores([text], directory)[0]
    initial = result["score"]
    result["score"] = combine(initial, raw)
    result["verdict"] = verdict(result["score"], CUTOFFS)
    result["profile_details"].update(CUTOFFS, hc3_index=initial, peer_index=raw,
                                     peer_model=REPO, peer_revision=REVISION)
    result["note"] += (" Compared with a local GPT-2 output detector on the first "
                       "512 tokens. Opposing directions return uncertain.")
