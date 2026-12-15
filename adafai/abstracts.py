"""A document-only model for research abstracts. No runtime ML dependency."""
import math
import re
import zlib
from collections import Counter

from adafai.hc3 import features, verdict

BUCKETS = 8192
GROUPS = (
    "is are was were be being been", "the", "we our us i my", "this these those",
    "a an", "of", "in", "for", "by", "which", "that", "and", "with", "on",
    "show shows find found results", "can could would may might", "to", "as",
    "is", "its their his her", "or", "at", "has have had", "not no", "also",
    "but", "from", "using use used", "than", "through",
)
PUNCTUATION = ',.:;()-"'


def extract(text, signals):
    tokens = re.findall("[a-z]+", text.lower())
    n = max(1, len(tokens))
    size = max(1, len(text))
    counts = Counter(tokens)
    chars = Counter(text)
    style = features(signals)
    style.update({
        "digit_share": len(re.findall("[0-9]", text)) / size,
        "uppercase_share": len(re.findall("[A-Z]", text)) / size,
        "mean_word_length": sum(map(len, tokens)) / n,
        "long_word_share": sum(len(t) > 7 for t in tokens) / n,
        "short_word_share": sum(len(t) == 1 for t in tokens) / n,
    })
    for ch in PUNCTUATION:
        style["frequency " + ch] = chars[ch] / size
    for group in GROUPS:
        style["frequency " + group] = sum(counts[t] for t in group.split()) / n
    buckets = {zlib.crc32(w.encode()) % BUCKETS for w in counts if len(w) > 1}
    return style, buckets


def predict(vector, model):
    values, buckets = vector
    terms = {
        key: (values[key] - model["means"][key]) * coef
        for key, coef in model["coefficients"].items()
    }
    weights = model["buckets"]
    terms["word_patterns"] = sum(weights[i] for i in sorted(buckets)) / math.sqrt(max(1, len(buckets)))
    z = model["intercept"] + sum(terms.values())
    score = round(1 / (1 + math.exp(-max(-50, min(z, 50)))), 4)
    return score, {k: round(v, 4) for k, v in terms.items()}


def classify(text, signals):
    from adafai._abstract_weights import MODEL

    score, terms = predict(extract(text, signals), MODEL)
    return {
        "score": score,
        "verdict": verdict(score, MODEL),
        "note": ("Fitted on RAID research abstracts and their paraphrases. "
                 "Not validated for essays or general prose. This is not proof of authorship."),
        "profile_details": {
            "logit_contributions": terms,
            "intercept": MODEL["intercept"],
            "human_below": MODEL["human_below"],
            "ai_above": MODEL["ai_above"],
        },
    }
