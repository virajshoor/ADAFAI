"""Opt-in English answer profile. No corpus or numerical library at runtime."""
import math

NOTE = ("Fitted on older HC3 English Q&A. Not validated for essays, other "
        "languages or newer models. This index is not proof of authorship.")


def features(signals: dict) -> dict:
    """Keep training, inference and explanation on the same eight features."""
    style = signals["stylometry"]
    discourse = signals["discourse"]
    return {
        "sentence_length_cv": style["sentence_length_cv"],
        "lexical_diversity_mattr": style["lexical_diversity_mattr"],
        "repeated_trigram_ratio": style["repeated_trigram_ratio"],
        "ai_phrase_density_per_1000w": min(20, style["ai_phrase_density_per_1000w"]),
        "punctuation_entropy": style["punctuation_entropy"],
        "negation_pivots_per_1000w": min(20, discourse["negation_pivots_per_1000w"]),
        "tricolons_per_1000w": min(20, discourse["tricolons_per_1000w"]),
        "self_qa_per_1000w": min(20, discourse["self_qa_per_1000w"]),
    }


def predict(values, model):
    """Report each term relative to the training mean, in logit units."""
    terms = {
        key: (values[key] - model["means"][key]) * coef
        for key, coef in model["coefficients"].items()
    }
    z = model["intercept"] + sum(terms.values())
    index = round(1 / (1 + math.exp(-max(-50, min(z, 50)))), 4)
    return index, {name: round(x, 4) for name, x in terms.items()}


def verdict(score, model):
    # Equality goes to uncertain to avoid optimistic handling of ties.
    if score > model["ai_above"]:
        return "likely AI-generated"
    if score < model["human_below"]:
        return "likely human"
    return "uncertain"


def classify(signals):
    from adafai._hc3_weights import MODEL

    score, terms = predict(features(signals), MODEL)
    return {
        "score": score,
        "verdict": verdict(score, MODEL),
        "note": NOTE,
        "profile_details": {
            "logit_contributions": terms,
            "intercept": MODEL["intercept"],
            "human_below": MODEL["human_below"],
            "ai_above": MODEL["ai_above"],
        },
    }
