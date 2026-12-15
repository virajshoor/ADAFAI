"""Document scoring profiles with optional language-model diagnostics.

Always-on signals (stylometry, unicode forensics, discourse structure) are
pure standard library. Perplexity and Binoculars need torch+transformers
and run only with use_models=True. Neither changes the document verdict.

The default profile uses heuristic weights. The optional HC3 Q&A profile
uses coefficients fitted on labeled data and a development uncertainty band.
Treat the score as triage, not proof - see README "Limitations". See benchmarks/README.md for how to
measure ranking, verdict counts and abstentions on a paired corpus.

Watermark checks live in adafai.watermark and are deliberately separate:
a keyed watermark test has a different null hypothesis from style
classification. Unicode formatting is a diagnostic, not proof of origin.
"""
import unicodedata

from adafai.discourse import analyze_discourse
from adafai.stylometry import analyze_stylometry
from adafai.unicode_forensics import analyze_unicode

# Below this, statistical signals are noise. The literature is
# consistent that short texts are not reliably classifiable.
MIN_WORDS_FOR_VERDICT = 150


def _abstain_reason(text: str, style: dict) -> str | None:
    n = style["word_count"]
    if n < MIN_WORDS_FOR_VERDICT:
        return f"{n} words is below the {MIN_WORDS_FOR_VERDICT}-word floor."
    # These are English heuristics. This coarse script check is not a
    # language classifier: plenty of non-English prose uses Latin script.
    letters = [c for c in text if c.isalpha()]
    latin = sum(unicodedata.name(c, "").startswith("LATIN ") for c in letters)
    if not letters or latin < 0.8 * len(letters):
        return "Not enough Latin-script text for these English writing signals."
    if style["repeated_trigram_ratio"] >= 0.8:
        return "Too much repeated material for a useful comparison."
    return None


def analyze(
    text: str,
    use_models: bool = False,
    perplexity_model: str = "distilgpt2",
    binoculars_observer: str = "distilgpt2",
    binoculars_performer: str = "gpt2",
    *,
    profile: str = "general",
    peer_dir: str | None = None,
) -> dict:
    if profile not in ("general", "hc3", "abstracts"):
        raise ValueError("profile must be 'general', 'hc3' or 'abstracts'")
    if peer_dir is not None and profile != "hc3":
        raise ValueError("peer_dir requires the HC3 profile")
    if profile != "general" and use_models:
        raise ValueError("Fitted profiles cannot be combined with use_models")
    signals = {
        "stylometry": analyze_stylometry(text),
        "unicode": analyze_unicode(text),
        "discourse": analyze_discourse(text),
    }
    # Discourse is weighted on par with stylometry on purpose: the surface
    # statistics stylometry measures are exactly what a humanizer pass
    # rewrites, while the rhetorical scaffold is what survives it.
    weights = {"stylometry": 0.30, "discourse": 0.35}
    reason = _abstain_reason(text, signals["stylometry"])

    if use_models and reason is None:
        from adafai.binoculars import analyze_binoculars
        from adafai.perplexity import analyze_perplexity

        signals["perplexity"] = analyze_perplexity(text, model_name=perplexity_model)

        signals["binoculars"] = analyze_binoculars(
            text, observer_name=binoculars_observer, performer_name=binoculars_performer
        )

    total = sum(weights.values())
    score = sum(signals[k]["score"] * w for k, w in weights.items()) / total

    word_count = signals["stylometry"]["word_count"]
    if reason is not None:
        verdict = "insufficient evidence"
    elif score < 0.30:
        verdict = "likely human"
    elif score < 0.70:
        verdict = "uncertain"
    else:
        verdict = "likely AI-generated"

    result = {
        "profile": profile,
        "score": None if reason else round(score, 4),
        "verdict": verdict,
        "word_count": word_count,
        "signals": signals,
    }

    if reason:
        result["note"] = reason + " No authorship score; details are descriptive only."
    elif profile == "abstracts":
        from adafai.abstracts import classify

        result.update(classify(text, signals))
    elif profile == "hc3":
        from adafai.hc3 import classify

        result.update(classify(signals))
        if peer_dir is not None:
            from adafai.peer import add_comparison

            add_comparison(result, text, peer_dir)
    else:
        result["note"] = (
            "Heuristic ensemble with unfitted weights - triage signal, not proof. "
            "Never use as sole evidence in an academic-integrity or disciplinary decision."
        )

    # Preserve the original field name for API clients.
    if signals["unicode"]["flags"]:
        result["provenance_flags"] = signals["unicode"]["flags"]

    return result
