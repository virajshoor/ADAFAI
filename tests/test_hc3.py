"""Check model export, abstentions, and train/development/test isolation."""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adafai import analyze
from adafai._hc3_weights import MODEL
from adafai.hc3 import predict, verdict
from benchmarks.fit_hc3 import examples, export, thresholds


def test_profile_explains_its_index():
    text = (ROOT / "tests/fixtures/ai_essay_original.txt").read_text(encoding="utf-8")
    assert analyze(text) == analyze(text, profile="general")
    result = analyze(text, profile="hc3")
    assert result["score"] == 0.3523
    assert result["verdict"] == "uncertain"
    details = result["profile_details"]
    terms = details["logit_contributions"]
    assert len(terms) == 8
    z = details["intercept"] + sum(terms.values())
    assert abs(1 / (1 + math.exp(-z)) - result["score"]) < 0.0002
    assert predict(MODEL["means"], MODEL)[1] == dict.fromkeys(terms, 0)


def test_profile_abstains_and_rejects_mixed_modes():
    for text in ("too short", "one two three " * 90, "λόγος " * 200):
        r = analyze(text, profile="hc3")
        assert r["score"] is None and "profile_details" not in r
    for args in (dict(profile="unknown"), dict(profile="hc3", use_models=True)):
        try:
            analyze("text", **args)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected invalid option error")


def test_ties_are_uncertain_and_tails_conservative():
    model = thresholds([0.7] * 99 + [0.8], [0.3] * 99 + [0.2])
    assert model == {"human_below": 0.3, "ai_above": 0.7}
    assert verdict(0.7, model) == verdict(0.3, model) == "uncertain"
    assert verdict(0.2999, model) == "likely human"
    assert verdict(0.7001, model) == "likely AI-generated"
    assert thresholds([0.1], [0.9]) == {"human_below": 0.5, "ai_above": 0.5}


def test_filter_precedes_feature_extraction():
    data = [
        ("test", "wiki_csai", "skip", "skip"),
        ("development", "medicine", "skip", "skip"),
        ("train", "finance", "skip", "skip"),
        ("train", "reddit_eli5", "h", "a"),
        ("development", "wiki_csai", "x", "y"),
    ]
    with patch("benchmarks.fit_hc3.analyze", return_value={"score": None}) as mock:
        assert list(examples(data)) == []
    assert [args[0][0] for args in mock.call_args_list] == list("haxy")


def test_browser_and_python_have_matching_model():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for name in ("docs", "adafai"):
            (root / name).mkdir()
        export(MODEL, root)
        for path in ("docs/hc3_weights.js", "adafai/_hc3_weights.py"):
            assert (root / path).read_text() == (ROOT / path).read_text()


def test_cli_profile_and_incompatible_options():
    cmd = [sys.executable, "-m", "adafai.cli", "detect", "--profile", "hc3",
           "--file", "tests/fixtures/ai_essay_original.txt"]
    r = json.loads(subprocess.check_output(cmd + ["--json"], cwd=ROOT))
    assert r["score"] == 0.3523 and r["profile"] == "hc3"
    for opt in ("--models", "--spans"):
        p = subprocess.run(cmd + [opt], cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 2 and "document model" in p.stderr


if __name__ == "__main__":
    test_profile_explains_its_index()
    test_profile_abstains_and_rejects_mixed_modes()
    test_ties_are_uncertain_and_tails_conservative()
    test_filter_precedes_feature_extraction()
    test_browser_and_python_have_matching_model()
    test_cli_profile_and_incompatible_options()
    print("ok")
