"""Regression cases shared conceptually with the no-dependency browser port."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adafai import analyze, analyze_discourse, analyze_spans, analyze_unicode
from adafai.stylometry import _words, ai_phrase_density, phrase_matches


def test_words_and_phrases_do_not_overcount():
    assert _words("They’re in a café. ''") == ["they're", "in", "a", "café"]
    assert _words("cafe\u0301") == ["café"]
    assert phrase_matches("Robustly, we delve   into a rich tapestry; boasts.") == [
        "delve into", "rich tapestry", "boasts",
    ]
    assert ai_phrase_density("plays a pivotal role", 1000) == 1
    assert analyze_discourse("It isn’t ready, but it works.") == analyze_discourse(
        "It isn't ready, but it works."
    )
    assert analyze_spans("Literal \ue000 stays.")["sentences"][0]["text"] == "Literal \ue000 stays."


def test_ordinary_multilingual_text_is_not_evasion():
    assert analyze_unicode("Мой текст. Greek: Αθήνα.")["score"] == 0
    assert len(analyze_unicode("xΑx xАx")["homoglyphs"]) == 2
    sample = (ROOT / "tests/fixtures/ai_essay_original.txt").read_text(encoding="utf-8")
    assert analyze(sample)["score"] == analyze("👩‍💻 " + sample)["score"]
    assert analyze_unicode("A\nB\x01")["flags"] == ["non-printable characters present"]


def test_abstention_has_no_score_and_skips_optional_models():
    for t in ("", "’ '" * 200, "it’s " * 149, "да " * 160, "a tiny loop. " * 80):
        r = analyze(t, use_models=True)
        assert r["verdict"] == "insufficient evidence"
        assert r["score"] is None
        assert "perplexity" not in r["signals"]


def test_cli_abstention():
    cmd = [sys.executable, "-m", "adafai.cli", "detect", "--text", "Too short."]
    plain = subprocess.check_output(cmd + ["--spans"], cwd=ROOT, text=True)
    assert "insufficient evidence" in plain
    assert "score   :" not in plain and "most AI-like" not in plain
    data = subprocess.check_output(cmd + ["--json"], cwd=ROOT, text=True)
    assert json.loads(data)["score"] is None


if __name__ == "__main__":
    test_words_and_phrases_do_not_overcount()
    test_ordinary_multilingual_text_is_not_evasion()
    test_abstention_has_no_score_and_skips_optional_models()
    test_cli_abstention()
    print("ok")
