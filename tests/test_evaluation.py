import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.hc3 import auc, evaluate, pairs, read_corpus


def test_auc_ties_missing_and_one_class():
    assert auc([(0, 0.1), (1, 0.8)]) == 1
    assert auc([(0, 0.9), (1, 0.3)]) == 0
    assert auc([(0, 0.1), (0, 0.5), (1, 0.5), (1, None)]) == 0.75
    assert auc([(0, None), (1, 0.9)]) is None
    assert auc([]) is None


def test_no_shared_questions_or_answers():
    def row(q, h, a):
        return json.dumps(dict(question=q, human_answers=[(h + " ") * 150],
                               chatgpt_answers=[(a + " ") * 150], source="A"))
    data = [row("first", "one", "two"), row(" FIRST  ", "other", "new"),
            row("next", "TWO", "three"), row("last", "four", "four"),
            row("short", "", "x"), row("independent", "five", "six")]
    out = list(pairs(data))
    assert len(out) == 2 and list(pairs(data)) == out
    assert [h.split()[0] for _, _, h, _ in out] == ["one", "five"]


def test_report_counts_abstentions_without_training_on_the_holdout():
    def predict(t):
        assert t in ("h", "a")
        if t == "h":
            return {"score": None, "verdict": "insufficient evidence"}
        return {"score": 0.1, "verdict": "likely human"}
    report = evaluate([("train", "A", "skip", "skip"), ("development", "A", "skip", "skip"),
                       ("test", "B", "h", "a")], predict)
    assert report["all"] == report["by_source"]["B"]
    assert report["all"]["auroc_scored"] is None
    assert report["all"]["scored"] == 1
    assert report["all"]["documents"] == 2
    assert report["all"]["human_verdicts"]["insufficient evidence"] == 1
    assert report["all"]["chatgpt_verdicts"]["likely human"] == 1


def test_unknown_corpus_rejected():
    try:
        list(read_corpus(Path(__file__)))
    except ValueError as exc:
        assert "SHA-256" in str(exc)
    else:
        raise AssertionError("Expected an error on a different snapshot")


if __name__ == "__main__":
    test_auc_ties_missing_and_one_class()
    test_no_shared_questions_or_answers()
    test_report_counts_abstentions_without_training_on_the_holdout()
    test_unknown_corpus_rejected()
    print("ok")
