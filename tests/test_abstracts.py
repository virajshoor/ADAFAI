"""Check source grouping, held-out scoring and browser export without a corpus."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adafai import analyze
from adafai._abstract_weights import MODEL
from adafai.abstracts import BUCKETS, extract, predict
from benchmarks.raid import bucket, evaluate, export, groups


def rows(source, prefix):
    for label, key in [("human", source), ("mpt", "m" + source)]:
        for version in ("none", "paraphrase"):
            yield dict(domain="abstracts", model=label, attack=version,
                       source_id=source, adv_source_id=key,
                       generation=f"{prefix} {label} {version}")


class AbstractTests(unittest.TestCase):
    def test_no_duplicate_original_or_paraphrase_leakage(self):
        original = list(rows("a", "first"))
        duplicate = list(rows("b", "second"))
        duplicate[-1]["generation"] = original[-1]["generation"].upper()
        partial = list(rows("c", "third"))[:-1]
        data = original + duplicate + partial + list(rows("d", "last"))
        selected = list(groups(data))
        self.assertEqual([key for key, _ in selected], ["a", "d"])
        self.assertEqual(selected, list(groups(reversed(data))))
        for key, texts in selected:
            self.assertEqual(len(texts), 4)
            self.assertIn(bucket(key), range(10))

    def test_evaluation_never_counts_training_or_development(self):
        docs = [(0, 0, "none", None, 0, "training"),
                (7, 1, "none", None, 1, "development"),
                (8, 0, "none", None, None, "insufficient evidence"),
                (8, 1, "paraphrase", None, 0.5, "other version")]
        result = evaluate(docs, MODEL, "none")
        self.assertEqual(result["documents"], 1)
        self.assertEqual(result["scored"], 0)
        self.assertEqual(result["human_source"], {"insufficient evidence": 1})

    def test_frozen_export_and_profile_cli(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("docs", "adafai"):
                (root / name).mkdir()
            export(MODEL, root)
            for path in ("docs/abstract_weights.js", "adafai/_abstract_weights.py"):
                self.assertEqual((root / path).read_text(), (ROOT / path).read_text())
        self.assertEqual(len(MODEL["buckets"]), BUCKETS)
        text = (ROOT / "tests/fixtures/ai_essay_original.txt").read_text(encoding="utf-8")
        r = analyze(text, profile="abstracts")
        vector = extract(text, r["signals"])
        self.assertEqual(set(vector[0]), set(MODEL["means"]))
        self.assertEqual(predict(vector, MODEL)[0], r["score"])
        self.assertIn("word_patterns", r["profile_details"]["logit_contributions"])
        cli = [sys.executable, "-m", "adafai.cli", "detect", "--profile", "abstracts",
               "--file", "tests/fixtures/ai_essay_original.txt", "--json"]
        self.assertEqual(json.loads(subprocess.check_output(cli, cwd=ROOT)), r)

    def test_existing_quality_gates_still_apply(self):
        self.assertIsNone(analyze("too short", profile="abstracts")["score"])
        with self.assertRaises(ValueError):
            analyze("example", profile="abstracts", use_models=True)
        with self.assertRaises(ValueError):
            analyze("example", profile="abstracts", peer_dir="unused")


if __name__ == "__main__":
    unittest.main()
