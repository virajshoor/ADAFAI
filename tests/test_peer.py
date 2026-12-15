"""No network or model download needed to check the comparison protocol."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adafai import analyze
from adafai.peer import CUTOFFS, combine, load
from benchmarks.peer import limits, report, select


class PeerTests(unittest.TestCase):
    def test_direction_conflict_is_uncertain(self):
        self.assertEqual(combine(0.1, 0.99), 0.5)
        self.assertEqual(combine(0.99, 0.1), 0.5)
        self.assertEqual(combine(0.5, 1), 0.5)
        self.assertEqual(combine(0.91, 0.97), 0.94)

    def test_profile_is_opt_in_and_respects_abstention(self):
        with patch("adafai.peer.scores", return_value=[0.99]) as peer:
            self.assertIsNone(analyze("short", profile="hc3", peer_dir="unused")["score"])
            peer.assert_not_called()
            with self.assertRaises(ValueError):
                analyze("short", peer_dir="unused")
            text = (ROOT / "tests/fixtures/ai_essay_original.txt").read_text(encoding="utf-8")
            result = analyze(text, profile="hc3", peer_dir="unused")
            self.assertEqual(result["verdict"], "uncertain")
            self.assertEqual(result["profile_details"]["peer_index"], 0.99)
            self.assertEqual(result["profile_details"]["hc3_index"], 0.3523)
            peer.assert_called_once_with([text], "unused")

    def test_unverified_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "Missing"):
                load(d)
            (Path(d) / "config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load(d)

    def test_paired_sample_and_common_denominators(self):
        data = [("test", "wiki_csai", "h", "g"), ("train", "wiki_csai", "x", "y"),
                ("test", "finance", "a", "b")]
        self.assertEqual(select(data, "test"), [(0, "h"), (1, "g")])
        dev = [(0, 0.4, 0.01, 0.01), (1, 0.5, 0.9, 0.9)]
        test = dev + [(0, None, None, 1.0)]
        r = report(dev, test)
        self.assertEqual(r["common_documents"], 2)
        self.assertEqual(r["peer_auroc_common"], 1)
        self.assertEqual(r["peer_auroc_all"], 0.5)
        self.assertEqual(r["cutoffs"], limits(dev))
        self.assertLessEqual(CUTOFFS["human_below"], 0.25)
        self.assertGreaterEqual(CUTOFFS["ai_above"], 0.75)


if __name__ == "__main__":
    unittest.main()
