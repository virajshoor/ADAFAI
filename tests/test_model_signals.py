"""Check optional language models without network access or large weights."""
import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adafai import analyze, binoculars as bino, perplexity as ppl

try:
    import torch
except ImportError:
    torch = None


class DiagnosticTests(unittest.TestCase):
    def test_no_borrowed_cutoff_or_neutral_vote(self):
        with patch.object(bino, "binoculars_score", return_value=0.90001):
            result = bino.analyze_binoculars("test")
            self.assertIsNone(result["threshold"])
            self.assertIsNone(result["below_threshold"])
            self.assertIsNone(result["score"])
            self.assertTrue(bino.analyze_binoculars("test", threshold=0.90002)["below_threshold"])
            self.assertFalse(bino.analyze_binoculars("test", threshold=0.90001)["below_threshold"])
        with patch.object(bino, "binoculars_score", return_value=None):
            self.assertIsNone(bino.analyze_binoculars("test", threshold=0.9)["below_threshold"])
        for bad in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                bino.analyze_binoculars("test", threshold=bad)
        self.assertIsNone(bino.binoculars_score("  "))

    def test_optional_measurements_do_not_swing_verdict(self):
        text = (ROOT / "tests/fixtures/ai_essay_original.txt").read_text(encoding="utf-8")
        base = analyze(text)
        with patch.object(bino, "analyze_binoculars", return_value={"raw_score": 0.01, "score": None}), \
             patch.object(ppl, "analyze_perplexity", return_value={"score": 1.0}):
            extra = analyze(text, use_models=True)
        for field in ("verdict", "score"):
            self.assertEqual(base[field], extra[field])
        self.assertEqual(extra["signals"]["binoculars"]["raw_score"], 0.01)
        json.dumps(extra, allow_nan=False)


@unittest.skipUnless(torch is not None, "optional torch dependency")
class LossTests(unittest.TestCase):
    def test_matches_hand_derived_asymmetric_ratio(self):
        ids = torch.tensor([[0, 1, 0]])
        p = torch.tensor([[[0.1, 0.9], [0.6, 0.4], [0.9, 0.1]]])
        q = torch.tensor([[[0.3, 0.7], [0.8, 0.2], [0.01, 0.99]]])
        numerator = -(math.log(0.7) + math.log(0.8)) / 2
        denominator = -sum(a * math.log(b) for a, b in zip(p.flatten(), q.flatten())) / 3
        got = bino._loss_ratio(p.log(), q.log(), ids, torch)
        self.assertAlmostEqual(got, numerator / denominator, places=6)
        self.assertNotAlmostEqual(got, math.exp(numerator - denominator))

    def test_invalid_shapes_and_nonfinite(self):
        ids = torch.tensor([[0, 1]])
        logits = torch.zeros((1, 2, 2))
        with self.assertRaises(ValueError):
            bino._loss_ratio(logits, logits[:, :, :1], ids, torch)
        self.assertIsNone(bino._loss_ratio(logits, logits * math.inf, ids, torch))
        self.assertIsNone(bino._loss_ratio(logits[:, :1], logits[:, :1], ids[:, :1], torch))

    def test_tokenizer_guard_precedes_model_load(self):
        try:
            import transformers
        except ImportError:
            self.skipTest("optional transformers dependency")
        tokens = [Mock(get_vocab=lambda: {"a": 0}), Mock(get_vocab=lambda: {"b": 0})]
        with patch.object(transformers.AutoTokenizer, "from_pretrained", side_effect=tokens), \
             patch.object(transformers.AutoModelForCausalLM, "from_pretrained") as load:
            with self.assertRaisesRegex(ValueError, "vocabularies"):
                bino._load_pair("left", "right")
            load.assert_not_called()

    def test_single_sequence_and_overflow(self):
        tok = Mock(return_value={"input_ids": torch.tensor([[0, 1]])})
        lm = Mock(return_value=SimpleNamespace(logits=torch.zeros((1, 2, 2)),
                                               loss=torch.tensor(2000.0)))
        with patch.object(bino, "_load_pair", return_value=(tok, lm, lm, torch)):
            self.assertAlmostEqual(bino.binoculars_score("two tokens"), 1)
            self.assertFalse(tok.call_args.kwargs["padding"])
            self.assertEqual(tok.call_args.kwargs["max_length"], 512)
        with patch.object(ppl, "_load", return_value=(tok, lm, torch)):
            result = ppl.analyze_perplexity("Dr. Smith paid 3.14 dollars. Good.")
            self.assertIsNone(result["perplexity"])
            self.assertIsNone(result["burstiness"])
            json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
