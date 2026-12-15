"""Exercise full detection windows and SynthID's real Transformers processor."""
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import (
    AutoTokenizer, BayesianDetectorConfig, BayesianDetectorModel,
    SynthIDTextWatermarkDetector, SynthIDTextWatermarkingConfig, WatermarkLogitsProcessor,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adafai.watermark import detect_green_red
from adafai.watermark.kirchenbauer import DEFAULT_HASH_KEY
from adafai.watermark.synthid import detect_synthid


class WatermarkTests(unittest.TestCase):
    def test_full_sequence_matches_transformers_for_both_schemes(self):
        ids = torch.randint(0, 103, (180,), generator=torch.Generator().manual_seed(81))
        for scheme in ("selfhash", "lefthash"):
            for width in (1, 3):
                ref = WatermarkLogitsProcessor(
                    vocab_size=103, device="cpu", greenlist_ratio=0.25, hashing_key=DEFAULT_HASH_KEY,
                    seeding_scheme=scheme, context_width=width)
                start = width - int(scheme == "selfhash")
                hits = 0
                for i in range(start, len(ids)):
                    context = ids[i-start:i+1] if scheme == "selfhash" else ids[i-width:i]
                    hits += int(ids[i] in ref._get_greenlist_ids(context))
                result = detect_green_red(ids, vocab_size=103, context_width=width,
                                          seeding_scheme=scheme, ignore_repeated_ngrams=False)
                n = len(ids) - start
                rate = 25 / 103
                self.assertEqual(result["num_tokens_scored"], n)
                self.assertEqual(result["green_hits"], hits)
                self.assertEqual(result["effective_gamma"], rate)
                self.assertEqual(result["z_score"], round((hits - rate*n) / math.sqrt(n*rate*(1-rate)), 4))

    def test_invalid_or_insufficient_evidence(self):
        self.assertIsNone(detect_green_red([])["z_score"])
        for ids, kwargs in [([1, 2], {}), ([1, 2], {"vocab_size": 10, "gamma": 0}),
                            ([1], {"vocab_size": 10, "context_width": 0}),
                            ([0, 10], {"vocab_size": 10}), ([-1], {"vocab_size": 10}),
                            ([0.3, 0.7], {"vocab_size": 10}), ([[1, 2]], {"vocab_size": 10})]:
            with self.assertRaises(ValueError):
                detect_green_red(ids, **kwargs)
        tiny = detect_green_red([1, 2, 1, 2, 1, 2] * 30, vocab_size=100)
        self.assertEqual(tiny["num_tokens_scored"], 2)
        self.assertIsNone(tiny["p_value"])
        self.assertFalse(tiny["is_watermarked"])

    def test_synthid_matches_transformers_posterior(self):
        ids = torch.tensor([[1, 4, 3, 8, 2, 10, 7, 5, 6, 1, 2]])

        class Tokenizer:
            eos_token_id = 49

            def __len__(self):
                return 50

            def __call__(self, texts, **kwargs):
                return {"input_ids": ids}

        tokenizer = Tokenizer()
        keys = [7, 31, 47]
        model = BayesianDetectorModel(BayesianDetectorConfig(watermarking_depth=len(keys))).eval()
        config = SynthIDTextWatermarkingConfig(keys=keys, ngram_len=4)
        processor = config.construct_processor(vocab_size=50, device=model.device)
        ref = SynthIDTextWatermarkDetector(model, processor, tokenizer)
        with torch.inference_mode():
            expected = ref(ids)[0].item()
        with patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer), \
             patch.object(BayesianDetectorModel, "from_pretrained", return_value=model):
            result = detect_synthid("unused", "local", "local", keys, ngram_len=4)
            self.assertEqual(result["watermark_probability"], round(expected, 4))
            self.assertEqual(result["is_watermarked"], expected > 0.5)
            with self.assertRaisesRegex(ValueError, "depth"):
                detect_synthid("unused", "local", "local", keys[:-1], ngram_len=4)
            short = detect_synthid("unused", "local", "local", keys, ngram_len=20)
            self.assertIsNone(short["watermark_probability"])


if __name__ == "__main__":
    unittest.main()
