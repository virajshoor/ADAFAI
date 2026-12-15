<div align="center">

# ADAFAI

### Automated Detection Algorithm For Artificial Intelligence

**An open-source, multi-signal toolkit for detecting AI-generated text — and for reading the watermarks model providers have started shipping.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)](#honest-limitations)

</div>

---

## Why another detector

Most AI detectors are a black box that returns a percentage. That percentage gets
used to accuse students of cheating, and nobody — including the vendor — can
explain where it came from.

ADAFAI takes the opposite stance:

- **Every signal is separable and inspectable.** You get each component score, not just a verdict.
- **Watermark detection is kept separate from statistical guessing.** A green-list z-test is a cryptographic result with a real p-value. Blending it into a vibes-based average would throw away the only part that can actually be *proven*.
- **It can abstain.** Under 150 words, with mostly repetitive text, or with too little Latin script, the verdict is `insufficient evidence` and the document score is `null`.
- **The limitations are in the README, not buried.** [Read them](#honest-limitations) before you use this on a real person.

---

## Quick start

```bash
git clone https://github.com/virajshoor/ADAFAI.git
cd ADAFAI
pip install -e .
```

The core signals are **standard library only** — no dependencies, no model downloads:

```bash
adafai detect --file tests/fixtures/ai_essay_original.txt
```

```
verdict : uncertain
score   : 0.3999  (heuristic index, not a probability)
words   : 960

signals:
  stylometry   0.1643
  unicode      0.0  (formatting only)
  discourse    0.6019

Heuristic ensemble with unfitted weights - triage signal, not proof.
```

For long English **question answers similar to HC3**, select the fitted profile in the browser, call `analyze(text, profile="hc3")`, or run:

```bash
adafai detect --profile hc3 --file answer.txt
```

It explains each feature contribution. Its conservative uncertainty band is fitted for this narrow use case, not essays or current models. It is a document model, so do not combine it with `--models` or `--spans`. The general heuristic remains the default.

For a second opinion on similar Q&A, Python users can supply a [verified local RoBERTa detector](benchmarks/README.md#optional-external-detector-comparison) via `--profile hc3 --peer-dir /path/to/files` or `analyze(text, profile="hc3", peer_dir="/path/to/files")`. It never uploads text. If the two indices disagree about direction, ADAFAI returns uncertain. On a 128-pair subset the combination beat HC3 alone at ranking but not standalone RoBERTa. This option requires the separately downloaded file set and `.[models]`.

For **English research abstracts**, select `Research abstracts only (RAID)` in the browser, `--profile abstracts` on the CLI or `analyze(text, profile="abstracts")` in Python. This profile was fitted on original and paraphrased abstracts. On 357 held-out source groups, including rewrites in training increased rewritten machine-source flags from 104 to 139 and human-source flags from 4 to 5; it also missed more original machine answers. [Read the full benchmark and tradeoffs](benchmarks/README.md#research-abstracts-robustness-to-paraphrasing). Neither fitted profile is intended for general essays.

Add optional language-model diagnostics to the general profile. They download model weights on first use. Neither diagnostic changes the document verdict: the shipped model pair has no validated cutoff for your text.

```bash
pip install -e ".[models]"
adafai detect --file essay.txt --models
```

Binoculars reports the raw [reference loss ratio](https://github.com/ahans30/Binoculars/tree/main/binoculars) over at most 512 tokens. `analyze_binoculars(text, threshold=...)` compares the unrounded ratio against a positive, finite cutoff you have validated on the same models and domain. Otherwise `threshold`, `below_threshold` and the legacy `score` are null. A lower ratio is not a probability. Perplexity covers up to 1,024 input tokens and up to 1,024 tokens per sentence for burstiness.

As a library:

```python
from adafai import analyze

result = analyze(open("essay.txt").read(), use_models=True)
print(result["verdict"], result["score"])
print(result["signals"]["binoculars"])
```

---

## Web UI

**[https://virajshoor.github.io/ADAFAI/](https://virajshoor.github.io/ADAFAI/)** — paste any amount
of text and get descriptive metrics. In general mode, when there is enough evidence, you also get a verdict and a sentence-by-sentence
heatmap where clicking a sentence shows exactly *why* it scored what it did
(named tell-phrases, invisible characters, local diversity, repetition).

The UI is a zero-dependency static site in `docs/`: the core signals are ported
to JavaScript and run entirely in your browser, so **nothing is uploaded and
there is no length limit**. The torch-based signals (perplexity, Binoculars,
watermarks) can't run in a browser and remain Python-only.

It deploys via `.github/workflows/pages.yml` on every push to `main` that
touches `docs/`. One-time setup: **Settings → Pages → Source → GitHub Actions**.

---

## What it detects

| Signal | What it measures | Deps | Status |
|---|---|:--:|:--:|
| **Stylometry** | Lexical diversity (MATTR), sentence-length variance, punctuation entropy, self-repetition, and density of overused AI-tell phrases (*delve, underscore, tapestry, pivotal…*) | none | ✅ |
| **Unicode forensics** | Formatting diagnostics only. Mixed-script lookalikes are reported within words, not for standalone Greek or Cyrillic text. Formatting is not a vote on authorship. | none | ✅ |
| **Discourse structure** | Patterns that may or may not survive a rewrite: negation pivots (*not merely X… but rather Y*), rule-of-three lists, self-answered questions (*Slightly creepy? Sure.*), per-paragraph punch-line cadence, paragraph-length uniformity | none | ✅ |
| **Perplexity + burstiness** | How predictable the text is under the chosen model, and how that varies between sentences | torch | ✅ |
| **Binoculars** | Performer next-token loss divided by observer-to-performer cross-entropy ([Hans et al., ICML 2024](https://arxiv.org/abs/2401.12070)) | torch | ✅ |
| **Green-list watermark** | Kirchenbauer et al. z-test — **verified interoperable** with the reference implementation | torch | ✅ |
| **Fast-DetectGPT** | Conditional probability curvature ([Bao et al.](https://arxiv.org/abs/2310.05130)) | torch | 🚧 |
| **GLTR rank buckets** | Token-rank histogram ([Gehrmann et al.](https://arxiv.org/abs/1906.04043)) | torch | 🚧 |

---

## Watermarking: what each provider actually does

This is the part of the landscape that changed fastest, and it's where detection
can be *certain* rather than statistical — but only if you hold the key.

| Provider | Status | Can outsiders detect it? |
|---|---|---|
| **Google** (Gemini) | [SynthID-Text](https://www.nature.com/articles/s41586-024-08025-4) has run in production since 2024 — the first LLM watermark deployed at scale. Biases sampling via *Tournament Sampling*: pseudorandom scoring functions seeded by a secret key and the preceding n-gram decide which token wins each position. | ❌ Only via Google's gated SynthID Detector. Production keys are not published. |
| **Anthropic** (Claude) | Began embedding an invisible text watermark on **2 August 2026**, biasing the randomness behind word choice. Driven by EU AI Act Article 50; no opt-out. A detection API has been announced but not yet shipped publicly. | ⏳ Not yet — no public endpoint. Won't catch heavily rewritten, mixed, or very short text even once it lands. |
| **OpenAI** (ChatGPT) | Built a working cryptographic watermarking prototype years ago and **deliberately never shipped it**, citing robustness, false positives, and user backlash. | ➖ Nothing to detect. Reported honestly rather than faked. |

### What ADAFAI can genuinely do today

Watermarks you generate yourself, where you hold the key:

```python
from adafai.watermark import detect_green_red
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
ids = tok(suspect_text, return_tensors="pt")["input_ids"][0]

print(detect_green_red(ids, hash_key=15485863, vocab_size=len(tok)))
# {'z_score': 11.4, 'p_value': 2.3e-30, 'is_watermarked': True, ...}
```

```bash
adafai watermark --file output.txt --tokenizer gpt2 --key 15485863
```

This detector reproduces the reference PRNG exactly — `torch.randperm` seeded
`hash_key * prev_token`, both `lefthash` and `selfhash` schemes. The test suite
asserts green-list equality against `transformers`' own
`WatermarkLogitsProcessor` rather than against itself, so interoperability is
proven, not assumed.

---

## Honest limitations

> **Never use ADAFAI as sole evidence in an academic-integrity or disciplinary decision.**
> No detector on the market — this one included — is accurate enough to justify that.

- **Narrow benchmark, not a guarantee.** The [reproducible English HC3 check](benchmarks/README.md) covers 1,116 held-out question pairs. On the 2,133 scored answers the fitted profile raised AUROC from 0.801 to 0.963. It flagged 456 of 1,116 machine answers and 4 of 1,116 human answers, with 1,186 uncertain results and 99 abstentions. This is not 96% accuracy. Do not treat a low score as proof of human writing.
- **Rewriting changes scores.** A paraphrase can change style and structure. The research-abstract profile includes paraphrased machine and human controls, but it cannot identify a particular rewriting service or recover original authorship. Do not use it to judge an individual.
- **Scope matters.** The rules target English prose, not code, poetry or other languages. As conservative guardrails, the tool abstains below 150 words, below 80% Latin letters or at 80% repeated trigrams. This is not language identification. Abstentions have no document score and skip model downloads. Metrics remain available for inspection.
- **Non-native English writers get false positives.** Stylometric and perplexity signals systematically misfire on ESL writing across every tool in this space. If you deploy this in an educational setting without accounting for that, you will disproportionately harm the students least able to contest it.
- **Formatting cannot identify an author.** The Unicode diagnostic and legacy `provenance_flags` field describe characters, including ordinary emoji joiners and smart quotes. They do not directly raise a document or sentence score. Phrases count once per nonoverlapping match, preferring the longest complete phrase. Apostrophes inside contractions do not split words.
- **Per-sentence scores are navigation hints, not mini-verdicts.** They exist to show *where* the document-level signals concentrate. A flagged sentence is a reason to look closer, not evidence about that sentence.

---

## Roadmap

- [x] [Paired HC3 evaluation](benchmarks/README.md) with AUROC, coverage and per-source verdict counts
- [x] Evaluate on [paired RAID abstracts](benchmarks/README.md#research-abstracts-robustness-to-paraphrasing) and their published paraphrases
- [ ] Expand to more domains and M4, with enough human examples for low false-positive-rate estimates
- [x] **Fitted Q&A profile** with development cutoffs and inspectable contributions
- [ ] **Calibrated thresholds** — publish validated cutoffs for specific model pairs and domains. Until then, report raw ratios only
- [ ] Fast-DetectGPT and GLTR over a shared forward pass
- [x] Per-sentence scoring for mixed human/AI documents (`adafai.spans`, powers the web UI heatmap)
- [ ] Anthropic watermark API once the endpoint ships

---

## Project layout

```
adafai/
├── stylometry.py          # lexical + statistical features (no deps)
├── unicode_forensics.py   # character-level provenance (no deps)
├── discourse.py           # rhetorical-scaffold features, robust to rewriting (no deps)
├── spans.py               # per-sentence localization + reasons (no deps)
├── perplexity.py          # perplexity + burstiness
├── binoculars.py          # cross-model loss ratio
├── detector.py            # ensemble → score + verdict
├── cli.py                 # adafai detect [--spans] / adafai watermark
└── watermark/
    ├── kirchenbauer.py    # green/red-list z-test (reference-interoperable)
    ├── synthid.py         # SynthID-Text detector wrapper
    └── providers.py       # per-provider watermark status
docs/                      # web UI (zero-dependency JS port of the core signals)
tests/                     # assert-based, no framework required
tests/fixtures/            # real false-negative report texts, shared by the Python and JS checks
```

Run the checks:

```bash
python tests/test_stylometry.py && python tests/test_unicode_forensics.py && python tests/test_kirchenbauer.py
python tests/test_spans.py && python tests/test_discourse.py && python tests/test_evidence.py
python tests/test_evaluation.py && python tests/test_hc3.py && python tests/test_peer.py
python tests/test_abstracts.py
python tests/test_model_signals.py  # optional dependencies enable tensor tests
node tests/test_web_ui.mjs   # browser-port parity behaviors
```

`adafai detect --spans` additionally lists the most AI-like sentences and the
reason for each — useful for mixed human/AI documents.

---

## Contributing

Issues and PRs welcome — particularly labeled evaluation data, which is the
single thing most blocking real accuracy numbers.

Please don't submit PRs that add accuracy claims without measurement to back them.

## License

[MIT](LICENSE) © 2026 Viraj Shoor for the software. The two generated HC3 coefficient files are [CC BY-SA 4.0, derived from Guo et al.](benchmarks/README.md#opt-in-fitted-qa-profile).
