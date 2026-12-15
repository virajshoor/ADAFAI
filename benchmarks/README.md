# Reproducing the English HC3 check

This is a **corpus-specific diagnostic**, not an authorship guarantee. HC3 is old, mostly Reddit ELI5 and finance Q&A. It does not establish performance on contemporary models, paraphrases, essays, or multilingual writing. AUROC measures ranking across scored texts, not the fraction of correct verdicts.

From the repository root with Python 3.10+:

```bash
curl -fL 'https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/4d0ff18143b5a7e1b1e79beb540c04549d1e59d3/all.jsonl' -o /tmp/hc3.jsonl
python -m benchmarks.hc3 /tmp/hc3.jsonl
python tests/test_evaluation.py
```

Source: [Guo et al., Human ChatGPT Comparison Corpus](https://huggingface.co/datasets/Hello-SimpleAI/HC3). Respect its terms and source-specific licences. This repository contains no corpus text or answer identifiers. The local reader verifies SHA-256 before analysis and never sends text anywhere.

## Protocol

* Use the first human and first ChatGPT answer per question. Require at least 150 whitespace-delimited words in **both** before seeing any score. This prefilter is deliberately independent of ADAFAI's tokenizer. A document can still be too short to score.
* Keep the first eligible occurrence of each question or answer, comparing casefolded text with collapsed whitespace. If either answer appeared before, skip the pair. This removes exact normalized duplicates, not all near duplicates.
* Split by the first eight hexadecimal digits of the normalized question's SHA-256, modulo 10. Buckets 0–5: training (3,451 pairs); 6–7: development (1,094); 8–9: test (1,116). Keep both sides in the same split. Evaluate on test only.
* Report AUROC on non-null document scores, with half credit for ties. Report each verdict count over **all** documents, including abstentions and uncertainty. A one-class slice has no AUROC. Do not estimate a 0.01% false positive rate on this small sample.

## Heuristic baseline

After the evidence-quality fixes, the test split had 2,232 answers, 2,133 scored. AUROC was **0.800584**. The default threshold never returned “likely AI-generated” on this split; good ranking alone does not yield useful decisions.

| Source label | Likely human | Uncertain | Likely AI-generated | Insufficient evidence |
|---|---:|---:|---:|---:|
| Human | 1,002 | 20 | 0 | 94 |
| ChatGPT | 914 | 197 | 0 | 5 |

Raw aggregate output by source is in [heuristic.json](heuristic.json).
