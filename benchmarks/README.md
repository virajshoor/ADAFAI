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

## Opt-in fitted Q&A profile

The fitted profile is deliberately **not** the default. It learns how older ChatGPT answers differ from lengthy human answers in two HC3 sources. Neither an index nor a threshold from that distribution is a probability that a particular author used AI.

```bash
# From the working tree. Fitting rewrites the two generated weights files.
python -m pip install -e ".[fit]"
python -m benchmarks.fit_hc3 /tmp/hc3.jsonl
python -m benchmarks.hc3 /tmp/hc3.jsonl --profile hc3
python tests/test_hc3.py
```

* Only `reddit_eli5` and `wiki_csai` enter training or cutoff selection. The [source table](https://github.com/Hello-SimpleAI/chatgpt-comparison-detection#dataset-copyright) lists BSD and CC BY-SA for those upstream sources; sources with unknown or custom terms are excluded from fitting and tuning. The other domains in the aggregate evaluation are out of training scope.
* A class-balanced logistic regression learns from 4,654 scored training answers. It uses standardized sentence-length variation, lexical diversity, repeated trigrams, punctuation entropy, and four rates per 1,000 words (phrases, pivots, three-part lists and self-answered questions, capped at 20 each). No site names, prompts, raw tokens or domain labels are model inputs. Each reported contribution is relative to the training mean; the sum plus the intercept goes through a logistic function. Feature contributions are rounded for display.
* Two separate tails are set on 686 scored human and 791 scored ChatGPT development answers. Use the (floor(n/100) + 1)th largest human score and correspondingly smallest machine score, keeping 0.5 inside the uncertain band. Strict comparisons on the four-decimal index keep ties uncertain. The resulting cutoffs are below **0.0724** for likely human and above **0.9664** for likely AI. The nominal 1% cap for each kind of misclassification applies only to scored examples on development, not future data.
* The 1,116 test pairs never enter fitting or cutoff selection. These are internal test results, not a blind external validation: the same corpus was explored while developing the features. Reproduction used Python 3.12 and scikit-learn 1.8.0. Other solver versions can produce slightly different coefficients. Both runtimes ship the same exported numbers without a scikit-learn runtime dependency.

| Source label | Likely human | Uncertain | Likely AI-generated | Insufficient evidence |
|---|---:|---:|---:|---:|
| Human | 475 | 543 | 4 | 94 |
| ChatGPT | 12 | 643 | 456 | 5 |

On the same 2,133 scored texts AUROC was **0.962864**, up from 0.800584. This does **not** mean 96% accuracy. Only 947/2,232 answers received a directional verdict, and 16 of these were wrong. In particular, the profile flagged 4/1,116 human answers and 456/1,116 ChatGPT answers. Two false positives came from just 67 human Wikipedia answers. Small slices are noisy. See [fitted.json](fitted.json) for the full breakdown. The repository's out-of-domain humanized essay can receive a false “likely human” from this profile; use neither profile as an authorship test.

**Attribution:** The generated numeric parameters in `adafai/_hc3_weights.py` and `docs/hc3_weights.js` are derived by fitting and thresholding the [HC3 dataset by Guo et al. (2023)](https://huggingface.co/datasets/Hello-SimpleAI/HC3), and distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Application and training code remain under the repository's MIT license.

## Optional external detector comparison

The peer is [OpenAI's RoBERTa-base GPT-2 output detector](https://huggingface.co/openai-community/roberta-base-openai-detector) (MIT), not an OpenAI service or a current commercial detector. The model targets GPT-2 text, not current AI writing. We never use its outputs as truth. Its inputs stay local. To reproduce with the exact model, separately download approximately 500 MB of verified files into an otherwise empty directory:

```bash
python -m pip install -e ".[models]"
mkdir -p /tmp/adafai-peer
for f in config.json tokenizer.json tokenizer_config.json merges.txt vocab.json model.safetensors; do
  curl -fL "https://huggingface.co/openai-community/roberta-base-openai-detector/resolve/6cba99c003b711c7fe94f8a3aa2be35a792cb6fa/$f" -o "/tmp/adafai-peer/$f"
done
python -m benchmarks.peer /tmp/hc3.jsonl /tmp/adafai-peer
adafai detect --profile hc3 --peer-dir /tmp/adafai-peer --file answer.txt
```

The loader requires known SHA-256 hashes, offline mode, safe tensor weights and the expected label order. The peer reads at most 512 tokens. Installations without the optional files do not load it. We used PyTorch 2.7.1 CPU, Transformers 4.57.6 and batches of four in the comparison. Floating point results may vary slightly.

For each of development and test, sort eligible ELI5 and Wikipedia pairs by the normalized human-answer digest and then the generated-answer digest; take 128 pairs from each. Preserve ADAFAI's normal abstentions. Compare all methods on the same scored texts, and additionally report the standalone peer on every text. Combine a fitted HC3 index and the peer's “Fake” output by equal weighting only if both fall strictly on the same side of 0.5. Otherwise return 0.5 (uncertain). Apply the HC3 tail rule to the development sample only, with an uncertainty band at least as wide as [0.25, 0.75].

On this **small, exploratory** 128-pair test subset, 242 of 256 answers received a score.

| Method | AUROC on those same 242 answers |
|---|---:|
| General rules | 0.782141 |
| Fitted HC3 | 0.940310 |
| Local RoBERTa alone | 0.999931 |
| HC3 with peer agreement | 0.987767 |

RoBERTa alone ranked these answers best. The optional agreement rule improved over HC3 alone, not over standalone RoBERTa. Using the development rule, the combined profile called 107/128 generated answers likely AI and flagged 0/128 human answers, versus 51 and 1 without the peer. The combined profile returned 38 uncertain and 14 insufficient-evidence results. Zero observed false positives here does **not** establish zero risk. The peer was selected and inspected on this corpus; pretraining overlap cannot be ruled out. Do not extrapolate to new models or paraphrases. See [peer.json](peer.json) for exact counts.

## Research abstracts: robustness to paraphrasing

This is an internal experiment on the **labeled training portion** of [RAID by Dugan et al. (ACL 2024)](https://aclanthology.org/2024.acl-long.674/), not an official RAID test score. The [MIT dataset](https://huggingface.co/datasets/liamdugan/raid) and [authors' repository](https://github.com/liamdugan/raid) include actual adversarial paraphrases of both human and machine originals. We use those released examples locally, not a commercial “humanizer” or anyone's private text. A rewritten human answer is a **human-source control**, not an untouched human document. The target is the source lineage prior to the rewrite.

Recreate the profile (overwrites both generated weight files) with the training dependencies described above. The complete CSV is over 11 GB; only two exact ranges are needed, about 100 MB total.

```bash
mkdir -p /tmp/adafai-raid
for r in 0-49999999 205000000-254999999; do
  curl -fL --range "$r" --max-filesize 50000000 \
    'https://huggingface.co/datasets/liamdugan/raid/resolve/865cac74188466cb0c3b7574a10204007b57a459/train.csv' \
    -o "/tmp/adafai-raid/abstracts-$r.csv"
done
python -m benchmarks.raid /tmp/adafai-raid
python tests/test_abstracts.py
```

* Verify SHA-256, discard incomplete boundary records, select abstracts only. Match each paraphrase by its original ID. For each human source ID, select exactly one machine counterpart by the smallest SHA-256 of its generation ID. The possible generators in these slices are GPT-2, Llama Chat, Mistral, Mistral Chat, MPT and MPT Chat.
* Prefer the first source in sorted ID order when a normalized duplicate would leak across groups. Exclude incomplete and duplicate quartets. All four versions of a given source stay together. Split by the first eight hexadecimal digits of SHA-256(source ID) modulo ten, using the same 60/20/20 bucket rule as above. 1,763 groups remain; 357 are test groups.
* The classifier combines style and word-pattern features. Along with the eight core measurements, use length, case, punctuation and common word frequencies, plus the presence of lowercase ASCII words with at least two letters, hashed with CRC32 into 8,192 buckets. Normalize each document's binary bucket vector to length 10. A class-balanced logistic regression (C = 0.25) uses standardized style features. The exported arrays contain numbers, not the corpus. Individual word coefficients are not explanations: hash collisions are possible.
* Compare two otherwise identical fits: 1,398 eligible training originals versus 2,753 eligible originals and rewrites. For both, apply the same 1% development tail procedure as above separately for originals and paraphrases. Use the wider combined uncertainty band (lowest lower cutoff, highest upper cutoff). The shipped model uses the augmented fit. The 1% development target is **not** a guarantee on test data. Scores are omitted under the same input-quality rules in all three methods.

| Test variant | Scored / total | General AUROC | Originals-only fit | Fit with rewrites |
|---|---:|---:|---:|---:|
| Original | 471 / 714 | 0.703043 | 0.980909 | 0.983321 |
| Paraphrased | 442 / 714 | 0.662134 | 0.927585 | 0.944983 |

Augmentation raised the number of paraphrased machine sources flagged from 104 to 139 of 357, while human-source flags went from 4 to 5 of 357. On originals it lowered machine flags from 178 to 164 and human flags from 10 to 5. With the shipped profile, 243 originals and 272 rewrites abstained; a further 167 originals and 204 rewrites were uncertain. See [abstracts.json](abstracts.json) for counts. Within each row the three methods score the same documents, but originals and rewrites can differ in eligibility. The method is not validated on general prose, student essays, other generators or arbitrary rewriting tools.
