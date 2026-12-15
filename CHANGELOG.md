# Changelog

## Unreleased

### Keyed watermark checks

* Match full selfhash candidate windows, account for the integer green-list size and avoid significance claims on samples too small for the normal approximation. **API change:** pass the real `vocab_size` for nonempty inputs. CLI users can override the tokenizer size with `--vocab-size`.
* Wire the configured SynthID processor into the Bayesian detector, check key depth and return no probability on text shorter than an n-gram.
* Document actual integration support and statistical limitations instead of claiming proof or speculating about deployments.

### Research abstracts and rewrites

* Add an opt-in, locally scored research-abstract profile to Python, CLI and browser. Train on paired originals and paraphrases of both human and machine sources, with an explicit uncertainty band.
* Publish the grouped RAID reproduction, a no-augmentation comparison, and source-level false positives, coverage and limitations. Do not apply the model to general writing by default.

### Local peer comparison

* Add a checksum-pinned, offline RoBERTa comparison for HC3 in Python and the CLI. Make opposing directions uncertain and preserve input-quality abstentions.
* Report same-text AUROC for the heuristic, fitted, standalone peer and combined methods; keep development and test samples separate.

### Language-model diagnostics

* Correct Binoculars to use the performer's next-token loss and the observer-to-performer cross-entropy over all unpadded positions. Reject mismatched vocabularies and unavailable or nonfinite measurements.
* **Behavior change:** `--models` now reports descriptive measurements without adding uncalibrated votes. Binoculars no longer uses a Falcon cutoff on other models or fabricates a neutral score. Its legacy `score` is null; use `raw_score` and, if explicitly calibrated, `below_threshold`.
* Use the common sentence splitter for burstiness and handle perplexity overflow without emitting invalid JSON.

### Fitted English Q&A profile

* Add an opt-in HC3 profile to Python, the CLI and the browser. Report feature contributions and separate uncertain, short and out-of-scope results. The general heuristic remains the default.
* Add reproducible fitting, development cutoffs, paired test counts and licensing for the generated coefficients. Align browser rounding with Python on exact feature ties.

### Evaluation

* Add a reproducible, question-separated English HC3 check with exact duplicate exclusion, tie-aware AUROC, abstentions, and per-source decision counts.

### Text analysis

* Count complete phrases once, normalize curly apostrophes, and keep sentence positions tied to the original input in Python and the browser.
* Report formatting separately from authorship. Only flag lookalikes in mixed-script words.
* Abstain on short, mostly repeated, or predominantly non-Latin input. **API change:** the document score is now null when the verdict is `insufficient evidence`. Model inference is skipped in this case.
