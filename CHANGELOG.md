# Changelog

## Unreleased

### Fitted English Q&A profile

* Add an opt-in HC3 profile to Python, the CLI and the browser. Report feature contributions and separate uncertain, short and out-of-scope results. The general heuristic remains the default.
* Add reproducible fitting, development cutoffs, paired test counts and licensing for the generated coefficients. Align browser rounding with Python on exact feature ties.

### Evaluation

* Add a reproducible, question-separated English HC3 check with exact duplicate exclusion, tie-aware AUROC, abstentions, and per-source decision counts.

### Text analysis

* Count complete phrases once, normalize curly apostrophes, and keep sentence positions tied to the original input in Python and the browser.
* Report formatting separately from authorship. Only flag lookalikes in mixed-script words.
* Abstain on short, mostly repeated, or predominantly non-Latin input. **API change:** the document score is now null when the verdict is `insufficient evidence`. Model inference is skipped in this case.
