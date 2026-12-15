# Changelog

## Unreleased

### Evaluation

* Add a reproducible, question-separated English HC3 check with exact duplicate exclusion, tie-aware AUROC, abstentions, and per-source decision counts.

### Text analysis

* Count complete phrases once, normalize curly apostrophes, and keep sentence positions tied to the original input in Python and the browser.
* Report formatting separately from authorship. Only flag lookalikes in mixed-script words.
* Abstain on short, mostly repeated, or predominantly non-Latin input. **API change:** the document score is now null when the verdict is `insufficient evidence`. Model inference is skipped in this case.
