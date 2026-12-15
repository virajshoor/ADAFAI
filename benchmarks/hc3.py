"""Evaluate ADAFAI on paired HC3 answers. See benchmarks/README.md."""
import argparse
import hashlib
import json
import math
from collections import Counter
from itertools import groupby
from pathlib import Path

from adafai import analyze

CORPUS_SHA256 = "ee231f82283d754050a4dc58ecf9331afaf5daea7283c6da0b096ed0fb2774cf"


def digest(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def pairs(lines):
    """Keep the first eligible, distinct human/ChatGPT pair per question.

    A duplicate of either answer, even under a different question, excludes
    the pair so neither answer can leak from training to a holdout split.
    """
    questions, answers = set(), set()
    for line in lines:
        row = json.loads(line)
        if not row["human_answers"] or not row["chatgpt_answers"]:
            continue
        a, b = row["human_answers"][0], row["chatgpt_answers"][0]
        if not row["question"].strip() or min(len(a.split()), len(b.split())) < 150:
            continue
        question = digest(row["question"])
        keys = {digest(a), digest(b)}
        if question in questions or len(keys) < 2 or not keys.isdisjoint(answers):
            continue
        questions.add(question)
        answers.update(keys)
        bucket = int(question[:8], 16) % 10
        split = "train" if bucket < 6 else "development" if bucket < 8 else "test"
        yield split, row["source"], a, b


def read_corpus(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != CORPUS_SHA256:
        raise ValueError("Unexpected HC3 SHA-256; check the snapshot in benchmarks/README.md")
    with path.open(encoding="utf-8") as f:
        yield from pairs(f)


def auc(samples):
    """Mann-Whitney AUROC, counting ties as half a win. No score = excluded."""
    ranked = sorted((score, label) for label, score in samples if score is not None)
    negatives = positives = 0
    wins = 0.0
    for score, group in groupby(ranked, key=lambda pair: pair[0]):
        if not math.isfinite(score):
            raise ValueError("Non-finite score")
        labels = Counter(label for _, label in group)
        wins += labels[1] * (negatives + labels[0] / 2)
        negatives += labels[0]
        positives += labels[1]
    return round(wins / (positives * negatives), 6) if positives and negatives else None


def summarize(rows):
    """Describe both ranking on scored documents and decisions on ALL documents."""
    counts = [Counter(), Counter()]
    for label, score, verdict in rows:
        counts[label][verdict] += 1
    return {
        "documents": len(rows),
        "scored": sum(score is not None for _, score, _ in rows),
        "auroc_scored": auc((label, score) for label, score, _ in rows),
        "human_verdicts": dict(counts[0]),
        "chatgpt_verdicts": dict(counts[1]),
    }


def evaluate(data, predict=analyze):
    rows = []
    domains = {}
    for split, domain, human, machine in data:
        if split != "test":
            continue
        for label, text in enumerate((human, machine)):
            result = predict(text)
            row = (label, result["score"], result["verdict"])
            rows.append(row)
            domains.setdefault(domain, []).append(row)
    if not rows:
        raise ValueError("No eligible test pairs")
    return {"all": summarize(rows), "by_source": {
        domain: summarize(items) for domain, items in sorted(domains.items())
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="Local HC3 all.jsonl snapshot")
    parser.add_argument("--profile", choices=("general", "hc3"), default="general")
    args = parser.parse_args()
    report = evaluate(read_corpus(args.corpus), lambda t: analyze(t, profile=args.profile))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
