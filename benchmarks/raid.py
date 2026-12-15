"""Reproduce style + word-pattern training on RAID abstract originals and rewrites."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from adafai import analyze
from adafai.abstracts import BUCKETS, extract, predict, verdict
from benchmarks.fit_hc3 import thresholds
from benchmarks.hc3 import digest, summarize

RANGES = {
    "0-49999999": "eb213db83d0adf7e174b65272773bf3c3585c5e1d2f392d7fc6bf3de7083142b",
    "205000000-254999999": "5c28262a4a5e28d902929d94d3591e4235b2da502521decb77c737e7ed4ed0d1",
}
FIELDS = ("id,adv_source_id,source_id,model,decoding,repetition_penalty,attack,"
          "domain,title,prompt,generation").split(",")
VARIANTS = ("none", "paraphrase")


def read_ranges(directory):
    for region, checksum in RANGES.items():
        data = (directory / f"abstracts-{region}.csv").read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("RAID range checksum mismatch; see benchmarks/README.md")
        # Each pinned byte range can start/end mid-row. Use only complete records.
        starts = list(re.finditer(rb"(?m)^(?:[0-9a-f-]{36},){3}", data))
        text = data[starts[0].start():starts[-1].start()].decode("utf-8")
        yield from csv.DictReader(io.StringIO(text), fieldnames=FIELDS)


def bucket(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 10


def groups(rows):
    """One source, two lineages, two versions each. Exclude duplicate groups."""
    pool = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["domain"] != "abstracts" or row["attack"] not in VARIANTS:
            continue
        pool[row["source_id"]][row["adv_source_id"]][row["attack"]] = row

    seen = set()
    for source, versions in sorted(pool.items()):
        candidates = [key for key, v in versions.items() if key != source and
                      all(t in v for t in VARIANTS) and v["none"]["model"] != "human"]
        human = versions.get(source, {})
        if not candidates or not all(t in human for t in VARIANTS):
            continue
        key = min(candidates, key=lambda x: hashlib.sha256(x.encode()).digest())
        chosen = [(label, t, v[t]["generation"]) for label, v in enumerate((human, versions[key]))
                  for t in VARIANTS]
        keys = {digest(text) for _, _, text in chosen}
        if len(keys) != 4 or not keys.isdisjoint(seen):
            continue
        seen.update(keys)
        yield source, chosen


def prepare(data):
    for source, texts in data:
        for label, variant, text in texts:
            result = analyze(text)
            vector = None if result["score"] is None else extract(text, result["signals"])
            yield (bucket(source), label, variant, vector, result["score"], result["verdict"])


def fit(rows, augment):
    import numpy as np
    from scipy.sparse import csr_matrix, hstack
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    train = [(label, vector) for fold, label, variant, vector, *_ in rows
             if fold < 6 and vector and (augment or variant == "none")]
    names = list(train[0][1][0])
    scaler = StandardScaler()
    x = scaler.fit_transform([[style[k] for k in names] for _, (style, _) in train])
    counts, columns, offsets = [], [], [0]
    for _, (_, bins) in train:
        columns.extend(sorted(bins))
        counts.extend([10 / math.sqrt(max(1, len(bins)))] * len(bins))
        offsets.append(len(counts))
    words = csr_matrix((counts, columns, offsets), shape=(len(train), BUCKETS))
    clf = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, tol=1e-8)
    clf.fit(hstack([words, x]), [y for y, _ in train])
    coef = clf.coef_[0]

    def named(values):
        return {k: round(float(v), 10) for k, v in zip(names, values, strict=True)}

    model = {
        "intercept": round(float(clf.intercept_[0]), 10),
        "means": named(scaler.mean_),
        "coefficients": named(coef[BUCKETS:] / scaler.scale_),
        "buckets": np.round(coef[:BUCKETS] * 10, 6).tolist(),
    }
    # Use the same development protocol for both fits. Bound the two
    # directional errors separately for original and paraphrased answers.
    limits = []
    for v in VARIANTS:
        scores = [[], []]
        for fold, label, variant, vector, *_ in rows:
            if 6 <= fold < 8 and variant == v and vector:
                scores[label].append(predict(vector, model)[0])
        limits.append(thresholds(*scores))
    model["human_below"] = min(x["human_below"] for x in limits)
    model["ai_above"] = max(x["ai_above"] for x in limits)
    return model, len(train)


def evaluate(rows, model, variant):
    results = []
    for fold, label, version, vector, base, original in rows:
        if fold < 8 or variant != version:
            continue
        if model is None or vector is None:
            results.append((label, base, original))
        else:
            score = predict(vector, model)[0]
            results.append((label, score, verdict(score, model)))
    result = summarize(results)
    result["machine_source"] = result.pop("chatgpt_verdicts")
    result["human_source"] = result.pop("human_verdicts")
    return result


def export(model, root):
    header = "Generated from RAID (Dugan et al.); see benchmarks/README.md."
    # Wrap long vectors for review. The exact same numbers ship in both runtimes.
    data = json.dumps({k: v for k, v in model.items() if k != "buckets"}, indent=4)
    values = model["buckets"]
    chunks = [", ".join(map(str, values[i:i+12])) for i in range(0, len(values), 12)]
    data = data[:-2] + ',\n    "buckets": [\n        ' + ',\n        '.join(chunks) + '\n    ]\n}'
    (root / "adafai/_abstract_weights.py").write_text(
        f"# {header}\nMODEL = {data}\n", encoding="utf-8")
    (root / "docs/abstract_weights.js").write_text(
        f"// {header}\nexport const MODEL = {data};\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = list(prepare(groups(read_ranges(args.directory))))
    report = {"groups": len(rows) // 4}
    for key, augment in (("general", None), ("original_only", False), ("with_rewrites", True)):
        model, n = (None, 0) if augment is None else fit(rows, augment)
        report[key] = {"training_documents": n, **{
            v: evaluate(rows, model, v) for v in VARIANTS
        }}
        if augment:
            export(model, Path(__file__).resolve().parents[1])
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
