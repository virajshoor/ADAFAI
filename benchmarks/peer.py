"""Paired HC3 comparison with an offline MIT GPT-2 output detector."""
import argparse
import json
from pathlib import Path

from adafai import analyze
from adafai.hc3 import features, predict, verdict
from adafai._hc3_weights import MODEL
from adafai.peer import combine, scores
from benchmarks.fit_hc3 import SOURCES, thresholds
from benchmarks.hc3 import auc, digest, read_corpus, summarize


def select(data, part, limit=128):
    pairs = [(digest(a), digest(b), a, b) for split, src, a, b in data
             if src in SOURCES and split == part]
    return [(label, t) for _, _, a, b in sorted(pairs)[:limit] for label, t in enumerate((a, b))]


def samples(items, directory):
    for i in range(0, len(items), 4):
        batch = items[i:i + 4]
        peer = scores([t for _, t in batch], directory)
        for (label, text), p in zip(batch, peer, strict=True):
            base = analyze(text)
            index = None if base["score"] is None else predict(features(base["signals"]), MODEL)[0]
            yield label, base["score"], index, p


def limits(dev):
    by_label = [[], []]
    for label, _, h, p in dev:
        if h is not None:
            by_label[label].append(combine(h, p))
    result = thresholds(*by_label)
    result["human_below"] = min(result["human_below"], 0.25)
    result["ai_above"] = max(result["ai_above"], 0.75)
    return result


def report(dev, test):
    cutoffs = limits(dev)
    common = [row for row in test if row[2] is not None]
    combined, single = [], []
    for label, _, h, p in test:
        score = None if h is None else combine(h, p)
        for rows, index, model in ((combined, score, cutoffs), (single, h, MODEL)):
            decision = "insufficient evidence" if index is None else verdict(index, model)
            rows.append((label, index, decision))
    return {
        "cutoffs": cutoffs,
        "common_documents": len(common),
        "general_auroc_common": auc((y, s) for y, s, _, _ in common),
        "peer_auroc_common": auc((y, p) for y, _, _, p in common),
        "peer_auroc_all": auc((y, p) for y, _, _, p in test),
        "hc3": summarize(single),
        "hc3_with_peer": summarize(combined),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    dev, test = [list(samples(select(read_corpus(args.corpus), part), args.directory))
                 for part in ("development", "test")]
    print(json.dumps(report(dev, test), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
