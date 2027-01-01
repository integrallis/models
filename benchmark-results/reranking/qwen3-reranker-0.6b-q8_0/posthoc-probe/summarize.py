#!/usr/bin/env python3
"""Re-derives the post-hoc probe figures in ../README.md from committed raw files (#583 review).

llama.cpp: each set's llama-server-rerank.json. Ours: P(yes) = logistic(margin) from
../f32-reference/models-margins.json, which Qwen3RerankerModelFixtureIntegrationTest writes on
score()'s path. Standard library only.
"""
import json
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent


def order(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def main():
    margins = json.loads((HERE.parent / "f32-reference" / "models-margins.json").read_text(encoding="utf-8"))
    ours = {(r["set"], r["query"], r["index"]): 1.0 / (1.0 + math.exp(-r["margin"])) for r in margins["pairs"]}
    pairs = worst = 0
    mid = mid_over = 0
    queries = identical = 0
    worst = 0.0
    misses = []
    for name in ("probe", "probe2"):
        for exchange in json.loads((HERE / name / "llama-server-rerank.json").read_text(encoding="utf-8"))["queries"]:
            query = exchange["request"]["query"]
            theirs = {row["index"]: row["relevance_score"] for row in exchange["response"]["results"]}
            keys = sorted(theirs)
            mine = [ours[(name, query, i)] for i in keys]
            reference = [theirs[i] for i in keys]
            for a, b in zip(mine, reference):
                pairs += 1
                worst = max(worst, abs(a - b))
                if 0.1 < b < 0.9:
                    mid += 1
                    mid_over += abs(a - b) > 0.02
            queries += 1
            if order(mine) == order(reference):
                identical += 1
            else:
                swapped = [
                    "docs %d/%d: llama.cpp %.6f vs %.6f (gap %.2e), ours %.6f vs %.6f"
                    % (keys[i], keys[j], reference[i], reference[j], abs(reference[i] - reference[j]), mine[i], mine[j])
                    for i in range(len(keys)) for j in range(i + 1, len(keys))
                    if (reference[i] - reference[j]) * (mine[i] - mine[j]) < 0
                ]
                misses.append("%s / %s: %s" % (name, query, "; ".join(swapped)))
    print("Probe pairs: %d. Max abs dP vs llama.cpp: %.4f." % (pairs, worst))
    print("Mid-range pairs (llama.cpp P in (0.1, 0.9)): %d; over 0.02: %d." % (mid, mid_over))
    print("Queries with identical rank order: %d of %d." % (identical, queries))
    for miss in misses:
        print("- " + miss)


if __name__ == "__main__":
    main()
