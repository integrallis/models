#!/usr/bin/env python3
"""Prints the README's results tables from the committed raw files (#355). Standard library only."""

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent


def main():
    ours = json.loads((HERE / "models-report.json").read_text(encoding="utf-8"))
    server = json.loads((HERE / "llama-server-rerank.json").read_text(encoding="utf-8"))
    oracle = {}
    for exchange in server["queries"]:
        scores = {}
        for row in exchange["response"]["results"]:
            scores[row["index"]] = row["relevance_score"]
        oracle[exchange["request"]["query"]] = [scores[i] for i in sorted(scores)]

    print("| query | doc | llama.cpp P(yes) | Models P(yes) | abs diff |")
    print("|---|---:|---:|---:|---:|")
    worst = 0.0
    for entry in ours["queries"]:
        reference = oracle[entry["query"]]
        assert reference == entry["llamaCpp"], "report and server file disagree"
        for index, (theirs, mine) in enumerate(zip(reference, entry["ours"])):
            worst = max(worst, abs(theirs - mine))
            print(
                "| %s | %d | %.6f | %.6f | %.6f |"
                % (entry["query"], index, theirs, mine, abs(theirs - mine))
            )
    print()
    print("| query | llama.cpp order | Models order | identical |")
    print("|---|---|---|---|")
    for entry in ours["queries"]:
        print(
            "| %s | %s | %s | %s |"
            % (
                entry["query"],
                entry["llamaCppOrder"],
                entry["oursOrder"],
                "yes" if entry["llamaCppOrder"] == entry["oursOrder"] else "NO",
            )
        )
    print()
    split = ours["oneShotVersusSplit"]
    print(
        "Pairs: %d. Max abs diff: %.6f (tolerance %.2f). Mean abs diff: %.6f."
        % (ours["pairs"], worst, ours["tolerance"], ours["meanAbsDiff"])
    )
    print(
        "One prefill of the whole prompt against prefix-then-document: %d of %d pairs bit-identical,"
        " max abs diff %s." % (split["bitIdentical"], split["pairs"], split["maxAbsDiff"])
    )


if __name__ == "__main__":
    main()
