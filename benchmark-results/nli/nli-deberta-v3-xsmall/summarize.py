#!/usr/bin/env python3
"""Prints the README's results tables from the committed raw files (#355). Standard library only."""

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent


def main():
    reference = json.loads((HERE / "transformers-reference.json").read_text(encoding="utf-8"))
    ours = json.loads((HERE / "models-report.json").read_text(encoding="utf-8"))
    labels = reference["labels"]
    print("| pair | tokens | label | Transformers | Models | abs diff |")
    print("|---:|---:|---|---:|---:|---:|")
    worst = 0.0
    agree = 0
    for index, (theirs, mine) in enumerate(zip(reference["pairs"], ours["pairs"])):
        for label, expected, actual in zip(labels, theirs["logits"], mine["ours"]):
            worst = max(worst, abs(expected - actual))
            print(
                "| %d | %d | %s | %.6f | %.6f | %.2e |"
                % (index, len(theirs["tokens"]), label, expected, actual, abs(expected - actual))
            )
        agree += theirs["prediction"] == mine["prediction"]
    print()
    print(
        "Logits: %d. Max abs diff: %.2e (tolerance %g). Mean abs diff: %.2e."
        " Predictions identical: %d of %d."
        % (ours["logits"], worst, ours["tolerance"], ours["meanAbsDiff"], agree, len(ours["pairs"]))
    )
    before = (HERE / "reranker-bits-main-c60419c7.txt").read_text(encoding="utf-8")
    after = (HERE / "reranker-bits-branch.txt").read_text(encoding="utf-8")
    print(
        "One-logit reranker (mxbai), origin/main c60419c7 against this branch: %d scores, %s."
        % (len(before.splitlines()), "bit-identical" if before == after else "DIFFERENT")
    )


if __name__ == "__main__":
    main()
