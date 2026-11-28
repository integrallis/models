"""Compare the token ids our tokenizer produced with a reference tokenizer's ids.

Usage: python3 -I compare_tokens.py <java report.json> <reference tokens.json>
Prints one line per probe that differs and a summary line; exits 1 on any difference.
"""
import json
import sys
from pathlib import Path


def main(report, oracle):
    ours = json.loads(Path(report).read_text(encoding="utf-8"))["perProbe"]
    theirs = json.loads(Path(oracle).read_text(encoding="utf-8"))
    if [p["probe"] for p in ours] != [p["probe"] for p in theirs]:
        raise SystemExit("probe texts differ between the two files")
    differing = 0
    total_tokens = 0
    for a, b in zip(ours, theirs):
        total_tokens += len(b["tokenIds"])
        if a["tokenIds"] != b["tokenIds"]:
            differing += 1
            print(f"DIFF {a['probe'][:60]!r}\n  java  {a['tokenIds']}\n  ref   {b['tokenIds']}")
    print(f"{len(ours) - differing}/{len(ours)} probes token-identical "
          f"({total_tokens} reference tokens in total)")
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
