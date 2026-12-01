"""Per-probe agreement of this runtime and llama.cpp with the PyTorch reference (stdlib only).

Usage:
  python3 -I compare_pytorch.py <pytorch reference.json> <pytorch tokens.json>
      <java gate report.json> [<llama.cpp reference.json>] > out.txt

For each probe: cosine and max |component delta| of Models (GGUF, pure Java) against
PyTorch (BAAI float32), of llama.cpp (same GGUF) against PyTorch, and of Models against
llama.cpp; and whether this runtime's token ids equal the PyTorch tokenizer's. All vectors are
L2-normalized by their producers; cosine is computed without renormalizing (norms are printed
in the gate reports and deviate from 1 by < 1e-6).
No pass bound is applied: #483 sets none for the PyTorch comparison. Without a llama.cpp
reference (the FP16 run has none) the llama.cpp columns are omitted.
"""
import json
import math
import sys


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def maxabs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def main(pytorch_ref, pytorch_tokens, java_report, llama_ref=None):
    pt = json.load(open(pytorch_ref, encoding="utf-8"))
    pt_tokens = json.load(open(pytorch_tokens, encoding="utf-8"))
    java = json.load(open(java_report, encoding="utf-8"))
    llama = json.load(open(llama_ref, encoding="utf-8")) if llama_ref else None
    for name, doc in (("java", java), ("llama.cpp", llama or java)):
        if doc["probeSetSha256"] != pt["probeSetSha256"]:
            raise SystemExit(f"{name} probe set differs from the PyTorch reference")
    rows = java["perProbe"]
    if not (len(rows) == len(pt["vectors"]) == len((llama or pt)["vectors"]) == len(pt_tokens)):
        raise SystemExit("probe counts differ")
    print(f"PyTorch: {pt['oracleVersion']} {json.dumps(pt['oracleEnvironment'])}")
    print(f"llama.cpp: {llama['oracleVersion'] if llama else '(none)'}; Models report: {java_report}")
    print(f"probe set sha256 {pt['probeSetSha256']}, {len(rows)} probes")
    print(f"{'#':>3} {'tok':>4} {'cos M-PT':>12} {'maxabs M-PT':>11} {'cos L-PT':>12} "
          f"{'maxabs L-PT':>11} {'cos M-L':>12}  probe")
    stats = {k: [] for k in ("cmp", "amp", "clp", "alp", "cml")}
    token_mismatch = 0
    for i, row in enumerate(rows):
        m, p = row["vector"], pt["vectors"][i]
        l = llama["vectors"][i] if llama else None
        same = row["tokenIds"] == pt_tokens[i]["tokenIds"]
        token_mismatch += not same
        if row["probe"] != pt_tokens[i]["probe"]:
            raise SystemExit(f"probe {i} text differs")
        v = dict(cmp=cosine(m, p), amp=maxabs(m, p))
        if llama:
            v.update(clp=cosine(l, p), alp=maxabs(l, p), cml=cosine(m, l))
        for k, x in v.items():
            stats[k].append(x)
        text = row["probe"] if len(row["probe"]) <= 40 else row["probe"][:37] + "..."
        rest = (f"{v['clp']:12.9f} {v['alp']:11.3e} {v['cml']:12.9f}" if llama
                else f"{'-':>12} {'-':>11} {'-':>12}")
        print(f"{i:3d} {'same' if same else 'DIFF':>4} {v['cmp']:12.9f} {v['amp']:11.3e} "
              f"{rest}  {text}")
    n = len(rows)
    print(f"Models vs PyTorch:    min cosine {min(stats['cmp']):.9f}  mean {sum(stats['cmp'])/n:.9f}"
          f"  max |delta| {max(stats['amp']):.3e}")
    if llama:
        print(f"llama.cpp vs PyTorch: min cosine {min(stats['clp']):.9f}"
              f"  mean {sum(stats['clp'])/n:.9f}  max |delta| {max(stats['alp']):.3e}")
        print(f"Models vs llama.cpp:  min cosine {min(stats['cml']):.9f}"
              f"  mean {sum(stats['cml'])/n:.9f}")
    print(f"token ids, Models vs PyTorch tokenizer: {n - token_mismatch}/{n} identical")


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
