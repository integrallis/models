#!/usr/bin/env python3
"""Applies the frozen decision rule in README.md to the committed raw files. Standard library only.

Inputs: reference-margins.json (Transformers, unquantized), models-margins.json (ours, written by
Qwen3RerankerModelFixtureIntegrationTest with -Dmodels.qwen3Reranker.margins), and the three
llama-server-rerank.json files (llama.cpp's float32 P(yes)).
"""

import json
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
RERANK = {
    "frozen": HERE.parent / "llama-server-rerank.json",
    "probe": HERE.parent / "posthoc-probe" / "probe" / "llama-server-rerank.json",
    "probe2": HERE.parent / "posthoc-probe" / "probe2" / "llama-server-rerank.json",
}
SLACK = 1.10
TRIPWIRE = 0.5
BOOTSTRAP = 10000


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def order(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def main():
    reference = {(r["set"], r["query"], r["index"]): r["margin"] for r in load(HERE / "reference-margins.json")["pairs"]}
    ours = {(r["set"], r["query"], r["index"]): r["margin"] for r in load(HERE / "models-margins.json")["pairs"]}
    llama = {}
    unresolved = []
    for name, path in RERANK.items():
        for exchange in load(path)["queries"]:
            query = exchange["request"]["query"]
            for row in exchange["response"]["results"]:
                key = (name, query, row["index"])
                p = row["relevance_score"]
                if 0.0 < p < 1.0:
                    llama[key] = math.log(p / (1.0 - p))
                else:
                    unresolved.append(key)
    assert set(reference) == set(ours), "reference and ours cover different pairs"
    both = [k for k in reference if k in llama]

    def stats(arm):
        errors = [abs(arm[k] - reference[k]) for k in both]
        return sum(errors) / len(errors), max(errors)

    ours_mean, ours_max = stats(ours)
    llama_mean, llama_max = stats(llama)
    print("Pairs: %d. Both Q8_0 arms finite on %d; llama.cpp P exactly 0 or 1 on %d %s."
          % (len(reference), len(both), len(unresolved), unresolved))
    print()
    print("| arm | mean abs(m - m_ref) | max abs(m - m_ref) | queries in the reference's exact order |")
    print("|---|---:|---:|---:|")
    queries = sorted({(k[0], k[1]) for k in reference})
    for label, arm in (("Models (ours), Q8_0", ours), ("llama.cpp, Q8_0", llama)):
        exact = 0
        for q in queries:
            keys = sorted(k for k in reference if (k[0], k[1]) == q)
            if all(k in arm for k in keys):
                exact += order([arm[k] for k in keys]) == order([reference[k] for k in keys])
        mean, peak = stats(arm)
        print("| %s | %.4f | %.4f | %d of %d |" % (label, mean, peak, exact, len(queries)))
    print()
    print("Queries not in the reference's exact order (swapped pairs, with each arm's and the reference's margins):")
    for label, arm in (("Models", ours), ("llama.cpp", llama)):
        for q in queries:
            keys = sorted(k for k in reference if (k[0], k[1]) == q)
            ref_order = order([reference[k] for k in keys])
            arm_order = order([arm[k] for k in keys])
            if arm_order != ref_order:
                swaps = []
                for a_pos in range(len(keys)):
                    for b_pos in range(a_pos + 1, len(keys)):
                        i, j = keys[a_pos], keys[b_pos]
                        if (reference[i] - reference[j]) * (arm[i] - arm[j]) < 0:
                            swaps.append("docs %d/%d: ref %.3f vs %.3f (gap %.3f), %s %.3f vs %.3f"
                                         % (i[2], j[2], reference[i], reference[j], abs(reference[i] - reference[j]),
                                            label, arm[i], arm[j]))
                print("- %s, %s / %s: %s" % (label, q[0], q[1], "; ".join(swaps)))
    print()
    # Paired bootstrap over pairs of (|ours - ref| - |llama.cpp - ref|): how sure "closer" is.
    import random
    rng = random.Random(355)
    differences = [abs(ours[k] - reference[k]) - abs(llama[k] - reference[k]) for k in both]
    means = []
    for _ in range(BOOTSTRAP):
        sample = [differences[rng.randrange(len(differences))] for _ in differences]
        means.append(sum(sample) / len(sample))
    means.sort()
    low, high = means[int(0.025 * BOOTSTRAP)], means[int(0.975 * BOOTSTRAP) - 1]
    print("Mean of |ours - ref| - |llama.cpp - ref|: %+.4f; paired bootstrap 95%% interval over pairs"
          " (%d resamples, seed 355): [%+.4f, %+.4f]%s."
          % (sum(differences) / len(differences), BOOTSTRAP, low, high,
             ", which includes 0" if low <= 0.0 <= high else ""))
    verdict = "AT LEAST AS CLOSE AS llama.cpp" if ours_mean <= SLACK * llama_mean else "FARTHER THAN llama.cpp"
    print("Primary (frozen): ours %.4f vs %.2f x llama.cpp %.4f = %.4f -> %s."
          % (ours_mean, SLACK, llama_mean, SLACK * llama_mean, verdict))
    gaps = [ours[k] - llama[k] for k in both]
    print("Tripwire (set after the review; not evidence): max abs(m_ours - m_llama.cpp) = %.4f, bound %.1f -> %s."
          % (max(abs(g) for g in gaps), TRIPWIRE, "within" if max(abs(g) for g in gaps) <= TRIPWIRE else "EXCEEDED"))
    print()
    print("| set | query | doc | m_ref | m_ours | m_llama.cpp | ours - ref | llama.cpp - ref |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for k in sorted(reference):
        m_llama = llama.get(k)
        print("| %s | %s | %d | %.3f | %.3f | %s | %+.3f | %s |" % (
            k[0], k[1], k[2], reference[k], ours[k],
            "n/a" if m_llama is None else "%.3f" % m_llama, ours[k] - reference[k],
            "n/a" if m_llama is None else "%+.3f" % (m_llama - reference[k])))


if __name__ == "__main__":
    main()
