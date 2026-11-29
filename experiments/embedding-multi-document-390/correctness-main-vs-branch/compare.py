"""Compare two EmbeddingBitDumpTest dumps bit for bit. Usage: python3 -I compare.py main.tsv branch.tsv"""
import sys


def load(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        model, arm, route, index, bits = line.rstrip("\n").split("\t")
        rows[(model, arm, route, int(index))] = bits.split(",")
    return rows


main, branch = load(sys.argv[1]), load(sys.argv[2])
if set(main) != set(branch):
    print("KEY MISMATCH", sorted(set(main) ^ set(branch)))
    sys.exit(2)
cells = {}
for key in sorted(main):
    model, arm, route, _ = key
    a, b = main[key], branch[key]
    differing = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
    cell = cells.setdefault((model, arm, route), [0, 0, 0])
    cell[0] += 1
    cell[1] += differing == 0
    cell[2] += differing
failed = False
print("model\tarm\troute\tvectors\tbit_identical_vectors\tdiffering_components")
for (model, arm, route), (n, same, diff) in sorted(cells.items()):
    print(f"{model}\t{arm}\t{route}\t{n}\t{same}\t{diff}")
    failed |= same != n
# On the branch, embedAll must also equal embed for the same text.
for key in sorted(branch):
    model, arm, route, index = key
    if route == "embedAll" and branch[key] != branch[(model, arm, "embed", index)]:
        print("BRANCH embedAll != embed", key)
        failed = True
print("RESULT", "DIFFERENT" if failed else "ALL BIT-IDENTICAL")
sys.exit(1 if failed else 0)
