#!/usr/bin/env bash
# GLiNER2 row of the architecture-parity protocol. Downloads the pinned snapshot and WNUT-17 test
# file into WORK, builds the cases, runs the publisher reference in a fresh uv venv and the Models
# arm, and writes the comparison. Usage: run_gliner2.sh WORK_DIR
set -euo pipefail
WORK=${1:?usage: run_gliner2.sh WORK_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=$REPO/experiments/architecture-parity/results/gliner2
REV=f9634218e53580c56edf0de97ca1a7d3f1c2354e
WNUT=https://raw.githubusercontent.com/leondz/emerging_entities_17/e52a2d2a71ac1a051ca2d532eef28653c5c02603/emerging.test.annotated
mkdir -p "$WORK/snapshot/encoder_config" "$WORK/wnut17" "$OUT"

for f in added_tokens.json config.json encoder_config/config.json model.safetensors \
         special_tokens_map.json spm.model tokenizer.json tokenizer_config.json; do
  [ -f "$WORK/snapshot/$f" ] || curl -sfL -o "$WORK/snapshot/$f" \
    "https://huggingface.co/fastino/gliner2-base-v1/resolve/$REV/$f"
done
python3 -I "$HERE/snapshot.py" verify --snapshot "$WORK/snapshot" --manifest "$HERE/snapshot.json"
[ -f "$WORK/wnut17/emerging.test.annotated" ] || curl -sfL -o "$WORK/wnut17/emerging.test.annotated" "$WNUT"
python3 -I "$HERE/build_cases.py" --source "$WORK/wnut17/emerging.test.annotated" --output "$WORK/cases.jsonl"
cmp "$WORK/cases.jsonl" "$OUT/cases.jsonl"  # the committed cases are the frozen ones

# Reference arm: fresh venv, hash-locked.
rm -rf "$WORK/venv"
uv venv -q --python 3.12 "$WORK/venv"
uv pip sync -q --python "$WORK/venv/bin/python" --require-hashes "$HERE/requirements-macos-x86_64.lock"
"$WORK/venv/bin/python" -I "$HERE/reference_ner.py" --snapshot "$WORK/snapshot" \
  --manifest "$HERE/snapshot.json" --cases "$OUT/cases.jsonl" --output "$OUT/reference.jsonl" \
  2> "$OUT/reference.stderr"
uv pip freeze --python "$WORK/venv/bin/python" > "$OUT/reference-pip-freeze.txt"

# Models arm: the production loader on :backend-native's runtime classpath.
CP=$("$REPO/gradlew" -q -p "$REPO" -I "$HERE/classpath.init.gradle.kts" \
  :backend-native:printGlinerParityClasspath \
  -x :backend-cuda:compilePtx -x :backend-cuda:preparePtxResources 2>/dev/null \
  | sed -n 's/^GLINER_PARITY_CLASSPATH=//p')
rm -rf "$WORK/classes"
javac -d "$WORK/classes" -cp "$CP" "$HERE/ModelsGlinerArm.java"
java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -Xmx8g \
  -cp "$WORK/classes:$CP" ModelsGlinerArm "$WORK/snapshot" "$HERE/snapshot.json" \
  "$OUT/cases.jsonl" "$OUT/models.jsonl" 2> "$OUT/models.stderr"
git -C "$REPO" rev-parse HEAD > "$OUT/models-revision.txt"

python3 -I "$HERE/compare_ner.py" --cases "$OUT/cases.jsonl" --candidate "$OUT/models.jsonl" \
  --reference "$OUT/reference.jsonl" --output "$OUT/comparison.json" | tee "$OUT/compare.log"
