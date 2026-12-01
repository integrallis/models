#!/usr/bin/env bash
# The local phase of the KV-routing qualification (#398), exactly as README.md freezes it.
#
# Usage: run-local-phase.sh WORKLOAD_DIR OUTPUT_DIR
#
# Stages, each refusing to start without its prerequisite:
#   1. the native benchmark distribution exists (./gradlew -PmodelsBenchNative=true
#      :models-bench:installDist), and the tree it was built from is clean (the runner refuses a
#      dirty tree itself);
#   2. the pinned model fixture exists at its registry path with its registry SHA-256;
#   3. WORKLOAD_DIR holds the pinned traces (fetch-workloads.sh);
#   4. OUTPUT_DIR does not exist yet: a run never writes into an earlier run's evidence.
# Then BLOCKS repetitions of ABBA (static, kv-aware, kv-aware, static) plus the three control arms,
# per workload, each arm in a fresh JVM; then the frozen decision rule (kv-routing-compare).
#
# Stop rules (coded here, not only written down): the first arm that exits non-zero stops the run
# (an invalid control or a crash is reported, not retried); a run past MAX_HOURS stops before its
# next arm and writes STOPPED. Either leaves an INVALID verdict, which is the result.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 WORKLOAD_DIR OUTPUT_DIR" >&2
  exit 2
fi
workloads=$(cd "$1" && pwd)
output=$2
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
bench="$repo/models-bench/build/install/models-bench/bin/models-bench"

# Frozen protocol constants (README.md, "Arms and configuration").
BLOCKS=5
MAX_HOURS=${MAX_HOURS:-14}
MODEL="${MODELS_FIXTURES_DIRECTORY:-$HOME/.jvllm/models}/Qwen3-0.6B-Q4_0.gguf"
MODEL_SHA256=da2572f16c06133561ce56accaa822216f2391ef4d37fba427801cd6736417d4
THREADS=4
CONCURRENCY=2
MAX_TOKENS=64
CONTEXT=16384
WEIGHT=1.0
declare -A CONVERSATIONS=([mt-bench]=80 [bfcl-multi-turn-base]=40 [bfcl-multi-turn-miss-func]=40)
WORKLOADS=(mt-bench bfcl-multi-turn-base bfcl-multi-turn-miss-func)

[[ -x "$bench" ]] || { echo "stage 1: build $bench with -PmodelsBenchNative=true first" >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "stage 2: run ./gradlew :backend-java:downloadQwen306BQ40Model" >&2; exit 1; }
if command -v sha256sum >/dev/null; then
  actual=$(sha256sum "$MODEL" | cut -d' ' -f1)
else
  actual=$(shasum -a 256 "$MODEL" | cut -d' ' -f1)
fi
[[ "$actual" == "$MODEL_SHA256" ]] || { echo "stage 2: $MODEL is $actual" >&2; exit 1; }
"$here/fetch-workloads.sh" "$workloads" >/dev/null || { echo "stage 3: traces" >&2; exit 1; }
[[ ! -e "$output" ]] || { echo "stage 4: $output exists; use a new directory" >&2; exit 1; }
mkdir -p "$output"
output=$(cd "$output" && pwd)

members="replica-a=$MODEL,replica-b=$MODEL"
started=$(date +%s)
cp "$0" "$output/run-local-phase.sh.used"
{
  echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "revision $(git -C "$repo" rev-parse HEAD)"
  echo "blocks $BLOCKS threads $THREADS concurrency $CONCURRENCY max-tokens $MAX_TOKENS"
} >"$output/RUN.txt"

arm() { # workload block position policy [extra args...]
  local workload=$1 block=$2 position=$3 policy=$4
  shift 4
  if (($(date +%s) - started > MAX_HOURS * 3600)); then
    echo "stopped before $workload/$block/$position: past $MAX_HOURS h" | tee "$output/STOPPED"
    exit 1
  fi
  local dir="$output/$workload/$block/$position"
  local weight=()
  [[ "$policy" == kv-aware ]] && weight=(--prefill-time-weight "$WEIGHT")
  echo "== $workload $block $position"
  "$bench" kv-routing-qualification \
    --workload "$workload" --workload-dir "$workloads" \
    --policy "$policy" "${weight[@]}" "$@" \
    --members "$members" --template chatml-no-think \
    --conversations "${CONVERSATIONS[$workload]}" --max-tokens "$MAX_TOKENS" \
    --concurrency "$CONCURRENCY" --context "$CONTEXT" --native true --threads "$THREADS" \
    --run-id "$workload-$block-$position" --output "$dir" 2>&1 | tee "$dir.log"
  local status=${PIPESTATUS[0]}
  if ((status != 0)); then
    echo "arm $workload/$block/$position exited $status; stopping" | tee "$output/STOPPED"
    exit 1
  fi
}

for ((k = 1; k <= BLOCKS; k++)); do
  for workload in "${WORKLOADS[@]}"; do
    block="block-$k"
    mkdir -p "$output/$workload/$block"
    arm "$workload" "$block" r1-static static
    arm "$workload" "$block" r2-kv-aware kv-aware
    arm "$workload" "$block" r3-kv-aware kv-aware
    arm "$workload" "$block" r4-static static
    arm "$workload" "$block" c1-no-cache-credit kv-aware --cache-credit off
    arm "$workload" "$block" c2-no-prefix-reuse kv-aware --prefix-reuse off
    arm "$workload" "$block" c3-inactive-warming kv-aware --inactive-warming on
  done
done

echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$output/RUN.txt"
"$bench" kv-routing-compare --root "$output" --output "$output/verdict.json"
