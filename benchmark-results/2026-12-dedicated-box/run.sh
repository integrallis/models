#!/usr/bin/env bash
# Dedicated-box measurement campaign (#492, #482, #490). Protocol: README.md beside this file,
# frozen before any data was collected. This script is the protocol's executable form; if the two
# disagree, the README is the record and the disagreement is a defect to report, not to resolve by
# picking whichever gives the nicer number.
#
#   run.sh setup            install the toolchain (fresh Ubuntu 24.04, root) and nothing else
#   run.sh q492|q482|q490   run one question (each runs setup first; setup is idempotent)
#   run.sh q481             pool sizing (#481) at the PR #526 head (Q481_REF overrides the pin)
#   run.sh q398             KV-aware routing (#398) at the PR #533 head (Q398_REF overrides the pin)
#   run.sh all              q482, q481, q490, q492, q398
#
# SMOKE=1 runs every question at its tiniest configuration on a developer machine, skips the system
# install, and writes under $CAMPAIGN_WORK/smoke-raw instead of raw/. Smoke output is never a result.
#
# Bash 3.2 compatible on purpose (the smoke runs on macOS): no associative arrays, no mapfile, no
# expansion of possibly-empty arrays under set -u.
set -euo pipefail

CAMPAIGN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(git -C "$CAMPAIGN_DIR" rev-parse --show-toplevel)"
SMOKE="${SMOKE:-0}"
WORK="${CAMPAIGN_WORK:-/opt/models-campaign}"
# The repository's fixture installer and the calibration task both default to this directory, and
# the installer's JavaExec does not forward -Dmodels.fixtures.directory, so it is not configurable.
FIX="$HOME/.jvllm/models"
if [ "$SMOKE" = "1" ]; then RAW="$WORK/smoke-raw"; else RAW="$CAMPAIGN_DIR/raw"; fi

# ---------------------------------------------------------------------------------------------
# Pins. Every one of these is frozen with the protocol.
# ---------------------------------------------------------------------------------------------
# The origin/main commit this campaign branched from. The commit under measurement for q482 and
# q490 is the clone's HEAD, which may differ from it only in the paths CAMPAIGN_ALLOWED_DIFF lists.
BASE_CODE=61e3752f0a76a3f683d9d1dbe2a1fdb6b684229c
CAMPAIGN_ALLOWED_DIFF="benchmark-results/2026-12-dedicated-box/
models-spring-ai/build.gradle.kts
models-spring-ai/src/springAi21Test/java/com/integrallis/models/spring/ai/decision/SealedSetCalibration.java"
# q492: #497 (92e9296e) and its first parent. The parent is #496, which itself descends from the
# 700e6f80 base the 2026-11-28 README names; using the parent isolates #497 alone.
Q492_ROW=166007980e79e2fb10201eb1de4148269a1560a4
Q492_BATCHED=92e9296eedd62a95f5c71df35fb1ce59d196fde8
# q481: the head of PR #526 (feat/481-pool-sizing) at freeze time. Q481_REF=<sha> overrides it, and
# the override is recorded in raw/q481/arms.txt; a different commit is a protocol deviation.
Q481_REF="${Q481_REF:-26c9ce9662a11c3756f7661cfbd052fc6dcaa638}"
Q481_BENCHMARKS="EmbeddingEncoderPoolBenchmark DebertaRerankerPoolBenchmark GlinerPoolBenchmark"
# q398: the head of PR #533 (feat/398-397-kv-routing) at freeze time; its own frozen protocol is
# benchmark-results/2026-11-30-kv-routing-qualification/README.md at that commit. Q398_REF=<sha>
# overrides it (for example the merge commit on main), and the override is recorded.
Q398_REF="${Q398_REF:-60ce94afffd54ff0f837bdcf55b8fb485405ef5f}"
Q398_DIR=benchmark-results/2026-11-30-kv-routing-qualification
Q398_JAVA_OPTS="-Xmx24g"
EMBEDDINGGEMMA_URL=https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/0f741b5a6585bd53aeb15cd1372c56f2a0f65e12/embeddinggemma-300M-Q8_0.gguf
EMBEDDINGGEMMA_SHA256=b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63

JDK_VERSION=25.0.3+9
JDK_URL=https://github.com/adoptium/temurin25-binaries/releases/download/jdk-25.0.3%2B9/OpenJDK25U-jdk_x64_linux_hotspot_25.0.3_9.tar.gz
JDK_SHA256=69264a7a211bf5029830d07bc3370f879769d62ebc5b5488e90c9343a2da0e1f
RUSTUP_VERSION=1.28.2
RUSTUP_SHA256=20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c
# The repository's rust-toolchain.toml; backend-native's cargo build resolves it from the root.
RUST_TOOLCHAIN=1.96.0

LLAVA_REV=ffb5e9a1a3172f82448fbdbe578a051c8dc2ff77
LLAVA_TEXT_URL=https://huggingface.co/second-state/Llava-v1.5-7B-GGUF/resolve/$LLAVA_REV/llava-v1.5-7b-Q4_K_M.gguf
LLAVA_TEXT_SHA256=2687b20ac8b7a23f6c70296d5b1e7f908fef2ce4769ecdebd1bb9503528a75bf
LLAVA_PROJ_URL=https://huggingface.co/second-state/Llava-v1.5-7B-GGUF/resolve/$LLAVA_REV/llava-v1.5-7b-mmproj-model-f16.gguf
LLAVA_PROJ_SHA256=50da4e5b0a011615f77686f9b02613571e65d23083c225e107c08c3b1775d9b1
QWEN25_REV=91cad51170dc346986eccefdc2dd33a9da36ead9
QWEN25_URL=https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/$QWEN25_REV/qwen2.5-1.5b-instruct-q4_k_m.gguf
QWEN25_SHA256=6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
# Qwen3-1.7B-Q8_0 comes from the repository's own registry (qwen3_1_7b_q8_0, sha256 061b54da...),
# fetched by :backend-java:downloadQwen317BQ80Model, which the calibration task depends on.

TREC_URL=https://cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label
TREC_SHA256=033f22c028c2bbba9ca682f68ffe204dc1aa6e1cf35dd6207f2d4ca67f0d0e8e
SNIPS_COMMIT=b86ac7f1577868c42158d0dec77db50956046696
SNIPS_INTENTS="AddToPlaylist BookRestaurant GetWeather PlayMusic RateBook SearchCreativeWork SearchScreeningEvent"
snips_sha256() {
  case "$1" in
    AddToPlaylist) echo 14cc9ee49ae477b1452632a6e835498cf4c32da397b16967c82abb3e50403e83 ;;
    BookRestaurant) echo 4f7258ccc768b777b2eb8916532db9aa50dbd058ddf1ffb0dc59218963e7442a ;;
    GetWeather) echo 60c095e193655d6ca92be220fed3926ca25e18cd70c85664145efe25d80993af ;;
    PlayMusic) echo 922212775e26259d5bffeaf79b6048d070ca017d229df00b2cc9800f71c75d20 ;;
    RateBook) echo c1f8b4114da0bb5e8afd78a8062766e18b2eabb0e717539598db01b09d04619b ;;
    SearchCreativeWork) echo 8a5e830eddb185d3e4a9d27ded140a145d04766bdce0e58834676ede32d13e77 ;;
    SearchScreeningEvent) echo 81e1445713e03c7c3e615353c5f3fee05f369fe9834100b9b9735900a96b9498 ;;
    *) die "no pinned SNIPS digest for $1" ;;
  esac
}

# ---------------------------------------------------------------------------------------------
# Frozen measurement parameters (full run, then smoke).
# ---------------------------------------------------------------------------------------------
if [ "$SMOKE" = "1" ]; then
  Q482_BLOCKS=1; Q482_WARMUPS=0; Q482_ITERATIONS=1; Q482_MAX_TOKENS=4
  Q490_LIMIT=10; Q490_BOOTSTRAP=200
  Q492_SAMPLE_SECONDS=30
  # One fork, one short warm-up and measurement iteration: plumbing only.
  Q481_JMH_OVERRIDES="-f 1 -wi 1 -i 1 -r 1s"
  ROUND_TIMEOUT_Q482=3600; CORPUS_TIMEOUT_Q490=14400; ROUND_TIMEOUT_Q492=3600; ROUND_TIMEOUT_Q481=3600
else
  Q482_BLOCKS=2; Q482_WARMUPS=2; Q482_ITERATIONS=10; Q482_MAX_TOKENS=32
  Q490_LIMIT=0; Q490_BOOTSTRAP=10000
  Q492_SAMPLE_SECONDS=600
  # The benchmarks' own annotations: 3 forks x (3 x 5 s warm-up + 5 x 10 s measurement).
  Q481_JMH_OVERRIDES=""
  ROUND_TIMEOUT_Q482=3600; CORPUS_TIMEOUT_Q490=108000; ROUND_TIMEOUT_Q492=28800; ROUND_TIMEOUT_Q481=7200
fi
Q482_CONTEXT=2048
# models-bench/build.gradle.kts jmh { jvmArgs }, which the Gradle jmh task passed to each fork.
Q481_FORK_JVM_ARGS="--add-modules jdk.incubator.vector -Xms2g -Xmx8g -XX:+UseG1GC"
Q482_HEAP="-Xms8g -Xmx8g"
BOOTSTRAP_SEED=20261201
QUIET_LOAD=1.0
QUIET_WAIT_SECONDS=900

GRADLE_FLAGS="--no-daemon --console=plain --stacktrace"
# backend-cuda's resources depend on compilePtx (a pinned nightly with rust-src, llvm-bitcode-linker
# and the nvptx target). models-bench depends on backend-cuda, so q482 excludes the two PTX tasks:
# the jar is then built without the PTX module, and nothing measured here touches CUDA.
NO_PTX="-x :backend-cuda:compilePtx -x :backend-cuda:preparePtxResources"

# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
log() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
die() { log "FATAL: $*"; exit 1; }

with_timeout() {
  local seconds="$1"; shift
  if command -v timeout >/dev/null 2>&1; then
    timeout --kill-after=60 "$seconds" "$@"
  elif command -v gtimeout >/dev/null 2>&1; then
    gtimeout --kill-after=60 "$seconds" "$@"
  else
    [ "$SMOKE" = "1" ] || die "coreutils timeout is required"
    "$@"
  fi
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# fetch URL SHA256 DEST: download once, verify, keep. A mismatch is fatal and the file is removed.
fetch() {
  local url="$1" sha="$2" dest="$3"
  mkdir -p "$(dirname "$dest")"
  if [ -f "$dest" ] && [ "$(sha256_of "$dest")" = "$sha" ]; then
    log "verified $dest"; return 0
  fi
  log "downloading $url"
  curl -fL --retry 5 --retry-delay 10 -o "$dest.part" "$url"
  local got; got="$(sha256_of "$dest.part")"
  if [ "$got" != "$sha" ]; then
    rm -f "$dest.part"; die "sha256 mismatch for $url: expected $sha, got $got"
  fi
  mv "$dest.part" "$dest"
  log "verified $dest"
}

env_setup() {
  if [ "$SMOKE" = "1" ]; then
    if [ -z "${JAVA_HOME:-}" ] && [ -x /usr/libexec/java_home ]; then
      JAVA_HOME="$(/usr/libexec/java_home -v 25)"
    fi
  else
    JAVA_HOME="$WORK/jdk-$JDK_VERSION"
  fi
  [ -n "${JAVA_HOME:-}" ] && [ -x "$JAVA_HOME/bin/java" ] || die "no JDK 25 at JAVA_HOME=${JAVA_HOME:-unset}"
  export JAVA_HOME
  export PATH="$JAVA_HOME/bin:$HOME/.cargo/bin:$PATH"
  "$JAVA_HOME/bin/java" -version 2>&1 | grep -q '"25' || die "JAVA_HOME is not a JDK 25"
}

setup() {
  mkdir -p "$WORK" "$RAW"
  if [ "$SMOKE" = "1" ]; then
    log "SMOKE: skipping system installs"
    env_setup
    return 0
  fi
  [ "$(id -u)" = "0" ] || die "setup expects a root shell on a fresh Ubuntu 24.04 box"
  grep -q 'VERSION_ID="24.04"' /etc/os-release || die "expected Ubuntu 24.04"
  [ "$(uname -m)" = "x86_64" ] || die "expected x86_64"
  # Background package activity would sit inside the measurement windows.
  systemctl stop unattended-upgrades.service apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
  systemctl stop apt-daily.service apt-daily-upgrade.service 2>/dev/null || true
  export DEBIAN_FRONTEND=noninteractive
  # build-essential: cc/ld for cargo. libfreetype6/fontconfig: the LLaVA test builds PNGs with AWT.
  apt-get update -q
  apt-get install -y -q --no-install-recommends build-essential git jq curl zstd python3 \
    ca-certificates procps libfreetype6 fontconfig
  if [ ! -x "$WORK/jdk-$JDK_VERSION/bin/java" ]; then
    fetch "$JDK_URL" "$JDK_SHA256" "$WORK/downloads/jdk.tar.gz"
    rm -rf "$WORK/jdk-$JDK_VERSION.tmp" && mkdir -p "$WORK/jdk-$JDK_VERSION.tmp"
    tar -xzf "$WORK/downloads/jdk.tar.gz" -C "$WORK/jdk-$JDK_VERSION.tmp" --strip-components=1
    mv "$WORK/jdk-$JDK_VERSION.tmp" "$WORK/jdk-$JDK_VERSION"
  fi
  if ! command -v "$HOME/.cargo/bin/rustup" >/dev/null 2>&1; then
    fetch "https://static.rust-lang.org/rustup/archive/$RUSTUP_VERSION/x86_64-unknown-linux-gnu/rustup-init" \
      "$RUSTUP_SHA256" "$WORK/downloads/rustup-init"
    chmod +x "$WORK/downloads/rustup-init"
    "$WORK/downloads/rustup-init" -y --no-modify-path --profile minimal --default-toolchain none
  fi
  "$HOME/.cargo/bin/rustup" toolchain install "$RUST_TOOLCHAIN" --profile minimal --no-self-update
  env_setup
}

host_facts() {
  local out="$1"
  mkdir -p "$(dirname "$out")"
  {
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "smoke: $SMOKE"
    echo "repo_head: $(git -C "$REPO" rev-parse HEAD)"
    echo "base_code: $BASE_CODE"
    echo "--- uname -a"; uname -a
    echo "--- os-release"; cat /etc/os-release 2>/dev/null || sw_vers 2>/dev/null || true
    echo "--- lscpu"; lscpu 2>/dev/null || sysctl machdep.cpu.brand_string hw.physicalcpu hw.logicalcpu 2>/dev/null || true
    echo "--- nproc"; nproc 2>/dev/null || sysctl -n hw.ncpu
    echo "--- memory"; free -b 2>/dev/null || sysctl -n hw.memsize
    echo "--- transparent_hugepage"; cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo n/a
    echo "--- loadavg"; cat /proc/loadavg 2>/dev/null || sysctl -n vm.loadavg
    echo "--- java -version"; "$JAVA_HOME/bin/java" -version 2>&1
    echo "--- rustc"; (rustc "+$RUST_TOOLCHAIN" --version 2>/dev/null || echo "rustc $RUST_TOOLCHAIN not installed")
    echo "--- disk"; df -h "$WORK" 2>/dev/null || true
  } > "$out"
}

# The clone's HEAD may differ from BASE_CODE only in the allowed paths: the code measured for q482
# and q490 is BASE_CODE plus this PR's test-only per-item output.
check_code() {
  git -C "$REPO" cat-file -e "$BASE_CODE^{commit}" 2>/dev/null || git -C "$REPO" fetch -q origin "$BASE_CODE"
  local changed path ok allowed
  changed="$(git -C "$REPO" diff --name-only "$BASE_CODE" HEAD)"
  for path in $changed; do
    ok=0
    for allowed in $CAMPAIGN_ALLOWED_DIFF; do
      case "$path" in "$allowed"*) ok=1 ;; esac
    done
    [ "$ok" = "1" ] || die "HEAD differs from $BASE_CODE outside the frozen paths: $path"
  done
}

# arm NAME SHA -> prints the path of a clean detached worktree at SHA (created once, reused).
arm() {
  local sha="$2" dir="$WORK/arms/$1"
  git -C "$REPO" cat-file -e "$sha^{commit}" 2>/dev/null || git -C "$REPO" fetch -q origin "$sha"
  if [ ! -d "$dir" ]; then
    mkdir -p "$WORK/arms"
    git -C "$REPO" worktree add -q --detach "$dir" "$sha" >&2
  fi
  [ "$(git -C "$dir" rev-parse HEAD)" = "$sha" ] || die "$dir is not at $sha"
  [ -z "$(git -C "$dir" status --porcelain --untracked-files=normal)" ] || die "$dir is not clean"
  echo "$dir"
}

# Before each measured round: wait (bounded) for a quiet host, and record the load either way.
wait_quiet() {
  local record="$1" waited=0 load
  while :; do
    load="$(cut -d' ' -f1 /proc/loadavg 2>/dev/null || sysctl -n vm.loadavg | awk '{print $2}')"
    if [ "$SMOKE" = "1" ] || awk -v l="$load" -v q="$QUIET_LOAD" 'BEGIN{exit !(l<=q)}' \
        || [ "$waited" -ge "$QUIET_WAIT_SECONDS" ]; then
      echo "load1_at_start=$load waited_s=$waited" > "$record"
      return 0
    fi
    sleep 30; waited=$((waited + 30))
  done
}

abba() { "$JAVA_HOME/bin/java" "$REPO/models-bench/src/main/java/com/integrallis/models/bench/AbbaRule.java" "$@"; }

write_analyzer() {
  mkdir -p "$WORK/tools"
  cat > "$WORK/tools/analyze.py" <<'PY'
"""Campaign analysis: reads raw artifacts only, writes summary.json and summary.md beside them."""
import glob
import json
import os
import random
import re
import sys


def ece(confidences, correct, bins=15):
    # Calibration.expectedCalibrationError (models-decisions), transcribed.
    counts = [0] * bins
    hits = [0] * bins
    sums = [0.0] * bins
    for c, ok in zip(confidences, correct):
        b = min(int(c * bins), bins - 1)
        counts[b] += 1
        sums[b] += c
        hits[b] += 1 if ok else 0
    n = len(confidences)
    return sum((counts[b] / n) * abs(hits[b] / counts[b] - sums[b] / counts[b])
               for b in range(bins) if counts[b])


def median(values):
    s = sorted(values)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def q482_rounds(raw):
    rounds = []
    for path in sorted(glob.glob(os.path.join(raw, "round-*.json"))):
        if path.endswith(".meta.json"):
            continue
        name = os.path.basename(path)[:-5]
        _, index, arm, backend = name.split("-", 3)
        report = json.load(open(path))
        trials = [t for t in report["trials"] if t["successful"]]
        if len(trials) != len(report["trials"]):
            raise SystemExit(f"{path}: failed trials")
        kernel = {o["id"]: o["status"] for o in report["backendDiagnostics"]["optimizations"]}
        rounds.append({
            "index": int(index), "arm": arm, "backend": backend,
            "prefill_ms": [t["inputTokens"] * 1000.0 / t["prefillTokensPerSecond"] for t in trials],
            "tpot_ms": [1000.0 / t["decodeTokensPerSecond"] for t in trials
                        if t["decodeTokensPerSecond"] > 0],
            "input_tokens": sorted({t["inputTokens"] for t in trials}),
            "output_tokens": sorted({t["outputTokens"] for t in trials}),
            "output_sha256": sorted({t["outputSha256"] for t in trials}),
            "native_batched_matrix_kernel": kernel.get("native-batched-matrix-kernel", "absent"),
            "plan_version": report["backendDiagnostics"]["planVersion"],
        })
    return sorted(rounds, key=lambda r: r["index"])


def cmd_q482_inputs(raw, block, metric):
    rounds = q482_rounds(raw)[4 * block:4 * block + 4]
    if [r["arm"] for r in rounds] != ["A", "B", "B", "A"]:
        raise SystemExit(f"block {block} is not ABBA: {[r['arm'] for r in rounds]}")
    for r in rounds:
        if not r[metric]:
            raise SystemExit(f"round {r['index']} has no {metric} samples")
        print(",".join(repr(v) for v in r[metric]))


def cmd_q482_verdict(raw, blocks):
    rounds = q482_rounds(raw)
    gates = []
    for r in rounds:
        want = "DISABLED" if r["arm"] == "A" else "ENABLED"
        if r["native_batched_matrix_kernel"] != want:
            gates.append(f"round {r['index']} arm {r['arm']}: native-batched-matrix-kernel is "
                         f"{r['native_batched_matrix_kernel']}, expected {want}")
    results = []
    for block in range(blocks):
        prefill = json.load(open(os.path.join(raw, f"abba-block{block}-prefill.json")))
        tpot = json.load(open(os.path.join(raw, f"abba-block{block}-tpot.json")))
        speedup = 1.0 / (1.0 + prefill["regression"])
        results.append({
            "block": block, "prefill": prefill, "tpot": tpot, "prefill_speedup": speedup,
            "adopt": (prefill["verdict"] != "INCONCLUSIVE" and speedup >= 1.10
                      and tpot["verdict"] == "PASS"),
            "reject": (prefill["verdict"] != "INCONCLUSIVE" and tpot["verdict"] != "INCONCLUSIVE"
                       and (speedup < 1.10 or tpot["verdict"] == "FAIL")),
        })
    if gates:
        decision = "INVALID (route gate failed)"
    elif all(r["adopt"] for r in results):
        decision = "CHANGE DEFAULT (speed gate met in every block)"
    elif all(r["reject"] for r in results):
        decision = "KEEP DEFAULT (speed gate not met)"
    else:
        decision = "INCONCLUSIVE (noise above 5% or blocks disagree); no default change"
    tokens_a = {s for r in rounds if r["arm"] == "A" for s in r["output_sha256"]}
    tokens_b = {s for r in rounds if r["arm"] == "B" for s in r["output_sha256"]}
    summary = {"decision": decision, "gates_failed": gates, "blocks": results, "rounds": rounds,
               "same_output_text_across_arms": tokens_a == tokens_b}
    finish(raw, summary, [
        "| block | prefill A ms | prefill B ms | speedup | prefill noise | TPOT verdict |",
        "|---|---|---|---|---|---|",
    ] + [f"| {r['block']} | {r['prefill']['baseline']:.1f} | {r['prefill']['candidate']:.1f} | "
         f"{r['prefill_speedup']:.3f} | {100 * r['prefill']['noise']:.2f}% | "
         f"{r['tpot']['verdict']} ({100 * r['tpot']['regression']:+.2f}%, noise "
         f"{100 * r['tpot']['noise']:.2f}%) |" for r in results])


LLAVA = re.compile(r"LLAVA-PORTABLE positions=(\d+) imageRows=(\d+) bytes=(\d+) donorPrefillMs=(\d+)"
                   r" importMs=(\d+) recomputeMs=(\d+) argmax=(-?\d+) identicalToDonor=(\w+)"
                   r" identicalToRecompute=(\w+)")


def q492_rounds(raw):
    rounds = []
    for d in sorted(glob.glob(os.path.join(raw, "round-*"))):
        _, index, arm = os.path.basename(d).split("-")
        text = open(os.path.join(d, "gradle.log"), errors="replace").read()
        m = LLAVA.search(text)
        frames = json.load(open(os.path.join(d, "frames.json")))
        junit = json.load(open(os.path.join(d, "junit.json")))
        r = {"index": int(index), "arm": arm, "junit": junit, "frames": frames,
             "parsed": m is not None}
        if m:
            g = m.groups()
            r.update(positions=int(g[0]), image_rows=int(g[1]), bytes=int(g[2]),
                     donor_ms=int(g[3]), import_ms=int(g[4]), recompute_ms=int(g[5]),
                     argmax=int(g[6]), identical_to_donor=g[7] == "true",
                     identical_to_recompute=g[8] == "true")
        rounds.append(r)
    return sorted(rounds, key=lambda r: r["index"])


def q492_gates(rounds, smoke):
    gates = []
    for r in rounds:
        j = r["junit"]
        if smoke:
            continue
        if not (j["tests"] == 1 and j["skipped"] == 0 and j["failures"] == 0 and j["errors"] == 0):
            gates.append(f"round {r['index']}: junit {j}")
        if not r["parsed"]:
            gates.append(f"round {r['index']}: no LLAVA-PORTABLE line")
            continue
        if (r["positions"], r["image_rows"], r["bytes"]) != (595, 576, 623902939):
            gates.append(f"round {r['index']}: cell shape {r['positions']}/{r['image_rows']}/{r['bytes']}")
        if not (r["identical_to_donor"] and r["identical_to_recompute"]):
            gates.append(f"round {r['index']}: logits not identical")
        if r["frames"]["native_kernel_samples"] != 0:
            gates.append(f"round {r['index']}: native kernel frames seen")
        if r["arm"] == "B" and r["frames"]["batched_samples"] == 0:
            gates.append(f"round {r['index']}: batched path never sampled")
        if r["arm"] == "A" and r["frames"]["batched_samples"] != 0:
            gates.append(f"round {r['index']}: batched path sampled in the row arm")
    return gates


def cmd_q492_inputs(raw):
    rounds = q492_rounds(raw)
    if [r["arm"] for r in rounds] != ["A", "B", "B", "A"]:
        raise SystemExit(f"rounds are not ABBA: {[r['arm'] for r in rounds]}")
    for r in rounds:
        if not r["parsed"]:
            raise SystemExit(f"round {r['index']}: no LLAVA-PORTABLE line")
        print(f"{r['donor_ms']},{r['recompute_ms']}")


def cmd_q492_verdict(raw, smoke):
    rounds = q492_rounds(raw)
    gates = q492_gates(rounds, smoke)
    path = os.path.join(raw, "abba-prefill.json")
    if not os.path.exists(path):
        finish(raw, {"decision": "NO DATA (no parsed rounds)", "gates_failed": gates,
                     "rounds": rounds}, ["no parsed rounds"])
        return
    result = json.load(open(path))
    speedup = 1.0 / (1.0 + result["regression"])
    if gates:
        decision = "INVALID (gate failed)"
    elif result["verdict"] == "INCONCLUSIVE":
        decision = "INCONCLUSIVE (pair spread above 5%); no speedup claimed"
    elif speedup >= 1.10:
        decision = f"SPEEDUP CLAIMED on this host: {speedup:.3f}x"
    else:
        decision = f"NO SPEEDUP CLAIMED: {speedup:.3f}x is below the 1.10x bar"
    finish(raw, {"decision": decision, "gates_failed": gates, "abba": result,
                 "speedup": speedup, "rounds": rounds}, [
        "| round | arm | donor ms | recompute ms |", "|---|---|---|---|"] + [
        f"| {r['index']} | {r['arm']} | {r.get('donor_ms')} | {r.get('recompute_ms')} |"
        for r in rounds] + ["", f"ABBA: {result}", f"speedup {speedup:.4f}"])


SUMMARY = re.compile(r"letter path acc=([0-9.]+) ECE=([0-9.]+) \| fitted direct acc=([0-9.]+)"
                     r" ECE=([0-9.]+) T=([0-9.]+) \| fitted via Spring acc=([0-9.]+) ECE=([0-9.]+)")


def cmd_q490(raw, corpora, resamples, seed, smoke):
    out = {}
    lines = ["| corpus | sealed n | letter ECE | fitted ECE | diff | 95% CI | verdict |",
             "|---|---|---|---|---|---|---|"]
    for corpus in corpora:
        rows = [l.rstrip("\n").split("\t")
                for l in open(os.path.join(raw, corpus, "items.tsv")).readlines()[1:]]
        lc = [float(r[4]) for r in rows]
        lk = [r[5] == "true" for r in rows]
        fc = [float(r[7]) for r in rows]
        fk = [r[8] == "true" for r in rows]
        n = len(rows)
        letter, fitted = ece(lc, lk), ece(fc, fk)
        m = SUMMARY.search(open(os.path.join(raw, corpus, "gradle.log"), errors="replace").read())
        consistency = None
        if m:
            consistency = (abs(float(m.group(2)) - letter) <= 5e-5
                           and abs(float(m.group(7)) - fitted) <= 5e-7)
        rng = random.Random(seed)
        diffs = []
        for _ in range(resamples):
            idx = [rng.randrange(n) for _ in range(n)]
            diffs.append(ece([lc[i] for i in idx], [lk[i] for i in idx])
                         - ece([fc[i] for i in idx], [fk[i] for i in idx]))
        diffs.sort()
        lo = diffs[int(0.025 * resamples)]
        hi = diffs[min(resamples - 1, int(0.975 * resamples))]
        if consistency is False:
            verdict = "INVALID (script ECE does not reproduce the test's printed ECE)"
        elif lo > 0:
            verdict = "fitted path better calibrated (CI excludes 0)"
        elif hi < 0:
            verdict = "fitted path worse calibrated (CI excludes 0)"
        else:
            verdict = "no calibration claim (CI includes 0)"
        out[corpus] = {"sealed_n": n, "letter_ece": letter, "fitted_ece": fitted,
                       "difference": letter - fitted, "ci95": [lo, hi], "resamples": resamples,
                       "seed": seed, "reproduces_test_output": consistency, "verdict": verdict,
                       "letter_accuracy": sum(lk) / n, "fitted_accuracy": sum(fk) / n}
        lines.append(f"| {corpus} | {n} | {letter:.4f} | {fitted:.4f} | {letter - fitted:+.4f} | "
                     f"[{lo:+.4f}, {hi:+.4f}] | {verdict} |")
    both = [out[c]["verdict"].startswith("fitted path better") for c in corpora]
    out["decision"] = ("calibration claim on both corpora" if all(both) else
                       "calibration claim on " + ", ".join(c for c, b in zip(corpora, both) if b)
                       if any(both) else "no calibration claim")
    finish(raw, out, lines + ["", out["decision"]])


POOL_LINE = re.compile(r"pool-sizing-481 pool=(\S+) arm=(\S+) (\S+)=(\d+) availableProcessors=(\d+)"
                       r" computeThreads=(\d+)")


def cmd_q481(raw, benchmarks, smoke):
    rows, gates, pools = [], [], {}
    lines = ["| benchmark | params | default | legacy | unit | verdict |",
             "|---|---|---|---|---|---|"]
    for name in benchmarks:
        log = open(os.path.join(raw, f"{name}.log"), errors="replace").read()
        counts = {}
        for m in POOL_LINE.finditer(log):
            counts.setdefault((m.group(1), m.group(2)), set()).add(int(m.group(4)))
        pool_names = sorted({k[0] for k in counts})
        for pool in pool_names:
            d, l = counts.get((pool, "default"), set()), counts.get((pool, "legacy"), set())
            pools[pool] = {"default": sorted(d), "legacy": sorted(l), "same_count": d == l}
            if len(d) != 1 or len(l) != 1:
                gates.append(f"{name}: pool {pool} resolved inconsistent counts {d} / {l}")
        if not pool_names:
            gates.append(f"{name}: no pool-sizing-481 line in the log")
        same = all(pools[p]["same_count"] for p in pool_names) if pool_names else False
        results = json.load(open(os.path.join(raw, f"{name}.json")))
        if not results:
            gates.append(f"{name}: empty JMH results")
        by_key = {}
        for r in results:
            params = dict(r.get("params", {}))
            arm = params.pop("arm")
            key = (r["benchmark"].rsplit(".", 1)[-1], tuple(sorted(params.items())))
            by_key.setdefault(key, {})[arm] = r["primaryMetric"]
        for (method, params), arms in sorted(by_key.items()):
            if set(arms) != {"default", "legacy"}:
                gates.append(f"{name}.{method}{params}: missing an arm")
                continue
            d, l = arms["default"], arms["legacy"]
            unit = d["scoreUnit"]
            if not unit.endswith("/op"):
                gates.append(f"{name}.{method}: unexpected unit {unit}")
            # JMH writes "NaN" (a string) when there are too few iterations for an error.
            err_d, err_l = float(d["scoreError"]), float(l["scoreError"])
            if err_d != err_d or err_l != err_l:
                if not smoke:
                    gates.append(f"{name}.{method}{params}: no JMH error estimate")
                err_d = 0.0 if err_d != err_d else err_d
                err_l = 0.0 if err_l != err_l else err_l
            slower = d["score"] - err_d > l["score"] + err_l
            if same:
                verdict = "NO DATA (both arms resolve to the same count on this host)"
            elif slower:
                verdict = "LOSS (default slower beyond the error bars)"
            else:
                verdict = "no loss"
            rows.append({"benchmark": name, "method": method, "params": dict(params),
                         "default": d, "legacy": l, "verdict": verdict})
            lines.append(f"| {name}.{method} | {dict(params)} | {d['score']:.3f} +- {err_d:.3f} | "
                         f"{l['score']:.3f} +- {err_l:.3f} | {unit} | {verdict} |")
    per_benchmark = {}
    for r in rows:
        per_benchmark.setdefault(r["benchmark"], []).append(r["verdict"])
    decision = {}
    for name, verdicts in per_benchmark.items():
        if any(v.startswith("LOSS") for v in verdicts):
            decision[name] = "REVERT this pool's default (loss on this host)"
        elif all(v.startswith("NO DATA") for v in verdicts):
            decision[name] = "NO DATA on this host"
        else:
            decision[name] = "no loss on this host (the hybrid-host half of #481 is not covered)"
    if gates:
        decision = {"all": "INVALID (gate failed)"}
    finish(raw, {"decision": decision, "gates_failed": gates, "pools": pools, "rows": rows},
           lines + ["", f"pools: {pools}"])


def finish(raw, summary, lines):
    json.dump(summary, open(os.path.join(raw, "summary.json"), "w"), indent=2, default=str)
    text = "\n".join(["Generated by run.sh from the raw files in this directory.", ""] + lines
                     + ["", f"decision: {summary.get('decision')}",
                        f"gates failed: {summary.get('gates_failed', [])}", ""])
    open(os.path.join(raw, "summary.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    command, raw = sys.argv[1], sys.argv[2]
    if command == "q482-inputs":
        cmd_q482_inputs(raw, int(sys.argv[3]), sys.argv[4])
    elif command == "q482-verdict":
        cmd_q482_verdict(raw, int(sys.argv[3]))
    elif command == "q492-inputs":
        cmd_q492_inputs(raw)
    elif command == "q492-verdict":
        cmd_q492_verdict(raw, sys.argv[3] == "1")
    elif command == "q481":
        cmd_q481(raw, sys.argv[3].split(","), sys.argv[4] == "1")
    elif command == "q490":
        cmd_q490(raw, sys.argv[3].split(","), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] == "1")
    else:
        raise SystemExit("unknown command " + command)
PY
}

analyze() { python3 -I "$WORK/tools/analyze.py" "$@"; }

junit_json() {
  # junit_json XML_DIR -> {"tests":..,"skipped":..,"failures":..,"errors":..} summed over files
  python3 -I - "$1" <<'PY'
import glob, json, sys, xml.etree.ElementTree as ET
total = {"tests": 0, "skipped": 0, "failures": 0, "errors": 0}
for f in glob.glob(sys.argv[1] + "/TEST-*.xml"):
    root = ET.parse(f).getroot()
    for k in total:
        total[k] += int(root.get(k, 0))
print(json.dumps(total))
PY
}

# ---------------------------------------------------------------------------------------------
# q482: PureJavaBackend.load(Path) (A) vs RustFfmBackend.load(Path) (B), one build, ABBA x2.
# ---------------------------------------------------------------------------------------------
write_q482_prompt() {
  cat > "$1" <<'TXT'
You are reviewing the design of a local inference service that runs a small instruction-tuned
language model inside a Java virtual machine for several internal tools. Each request arrives with a prompt of a few hundred tokens and asks for a short answer. The operators
care about three things. First, the time until the first token appears, because some tools are
interactive and people abandon them when they feel slow. Second, the steady rate of
token generation once the answer has started. Third, predictability: the same input on the same
machine should give the same output, so that a regression in quality can be traced to a change
in code or data rather than to chance. The team is considering whether to enable an optional
native matrix kernel for prompt processing, written in Rust and called through the foreign
function and memory interface, instead of the portable vector kernels that ship by default.
Proponents say the native kernel processes long prompts faster. Skeptics point out that it adds a
platform-specific library to every deployment, that it must be built and tested for each
operating system and processor family, and that a faster benchmark on one machine does not
guarantee a faster service on another. Write a short, balanced recommendation for the operators.
Explain what they should measure before deciding, which numbers would justify enabling the native
kernel by default, what could go wrong after enabling it, and how they would detect and roll back
a problem in production without losing the ability to reproduce earlier results.
TXT
}

q482() {
  setup; write_analyzer; check_code
  local out="$RAW/q482" sha arm_dir bench model prompt i blk arm backend
  sha="$(git -C "$REPO" rev-parse HEAD)"
  mkdir -p "$out"; host_facts "$out/host.txt"; cp "$out/host.txt" "$RAW/host.txt"
  model="$FIX/qwen2.5-1.5b-instruct-q4_k_m.gguf"
  fetch "$QWEN25_URL" "$QWEN25_SHA256" "$model"
  prompt="$out/prompt.txt"; write_q482_prompt "$prompt"
  arm_dir="$(arm q482 "$sha")"
  echo "code=$sha" > "$out/arms.txt"
  log "q482: building models-bench with the native runtime in $arm_dir"
  # shellcheck disable=SC2086
  (cd "$arm_dir" && ./gradlew $GRADLE_FLAGS $NO_PTX :models-bench:installDist -PmodelsBenchNative=true) \
    > "$out/build.log" 2>&1 || die "q482 build failed; see $out/build.log"
  [ -z "$(git -C "$arm_dir" status --porcelain --untracked-files=normal)" ] || die "build dirtied $arm_dir"
  bench="$arm_dir/models-bench/build/install/models-bench/bin/models-bench"
  [ -x "$bench" ] || die "no $bench"
  i=0
  for blk in $(seq 1 "$Q482_BLOCKS"); do
    for arm in A B B A; do
      i=$((i + 1))
      if [ "$arm" = "A" ]; then backend=pure-java; else backend=rust-ffm; fi
      local stem; stem="$out/round-$(printf %02d "$i")-$arm-$backend"
      if [ -f "$stem.json" ]; then log "q482: $stem.json exists, keeping it"; continue; fi
      wait_quiet "$stem.load.txt"
      log "q482: round $i arm $arm ($backend)"
      # The report is written only after the last trial, so an existing JSON is a complete round.
      (cd "$arm_dir" && export JAVA_OPTS="$Q482_HEAP" \
        MODELS_BENCH_OPTS="-Dmodels.bench.sourceTree=$arm_dir" && \
        with_timeout "$ROUND_TIMEOUT_Q482" "$bench" --backend "$backend" --model "$model" \
          --prompt-file "$prompt" --max-tokens "$Q482_MAX_TOKENS" --warmups "$Q482_WARMUPS" \
          --iterations "$Q482_ITERATIONS" --context "$Q482_CONTEXT" --output "$stem.json") \
        > "$stem.log" 2>&1 || { rm -f "$stem.json"; die "q482 round $i failed; see $stem.log"; }
    done
  done
  for blk in $(seq 0 $((Q482_BLOCKS - 1))); do
    for metric in prefill tpot; do
      local args; args="$(analyze q482-inputs "$out" "$blk" "${metric}_ms")"
      # shellcheck disable=SC2046
      abba $(echo "$args") > "$out/abba-block$blk-$metric.json"
    done
  done
  analyze q482-verdict "$out" "$Q482_BLOCKS"
}

# ---------------------------------------------------------------------------------------------
# q490: the Spring AI calibration run on TREC and SNIPS, per-item output, paired bootstrap.
# ---------------------------------------------------------------------------------------------
q490() {
  setup; write_analyzer; check_code
  local out="$RAW/q490" sha arm_dir corpus intent limit_flag=""
  sha="$(git -C "$REPO" rev-parse HEAD)"
  mkdir -p "$out"; host_facts "$out/host.txt"; cp "$out/host.txt" "$RAW/host.txt"
  fetch "$TREC_URL" "$TREC_SHA256" "$WORK/corpora/trec/TREC_10.label"
  for intent in $SNIPS_INTENTS; do
    fetch "https://raw.githubusercontent.com/sonos/nlu-benchmark/$SNIPS_COMMIT/2017-06-custom-intent-engines/$intent/validate_$intent.json" \
      "$(snips_sha256 "$intent")" "$WORK/corpora/snips/validate_$intent.json"
  done
  arm_dir="$(arm q490 "$sha")"
  echo "code=$sha" > "$out/arms.txt"
  [ "$Q490_LIMIT" -gt 0 ] && limit_flag="-Dmodels.fixtures.calibrationLimit=$Q490_LIMIT"
  for corpus in trec snips; do
    local dir="$out/$corpus"
    if [ -f "$dir/items.tsv" ] && [ -f "$dir/junit.json" ]; then log "q490: $corpus done, keeping it"; continue; fi
    rm -rf "$dir" && mkdir -p "$dir"
    rm -rf "$arm_dir/models-spring-ai/build/test-results/decisionCalibrationIntegrationTest"
    wait_quiet "$dir/load.txt"
    log "q490: $corpus"
    local start; start="$(date +%s)"
    # shellcheck disable=SC2086
    (cd "$arm_dir" && with_timeout "$CORPUS_TIMEOUT_Q490" ./gradlew $GRADLE_FLAGS \
      :models-spring-ai:decisionCalibrationIntegrationTest --rerun \
      -Dmodels.fixtures.calibrationCorpus="$corpus" \
      -Dmodels.fixtures.trecLabels="$WORK/corpora/trec/TREC_10.label" \
      -Dmodels.fixtures.snipsDirectory="$WORK/corpora/snips" \
      -Dmodels.fixtures.calibrationItemsOut="$dir/items.tsv" $limit_flag) \
      > "$dir/gradle.log" 2>&1 || die "q490 $corpus failed; see $dir/gradle.log"
    echo "wall_s=$(( $(date +%s) - start ))" > "$dir/wall.txt"
    cp "$arm_dir"/models-spring-ai/build/test-results/decisionCalibrationIntegrationTest/TEST-*.xml "$dir/"
    junit_json "$dir" > "$dir/junit.json"
    grep -q '"skipped": 0' "$dir/junit.json" || die "q490 $corpus was skipped: $(cat "$dir/junit.json")"
    [ -s "$dir/items.tsv" ] || die "q490 $corpus wrote no items"
  done
  analyze q490 "$out" trec,snips "$Q490_BOOTSTRAP" "$BOOTSTRAP_SEED" "$SMOKE"
}

# ---------------------------------------------------------------------------------------------
# q492: row path (A, 16600798) vs batched session image prefill (B, 92e9296e), one ABBA block.
# ---------------------------------------------------------------------------------------------
sample_stacks() {
  # sample_stacks GRADLE_PID DIR: jstack every Gradle test worker until GRADLE_PID exits.
  local gpid="$1" dir="$2" n=0 pid
  mkdir -p "$dir/jstack"
  while kill -0 "$gpid" 2>/dev/null; do
    sleep "$Q492_SAMPLE_SECONDS"
    for pid in $("$JAVA_HOME/bin/jps" -l 2>/dev/null | awk '/GradleWorkerMain/{print $1}'); do
      n=$((n + 1))
      "$JAVA_HOME/bin/jstack" "$pid" > "$dir/jstack/$(printf %04d $n)-$pid.txt" 2>/dev/null || true
    done
  done
}

count_frames() {
  # Samples (dumps) in which some thread is in each route; written as frames.json.
  local dir="$1" f batched=0 row=0 native=0 total=0
  for f in "$dir"/jstack/*.txt; do
    [ -f "$f" ] || continue
    total=$((total + 1))
    grep -q 'LlamaForwardPass.prefillSessionEmbeddingsBatched' "$f" && batched=$((batched + 1))
    if grep -q 'LlamaForwardPass.prefillEmbeddings' "$f" \
        && ! grep -q 'LlamaForwardPass.prefillSessionEmbeddingsBatched' "$f"; then row=$((row + 1)); fi
    grep -q 'backend.nativekernel\.' "$f" && native=$((native + 1))
  done
  printf '{"dumps": %d, "batched_samples": %d, "row_samples": %d, "native_kernel_samples": %d}\n' \
    "$total" "$batched" "$row" "$native" > "$dir/frames.json"
  if ls "$dir"/jstack/*.txt >/dev/null 2>&1; then
    tar -C "$dir" -cf - jstack | zstd -q -19 -o "$dir/jstack.tar.zst" && rm -rf "$dir/jstack"
  fi
}

q492() {
  setup; write_analyzer
  local out="$RAW/q492" row_dir batched_dir text proj i arm dir props
  mkdir -p "$out"; host_facts "$out/host.txt"; cp "$out/host.txt" "$RAW/host.txt"
  text="$FIX/llava/llava-v1.5-7b-Q4_K_M.gguf"; proj="$FIX/llava/llava-v1.5-7b-mmproj-model-f16.gguf"
  if [ "$SMOKE" = "1" ]; then
    # Smoke withholds the weights so the cell skips at its assumption: it proves the builds, the task
    # and the plumbing, not the measurement (one real round is hours).
    props="-Dmodels.fixtures.llavaText=$WORK/absent.gguf -Dmodels.fixtures.llavaProjector=$WORK/absent.gguf"
  else
    fetch "$LLAVA_TEXT_URL" "$LLAVA_TEXT_SHA256" "$text"
    fetch "$LLAVA_PROJ_URL" "$LLAVA_PROJ_SHA256" "$proj"
    props="-Dmodels.fixtures.llavaText=$text -Dmodels.fixtures.llavaProjector=$proj"
  fi
  row_dir="$(arm q492-row "$Q492_ROW")"
  batched_dir="$(arm q492-batched "$Q492_BATCHED")"
  printf 'A=%s\nB=%s\n' "$Q492_ROW" "$Q492_BATCHED" > "$out/arms.txt"
  for dir in "$row_dir" "$batched_dir"; do
    # A built native library would make every backend-java test JVM load it (backend-java's
    # build sets models.native.kernels.library when the file exists).
    [ ! -e "$dir/backend-native/build/rust-target/release/libjmodels_kernels.so" ] || die "native library present in $dir"
    log "q492: preparing $dir (the cell with the weights withheld, online, so measured rounds run offline)"
    # shellcheck disable=SC2086
    (cd "$dir" && ./gradlew $GRADLE_FLAGS :backend-java:llavaPortablePrefixIntegrationTest --rerun \
      -Dmodels.fixtures.llavaText="$WORK/absent.gguf" -Dmodels.fixtures.llavaProjector="$WORK/absent.gguf") \
      > "$out/prepare-$(basename "$dir").log" 2>&1 || die "q492 prepare failed in $dir"
    [ -z "$(git -C "$dir" status --porcelain --untracked-files=normal)" ] || die "prepare dirtied $dir"
  done
  i=0
  for arm in A B B A; do
    i=$((i + 1))
    if [ "$arm" = "A" ]; then dir="$row_dir"; else dir="$batched_dir"; fi
    local rdir="$out/round-$i-$arm"
    if [ -f "$rdir/junit.json" ]; then log "q492: round $i done, keeping it"; continue; fi
    rm -rf "$rdir" && mkdir -p "$rdir"
    rm -rf "$dir/backend-java/build/test-results/llavaPortablePrefixIntegrationTest"
    wait_quiet "$rdir/load.txt"
    log "q492: round $i arm $arm ($(git -C "$dir" rev-parse --short HEAD))"
    local start; start="$(date +%s)"
    # shellcheck disable=SC2086
    (cd "$dir" && with_timeout "$ROUND_TIMEOUT_Q492" ./gradlew $GRADLE_FLAGS --offline \
      :backend-java:llavaPortablePrefixIntegrationTest --rerun $props) > "$rdir/gradle.log" 2>&1 &
    local gpid=$!
    sample_stacks "$gpid" "$rdir" &
    local spid=$!
    local status=0
    wait "$gpid" || status=$?
    wait "$spid" || true
    echo "wall_s=$(( $(date +%s) - start )) exit=$status" > "$rdir/wall.txt"
    count_frames "$rdir"
    cp "$dir"/backend-java/build/test-results/llavaPortablePrefixIntegrationTest/TEST-*.xml "$rdir/" 2>/dev/null || true
    junit_json "$rdir" > "$rdir/junit.json"
    [ "$status" = "0" ] || die "q492 round $i exited $status; see $rdir/gradle.log (kill criterion: stop, record, no substitution)"
  done
  if [ "$SMOKE" = "1" ]; then
    analyze q492-verdict "$out" 1
  else
    local args; args="$(analyze q492-inputs "$out")"
    # shellcheck disable=SC2046
    abba $(echo "$args") > "$out/abba-prefill.json"
    analyze q492-verdict "$out" 0
  fi
}

# ---------------------------------------------------------------------------------------------
# Placeholders: two other PRs supply these questions' commands.
# ---------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------
# q481: pool sizing (#481, PR #526). JMH arm=default (computeThreads) vs arm=legacy (pre-#481
# count), both from one build at the PR head.
# ---------------------------------------------------------------------------------------------
q481() {
  setup; write_analyzer
  local out="$RAW/q481" arm_dir lib gliner reranker b
  mkdir -p "$out"; host_facts "$out/host.txt"; cp "$out/host.txt" "$RAW/host.txt"
  arm_dir="$(arm q481 "$Q481_REF")"
  printf 'code=%s\n' "$Q481_REF" > "$out/arms.txt"
  fetch "$EMBEDDINGGEMMA_URL" "$EMBEDDINGGEMMA_SHA256" "$FIX/embeddinggemma-300M-Q8_0.gguf"
  # The PR's own pinned, size- and SHA-checked fetcher.
  reranker="$(bash "$arm_dir/scripts/download-mxbai-reranker-fixture.sh" "$FIX/mxbai-rerank-xsmall-v1" | tail -1)"
  gliner="$FIX/gliner25-decide"
  python3 -I - "$arm_dir/experiments/gliner25-decide/snapshot.json" "$gliner" <<'PY'
import hashlib, json, pathlib, subprocess, sys
snap = json.load(open(sys.argv[1]))
root = pathlib.Path(sys.argv[2])
for f in snap["files"]:
    p = root / f["path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    def ok():
        return p.is_file() and hashlib.file_digest(p.open("rb"), "sha256").hexdigest() == f["sha256"]
    if ok():
        continue
    url = f"https://huggingface.co/fastino/GLiNER2.5-Decide/resolve/{snap['revision']}/{f['path']}"
    subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(p)], check=True)
    if not ok():
        p.unlink()
        raise SystemExit(f"sha256 mismatch for {f['path']}")
print("GLINER VERIFIED", snap["revision"])
PY
  log "q481: building the native library and the JMH jar in $arm_dir"
  # shellcheck disable=SC2086
  (cd "$arm_dir" && ./gradlew $GRADLE_FLAGS $NO_PTX :backend-native:cargoBuildRelease :models-bench:jmhJar) \
    > "$out/build.log" 2>&1 || die "q481 build failed; see $out/build.log"
  lib="$arm_dir/backend-native/build/rust-target/release/libjmodels_kernels.so"
  [ "$(uname -s)" = "Darwin" ] && lib="${lib%.so}.dylib"
  [ -f "$lib" ] || die "no native library in $arm_dir"
  local args="--enable-native-access=ALL-UNNAMED -Dmodels.native.kernels.library=$lib"
  args="$args -Dmodels.bench.embeddingModel=$FIX/embeddinggemma-300M-Q8_0.gguf"
  args="$args -Dmodels.bench.rerankerDirectory=$reranker -Dmodels.bench.glinerSnapshot=$gliner"
  echo "$args" > "$out/jvm-args.txt"
  local jar
  jar="$(ls "$arm_dir"/models-bench/build/libs/models-bench-*-jmh.jar)"
  [ -f "$jar" ] || die "no JMH jar in $arm_dir/models-bench/build/libs"
  for b in $Q481_BENCHMARKS; do
    if [ -f "$out/$b.json" ]; then log "q481: $b done, keeping it"; continue; fi
    wait_quiet "$out/$b.load.txt"
    log "q481: $b"
    # The JMH jar directly, not the Gradle jmh task: on 2026-12-01 the Gradle client hung after
    # BUILD SUCCESSFUL until the round timeout killed it (deviation 1 in README.md). The fork
    # JVM arguments are the models-bench jmh block's jvmArgs, then the fixture arguments.
    # shellcheck disable=SC2086
    with_timeout "$ROUND_TIMEOUT_Q481" "$JAVA_HOME/bin/java" -jar "$jar" "bench.pools.$b" \
      -jvmArgs "$Q481_FORK_JVM_ARGS" -jvmArgsAppend "$args" -rf json -rff "$out/$b.json.partial" \
      $Q481_JMH_OVERRIDES > "$out/$b.log" 2>&1 || die "q481 $b failed; see $out/$b.log"
    mv "$out/$b.json.partial" "$out/$b.json"
    # JMH reports a benchmark that throws as a <failure> and still exits 0; that is a failed run.
    if grep -q '<failure>' "$out/$b.log"; then
      mv "$out/$b.json" "$out/$b.failed.json"; die "q481 $b threw; see $out/$b.log"
    fi
    python3 -I -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])) else 1)' "$out/$b.json" \
      || { mv "$out/$b.json" "$out/$b.failed.json"; die "q481 $b produced no results; see $out/$b.log"; }
  done
  analyze q481 "$out" "$(echo $Q481_BENCHMARKS | tr ' ' ',')" "$SMOKE"
}
# ---------------------------------------------------------------------------------------------
# q398: KV-aware routing, local phase (#398, PR #533). The protocol, the runner and the decision
# rule are PR #533's own (kv-routing-local-v1); this function only provisions, runs it verbatim
# and copies its whole output directory, failures included, into raw/q398/.
# ---------------------------------------------------------------------------------------------
q398() {
  setup; write_analyzer
  local out="$RAW/q398" arm_dir stamp result status=0
  mkdir -p "$out"; host_facts "$out/host.txt"; cp "$out/host.txt" "$RAW/host.txt"
  if [ -f "$out/run/RUN.txt" ]; then
    log "q398: a run is already recorded in $out/run; a rerun is a new protocol revision, not a retry"
    return 0
  fi
  arm_dir="$(arm q398 "$Q398_REF")"
  printf 'code=%s\n' "$Q398_REF" > "$out/arms.txt"
  [ -x "$arm_dir/$Q398_DIR/run-local-phase.sh" ] || die "no runner at $Q398_REF"
  log "q398: fixture and native distribution in $arm_dir"
  # shellcheck disable=SC2086
  (cd "$arm_dir" && ./gradlew $GRADLE_FLAGS :backend-java:downloadQwen306BQ40Model \
    && ./gradlew $GRADLE_FLAGS $NO_PTX -PmodelsBenchNative=true :models-bench:installDist) \
    > "$out/build.log" 2>&1 || die "q398 build failed; see $out/build.log"
  [ -z "$(git -C "$arm_dir" status --porcelain --untracked-files=normal)" ] || die "build dirtied $arm_dir"
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  result="$WORK/kv-routing-local-v1-$stamp"
  # Both paths need the pinned traces. On 2026-12-01 only the smoke fetched them, so the full run
  # stopped at the runner's first line with no workload directory (deviation 2 in README.md).
  bash "$arm_dir/$Q398_DIR/fetch-workloads.sh" "$WORK/kv-routing-workloads" > "$out/fetch.log" 2>&1 \
    || die "q398 trace fetch failed; see $out/fetch.log"
  if [ "$SMOKE" = "1" ]; then
    # The runner's constants are frozen (5 blocks, 14 h cap) and it needs bash >= 4, so the smoke
    # runs one debug arm, as its README allows.
    mkdir -p "$result"
    (cd "$arm_dir" && models-bench/build/install/models-bench/bin/models-bench kv-routing-qualification \
      --workload mt-bench --workload-dir "$WORK/kv-routing-workloads" --policy kv-aware \
      --prefill-time-weight 1.0 --members "replica-a=$FIX/Qwen3-0.6B-Q4_0.gguf,replica-b=$FIX/Qwen3-0.6B-Q4_0.gguf" \
      --conversations 1 --max-tokens 4 --run-id smoke --output "$result/smoke") \
      > "$result/smoke.log" 2>&1 || status=$?
  else
    wait_quiet "$out/load.txt"
    log "q398: run-local-phase.sh (its own stop rules: first failed arm, or MAX_HOURS=14)"
    # Revision 2 (README.md, "q398 revision 2"): revision 1 ran on the JVM's default heap (a
    # quarter of RAM, 8 GB), and two replicas at 16384 context need about 7.5 GB of F32 KV on
    # the heap; its BFCL control arm stopped on OutOfMemoryError. The launcher sets no -Xmx, so
    # JAVA_OPTS sizes it. Nothing else changes: same code (Q398_REF), runner and constants.
    echo "JAVA_OPTS=$Q398_JAVA_OPTS" > "$out/jvm.txt"
    (cd "$arm_dir" && JAVA_OPTS="$Q398_JAVA_OPTS" "$Q398_DIR/run-local-phase.sh" \
      "$WORK/kv-routing-workloads" "$result") > "$out/runner.log" 2>&1 || status=$?
  fi
  echo "exit=$status" > "$out/runner-exit.txt"
  rm -rf "$out/run"
  [ -d "$result" ] || die "q398 runner exited $status without an output directory; see $out/runner.log"
  cp -R "$result" "$out/run"
  [ "$status" = "0" ] || die "q398 runner exited $status; its output is in $out/run (a stop is the result)"
  [ "$SMOKE" = "1" ] || jq -r '.verdict // .' "$out/run/verdict.json" | tee "$out/verdict.txt"
}

main() {
  [ $# -eq 1 ] || die "usage: run.sh setup|q492|q482|q490|q481|q398|all"
  case "$1" in
    setup) setup; host_facts "$RAW/host.txt" ;;
    q492) q492 ;;
    q482) q482 ;;
    q490) q490 ;;
    q481) q481 ;;
    q398) q398 ;;
    all) q482; q481; q490; q492; q398 ;;
    *) die "unknown question: $1" ;;
  esac
}

main "$@"
