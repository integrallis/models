#!/usr/bin/env bash
# Retained heap of one parsed uint8 metadata array, before and after #592.
# Usage: run.sh <before-ref> <after-ref>   (e.g. run.sh 617b906f HEAD)
# Builds backend-java's main sources for both refs with javac (no Gradle), compiles the probe
# backend-java/src/test/.../gguf/GgufMetadataHeapProbe.java from <after-ref> against each, writes
# 16 MiB and 80 MiB fixtures, and parses each under -Xmx96m and -Xmx2g.
set -euo pipefail
before=${1:?before ref}
after=${2:?after ref}
repo=$(git rev-parse --show-toplevel)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cache="$HOME/.gradle/caches/modules-2/files-2.1"
vectors=$(find "$cache/com.integrallis/vectors-core/0.1.51" -name 'vectors-core-0.1.51.jar' | head -1)
jackson=$(find "$cache/com.fasterxml.jackson.core/jackson-core" -name 'jackson-core-2.22.4.jar' | head -1)
probe=com.integrallis.models.backend.purejava.gguf.GgufMetadataHeapProbe
probe_src=backend-java/src/test/java/com/integrallis/models/backend/purejava/gguf/GgufMetadataHeapProbe.java
mkdir -p "$work/probe-src"
git -C "$repo" show "$after:$probe_src" > "$work/probe-src/GgufMetadataHeapProbe.java"
for ref in "$before" "$after"; do
  mkdir -p "$work/$ref/src" "$work/$ref/classes" "$work/$ref/probe"
  git -C "$repo" archive "$ref" backend-java/src/main/java models-api/src/main/java \
    | tar -x -C "$work/$ref/src"
  find "$work/$ref/src" -name '*.java' > "$work/$ref/sources.txt"
  javac --release 25 --add-modules jdk.incubator.vector -nowarn -d "$work/$ref/classes" \
    -cp "$vectors:$jackson" @"$work/$ref/sources.txt" 2>&1 | grep -v '^Note:' || true
  javac -cp "$work/$ref/classes" -d "$work/$ref/probe" "$work/probe-src/GgufMetadataHeapProbe.java"
done
java -cp "$work/$after/classes:$work/$after/probe" "$probe" write "$work/blob16.gguf" 16777216
java -cp "$work/$after/classes:$work/$after/probe" "$probe" write "$work/blob80.gguf" 83886080
echo "host $(sysctl -n machdep.cpu.brand_string 2>/dev/null || lscpu | grep 'Model name')"
echo "os $(uname -sr)"
java -version 2>&1 | head -2
for ref in "$before" "$after"; do
  echo "ref $ref = $(git -C "$repo" rev-parse "$ref")"
  for heap in 96m 2g; do
    for blob in blob16 blob80; do
      echo "== ref=$ref Xmx=$heap file=$blob"
      java "-Xmx$heap" -cp "$work/$ref/classes:$work/$ref/probe" "$probe" parse "$work/$blob.gguf" 2>&1
    done
  done
done
