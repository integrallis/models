#!/usr/bin/env bash
# Fetches the pinned, externally authored request traces of the KV-routing qualification (#398)
# into DIR and verifies every file against the SHA-256 frozen in workloads.json (and duplicated in
# KvRoutingWorkload.PINNED, which the runner checks again before it measures anything).
#
# Usage: fetch-workloads.sh DIR
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 DIR" >&2
  exit 2
fi
target=$1
here=$(cd "$(dirname "$0")" && pwd)
manifest="$here/workloads.json"

command -v jq >/dev/null || { echo "jq is required" >&2; exit 2; }
if command -v sha256sum >/dev/null; then
  sha() { sha256sum "$1" | cut -d' ' -f1; }
else
  sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
fi

jq -r '.files[] | [.path, .url, .sha256] | @tsv' "$manifest" |
  while IFS=$'\t' read -r relative url expected; do
    file="$target/$relative"
    mkdir -p "$(dirname "$file")"
    if [[ ! -f "$file" ]]; then
      curl -sfL --retry 3 "$url" -o "$file.part"
      mv "$file.part" "$file"
    fi
    actual=$(sha "$file")
    if [[ "$actual" != "$expected" ]]; then
      echo "MISMATCH $relative: $actual, pinned $expected" >&2
      exit 1
    fi
    echo "ok $relative"
  done
