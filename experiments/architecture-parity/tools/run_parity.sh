#!/usr/bin/env bash
# One architecture through the frozen protocol (../README.md).
#   tools/run_parity.sh NAME MODEL.gguf ORACLE_BIN RESULTS_ROOT
set -euo pipefail
name=$1 model=$2 oracle=$3 root=$4
here=$(cd "$(dirname "$0")/.." && pwd)
repo=$(cd "$here/../.." && pwd)
bench=$repo/models-bench/build/install/models-bench/bin/models-bench
work=$root/$name; rm -rf "$work"; mkdir -p "$work/prompts"
"$bench" logit-prompts --prompt-file "$repo/models-bench/prompts/completion.txt" --iterations 1 \
  --output "$work/prompts-nonce" > /dev/null
cp "$(ls "$work"/prompts-nonce/*.txt | head -1)" "$work/prompts/0-completion.txt"
cp "$here/prompts/code.txt" "$work/prompts/1-code.txt"
for q in question question-de; do
  idx=$([ $q = question ] && echo 2 || echo 3)
  if uv run -q --with jinja2==3.1.4 python -I "$here/tools/render_chat.py" "$model" \
      "$here/prompts/$q.txt" "$work/prompts/$idx-$q.txt"; then :; else
    echo "no chat template: $q skipped" | tee -a "$work/notes.txt"; fi
done
"$oracle" "$model" "$work/prompts" "$work/llama.cpp" 32 10 4096 > "$work/oracle.log" 2>&1
"$bench" logit-dump --model "$model" --backend pure-java --reference "$work/llama.cpp" \
  --prompts "$work/prompts" --context 4096 --output "$work/models" > "$work/dump.log" 2>&1 || {
  echo "logit-dump failed: $(tail -3 "$work/dump.log")"; exit 2; }
tok=$(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); t=d['promptTokenization']; print(sum(x['equal'] for x in t), len(t))" "$work/models/dump.json")
echo "tokenization equal: $tok" | tee "$work/tokenization.txt"
"$bench" logit-compare --reference "$work/llama.cpp" --candidate "$work/models" \
  --min-top1 0.95 --max-mean-kl 0.02 --max-p99-kl 0.25 --json "$work/comparison.json" \
  > "$work/compare.log" 2>&1 && verdict=PASS || verdict=FAIL
read -r same total <<< "$tok"; [ "$same" = "$total" ] || verdict=FAIL
echo "$name $verdict"; tail -15 "$work/compare.log"
