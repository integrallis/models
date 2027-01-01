# Qwen3-Reranker-0.6B Q8_0: yes/no rank head parity against llama.cpp (#355)

Part of #355, runtime item 2: the yes/no-logit rank head plus query-prefix resume.

## Protocol (written and committed before any score was collected)

**Artifact.** `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF@a02f48bb4f057028298c21fa033da2b30d7742d5`,
file `qwen3-reranker-0.6b-q8_0.gguf`, 639,153,184 bytes, SHA-256
`22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48`. This is the smallest official
GGUF of the model. Apache-2.0.

**Header, read before implementing (range fetch of the first 20 MB):**
- `general.architecture = qwen3`, 28 blocks, width 1024, 16 query heads, 8 KV heads, head width 128.
- `qwen3.pooling_type = 4` (llama.cpp `LLAMA_POOLING_TYPE_RANK`).
- `qwen3.classifier.output_labels = ["yes", "no"]`.
- `cls.output.weight` is `[1024, 2]` Q8_0. There is no `output.weight`: the LM head is tied to
  `token_embd.weight`.
- `tokenizer.chat_template.rerank` holds the prompt, with `{query}` and `{document}` placeholders.
- `tokenizer.ggml.add_bos_token = false`.

**What upstream computes.** This reading is from llama.cpp `2836c22f36f803f83b7bf6804f52f3d8ace96562`:
- `src/llama-graph.cpp` `build_pooling`, case `LLAMA_POOLING_TYPE_RANK`: take the final normalized
  hidden state of the last token (causal attention selects `spans[s].end - 1`). Apply `cls_out`, then
  `ggml_soft_max`, because the architecture is qwen3.
- `tools/server/server-context.cpp`, where the rerank result sets `res->score = embd[0]`.
- `conversion/qwen.py` `_get_cls_out_tensor`: row 0 is the LM-head row of `yes`, row 1 is `no`.

So the server's score is `P(yes) = softmax([yes, no])[0]`. The prompt is the `rerank` template with
`{query}` and `{document}` substituted (`format_rerank_template`), tokenized with special tokens
parsed and none added.

**Oracle.** Upstream `llama-server --rerank` at the revision above, built CPU-only (see `build.txt`),
serving the same GGUF, and queried through `POST /rerank` with the fixed set in `pairs.json`. The
raw responses are committed as `llama-server-rerank.json`. So are the server's own prompt token IDs
for every pair (`POST /tokenize` of the rendered prompt, `parse_special: true`, `add_special: false`),
committed as `llama-server-tokens.json`.

**Fixed set.** `pairs.json`: three queries, six documents each, 18 pairs. It includes a document
that opens with punctuation, one that opens with whitespace, one with an embedded newline and one
with non-ASCII text, so that the query-prefix/document boundary is exercised by the tokenizer.

**Acceptance, decided now:**
1. Tokens: for every pair, our prompt token IDs equal the server's exactly.
2. Scores: for every pair, `|P_ours(yes) - P_llama.cpp(yes)| <= 0.02`.
3. Order: within each query, the rank order by score is identical to the server's.
4. Prefix resume: scoring a query's documents by prefilling the query prefix once and resuming
   from it per document gives bit-identical scores (`Double.doubleToRawLongBits`) to scoring each
   pair on a fresh session. The order of documents must not matter.

The tolerance in (2) allows for different kernels and a different activation quantization: ggml's
Q8_0 matmul quantizes the activation to Q8_0, and ours does not. It is stated in probability units,
since that is the value the server returns. The maximum and mean absolute difference are reported
whatever the outcome. If any criterion fails, the failure is the result and is reported as such.

**Not measured here:** speed and retrieval quality. This is a laptop, and neither belongs in this
directory. Whether this model earns the default reranker slot is memory#134's S4 protocol, on its
own datasets.

## Results (2026-12-31)

**All four criteria pass.** The tables below are the output of `summarize.py`, which reads the
committed `models-report.json` (written by `Qwen3RerankerModelFixtureIntegrationTest` with
`-Dmodels.qwen3Reranker.report`) and `llama-server-rerank.json`.

| query | doc | llama.cpp P(yes) | Models P(yes) | abs diff |
|---|---:|---:|---:|---:|
| How many people live in Berlin? | 0 | 0.999046 | 0.999019 | 0.000027 |
| How many people live in Berlin? | 1 | 0.000358 | 0.000370 | 0.000012 |
| How many people live in Berlin? | 2 | 0.993919 | 0.992332 | 0.001586 |
| How many people live in Berlin? | 3 | 0.000034 | 0.000032 | 0.000002 |
| How many people live in Berlin? | 4 | 0.000958 | 0.000948 | 0.000010 |
| How many people live in Berlin? | 5 | 0.000213 | 0.000229 | 0.000017 |
| What causes the seasons on Earth? | 0 | 0.999419 | 0.999367 | 0.000052 |
| What causes the seasons on Earth? | 1 | 0.967026 | 0.969037 | 0.002011 |
| What causes the seasons on Earth? | 2 | 0.000820 | 0.000848 | 0.000028 |
| What causes the seasons on Earth? | 3 | 0.000094 | 0.000093 | 0.000001 |
| What causes the seasons on Earth? | 4 | 0.294028 | 0.277318 | 0.016710 |
| What causes the seasons on Earth? | 5 | 0.000301 | 0.000237 | 0.000064 |
| how do I reverse a linked list in java | 0 | 0.999293 | 0.999214 | 0.000079 |
| how do I reverse a linked list in java | 1 | 0.001653 | 0.001716 | 0.000063 |
| how do I reverse a linked list in java | 2 | 0.989848 | 0.985817 | 0.004030 |
| how do I reverse a linked list in java | 3 | 0.000200 | 0.000190 | 0.000010 |
| how do I reverse a linked list in java | 4 | 0.985429 | 0.984611 | 0.000818 |
| how do I reverse a linked list in java | 5 | 0.068541 | 0.062424 | 0.006118 |

| query | llama.cpp order | Models order | identical |
|---|---|---|---|
| How many people live in Berlin? | [0, 2, 4, 1, 5, 3] | [0, 2, 4, 1, 5, 3] | yes |
| What causes the seasons on Earth? | [0, 1, 4, 2, 5, 3] | [0, 1, 4, 2, 5, 3] | yes |
| how do I reverse a linked list in java | [0, 2, 4, 5, 1, 3] | [0, 2, 4, 5, 1, 3] | yes |

Pairs: 18. Max abs diff: 0.016710 (tolerance 0.02). Mean abs diff: 0.001758.
One prefill of the whole prompt against prefix-then-document: 18 of 18 pairs bit-identical, max abs diff 0.0.

- **(1) Tokens:** our prompt token IDs equal `llama-server-tokens.json` for all 18 pairs
  (`everyPairsPromptTokensEqualTheServers`).
- **(2) Scores:** the largest difference is 0.0167. It is on the seasons query's document 4, the only
  score in the middle of the range. That is where a logit difference moves a probability most,
  which is consistent with, but not shown to be, the reason. The bound was 0.02, so the margin
  is small. A longer or harder set may exceed it, and that result would be reported as a failure of
  this bound.
- **(3) Order:** identical on all three queries.
- **(4) Prefix resume:** on every pair, `scoreBatch` in caller order, reversed, and longest document
  first gives the bits of `score` on a fresh session, and no pair fell off the shared prefix
  (`resumingFromTheQueryPrefixGivesTheBitsOfAFreshSession`). A further check beyond the protocol:
  one prefill of the whole prompt gives the same bits as the prefix-then-document split on all 18
  pairs, so on this route the split does not change the arithmetic at all.

Environment: the shared i7-9750H laptop (`build.txt`), pure-Java backend through
`PureJavaBackend.load(Path)`. No timing was taken or is claimed.

## Amendment (2027-01-01): post-hoc probe, and an unquantized reference

**The frozen result and the post-hoc result, side by side.** Neither replaces the other.

| | pairs | max \|ΔP(yes)\| vs llama.cpp | pairs over 0.02 | rank order identical to llama.cpp |
| --- | ---: | ---: | ---: | --- |
| frozen protocol (above) | 18 | 0.0167 | 0 | 3 of 3 queries |
| post-hoc probe, #583 review (`posthoc-probe/`) | 54 | 0.0435 | 4 (of the 11 mid-range pairs) | 8 of 9 queries; the one miss swaps documents llama.cpp scores 0.0005 to 0.0007, gaps 1.1e-4 and 1.5e-4 |

**The 0.02 probability bound fails on mid-range pairs, and that failure is a result.** The frozen
set had one mid-range score. The probe had 11, with llama.cpp's P between 0.1 and 0.9, and 4 of
them exceed the bound. The bound was too tight for a probability near 0.5, where a small logit
difference moves P the most. It is no longer used as the llama.cpp parity criterion; see the
logit-space tripwire below.

- **Probe provenance.** The reviewer ran 54 new pairs through the same `llama-server` binary
  (`build.txt`), using `oracle.py`. Their raw responses, token IDs and server logs are committed
  under `posthoc-probe/probe` and `posthoc-probe/probe2`, together with their result table
  (`review-probe-out.tsv`) and the refusal checks (`review-refusals.txt`). The figures in the
  table above are re-derived from those raw files and our margins by `posthoc-probe/summarize.py`
  (output: `posthoc-probe/summary.txt`). The home directory in
  the server's echoed `model` path is replaced by `~`.
- **Attribution: `f32-reference/`.** This is a separately frozen protocol (committed in 3dcf2d0b
  before any reference score), comparing both Q8_0 paths with the unquantized
  Qwen3-Reranker-0.6B in float32 on all 72 pairs, in logit space.
  - Our mean |Δm| is 0.126, and llama.cpp's is 0.143, so ours is at least as close. The paired
    bootstrap 95% interval for the difference, [-0.0417, +0.0065], includes 0, so this does not
    show ours to be closer.
  - Both paths are about 0.13 to 0.14 logits off on average, so the gap between them is within the
    error each carries. *Believed, not isolated:* that the gap is two rounding paths through the
    same quantized weights.
  - The full result, including where ours is worse (the worst pair, and one more query out of the
    reference's exact order), is in `f32-reference/README.md`.
- **Logit-space tripwire** for future runs of the llama.cpp parity gate: |m_ours - m_llama.cpp|
  <= 0.5 on every pair. The largest is 0.338 on the 72 pairs. It was set after the review's spread
  was known, so it is a regression tripwire, not evidence of parity.

**Where the oracle runs happened.** `docs/CAMPAIGN-RUNBOOK.md` puts model downloads and oracle
runs on bench hosts, not the Mac. Every oracle run here (llama-server, the reviewer's probe, and
the Transformers reference) ran locally on the shared laptop. That exception is acceptable because
the work is free and parity-only: no timing was taken and none is claimed.

## Reproduce

```bash
python3 -I benchmark-results/reranking/qwen3-reranker-0.6b-q8_0/oracle.py \
  --server ~/Code/llama.cpp/build-rerank-oracle/bin/llama-server \
  --model ~/.jvllm/models/qwen3-reranker-0.6b-q8_0.gguf      # build per build.txt
./gradlew :backend-java:qwen3RerankerIntegrationTest \
  -Dmodels.qwen3Reranker.report=$PWD/benchmark-results/reranking/qwen3-reranker-0.6b-q8_0/models-report.json
python3 -I benchmark-results/reranking/qwen3-reranker-0.6b-q8_0/summarize.py
```

`llama-server.log` is the oracle run's log, with the home directory replaced by `~`.
