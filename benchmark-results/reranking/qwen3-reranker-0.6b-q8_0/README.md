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

## Results

Written after the run, from the committed raw files; see below.
