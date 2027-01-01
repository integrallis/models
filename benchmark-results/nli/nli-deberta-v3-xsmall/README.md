# cross-encoder/nli-deberta-v3-xsmall: N-label DeBERTa head parity against Transformers (#355)

This is #355 runtime item 1: an N-label head for the DeBERTa-v2 sequence classifier, which NLI
and FactCG models need. Before this change, `DebertaV2Weights` read one logit.

## Protocol (written and committed before any score was collected)

**Artifact.** `cross-encoder/nli-deberta-v3-xsmall@a150876415327c80daeff35ca6f68f5ed8cf5c24`,
Apache-2.0. It is the smallest NLI checkpoint on this graph, and it has the same DeBERTa-v3-xsmall
shape as the qualified `mxbai-rerank-xsmall-v1` (12 layers, 384 wide, 6 heads, 256 position
buckets). Its `id2label` is `{0: contradiction, 1: entailment, 2: neutral}`. The runtime bundle:

| file | bytes | SHA-256 |
| --- | ---: | --- |
| `config.json` | 1,053 | `8d9f07bf7ba54a6fc3b1962483056f94c39dcf188db4cf61843e1c88f94b2342` |
| `tokenizer.json` | 8,656,624 | `5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964` |
| `model.safetensors` | 283,353,172 | `4e4fc4977f8d29d2a164255c8f69b9d6c158deeb309bb5e70445b94666ccd9e9` |

**Header, read before implementing.** The file holds 203 tensors: 202 are F32, and
`deberta.embeddings.position_ids` is I64 `[1, 512]`, which the graph does not read.
`classifier.weight` is `[3, 384]`, `classifier.bias` is `[3]`, and `pooler.dense` is `[384, 384]`.

**Oracle.** Hugging Face Transformers 4.46.3 with PyTorch 2.2.2 (CPU, float32, `eval()`, no grad),
`AutoModelForSequenceClassification` and `AutoTokenizer` loaded from the same local files. The
tokenizer call is `tokenizer(premise, hypothesis, truncation=True, max_length=512)`. `oracle.py`
writes `transformers-reference.json`, which holds the token IDs and all three logits for every
pair, plus the library versions.

**Fixed set.** `pairs.json` holds 13 premise/hypothesis pairs across all three labels. One opens
with punctuation, one with whitespace and contains a newline, one is German, and the last is longer
than 512 tokens on purpose, so that truncation is compared too.

**Acceptance, decided now:**
1. Tokens: for every pair, our token IDs equal Transformers' exactly, the truncated pair included.
2. Logits: for every pair and every label, `|logit_ours - logit_transformers| <= 0.001`. This is
   the same gate the qualified mxbai reranker uses on this graph.
3. Prediction: for every pair, the argmax label is identical.
4. No regression: the existing one-logit reranker path returns the same bits as before the change
   (`DebertaV2WeightsIntegrationTest` and the mxbai reference test, unchanged). An N-label
   checkpoint is refused by `SafetensorsRerankingModel.load` rather than scored on logit 0.

The maximum and mean absolute logit difference are reported whatever the outcome. If a criterion
fails, that failure is the result.

**Not measured:** speed and task accuracy. Whether an NLI model earns the admission-gate role is
memory's protocol, on its own data.

## Results

Written after the run, from the committed raw files.
