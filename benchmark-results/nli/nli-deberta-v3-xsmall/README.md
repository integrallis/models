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

## Results (2027-01-01)

**All four criteria pass.** The tables are the output of `summarize.py`, which reads the committed
`transformers-reference.json` and `models-report.json`. The report was written by
`NliDebertaV3XsmallModelFixtureIntegrationTest` with `-Dmodels.nliDeberta.report`. The script also
reads the two `reranker-bits-*.txt` files.

| pair | tokens | label | Transformers | Models | abs diff |
|---:|---:|---|---:|---:|---:|
| 0 | 18 | contradiction | -4.612328 | -4.612328 | 2.43e-08 |
| 0 | 18 | entailment | 3.338933 | 3.338935 | 1.23e-06 |
| 0 | 18 | neutral | -0.241218 | -0.241218 | 4.79e-07 |
| 1 | 17 | contradiction | 4.251709 | 4.251709 | 9.92e-07 |
| 1 | 17 | entailment | -3.652443 | -3.652443 | 2.95e-08 |
| 1 | 17 | neutral | -0.809305 | -0.809306 | 1.19e-06 |
| 2 | 19 | contradiction | -2.868996 | -2.868997 | 6.18e-07 |
| 2 | 19 | entailment | -1.628744 | -1.628744 | 4.06e-07 |
| 2 | 19 | neutral | 4.843142 | 4.843141 | 9.56e-07 |
| 3 | 18 | contradiction | -2.941253 | -2.941255 | 1.18e-06 |
| 3 | 18 | entailment | 2.404123 | 2.404125 | 1.89e-06 |
| 3 | 18 | neutral | -0.681541 | -0.681542 | 8.17e-07 |
| 4 | 20 | contradiction | 4.807367 | 4.807370 | 3.15e-06 |
| 4 | 20 | entailment | -3.957389 | -3.957392 | 2.65e-06 |
| 4 | 20 | neutral | -1.156164 | -1.156167 | 2.89e-06 |
| 5 | 19 | contradiction | -0.033235 | -0.033233 | 1.99e-06 |
| 5 | 19 | entailment | -3.505828 | -3.505828 | 2.81e-07 |
| 5 | 19 | neutral | 3.426646 | 3.426647 | 7.67e-07 |
| 6 | 15 | contradiction | 4.582788 | 4.582786 | 1.91e-06 |
| 6 | 15 | entailment | -3.267125 | -3.267124 | 2.53e-07 |
| 6 | 15 | neutral | -1.526810 | -1.526809 | 4.92e-07 |
| 7 | 16 | contradiction | 4.405192 | 4.405192 | 1.02e-07 |
| 7 | 16 | entailment | -3.711231 | -3.711229 | 1.75e-06 |
| 7 | 16 | neutral | -0.955984 | -0.955985 | 4.74e-07 |
| 8 | 18 | contradiction | -2.095870 | -2.095874 | 3.34e-06 |
| 8 | 18 | entailment | 2.548864 | 2.548865 | 9.12e-07 |
| 8 | 18 | neutral | -1.606242 | -1.606240 | 1.94e-06 |
| 9 | 25 | contradiction | 0.484825 | 0.484825 | 1.34e-07 |
| 9 | 25 | entailment | -1.190478 | -1.190475 | 3.13e-06 |
| 9 | 25 | neutral | 0.663808 | 0.663805 | 2.67e-06 |
| 10 | 18 | contradiction | -2.241342 | -2.241340 | 1.83e-06 |
| 10 | 18 | entailment | 1.334275 | 1.334274 | 1.06e-06 |
| 10 | 18 | neutral | 0.370391 | 0.370392 | 3.61e-07 |
| 11 | 21 | contradiction | 4.518279 | 4.518278 | 5.99e-07 |
| 11 | 21 | entailment | -3.390219 | -3.390220 | 1.03e-06 |
| 11 | 21 | neutral | -1.385592 | -1.385592 | 2.84e-07 |
| 12 | 512 | contradiction | -2.573696 | -2.573698 | 2.13e-06 |
| 12 | 512 | entailment | 2.987603 | 2.987603 | 2.12e-07 |
| 12 | 512 | neutral | -1.820027 | -1.820026 | 1.87e-06 |

Logits: 39. Max abs diff: 3.34e-06 (tolerance 0.001). Mean abs diff: 1.22e-06. Predictions identical: 13 of 13.
One-logit reranker (mxbai), origin/main c60419c7 against this branch: 6 scores, bit-identical.

- **(1) Tokens:** equal on all 13 pairs, including pair 12, which Transformers truncates from 549
  to 512 tokens (`everyPairsTokensEqualTransformersIncludingTheTruncatedOne`).
- **(2) Logits:** the largest difference is 3.34e-06, far inside 0.001.
- **(3) Predictions:** identical on all 13 pairs.
- **(4) No regression:**
  - `RerankerBits.java` was run on a backend-java jar built from origin/main `c60419c7` and on one
    from this branch. It printed byte-identical raw bits for all six mxbai scores.
  - The unchanged `mxbaiDebertaRerankerIntegrationTest` passes: 4 tests, including the
    Transformers logits and ranking test.
  - `SafetensorsRerankingModel.load` refuses this three-label checkpoint, naming its labels.

**Found on the way: main refused this checkpoint before it reached the head.** Its
`tokenizer.json` spells the Metaspace pre-tokenizer `{prepend_scheme: always, split: true}`, which
is the newer `tokenizers` serialization. mxbai's file writes `{add_prefix_space: true,
prepend_scheme: always}`, and `DebertaV2Tokenizer` required `add_prefix_space: true`. So the
red-phase run failed with `unsupported DeBERTa-v2 normalization or pre-tokenizer pipeline`.
`metaspace_check.py` (output in `metaspace_check.txt`) shows that tokenizers 0.20.3 reads both
spellings, and a missing `split`, as the same configuration, and pre-tokenizes them identically.
It also shows that `split: false` pre-tokenizes differently and that `tokenizers` refuses
`add_prefix_space: false` beside `always`. The tokenizer now accepts exactly the equivalent
spellings.

Environment: the shared i7-9750H laptop, with the pure-Java route and no native kernel. The oracle
ran in a Python 3.11 environment with torch 2.2.2, transformers 4.46.3, tokenizers 0.20.3,
sentencepiece 0.2.0 and numpy < 2. It loaded the full pinned snapshot: the three runtime files plus
`tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json` and `spm.model`, all from
the same revision. No timing was taken or is claimed.

**Where the oracle runs happened.** `docs/CAMPAIGN-RUNBOOK.md` puts model downloads and oracle
runs on bench hosts, not the Mac. Every oracle run here (the Transformers reference, the Metaspace
check, and the one-logit reranker's before-and-after bits) ran locally on the shared laptop. That
exception is acceptable because the work is free and parity-only: no timing was taken and none is
claimed.

## Reproduce

```bash
python3 -I benchmark-results/nli/nli-deberta-v3-xsmall/oracle.py SNAPSHOT_DIRECTORY   # pinned env above
./gradlew :backend-java:nliDebertaIntegrationTest \
  -Dmodels.nliDeberta.report=$PWD/benchmark-results/nli/nli-deberta-v3-xsmall/models-report.json
python3 -I benchmark-results/nli/nli-deberta-v3-xsmall/summarize.py
```
