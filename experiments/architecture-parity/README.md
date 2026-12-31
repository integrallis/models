# Architecture parity on published weights

**Protocol, frozen before any data is collected.** Release 0.5.24 is held until every architecture
below either passes this protocol or is refused at load with a stated reason (owner decision,
2026-11-30).

## Why

The loader dispatch (`PureJavaBackend.java:493-562`, `DecoderArchitecture.java:31-59`) accepts
sixteen architectures that no test in this repository runs on published weights, and three of
them (`deepseek2`, `gemma3n`, `qwen3next`) have recorded defects on published weights
(`docs/content/modules/ROOT/pages/model-support.adoc`, "Two architectures have defects ...").
A synthetic fixture holds the axis it was built on constant, so it cannot find a wrong rope
variant, a wrong norm placement or a wrong tokenizer pre-split. Only published weights compared
against an independent implementation can.

## Hypothesis

For each architecture, Models' next-token distribution on the published artifact matches
llama.cpp's on the same token prefixes, within the differences two correct implementations of
the same quantized arithmetic produce.

## Oracle

llama.cpp, built CPU-only (`GGML_METAL=OFF`, `GGML_BLAS=OFF`) at the revision recorded in
`oracle-build.txt`, driving `models-bench/oracle/llama-logits-oracle` (#477). It tokenizes each
prompt with `add_special` and `parse_special`, evaluates it, and decodes greedily, dumping the
logits of every step. `models-bench logit-dump --reference` then scores the same prefixes on
Models (one prefill, then one `forwardTransient` per token), and `logit-compare` reports top-1
agreement, KL and the exact-continuation rate.

GLiNER2 and the two embedding models are not next-token models; their oracles are listed with
their rows.

## Prompts

Four prompts per decoder, 32 greedy tokens each:

1. `models-bench/prompts/completion.txt` behind the `logit-prompts` nonce (trial 0).
2. The fixed code prefix in `prompts/code.txt`.
3. A one-turn question (`prompts/question.txt`) rendered with **the artifact's own chat template**
   from its GGUF `tokenizer.chat_template`, rendered by Jinja2 outside Models, so a template the
   model was not trained on cannot hide a defect, and a defect in Models' own renderer cannot hide
   in both arms. Base models without a template skip this prompt and say so.
4. The same question in German (`prompts/question-de.txt`), rendered the same way, to exercise
   non-ASCII tokenization.

## Decision rule

Per architecture, over every scored row of the four prompts, on `pure-java`:

| Gate | Pass |
| --- | --- |
| Prompt tokenization | identical to llama.cpp on 4/4 prompts |
| Top-1 agreement | >= 0.95 |
| Mean KL (oracle ‖ Models) | <= 0.02 |
| p99 KL | <= 0.25 |

`logit-compare --min-top1 0.95 --max-mean-kl 0.02 --max-p99-kl 0.25` applies the last three. For
scale, Qwen3 1.7B Q8_0, an architecture that passes its real-weight tests, read top-1 0.9813, mean
KL 2.148e-03 and p99 1.807e-02 on this instrument (`benchmark-results/2026-11-28-logit-parity-smoke`).
The reported defects (only newlines, corrupted text, repetition) read top-1 near zero.

**Kill criterion per architecture:** an architecture that fails and cannot be fixed to pass this
rule is refused at load with a message naming the defect, not shipped as recognized.

**Not moved after data:** these thresholds, the prompts and the artifacts are fixed by this
commit. A failure is recorded as a failure.

## What passes produces

For every passing architecture, a test that runs the published weights:

- a pinned entry in `backend-java/src/test/resources/model-fixtures.properties` (revision URL,
  byte size, SHA-256);
- an integration test that asserts the four prompts tokenize to the committed llama.cpp token ids,
  and that teacher-forced on llama.cpp's committed greedy continuation, Models' argmax matches on
  at least 95% of positions;
- the oracle's `sequences.txt`, `records.txt`, `oracle.json` and `oracle-build.txt` committed under
  `results/<architecture>/`, with the logits file's SHA-256 (the logits themselves are too large).

Artifacts above what a hosted runner can hold run under the `model-fixture` tag, as
`Gemma4LargeModelFixtureSlowTest` does, and the README says which.

### How the replay test is implemented

One data-driven test replays every results directory; adding an architecture means adding data
only, never a test class. It lives in `models-bench`, where it reuses `logit-dump`'s own code:
`LogitParityCli.promptTokens` (the `encode(String)` versus `encodeControl` choice) for the
tokenization check and `LogitParityCli.teacherForce` (one prefill, then one `forwardTransient` per
committed token) for the agreement check, so the test and the CLI cannot take different paths.

A `results/<architecture>/` directory is replayed when its own artifacts record a pass, by the two
conditions `tools/run_parity.sh` prints PASS on: `tokenization.txt` reads `tokenization equal: N N`
and `comparison.json` lists no failures. `README.txt` is the human record and is not parsed. A
directory whose artifacts record a failure, or that is incomplete or names no fixture, appears in
the run as a skipped test with the reason (`verdict FAIL: top-1 agreement ...`), never silently.
Beyond the oracle files listed above, a replayable directory holds:

- `prompts/`: the exact prompt files the oracle was given (`0-completion.txt`, `1-code.txt`,
  `2-question.txt`, `3-question-de.txt`; the chat-template renderings are machine-made and must be
  committed byte for byte), one per line of `sequences.txt`, in sequence order;
- `fixture.properties`: one Java properties key, `fixture=<key>`, naming the pinned entry in
  `backend-java/src/test/resources/model-fixtures.properties`. The unit test
  `ArchitectureParityResultsTest` (plain `test` task, so CI) fails when the key is unknown, when the
  fixture's `architecture` field differs from the directory name, or when the prompt count differs
  from the sequence count.

**Which tag.** Decided by the pinned fixture's byte size, not by a hand-written field: below
3,000,000,000 bytes (`ArchitectureParityResults.HOSTED_RUNNER_FIXTURE_BYTES`) the architecture runs
in `ArchitectureParityReplayIntegrationTest`, tagged `integration`
(`./gradlew :models-bench:architectureParityTest`); at or above it, in
`ArchitectureParityReplayModelFixtureTest`, tagged `model-fixture`
(`./gradlew :models-bench:architectureParityModelFixtureTest`). Each class reports the other's
architectures as skipped with the reason. Both download and verify (size, SHA-256) the fixture on
first use. By the sizes in the table below: `mistral3`, `gemma`, `gemma2`,
`hunyuan-dense`, `phi3` and `lfm2` are integration; the larger decoders are `model-fixture`. The
non-decoder rows (`gemma-embedding`, GLiNER2) have their own oracles and are not replayed here.

## Artifacts

Smallest published file in a quantization Models executes, from the publisher or an established
converter, pinned to the revision below. Sizes are from the Hugging Face API on 2026-11-30. Every artifact's `general.architecture` was
read from its own header (a range request) before this table was frozen.

| Architecture | Artifact | Revision | Size |
| --- | --- | --- | --- |
| `gemma` | `bartowski/gemma-1.1-2b-it-GGUF` `gemma-1.1-2b-it-Q4_0.gguf` | `162c31b2e5af` | 1.55 GB |
| `gemma2` | `bartowski/gemma-2-2b-it-GGUF` `gemma-2-2b-it-Q4_K_M.gguf` | `855f67caed13` | 1.71 GB |
| `gemma-embedding` | `ggml-org/embeddinggemma-300M-GGUF` `embeddinggemma-300M-Q8_0.gguf` | `0f741b5a6585` | 0.33 GB |
| `hunyuan-dense` | `bartowski/tencent_Hunyuan-0.5B-Instruct-GGUF` `tencent_Hunyuan-0.5B-Instruct-Q4_0.gguf` | `13f644b4c489` | 0.34 GB |
| `phi3` | `microsoft/Phi-3-mini-4k-instruct-gguf` `Phi-3-mini-4k-instruct-q4.gguf` | `a64113399c2f` | 2.2 GB |
| `mistral3` | `mistralai/Ministral-3-3B-Instruct-2512-GGUF` `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf` | `eb599d408350` | 2.15 GB |
| `mellum` | `JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF` `Mellum2.1-12B-A2.5B-Instruct-Q4_K_M.gguf` (the publisher's GGUF; the Mellum 2 collection publishes Safetensors only) | `a7b59537ac5f` | 8.07 GB |
| `qwen3moe` | `ggml-org/Qwen3-30B-A3B-GGUF` `Qwen3-30B-A3B-Q4_K_M.gguf` | `5e715e4820c9` | 18.56 GB |
| `qwen35moe` | `bartowski/Qwen_Qwen3.5-35B-A3B-GGUF` `Qwen_Qwen3.5-35B-A3B-Q4_0.gguf` | `3d2a22d4eb63` | 20.84 GB |
| `qwen3next` | `unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF` `Qwen3-Next-80B-A3B-Instruct-Q4_0.gguf` | `6688872b7a4e` | 45.31 GB |
| `lfm2` | `LiquidAI/LFM2-1.2B-GGUF` `LFM2-1.2B-Q4_0.gguf` | `5399e76c648f` | 0.70 GB |
| `lfm2moe` | `LiquidAI/LFM2.5-8B-A1B-GGUF` `LFM2.5-8B-A1B-Q4_0.gguf` | `49c148317070` | 4.84 GB |
| `gpt-oss` (GGUF) | `ggml-org/gpt-oss-20b-GGUF` `gpt-oss-20b-MXFP4.gguf` | `41e8a94d15d6` | 12.11 GB |
| `deepseek2` | `second-state/DeepSeek-V2-Lite-Chat-GGUF` `DeepSeek-V2-Lite-Chat-Q4_0.gguf` | `fbba16c9ee1b` | 8.91 GB |
| `gemma3n` | `ggml-org/gemma-3n-E2B-it-GGUF` `gemma-3n-E2B-it-Q8_0.gguf` | `989cffaba239` | 4.79 GB |
| `muse-glimmer` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (the publisher's GGUF; added 2026-12-30 under the unchanged protocol, size from the Hugging Face API that day) | `916bf4e6737f` | 15.69 GB |
| GLiNER2 | `fastino/gliner2-base-v1` `model.safetensors` | `f9634218e535` | 0.83 GB |

Mellum 2 itself (owner decision, 2026-11-30, before any `mellum` data): `JetBrains/Mellum2-12B-A2.5B-Instruct`
Safetensors from the [Mellum 2 collection](https://huggingface.co/collections/JetBrains/mellum-2) are
converted with `convert_hf_to_gguf.py` at the oracle revision and quantized to Q4_K_M with that
revision's `llama-quantize`; the converted file runs the same protocol once. The Mellum2.1 file
above is the CI fixture, because a file we produced is not a published artifact.

Oracles for the non-decoder rows:

- `gemma-embedding`: llama.cpp `llama-embedding` at the same revision, mean-pooled and normalized
  as the GGUF declares; pass is cosine >= 0.999 on every one of the four prompts.
- GLiNER2: the publisher's reference implementation (`gliner2` on PyPI, pinned version recorded),
  on CPU in float32; pass is identical predicted spans and labels on a fixed set of ten sentences,
  and every score within 1e-3.

## Host

This runs on the development laptop (i7-9750H, 32 GB, AVX2) because it measures agreement, never
time. `qwen3next` at 45 GB exceeds this machine's memory; both engines memory-map the file, so it
is attempted here first, and moves to a rented host only with the owner's approval of the spend.
