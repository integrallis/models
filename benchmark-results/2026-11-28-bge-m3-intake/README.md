# bge-m3 intake: pure-Java BERT path against llama.cpp and the reference weights (#483)

Measured here, 2026-11-28, on an Intel i7-9750H (x86_64, AVX2, no AVX-512), macOS 26.6.2,
OpenJDK 25.0.3. This is a correctness record, not a catalog qualification (that lives in
ModelJars). The `embedMillis` fields in the Java reports are laptop smoke timings and support
no performance claim.

## Artifact

| | |
| --- | --- |
| repository | `gpustack/bge-m3-GGUF`, revision `2d48f1737679ad900d5c26c5aad5410e9c70fdca` |
| file | `bge-m3-Q8_0.gguf`, 634,553,760 bytes |
| sha256 | `950f4a8e5e19477a6d3c26d2f162233c20002c601f75e4b002e3239997821167` (equals the HF `X-Linked-ETag`) |
| license | MIT: README front matter at that revision and `general.license = mit` in the header |
| local path | `~/.jvllm/models/bge-m3/bge-m3-Q8_0.gguf` (fixture `bge_m3_q8_0`) |
| upstream weights | `BAAI/bge-m3`, revision `5617a9f61b028005a4858fdac845db406aefb181`, MIT |

The issue's header dump reproduces on every field, read through `GgufParser`
(`BgeM3EmbeddingModelFixtureIntegrationTest.declaresTheXlmRobertaContractTheIssueRecorded`):
389 tensors, 566,703,104 parameters, `position_embd.weight [1024, 8192] F32`,
`token_types.weight [1024] F32` (one-dimensional), all projections Q8_0, `token_embd` Q8_0.

## Results

| check | probes | result |
| --- | --- | --- |
| vectors vs llama.cpp, committed 8-probe gate | 8 | min cosine **0.9997582**, mean 0.9998212, max component delta 0.002737, max ‖v‖−1 4.23e-09: REPRODUCED (floor 0.999) |
| vectors vs llama.cpp, WMT24++ multilingual | 44 | min cosine **0.9995322**, mean 0.9998082, max component delta 0.003666, max ‖v‖−1 4.59e-09: REPRODUCED |
| token ids vs llama.cpp | 8 + 44 | 8/8 and 44/44 identical (100 and 2,326 tokens) |
| token ids vs `BAAI/bge-m3` `tokenizer.json` (HF `tokenizers` 0.22.1) | 8 + 44 | 8/8 and 44/44 identical |
| GGUF tables vs `BAAI/bge-m3` `pytorch_model.bin` | — | position row i bit-identical to HF row i+2 (rows 0,1,98,8191); token-type row bit-identical; token rows 0,2,5,35378,250000,250001 cosine ≥ 0.999958 (Q8_0); vocabulary: 1 of 250,002 entries differs (below) |

The lowest WMT24++ probe (0.9995322) is the Japanese social-domain sentence; its tokens are
identical on both sides, so the residual is arithmetic, not tokenization. Not decomposed further.
For scale (read from committed reports, oracle `a5822222`): granite-embedding-107m-multilingual
Q8_0 scored min 0.99990 and all-MiniLM-L6-v2 Q8_0 min 0.99944 on the 8-probe gate.

## What the qualification items came to

- **Load defect, fixed.** `BertWeights` required `token_types.weight` to be two-dimensional;
  this file stores the single row as `[1024]`, so the model could not be loaded at all.
  llama.cpp creates the tensor as `{n_embd, n_token_types}` (`src/models/bert.cpp:30` at
  `918fe468`) and accepts it. Now read as one row; `BertWeightsTokenTypesTest` fails without it.
- **token_type_count = 1.** The file does carry a type table (one row, bit-identical to HF
  `token_type_embeddings` row 0); it is added to every position, as llama.cpp does
  (`src/models/bert.cpp:91-92`, row 0 always).
- **Position offset.** `conversion/bert.py:105-112,545-549` (llama.cpp `918fe468`) sets
  `_position_offset = 1 + pad_token_id` and drops those rows; HF `config.json` has
  `pad_token_id = 1`, `max_position_embeddings = 8194`, and the GGUF table has 8192 rows =
  `context_length`. `hf-weights-check.txt` shows GGUF row i equals HF row i+2 bit for bit, so
  positions counted from zero (llama.cpp `inp_pos`, `BertForwardPass` `position`) are HF's
  2, 3, .... Inputs containing the pad id itself (HF assigns it `padding_idx`) are not covered.
- **Unigram vocabulary.** 250,002 entries; `add_space_prefix` and `remove_extra_whitespaces`
  are both true and read by `GgufTokenizer` into `UnigramTokenizer`; ids match both oracles on
  52 probes in ten languages. Whole-vocabulary comparison with
  `tokenizer.json`: the only difference is id 250001, which the converter wrote as the
  placeholder `[PAD250000]` (type 5, unused, score −10000) where HF has `<mask>`. The header's
  `mask_token_id = 250001` therefore points at a placeholder. Its embedding row is HF's
  `<mask>` row (cosine 0.999958). Ordinary text never produces it; noted, not changed.
- **CLS pooling, normalization.** `bert.pooling_type = 2`; BAAI's sentence-transformers config
  is `pooling_mode_cls_token: true` followed by `Normalize` (`hf-bge-m3/`). The Java default
  route (`GgufEmbeddingBackend.builder(backend).build()`) pools from metadata and normalizes.

Whole-network PyTorch reference: added 2026-11-30, see the next section.

## Whole-network reference against the original PyTorch model (2026-11-30)

Measured here, 2026-11-30, same host (i7-9750H, macOS 26.6.2, OpenJDK 25.0.3), from
`origin/main` at `61e3752f`. The laptop was shared with other jobs during the run; no timing
in these reports means anything.

**Protocol.** `pytorch_reference.py` loads `BAAI/bge-m3` at revision
`5617a9f61b028005a4858fdac845db406aefb181` (`pytorch_model.bin`, 2,271,145,830 bytes, sha256
`b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38`, equal to the HF
`X-Linked-ETag`; `tokenizer.json` sha256 `21106b6d…dd08` as above) on CPU in float32 and embeds
each probe alone (batch size 1, so no padding) two ways: `SentenceTransformer` as BAAI configures
it (Transformer, CLS pooling, Normalize) and plain `transformers` `AutoModel`
`last_hidden_state[:, 0]` plus L2. It refuses to write unless the two agree to 1e-5; they agreed
to max |delta| 2.98e-08 (8 probes) and 4.47e-08 (44 probes). The sentence-transformers vectors
are written in the embedding-equivalence gate format and this runtime is run through the existing
gate (`models-bench embedding-equivalence --probes --reference`), the same route as the
llama.cpp comparison above (`GgufEmbeddingBackend.builder(backend).build()`, pooling from metadata,
normalized). `compare_pytorch.py` then tabulates per probe: cosine and max |component delta| of
Models vs PyTorch, of llama.cpp (the committed `918fe468` vectors) vs PyTorch, and token-id
equality with the PyTorch tokenizer. The reference's `artifactSha256` field carries the GGUF
digest only because the gate refuses a reference naming other bytes; the vectors come from the
float32 checkpoint.

Two GGUF artifacts from `gpustack/bge-m3-GGUF@2d48f173`: the Q8_0 file above, and
`bge-m3-FP16.gguf` (1,157,671,200 bytes, sha256
`daec91ffb5dd0c27411bd71f29932917c49cf529a641d0168496c3a501e3062c`, equal to the HF
`X-Linked-ETag`; `general.file_type = 1`, 145 F16 and 244 F32 tensors). The FP16 run separates the
network from quantization: `f16_exactness.py` shows every one of the checkpoint's 567,754,752
float values survives a float32 -> float16 -> float32 round trip (`f16-exactness.txt`), so the
FP16 file carries BAAI's weights without loss and any difference left is arithmetic.

**Environment** (isolated `uv venv`, recorded in each reference's `oracleEnvironment`): CPython
3.12.13, torch 2.2.2 (the last x86_64-macOS wheel; this is why 3.12 and not the host's 3.14),
transformers 4.46.3, sentence-transformers 3.3.1, tokenizers 0.20.3, numpy 1.26.4,
huggingface_hub 0.26.5, safetensors 0.4.5; torch used 6 threads.

#483 sets no pass bound for the PyTorch comparison, so none is applied here. The gate prints its
own verdict against its 0.999 floor, which was set for same-bytes oracles (llama.cpp on the same
GGUF); against a float32 reference a Q8_0 file carries quantization error as well, and the
44-probe Q8_0 gate run reports `NOT REPRODUCED` (exit 1) for that reason. It is recorded as
measured, not as a defect claim either way.

| artifact | probes | Models vs PyTorch: min / mean cosine, max abs delta | llama.cpp vs PyTorch: min / mean cosine, max abs delta | token ids vs PyTorch tokenizer |
| --- | --- | --- | --- | --- |
| Q8_0 | 8 standard | 0.999367226 / 0.999510781, 4.215e-03 | 0.999353397 / 0.999496676, 4.304e-03 | 8/8 identical |
| Q8_0 | 44 WMT24++ | 0.998698512 / 0.999343751, 5.854e-03 | 0.999017329 / 0.999352494, 5.386e-03 | 44/44 identical |
| FP16 | 8 standard | 1.000000000 / 1.000000000, 2.780e-07 | not run | 8/8 identical |
| FP16 | 44 WMT24++ | not completed (see below) | not run | 44/44 identical (PyTorch side, cmp with the Q8_0 run's dump) |

Per-probe rows are in `pytorch-compare-*.txt`. What the numbers show:

- **The network matches PyTorch.** With lossless weights (FP16) this runtime reproduces the
  float32 PyTorch embeddings to at most 2.78e-07 per component on the 8 standard probes, the
  size of float32 accumulation-order differences.
- **Q8_0 distance from PyTorch is quantization, and llama.cpp sits at the same distance.** Mean
  cosine to PyTorch is 0.99951 (Models) vs 0.99950 (llama.cpp) on 8 probes and 0.99934 vs 0.99935
  on 44. Models and llama.cpp agree with each other (min 0.99953) more closely than either
  agrees with PyTorch.
- The lowest Q8_0 probe is again the Japanese social-domain sentence (#34): 0.998699 for Models,
  0.999017 for llama.cpp. It is also the lowest Models-vs-llama.cpp probe above; tokens are
  identical. Not decomposed further.
- The FP16 44-probe gate run was started (reference `reference-pytorch-wmt24pp-fp16.json` is
  committed) but had not finished after an hour on the shared laptop (the F16 matmul path,
  `TensorOps.multiplyF16Batch`, under heavy load from other jobs), so the FP16 network check
  covers the 8 standard probes only.
- Not covered: BGE-M3's sparse (`sparse_linear.pt`) and multi-vector ColBERT
  (`colbert_linear.pt`) heads. They are separate files in BAAI's repository, are not in either
  GGUF, and #483 does not ask for them; only the dense CLS embedding is compared. Inputs longer
  than the probes here (longest: 174 tokens) are not covered; the context is 8192.

## Probe sets

- `models-bench/src/main/resources/embedding-equivalence/probes.txt` (sha256 `a25952a4…`), the
  committed 8 probes; reference committed as `reference-bge-m3-q8_0.json`.
- `probes.txt` (sha256 `3d18e968cebc72d67dd00cd683314852e0592471bc6187e4ac102c11dc5bd554`),
  44 segments of `google/wmt24pp` (Apache-2.0) at revision
  `fd7405c06494bc66a57b25f55d217a72f96e60dc`, chosen by `select_probes.py` (rule in its
  docstring): 8 English sources plus 4 targets each for de_DE, fr_FR, es_MX, ru_RU, ar_EG,
  zh_CN, ja_JP, ko_KR, hi_IN. Input file sha256s:

```
5f9e403833ccb3cbab90c9247cd9617ab6744060dc72cfcc7b470ea82d19bd05  en-de_DE.jsonl
af9722b702087c0d3dfbd51bf6fd61b5bb89bce5bfc981615c68260253d1e676  en-fr_FR.jsonl
e88f65699e094b8bf865deb3424aa8d4ef17a6cadf687e2d5af78ab70d98c2ee  en-es_MX.jsonl
13b9417b25f677f80e9973737492ac3329a720cb85a351029c2b98fa7998deb6  en-ru_RU.jsonl
b0de2f3cb16df2acd31bdddaa1dbba20019feb356a71a10b4fe6b63cc4942cd9  en-ar_EG.jsonl
984ec4da714800aae2b9ee6e2601d1cadb01a770e01ed385d5283ce7a0585287  en-zh_CN.jsonl
58bbee69aed537d21e25f04c5eaf49c2c7aef1b1dddb918f6eac424ab93c7ec8  en-ja_JP.jsonl
4520124f3769cd711aab0c939aeb849a225dce51b761eeb419f46e555b02d7e5  en-ko_KR.jsonl
47c624def1f338dd04d9c2ea54ca124d082f9a39c628f17c9f44819265ad5579  en-hi_IN.jsonl
```

## Commands

llama.cpp at `918fe468dbaae80bcdaf975c1b368023f2578ead` (origin/master on 2026-11-28), built in
a separate worktree:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF
cmake --build build -j 3 --target llama-embedding llama-tokenize
M=~/.jvllm/models/bge-m3/bge-m3-Q8_0.gguf
build/bin/llama-embedding -m $M -f probes.txt --pooling cls --attention non-causal \
  --embd-output-format array --embd-normalize 2 --device none -c 2048 -t 6 --verbose-prompt \
  > llama-wmt24pp.stdout 2> llama-wmt24pp.stderr
build/bin/llama-embedding -m $M -f <models-bench>/.../embedding-equivalence/probes.txt \
  --pooling cls --attention non-causal --embd-output-format array --embd-normalize 2 \
  --device none -c 512 -t 6 --verbose-prompt > llama-standard8.stdout 2> llama-standard8.stderr
```

The 8-probe run was also made at `-c 2048`; its stdout was byte-identical to `-c 512`.

References and oracle token dumps (`llama_to_reference.py`), then this runtime through the
models-bench gate:

```sh
SHA=950f4a8e5e19477a6d3c26d2f162233c20002c601f75e4b002e3239997821167
O=918fe468dbaae80bcdaf975c1b368023f2578ead
R=../../models-bench/src/main/resources/embedding-equivalence
python3 -I llama_to_reference.py llama-standard8.stdout $R/probes.txt $SHA $O "BGE-M3 GGUF Q8_0" \
  $R/reference-bge-m3-q8_0.json llama-standard8-tokens.json
python3 -I llama_to_reference.py llama-wmt24pp.stdout probes.txt $SHA $O "BGE-M3 GGUF Q8_0" \
  reference-wmt24pp.json llama-wmt24pp-tokens.json
# from the repository root
./gradlew :models-bench:run --args="embedding-equivalence --model $M \
  --report benchmark-results/2026-11-28-bge-m3-intake/java-standard8.json"
./gradlew :models-bench:run --args="embedding-equivalence --model $M \
  --probes benchmark-results/2026-11-28-bge-m3-intake/probes.txt \
  --reference benchmark-results/2026-11-28-bge-m3-intake/reference-wmt24pp.json \
  --report benchmark-results/2026-11-28-bge-m3-intake/java-wmt24pp.json"
```

Token comparisons and the checks against BAAI's files (`tokenizers==0.22.1` in a throwaway venv;
`tokenizer.json` sha256 `21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08` at
`BAAI/bge-m3@5617a9f6`):

```sh
python3 -I compare_tokens.py java-wmt24pp.json llama-wmt24pp-tokens.json > tokens-llama-wmt24pp.txt
python -I hf_tokenize.py tokenizer.json probes.txt hf-wmt24pp-tokens.json
python3 -I compare_tokens.py java-wmt24pp.json hf-wmt24pp-tokens.json > tokens-hf-wmt24pp.txt
# (same for standard8)
python3 -I hf_tensor_rows.py 5617a9f61b028005a4858fdac845db406aefb181 hf-rows.json \
  embeddings.position_embeddings.weight:0,1,2,3,100,8193 \
  embeddings.token_type_embeddings.weight:0 \
  embeddings.word_embeddings.weight:0,2,5,35378,250000,250001
python3 -I check_against_hf_weights.py $M hf-rows.json tokenizer.json > hf-weights-check.txt
```

PyTorch reference (2026-11-30). `$HF` is a directory holding `BAAI/bge-m3` at `5617a9f6`
(`config.json`, `config_sentence_transformers.json`, `modules.json`,
`sentence_bert_config.json`, `special_tokens_map.json`, `tokenizer.json`,
`tokenizer_config.json`, `sentencepiece.bpe.model`, `1_Pooling/config.json`,
`pytorch_model.bin`, each fetched from `resolve/5617a9f61b028005a4858fdac845db406aefb181/`) plus
an empty `2_Normalize/`; the scripts live here, outside it:

```sh
uv venv -p 3.12 venv
uv pip install -p venv/bin/python torch==2.2.2 numpy==1.26.4 transformers==4.46.3 \
  sentence-transformers==3.3.1 huggingface_hub==0.26.5 safetensors==0.4.5
Q8=950f4a8e5e19477a6d3c26d2f162233c20002c601f75e4b002e3239997821167
F16=daec91ffb5dd0c27411bd71f29932917c49cf529a641d0168496c3a501e3062c
D=benchmark-results/2026-11-28-bge-m3-intake  # absolute paths below: :models-bench:run does not
S8=models-bench/src/main/resources/embedding-equivalence/probes.txt  # run from the repo root
venv/bin/python -I $D/pytorch_reference.py $HF $S8 $Q8 $D/reference-pytorch-standard8.json \
  $D/pytorch-standard8-tokens.json
venv/bin/python -I $D/pytorch_reference.py $HF $D/probes.txt $Q8 $D/reference-pytorch-wmt24pp.json \
  $D/pytorch-wmt24pp-tokens.json
venv/bin/python -I $D/pytorch_reference.py $HF $S8 $F16 $D/reference-pytorch-standard8-fp16.json \
  /tmp/tok8.json "BGE-M3 GGUF FP16"   # cmp: byte-identical to pytorch-standard8-tokens.json
venv/bin/python -I $D/pytorch_reference.py $HF $D/probes.txt $F16 \
  $D/reference-pytorch-wmt24pp-fp16.json /tmp/tok44.json "BGE-M3 GGUF FP16"   # likewise
venv/bin/python -I $D/f16_exactness.py $HF/pytorch_model.bin > $D/f16-exactness.txt
./gradlew :models-bench:run --args="embedding-equivalence --model $M --probes $S8 \
  --reference $D/reference-pytorch-standard8.json --report $D/java-vs-pytorch-standard8.json"
./gradlew :models-bench:run --args="embedding-equivalence --model $M --probes $D/probes.txt \
  --reference $D/reference-pytorch-wmt24pp.json --report $D/java-vs-pytorch-wmt24pp.json"
# and the same two with --model .../bge-m3-FP16.gguf, the -fp16 references, java-fp16-vs-pytorch-*
cd $D
python3 -I compare_pytorch.py reference-pytorch-standard8.json pytorch-standard8-tokens.json \
  java-vs-pytorch-standard8.json ../../$S8/../reference-bge-m3-q8_0.json > pytorch-compare-standard8.txt
python3 -I compare_pytorch.py reference-pytorch-wmt24pp.json pytorch-wmt24pp-tokens.json \
  java-vs-pytorch-wmt24pp.json reference-wmt24pp.json > pytorch-compare-wmt24pp.txt
python3 -I compare_pytorch.py reference-pytorch-standard8-fp16.json pytorch-standard8-tokens.json \
  java-fp16-vs-pytorch-standard8.json > pytorch-compare-standard8-fp16.txt
python3 -I compare_pytorch.py reference-pytorch-wmt24pp-fp16.json pytorch-wmt24pp-tokens.json \
  java-fp16-vs-pytorch-wmt24pp.json > pytorch-compare-wmt24pp-fp16.txt
```

## Files

`llama-*.stdout/.stderr` raw oracle output; `llama-*-tokens.json` ids llama.cpp fed the model;
`reference-wmt24pp.json` the oracle vectors in gate format; `java-*.json/.stdout` this runtime's
gate reports (vectors, token ids, per-probe cosine); `hf-*-tokens.json` the reference
tokenizer's ids; `tokens-*.txt` comparison summaries; `hf-rows.json` the BAAI tensor rows read;
`hf-weights-check.txt` the table and vocabulary check; `hf-bge-m3/` BAAI's config, tokenizer
config and sentence-transformers pooling/normalize modules at `5617a9f6`.
PyTorch reference (2026-11-30): `pytorch_reference.py`, `compare_pytorch.py`,
`f16_exactness.py`; `reference-pytorch-*.json` the float32 PyTorch vectors in gate format
(`-fp16` variants differ only in the artifact digest and model name);
`pytorch-*-tokens.json` the PyTorch tokenizer's ids; `pytorch-*.stdout` the two-route agreement
and versions; `java-vs-pytorch-*` and `java-fp16-vs-pytorch-*` this runtime's gate reports
against them; `pytorch-compare-*.txt` the per-probe tables; `f16-exactness.txt` the checkpoint
round-trip count.
