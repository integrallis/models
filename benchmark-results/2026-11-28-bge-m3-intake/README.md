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

Not done: a full forward pass of the reference PyTorch/sentence-transformers model. Current
PyTorch publishes no wheel for this Python 3.14/x86_64-macOS host and the checkpoint is 2.27 GB;
the checks above read only the tensors they need by HTTP range. Agreement with llama.cpp plus
the table and tokenizer checks against BAAI's files is what is established; agreement of the
whole network with PyTorch is not measured.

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

## Files

`llama-*.stdout/.stderr` raw oracle output; `llama-*-tokens.json` ids llama.cpp fed the model;
`reference-wmt24pp.json` the oracle vectors in gate format; `java-*.json/.stdout` this runtime's
gate reports (vectors, token ids, per-probe cosine); `hf-*-tokens.json` the reference
tokenizer's ids; `tokens-*.txt` comparison summaries; `hf-rows.json` the BAAI tensor rows read;
`hf-weights-check.txt` the table and vocabulary check; `hf-bge-m3/` BAAI's config, tokenizer
config and sentence-transformers pooling/normalize modules at `5617a9f6`.
