# Correctness: single-text embeddings, origin/main versus this branch (PR #503)

**Correctness evidence, not timing.** PR #503 rewrote the single-sequence encoder paths (BERT,
`gemma-embedding`, EmbeddingGemma 2) as the packed pass with one document. This checks that
single-text embeddings, and `embedAll`, are bit-identical to what origin/main produces.

## Builds compared

- **main:** origin/main `2d28a156`, built in a throwaway detached worktree. The shared checkout was not used.
- **branch:** `feat/embedding-multi-document-batch` `521599c4`, which is PR #503 rebased onto `2d28a156`.
- **Rust kernel:** one host-built `libjmodels_kernels.dylib` (sha256 in `sha256.txt`) served both builds. `backend-native` is unchanged between them.
- **Host:** i7-9750H laptop, macOS, JDK 25.0.3.

## 1. Raw bits from both builds

`EmbeddingBitDumpTest.java` was copied unchanged into each tree's `backend-java` test sources and run with:

```shell
EMBED_DUMP_OUT=<file> EMBED_DUMP_RUST_LIB=<dylib> \
  ./gradlew :backend-java:test --tests '*EmbeddingBitDumpTest' --rerun
```

It writes the IEEE-754 bits of every component of `embed(text)` and of `embedAll(texts)`:

- 16 documents: ragged, up to ~300 tokens, including a blank text and a repeat. They are the same documents as `MultiDocumentEmbeddingModelTest`.
- 4 pinned models: EmbeddingGemma 2 Q8_0, EmbeddingGemma 300M Q8_0, all-MiniLM-L6-v2 Q4_K_M and Qwen3-Embedding-0.6B Q8_0. Their sha256 values are in `sha256.txt`.
- Each model ran with Java projections and with the Rust kernel.

`compare.py` compares the two dumps bit for bit. `compare-output.txt` holds its result: all 256 vectors × 2 builds are bit-identical, with 0 differing components. On the branch, `embedAll` also equals `embed` for every text. The two dump files have the same SHA-256, so only `dump-main.tsv.gz` is kept.

## 2. Committed llama.cpp equivalence references (models-bench)

```shell
./gradlew :models-bench:run --args="embedding-equivalence --model <gguf> --report <json>"
```

This ran on both builds for the four models. Each has a committed reference in `models-bench/src/main/resources/embedding-equivalence/`. The reports are in `equivalence/` and the comparison is in `equivalence/summary.txt`:

- All four reproduce the reference on both builds, against the 0.999 floor.
- The aggregate metrics and every per-probe vector are identical between main and the branch.
- Only the wall-clock `embedMillis` field differs.

This harness uses the Java route with `embed` per probe, as the product's default CLI does.
