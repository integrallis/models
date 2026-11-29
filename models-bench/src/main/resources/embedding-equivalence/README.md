# Embedding equivalence gate

Tests that Models produces the same vectors as llama.cpp, for a pinned probe set over the same
model bytes.

Retrieval quality is a published property of the weights. What a runtime can get wrong is pooling,
rotary embeddings, dequantization, and normalization.

## Running it

```bash
./gradlew :models-bench:run --args="embedding-equivalence \
  --model ~/.modeljars/cache/sha256/06/06507c7b.../model.gguf \
  --report benchmark-results/embedding/qwen3-embedding-0.6b-q8_0.json"
```

Exits `0` when every probe cleared the floors, `1` when any did not, `2` on a usage or integrity
problem. Takes seconds: only this side runs.

A larger or different probe set (a multilingual parity study, say) runs through the same gate with
`--probes <probes.txt> --reference <reference.json>`, the reference generated from that file in
this directory's format. Both digests are still checked: the reference must name the probe file's
SHA-256 and the artifact's, or nothing is compared. `benchmark-results/2026-11-28-bge-m3-intake/`
is a worked example, including the script that turns `llama-embedding` output into a reference.

## Why the reference is committed

The reference vectors cannot drift unless the oracle build or the probe set changes, and both are
pinned by digest. Recomputing them each run would require a built llama.cpp on every machine that
runs the gate, to re-derive a constant. The CLI refuses to run if either digest has moved.

## The probe set

Eight probes covering the paths a runtime gets wrong:

| Probe | What it exercises |
| --- | --- |
| `The cat sat on the mat.` | Ordinary short prose, the baseline case |
| `How do I reset my password?` | Question form, the dominant retrieval-query shape |
| `Quantum chromodynamics describes...` | Rare tokens, far from the common subword paths |
| `a` | Single token: pooling and position handling with no context to hide in |
| `The quick brown fox... at dawn...` | Long input, where accumulated error and RoPE drift show |
| `Database backups are retained for 30 days.` | Digits and a factual statement |
| `def add(a, b): return a + b` | Code, punctuation-dense tokenization |
| `¿Dónde está la biblioteca?` | Non-Latin script, multi-byte UTF-8, inverted punctuation |

## Regenerating the reference

Required when the probe set changes or the oracle build is bumped. Both are recorded in the
reference file, and the CLI verifies both before comparing.

```bash
cd /path/to/llama.cpp
git rev-parse --short HEAD          # goes into oracleVersion

./build/bin/llama-embedding \
  -m /path/to/model.gguf \
  -f models-bench/src/main/resources/embedding-equivalence/probes.txt \
  --pooling last --embd-output-format array --embd-normalize 2 -c 512 -ngl 0
```

`--pooling last` matches how Qwen3-Embedding reduces states to a vector, `--embd-normalize 2` is
L2, and `-ngl 0` keeps it on CPU so the reference does not vary with the GPU. Changing any of them
changes what the vectors mean, so they must match the recorded `pooling` and `normalized`.

For a BERT encoder, make both execution choices explicit instead:

```bash
./build/bin/llama-embedding \
  -m /path/to/model.gguf \
  -f models-bench/src/main/resources/embedding-equivalence/probes.txt \
  --pooling mean --attention non-causal \
  --embd-output-format array --embd-normalize 2 --device none -c 512
```

These settings must agree with the artifact metadata. Models reads encoder pooling from that
metadata rather than accepting a caller override.

Write the output into `reference-<model>.json` with `oracleVersion`, `probeSetSha256`
(`sha256sum probes.txt`), and `artifactSha256` updated. Regenerate against the *unmodified*
runtime — a reference generated to accommodate a change proves nothing.

## The floors

**Cosine >= 0.999**, mirroring `ModelEmbeddingQualification.MINIMUM_ORACLE_COSINE` in ModelJars.
Duplicated because ModelJars depends on this project, not the reverse; every report writes the
value it used so the two cannot diverge silently.

**Unit length within 1e-3**, checked separately.

Both were placed against measurements. Agreement is not bit-exact — two independent
implementations accumulate floating point differently — so what matters is the distance between
the good band and the broken band:

| Run | Min cosine | Max ‖v‖ − 1 |
| --- | --- | --- |
| Correct (this runtime vs the reference) | 0.99950 | 2.7e-09 |
| Mean pooling instead of last-token | 0.66156 | — |
| L2 normalization skipped | **1.00000** | ~11 |
| *floor* | *0.999* | *1e-3* |

Wrong pooling scores 0.66 against a 0.9995 good band, so the agreement floor has wide margin
either side.

Cosine is scale-invariant, so an unnormalized runtime agrees with a normalized reference at
*exactly* 1.0 — measured via `llama-embedding --embd-normalize -1`. `vectors` uses a bare dot
product as a cosine shortcut and depends on unit length, hence the second floor.

The gate takes the worst probe: averaging lets one broken case hide behind seven good ones.

## A reference is not a qualification

`references.txt` lists every artifact an oracle run has been captured for, which is not the same
set as the artifacts this runtime can serve. The nine `jina-embeddings-v2-base-code` references are
the standing example: the oracle produced them, and `GgufEmbeddingBackend` then refused the
artifact with `Unsupported GGUF architecture: jina-bert-v2`. They are kept rather than deleted
because the oracle side of the comparison is done and pinned — re-running it would be re-deriving
work already committed — but they are evidence of a *pending* comparison, not a passed one.

Qualification is what the gate prints and what the catalog records. A reference file on its own
says only that the oracle was asked.
