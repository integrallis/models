# Multi-document embedding smoke, 2026-11-28 (laptop, not a result)

Purpose: confirm the batched `embedAll` default is not obviously slower than embedding one text
at a time, before it ships as the default. It is **not** a throughput measurement: the host is a
shared 6-core laptop (`machine.txt`) with other builds running, and there are five samples per arm.
The dedicated-host batch 1 versus batch 16 measurement, with peak memory, remains for #390.

Produced by:

```shell
./gradlew :backend-java:multiDocumentEmbeddingModelTest --max-workers=3 \
  -Dmodels.embedding.multiDocument.smokeOutput=<file>
```

on the uncommitted working tree of `feat/embedding-multi-document-batch` (base `92e9296e`),
before the default token bound was capped at 4096. The cap does not change these batches: the 16
documents total at most 497 tokens per model (`model-test.log`), below every bound in force.

- `smoke.jsonl`: raw per-sample wall-clock nanoseconds, two warmups discarded, alternating arms.
  `oneAtATimeNanos` calls `embed` per text; `embedAllNanos` is the default `embedAll`.
- `medians.txt`: medians derived from `smoke.jsonl`.
- `model-test.log`: the same run's exactness lines (every batched row bit-identical to the text
  embedded alone, 4 models, Java and Rust projections), cargo compile lines removed.

What it does and does not show: `embedAll` was not slower than one at a time in any of the eight
model/arm cells. It does not establish a speedup or its size. Separately, the EmbeddingGemma 300M
Rust arm is several times slower than its Java arm in *both* columns on this host; that concerns
the existing per-position projection route, not this change, and is unmeasured on a dedicated host.
