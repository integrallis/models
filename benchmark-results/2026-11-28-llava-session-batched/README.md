# The LLaVA 1.5 7B portable-prefix cell on the batched session image path (#492)

**Measured here, 2026-11-28, one run on a developer laptop** (`raw/host.txt`: i7-9750H, 6 cores /
12 threads). Code: branch `perf/session-image-prefill-batched` (base `700e6f80`), working tree as
committed. Test: `LlavaRealModelPortablePrefixIntegrationTest`, task
`:backend-java:llavaPortablePrefixIntegrationTest`. Weights: the same pinned files as
`2026-11-26-llava-portable-prefix`, sha256 in `raw/weights-sha256.txt`.

A thread dump taken during the run showed the session image rows in
`LlamaForwardPass.prefillSessionEmbeddingsBatched`, so the cell exercised the new path.

| field | value |
|---|---|
| prefix | "USER: " + one 336x336 synthetic PNG + "\nWhat is in the image? ASSISTANT:" = 595 positions, 576 image rows |
| payload | 623,902,939 bytes (the same as the 2026-11-26 row-path run) |
| receiver fork vs donor fork, next-token logits | identical (`containsExactly`) |
| receiver recomputing the prefix itself vs donor | identical |
| same bytes imported with a different image behind the same placeholders | refused |
| test | PASSED |

The test also printed these times: donor session prefill 2,985,318 ms, import 13,433 ms,
recomputation 3,120,588 ms. They come from a single run on a laptop, with no frozen protocol and
other work on the machine. They support no performance claim, and in particular no speedup over
the 2026-11-26 row-path figures. A speedup gets claimed only from a frozen protocol on a dedicated
host.
