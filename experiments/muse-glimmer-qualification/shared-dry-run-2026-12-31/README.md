# DEVELOPMENT dry run of the catalog RAG qualification, shared vCPU (2026-12-31)

**This is not a qualification, and nothing here goes into the catalog.** It is
`scripts/run-controlled-rag-qualification.sh`, unmodified, run with `RAG_THREADS=16` on the
shared-vCPU Hetzner cpx62 (`host.txt`) before the dedicated slot was free. Its purpose was to find
a failure early: the library-default smoke, Ollama loading the artifact, both comparator arms,
and the contribution gate.

Inputs:

- Model `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, sha256 `ded20b3b...addeb91`.
- Evidence label `meta_models_muse_glimmer_1_5_30b_gguf_int4_q4_k`. The catalog id is the owner's
  decision.
- Workload `general`, template `muse-glimmer-answer`.
- Models `3f60b3d0`.
- Comparators llama.cpp `627e27c65` and Ollama 0.40.26 (`ollama.version`).

What carries over to the dedicated run, because none of it depends on timing (`qualification.json`
and the reports beside it):

- The default-correctness smoke passed (`default-correctness/smoke.json`).
- Contribution gate: `modelAnswerRate` 0.8888888888888888 and `modelAnswerCorrectRate` 1.0,
  against 1/3 and 0.90.
- Both comparators loaded the artifact and answered 27/27 attempts.

What does not carry over is the relative gate: decode-throughput and latency ratios on shared
vCPU say nothing qualifying. The script's verdict was `FAILED_RELATIVE_GATE`, from the Ollama
comparison's decode-throughput ratio. It is recorded here as a development reading and decides
nothing.
