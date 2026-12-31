# Second #573 box: long-window parity and the frozen task suite (2026-12-31)

## Preflight control record

```text
Experiment:                    (1) supplementary architecture-parity rows past the 2048 window:
                               oracle driver with chunked prompt decode vs Models pure-java and
                               rust-ffm; (2) template tokenization model-fixture test; (3) the frozen
                               task suite (experiments/muse-glimmer-task-suite/README.md), four arms.
Artifacts:                     Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf @ 916bf4e6737f (sha256 ded20b3b...);
                               gemma-4-26B-A4B-it-Q4_K_M.gguf @ ae4d537a6345 (sha256 88f4a13b...);
                               Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf @ bf5b95e96dac (sha256 7b064f58...).
Oracle / comparator:           ggml-org/llama.cpp 627e27c65c9c6aa9f737683cecba7d93dff4b99b, CPU-only.
Branch / tree:                 integrallis/models fix/573-muse-glimmer, cloned from GitHub on the box.
Provider / region / exact plan: Hetzner Cloud, fsn1, cpx62 (16 shared vCPU, 32 GB, 640 GB),
                               ubuntu-24.04, ssh key vectors-bench-v2, firewall TCP/22 from the
                               operator /32. USD 0.2452 per hour.
Expected duration:             setup 20 min, long-window 40 min, task suite about 4 h.
Maximum authorized spend:      USD 3.00.
UTC deletion deadline:         2026-12-31T14:00Z (label delete-by=2026-12-31-1400Z)
Correctness gate:              the parity protocol bounds for the long-window rows; the task suite's
                               frozen decision rule.
Performance gate:              none. Shared vCPU; no timing here qualifies.
Stop condition:                a failed stage stops the chain; the box is deleted in the same call
                               that pulls the last artifact.
Secrets on the box:            none.
```

## Log
- 2026-12-31T01:40Z inventory before creation: servers 1 (memory-656-short, id 183887309, another session's, not touched); shared slot free.
- 2026-12-31T01:40Z server muse-573b-cpx62 created: id 183909862, cpx62, fsn1, IPv4 2.31.245.151 (recycled from the first #573 box), firewall muse-573b-ssh id 12542481, label delete-by=2026-12-31-1400Z.
- 2026-12-31T01:49Z chain started at models 3f60b3d09ebbbd887b22f27687584a5f521cb54b (rebased onto main f8a1d258).
- 2026-12-31T02:12Z pure-java long-window arm stopped after 17 min in its first 3084-token prefill (it had not finished 3084 prompt tokens in 17 min, i.e. under 3.1 tokens/s on this box), so the chain was resumed with the rust-ffm long-window arm only; the oracle dump and the prompts were already written and were kept.
- 2026-12-31T02:20Z found the stopped pure-java dump (pid 8756) still running beside the rust-ffm arm from 02:12Z; killed it. The rust-ffm long-window run shared the CPU with it for 8 minutes; this affects its wall time only, not its logits.
- 2026-12-31T02:49Z suite chain done; 02:51-02:59Z window off-by-one sensitivity run (mutated copy,
  --allow-dirty); 03:00-03:18Z development dry run of the controlled RAG qualification
  (experiments/muse-glimmer-qualification/shared-dry-run-2026-12-31/).
- 2026-12-31T03:19:46Z artifacts pulled and server 183909862 deleted in the same call; firewall
  12542481 deleted after it.
- 2026-12-31T03:20Z inventory after deletion: servers 1 (memory-656-short, id 183887309, another
  session's, not touched), firewalls 1 (theirs), volumes 0, primary IPs 2 (theirs), floating IPs 0,
  snapshots 0. Billed time about 1 h 40 m of cpx62 at USD 0.2452/h, about USD 0.41.
