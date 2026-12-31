# muse-glimmer architecture parity on one temporary Hetzner box (2026-12-30, issue #573)

Why a box: the artifact is 15,686,273,440 bytes and the development laptop had about 13 GB of free
disk, so it cannot hold the file. The owner asked for a 32-64 GB host first. Parity measures
agreement, not time; any decode figure taken on this shared-vCPU box is development-only and is
not a qualifying timing.

## Preflight control record

```text
Experiment:                    experiments/architecture-parity protocol (README.md, frozen),
                               tools/run_parity.sh, for general.architecture = muse-glimmer:
                               llama.cpp oracle arm and Models arms (pure-java, rust-ffm) on the
                               same host in the same session.
Artifact:                      meta-models/Muse-Glimmer-1.5-30B-GGUF @ 916bf4e6737f6e99751310a7d4c569f21da516aa
                               Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf, 15686273440 bytes,
                               sha256 ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91
Oracle:                        ggml-org/llama.cpp 627e27c65c9c6aa9f737683cecba7d93dff4b99b (2026-12-30),
                               CPU-only build (GGML_METAL=OFF, GGML_BLAS=OFF), driver
                               models-bench/oracle/llama-logits-oracle.cpp.
Branch / tree:                 integrallis/models fix/573-muse-glimmer, cloned on the box from the
                               public GitHub remote (no local tree is copied).
Provider / region / exact plan: Hetzner Cloud, fsn1, cpx62 (16 shared vCPU, 32 GB, 640 GB local
                               disk), ubuntu-24.04, ssh key vectors-bench-v2 (114663461), firewall
                               TCP/22 from 68.227.243.139/32. USD 0.2452 per hour.
Expected duration:             download + llama.cpp build ~ 30 min; oracle ~ 30 min; Models build
                               and two Models arms ~ 2 h. About 4 h, plus idle while code lands.
Maximum authorized spend:      USD 3.00 (about 12 h of cpx62). No hosted API calls.
UTC creation deadline:         2026-12-30T22:30Z
UTC deletion deadline:         2026-12-31T10:00Z (label delete-by=2026-12-31-1000Z)
Correctness gate:              the protocol's: tokenization equal on every prompt, top-1 >= 0.95,
                               mean KL <= 0.02, p99 KL <= 0.25 (logit-compare).
Performance gate:              none. Shared vCPU; timing is not qualifying here.
Stop condition:                a failed stage stops the chain; the box is deleted in the same call
                               that pulls the last artifact.
Secrets on the box:            none. Public Hugging Face and GitHub downloads only.
Local evidence destination:    experiments/architecture-parity/results/muse-glimmer/ and this log.
```

## Log
- 2026-12-30T22:07Z inventory before creation: servers 1 (memory-656-ccx33, id 183875082, another
  session's dedicated box, not touched), firewalls 1 (memory-656-ssh, theirs), volumes 0, primary
  IPs 2 (that server's), floating IPs 0, snapshots 0. Shared-vCPU slot unused.
- 2026-12-30T22:07Z server muse-573-cpx62 created: id 183875810, cpx62, fsn1, IPv4 2.31.245.151, firewall muse-573-ssh id 12540991 (TCP/22 from the operator /32), label delete-by=2026-12-31-1000Z.
- 2026-12-30T23:02Z bootstrap done 22:12Z (model sha256 verified, llama.cpp 627e27c65 built CPU-only, oracle driver built); parity chain started at models b178dfb5.
- 2026-12-30T23:25Z protocol arm PASS (pure-java, 18m14s wall) and rust-ffm arm PASS; supplementary long-window prompt (>2048 tokens) started, oracle vs rust-ffm.
- 2026-12-30T23:3xZ supplementary long-window attempts: a 4248-token prompt was refused by the oracle
  ("does not fit the context with 32 new tokens" at context 4096); a 2519-token prompt failed in the
  oracle ("n_tokens = 2519 exceeds n_batch = 2048"; the driver evaluates the prompt in one batch).
  The third attempt, 2037 prompt tokens, ran: the oracle stopped at an end-of-generation token after 12.
- 2026-12-30T23:55:09Z artifacts pulled (logits.f32 files left on the box, SHA-256 recorded) and
  server 183875810 deleted in the same call; firewall 12540991 deleted 23:55:19Z.
- 2026-12-30T23:55:19Z inventory after deletion: servers 1 (memory-656-short, id 183887309, another
  session's box, not touched), firewalls 1 (theirs), volumes 0, primary IPs 2 (theirs), floating
  IPs 0, snapshots 0. Billed time is about 1 h 47 m of cpx62 at USD 0.2452/h, about USD 0.44.
