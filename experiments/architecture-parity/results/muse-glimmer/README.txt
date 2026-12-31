muse-glimmer: Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (meta-models/Muse-Glimmer-1.5-30B-GGUF @ 916bf4e6737f,
15686273440 bytes, sha256 ded20b3b...addeb91), oracle llama.cpp 627e27c65 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: b178dfb5b85859d81cf0189f8d83568289c4fb2f (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 627e27c65 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).
Host: Hetzner cpx62, AMD EPYC-Genoa, 16 shared vCPU, 32 GB (host.txt; vps-log.md). Parity measures
agreement, not time; no timing on this box qualifies anything.

compare.log, verbatim (protocol arm, --backend pure-java):
128 prefixes over 4 sequences: top-1 agreement 1.0000, exact sequences 4/4, KL mean 7.364e-04 median 3.986e-05 p99 7.179e-03 max 9.481e-03, next-token NLL change -1.16e-05
  sequence 0: 32/32 top-1 agree, exact continuation, KL mean 1.303e-03 max 6.447e-03
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 4.459e-04 max 4.332e-03
  sequence 2: 32/32 top-1 agree, exact continuation, KL mean 8.531e-04 max 9.481e-03
  sequence 3: 32/32 top-1 agree, exact continuation, KL mean 3.441e-04 max 7.449e-03

Product route, rust-ffm/compare.log verbatim (same oracle dump, --backend rust-ffm,
native-quantized-decode=true, kernel-runtime=rust-ffm in rust-ffm/dump.json):
128 prefixes over 4 sequences: top-1 agreement 0.9922, exact sequences 3/4, KL mean 8.166e-04 median 3.815e-05 p99 8.414e-03 max 2.335e-02, next-token NLL change -2.07e-03
  sequence 0: 31/32 top-1 agree, first disagreement after 174 tokens, KL mean 1.402e-03 max 7.974e-03
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 4.339e-04 max 4.228e-03
  sequence 2: 32/32 top-1 agree, exact continuation, KL mean 5.328e-04 max 8.577e-03
  sequence 3: 32/32 top-1 agree, exact continuation, KL mean 8.977e-04 max 2.335e-02

Both arms report batched-prefill ENABLED (32), sliding-window-attention ENABLED with 39/52 local
layers, and the staged/pruned Llama shortcuts UNSUPPORTED (dump.json backendDiagnostics).
Prompts 2 and 3 are rendered by the GGUF's own template, which opens with <|begin_of_text|>; with
add_bos_token true both engines tokenize them with two leading BOS tokens (llama.cpp warns
check_double_bos_eos), and the tokenization still matches 4/4.

Supplementary, NOT the frozen protocol (long-window/): the protocol's prompts are 56-209 tokens,
under the 2048-token window, so they cannot exercise it. long-window/prompts/0-long.txt is 2037
tokens, the most that fits the oracle driver, which evaluates a prompt in one n_batch = 2048
batch. Two longer attempts were refused (vps-log.md). The model ended after 12 greedy tokens, so
only the last scored prefixes sit at positions >= 2048, where a local layer first drops a key.
This is weak evidence for the window boundary on real weights. Synthetic coverage of the boundary
is in MuseGlimmerForwardPassTest. long-window/compare.log, verbatim (rust-ffm):
12 prefixes over 1 sequences: top-1 agreement 1.0000, exact sequences 1/1, KL mean 3.973e-03 median 5.473e-05 p99 1.962e-02 max 2.089e-02, next-token NLL change -1.45e-02

Development-only wall clock, not a qualifying timing: the whole pure-java arm (load, 4 prefills,
128 teacher-forced steps) took 18:14 wall with max RSS 30246228 kB (run_parity.time). The rust-ffm
arm of the same work took about 2 min (box timestamps 23:22:52Z to 23:24:52Z, which include the
compare). No tokens/s figure is derived from either.

Published-weights replay: fixture muse_glimmer_1_5_30b_int4_q4_k (fixture.properties), 15686273440 bytes, so tag model-fixture:
models-bench ArchitectureParityReplayModelFixtureTest (./gradlew :models-bench:architectureParityModelFixtureTest)
from the committed prompts/, sequences.txt and records.txt.
