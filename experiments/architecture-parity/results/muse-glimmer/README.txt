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
under the 2048-token window, so no local layer ever masks a key in them.

CORRECTION. The first long-window run, a 2037-token prompt that ended after 12 greedy tokens,
was reported here as reaching past the window. It did not. Its last scored query was at position
2047, and LLAMA_SWA_TYPE_STANDARD masks a key only when p1 - p0 >= 2048, so that run had zero
masked rows. It has been replaced.

This run: models-bench/oracle/llama-logits-oracle.cpp now decodes a prompt longer than the
context's n_batch in chunks; a prompt of at most n_batch tokens is one chunk, as before. Two
continuation prompts of 3084 and 3853 tokens (long-window/prompts/, oracle.log) were scored for 32
greedy tokens each. Every scored row is past the window: the scored prefix lengths run from 3084
to 3884 (long-window/llama.cpp/records.txt), so each local layer drops at least the oldest 1036
keys at every row. The arm is the product route, rust-ffm, at models
3f60b3d09ebbbd887b22f27687584a5f521cb54b (rust-ffm/dump-meta.json; native-quantized-decode=true in
rust-ffm/dump.json). Same bounds. long-window/rust-ffm/compare.log, verbatim:
64 prefixes over 2 sequences: top-1 agreement 1.0000, exact sequences 2/2, KL mean 1.561e-03 median 7.693e-05 p99 2.648e-02 max 5.330e-02, next-token NLL change +2.28e-04
  sequence 0: 32/32 top-1 agree, exact continuation, KL mean 1.149e-03 max 1.072e-02
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 1.973e-03 max 5.330e-02
The pure-java arm of this run was stopped: it had not finished the first 3084-token prefill in 17
minutes (experiments/muse-glimmer-task-suite/vps-log.md). Both routes read the window from
LlamaConfig.attentionStartPosition in the same Java attention loop; rust-ffm replaces only the
matrix products. No shipped attention kernel takes a windowed or grouped-query call
(NativeCausalAttention.isEligible), so this loop is the only window implementation Muse Glimmer
reaches.

Sensitivity, NOT evidence of correctness (window-mutant/): the same past-window run, with the
window widened by one key (mutation.diff: attentionStartPosition position - slidingWindow instead
of position - slidingWindow + 1), on the same oracle dump and bounds. It PASSES them.
window-mutant/compare.log, verbatim:
64 prefixes over 2 sequences: top-1 agreement 1.0000, exact sequences 2/2, KL mean 1.125e-03 median 7.961e-05 p99 1.897e-02 max 2.488e-02, next-token NLL change +2.56e-04
So these bounds on real weights cannot tell a 2048-key window from a 2049-key one: one extra key
among more than 2000 attended ones moves the distribution less than two implementations' quantized
arithmetic does. The real-weights run shows the window engages and the output stays at
reference agreement past it. The exact boundary is held by the synthetic reference test:
MuseGlimmerForwardPassTest fails on this same mutation (6 of its tests), with window 3.

Development-only wall clock, not a qualifying timing: the whole pure-java arm (load, 4 prefills,
128 teacher-forced steps) took 18:14 wall with max RSS 30246228 kB (run_parity.time). The rust-ffm
arm of the same work took about 2 min (box timestamps 23:22:52Z to 23:24:52Z, which include the
compare). No tokens/s figure is derived from either.

Published-weights replay: fixture muse_glimmer_1_5_30b_int4_q4_k (fixture.properties), 15686273440 bytes, so tag model-fixture:
models-bench ArchitectureParityReplayModelFixtureTest (./gradlew :models-bench:architectureParityModelFixtureTest)
from the committed prompts/, sequences.txt and records.txt.
