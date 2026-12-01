lfm2: LFM2-1.2B-Q4_0.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: c2bc7dd2f080909d87c2d5653881e7a7e01cb3e4 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 1.0000, exact sequences 4/4, KL mean 6.840e-04 median 8.428e-05 p99 6.737e-03 max 1.303e-02, next-token NLL change -1.12e-03
  sequence 0: 32/32 top-1 agree, exact continuation, KL mean 6.430e-04 max 4.400e-03
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 4.596e-04 max 6.358e-03
  sequence 2: 32/32 top-1 agree, exact continuation, KL mean 4.449e-04 max 6.877e-03
  sequence 3: 32/32 top-1 agree, exact continuation, KL mean 1.188e-03 max 1.303e-02

Published-weights replay: fixture lfm2_1_2b_q4_0 (fixture.properties), 695749568 bytes, so tag integration:
models-bench ArchitectureParityReplayIntegrationTest (./gradlew :models-bench:architectureParityTest)
from the committed prompts/, sequences.txt and records.txt.
