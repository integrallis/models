mellum: Mellum2.1-12B-A2.5B-Instruct-Q4_K_M.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: c2bc7dd2f080909d87c2d5653881e7a7e01cb3e4 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9531, exact sequences 1/4, KL mean 1.383e-02 median 5.372e-04 p99 1.709e-01 max 2.058e-01, next-token NLL change +2.30e-02
  sequence 0: 29/32 top-1 agree, first disagreement after 168 tokens, KL mean 1.505e-02 max 1.095e-01
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 2.527e-04 max 2.420e-03
  sequence 2: 30/32 top-1 agree, first disagreement after 27 tokens, KL mean 1.343e-02 max 2.058e-01
  sequence 3: 31/32 top-1 agree, first disagreement after 51 tokens, KL mean 2.658e-02 max 1.755e-01

Published-weights replay: fixture mellum2_1_12b_a2_5b_instruct_q4_k_m (fixture.properties), 8071294048 bytes, so tag model-fixture:
models-bench ArchitectureParityReplayModelFixtureTest (./gradlew :models-bench:architectureParityModelFixtureTest)
from the committed prompts/, sequences.txt and records.txt.
