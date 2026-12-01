gemma2: gemma-2-2b-it-Q4_K_M.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: c2bc7dd2f080909d87c2d5653881e7a7e01cb3e4 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9688, exact sequences 2/4, KL mean 6.393e-03 median 1.458e-03 p99 4.590e-02 max 6.124e-02, next-token NLL change +4.69e-03
  sequence 0: 30/32 top-1 agree, first disagreement after 156 tokens, KL mean 9.946e-03 max 6.124e-02
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 2.798e-04 max 3.475e-03
  sequence 2: 32/32 top-1 agree, exact continuation, KL mean 4.104e-03 max 2.176e-02
  sequence 3: 30/32 top-1 agree, first disagreement after 54 tokens, KL mean 1.124e-02 max 4.683e-02

Published-weights replay: fixture gemma_2_2b_it_q4_k_m (fixture.properties), 1708582752 bytes, so tag integration:
models-bench ArchitectureParityReplayIntegrationTest (./gradlew :models-bench:architectureParityTest)
from the committed prompts/, sequences.txt and records.txt.
