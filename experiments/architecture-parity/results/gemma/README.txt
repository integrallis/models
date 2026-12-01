gemma: gemma-1.1-2b-it-Q4_0.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: c2bc7dd2f080909d87c2d5653881e7a7e01cb3e4 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9844, exact sequences 3/4, KL mean 1.534e-03 median 9.988e-05 p99 1.489e-02 max 1.873e-02, next-token NLL change -1.33e-03
  sequence 0: 32/32 top-1 agree, exact continuation, KL mean 1.492e-03 max 1.390e-02
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 2.096e-04 max 5.213e-03
  sequence 2: 30/32 top-1 agree, first disagreement after 49 tokens, KL mean 1.128e-03 max 1.075e-02
  sequence 3: 32/32 top-1 agree, exact continuation, KL mean 3.305e-03 max 1.873e-02

Published-weights replay: fixture gemma_1_1_2b_it_q4_0 (fixture.properties), 1551189728 bytes, so tag integration:
models-bench ArchitectureParityReplayIntegrationTest (./gradlew :models-bench:architectureParityTest)
from the committed prompts/, sequences.txt and records.txt.
