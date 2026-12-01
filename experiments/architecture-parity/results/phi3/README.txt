phi3: Phi-3-mini-4k-instruct-q4.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: c2bc7dd2f080909d87c2d5653881e7a7e01cb3e4 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9609, exact sequences 1/4, KL mean 1.347e-03 median 6.672e-05 p99 1.387e-02 max 1.545e-02, next-token NLL change +4.17e-03
  sequence 0: 29/32 top-1 agree, first disagreement after 181 tokens, KL mean 1.585e-03 max 8.478e-03
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 5.409e-04 max 1.011e-02
  sequence 2: 31/32 top-1 agree, first disagreement after 34 tokens, KL mean 6.822e-04 max 5.666e-03
  sequence 3: 31/32 top-1 agree, first disagreement after 67 tokens, KL mean 2.581e-03 max 1.545e-02

Published-weights replay: fixture phi3_mini_4k_instruct_q4 (fixture.properties), 2393231072 bytes, so tag integration:
models-bench ArchitectureParityReplayIntegrationTest (./gradlew :models-bench:architectureParityTest)
from the committed prompts/, sequences.txt and records.txt.
