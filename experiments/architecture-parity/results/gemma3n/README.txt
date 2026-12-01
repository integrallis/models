gemma3n: gemma-3n-E2B-it-Q8_0.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: c2bc7dd2f080909d87c2d5653881e7a7e01cb3e4 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9922, exact sequences 3/4, KL mean 1.660e-03 median 9.881e-06 p99 3.527e-02 max 3.943e-02, next-token NLL change +4.56e-03
  sequence 0: 32/32 top-1 agree, exact continuation, KL mean 2.562e-03 max 3.701e-02
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 1.878e-04 max 5.955e-03
  sequence 2: 31/32 top-1 agree, first disagreement after 53 tokens, KL mean 3.144e-03 max 3.943e-02
  sequence 3: 32/32 top-1 agree, exact continuation, KL mean 7.457e-04 max 1.322e-02

Published-weights replay: fixture gemma_3n_e2b_it_q8_0 (fixture.properties), 4788112064 bytes, so tag model-fixture:
models-bench ArchitectureParityReplayModelFixtureTest (./gradlew :models-bench:architectureParityModelFixtureTest)
from the committed prompts/, sequences.txt and records.txt.
