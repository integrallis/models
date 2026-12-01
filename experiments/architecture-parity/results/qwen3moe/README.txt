qwen3moe: Qwen3-30B-A3B-Q4_K_M.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: 57ecdff898b36dbd8adc73d016f45d78095b3f14 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9844, exact sequences 3/4, KL mean 3.436e-03 median 2.691e-05 p99 6.432e-02 max 9.751e-02, next-token NLL change -8.49e-05
  sequence 0: 30/32 top-1 agree, first disagreement after 159 tokens, KL mean 8.945e-03 max 9.751e-02
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 1.065e-03 max 1.164e-02
  sequence 2: 32/32 top-1 agree, exact continuation, KL mean 2.773e-03 max 3.449e-02
  sequence 3: 32/32 top-1 agree, exact continuation, KL mean 9.599e-04 max 1.360e-02

Published-weights replay: fixture qwen3_30b_a3b_q4_k_m (fixture.properties), 18556686240 bytes, so tag model-fixture:
models-bench ArchitectureParityReplayModelFixtureTest (./gradlew :models-bench:architectureParityModelFixtureTest)
from the committed prompts/, sequences.txt and records.txt.
