deepseek2: DeepSeek-V2-Lite-Chat-Q4_0.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: c2bc7dd2f080909d87c2d5653881e7a7e01cb3e4 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9844, exact sequences 3/4, KL mean 1.275e-02 median 5.308e-04 p99 2.099e-01 max 2.714e-01, next-token NLL change +1.27e-04
  sequence 0: 32/32 top-1 agree, exact continuation, KL mean 3.809e-03 max 2.371e-02
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 3.939e-03 max 4.149e-02
  sequence 2: 32/32 top-1 agree, exact continuation, KL mean 4.511e-03 max 5.342e-02
  sequence 3: 30/32 top-1 agree, first disagreement after 49 tokens, KL mean 3.875e-02 max 2.714e-01

Published-weights replay: fixture deepseek_v2_lite_chat_q4_0 (fixture.properties), 8905109824 bytes, so tag model-fixture:
models-bench ArchitectureParityReplayModelFixtureTest (./gradlew :models-bench:architectureParityModelFixtureTest)
from the committed prompts/, sequences.txt and records.txt.
