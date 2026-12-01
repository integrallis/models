hunyuan-dense: tencent_Hunyuan-0.5B-Instruct-Q4_0.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: c2bc7dd2f080909d87c2d5653881e7a7e01cb3e4 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9922, exact sequences 3/4, KL mean 2.099e-03 median 1.253e-03 p99 1.429e-02 max 1.918e-02, next-token NLL change +3.58e-03
  sequence 0: 32/32 top-1 agree, exact continuation, KL mean 2.553e-03 max 7.366e-03
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 4.685e-03 max 1.918e-02
  sequence 2: 32/32 top-1 agree, exact continuation, KL mean 3.874e-04 max 6.016e-03
  sequence 3: 31/32 top-1 agree, first disagreement after 52 tokens, KL mean 7.703e-04 max 3.431e-03

Published-weights replay: fixture hunyuan_0_5b_instruct_q4_0 (fixture.properties), 341060448 bytes, so tag integration:
models-bench ArchitectureParityReplayIntegrationTest (./gradlew :models-bench:architectureParityTest)
from the committed prompts/, sequences.txt and records.txt.
