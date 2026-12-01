gpt-oss: gpt-oss-20b-MXFP4.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: c2bc7dd2f080909d87c2d5653881e7a7e01cb3e4 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9922, exact sequences 3/4, KL mean 7.645e-04 median 1.219e-04 p99 1.270e-02 max 1.430e-02, next-token NLL change -3.09e-03
  sequence 0: 32/32 top-1 agree, exact continuation, KL mean 1.878e-03 max 1.430e-02
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 6.868e-04 max 9.419e-03
  sequence 2: 31/32 top-1 agree, first disagreement after 96 tokens, KL mean 3.792e-04 max 3.153e-03
  sequence 3: 32/32 top-1 agree, exact continuation, KL mean 1.145e-04 max 2.439e-03

Published-weights replay: fixture gpt_oss_20b_mxfp4 (fixture.properties), 12109566624 bytes, so tag model-fixture:
models-bench ArchitectureParityReplayModelFixtureTest (./gradlew :models-bench:architectureParityModelFixtureTest)
from the committed prompts/, sequences.txt and records.txt.
