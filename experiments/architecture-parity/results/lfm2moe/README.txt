lfm2moe: LFM2.5-8B-A1B-Q4_0.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: 57ecdff898b36dbd8adc73d016f45d78095b3f14 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9531, exact sequences 2/4, KL mean 6.390e-03 median 4.253e-05 p99 8.230e-02 max 2.301e-01, next-token NLL change +2.91e-03
  sequence 0: 28/32 top-1 agree, first disagreement after 154 tokens, KL mean 2.210e-02 max 2.301e-01
  sequence 1: 30/32 top-1 agree, first disagreement after 31 tokens, KL mean 3.281e-03 max 6.690e-02
  sequence 2: 32/32 top-1 agree, exact continuation, KL mean 1.209e-04 max 2.024e-03
  sequence 3: 32/32 top-1 agree, exact continuation, KL mean 5.593e-05 max 3.438e-04

Published-weights replay: fixture lfm2_5_8b_a1b_q4_0 (fixture.properties), 4844678368 bytes, so tag model-fixture:
models-bench ArchitectureParityReplayModelFixtureTest (./gradlew :models-bench:architectureParityModelFixtureTest)
from the committed prompts/, sequences.txt and records.txt.
