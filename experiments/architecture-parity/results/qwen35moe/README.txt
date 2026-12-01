qwen35moe: Qwen_Qwen3.5-35B-A3B-Q4_0.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: 5cc7f248cf17e053cd4cb82b24b2c7a8b10926d7 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9922, exact sequences 3/4, KL mean 1.577e-03 median 9.884e-06 p99 4.093e-02 max 7.880e-02, next-token NLL change +1.45e-03
  sequence 0: 31/32 top-1 agree, first disagreement after 156 tokens, KL mean 3.177e-03 max 4.991e-02
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 4.795e-04 max 2.877e-03
  sequence 2: 32/32 top-1 agree, exact continuation, KL mean 1.277e-05 max 3.567e-04
  sequence 3: 32/32 top-1 agree, exact continuation, KL mean 2.640e-03 max 7.880e-02

Models commit 5cc7f248 is the first commit of branch fix/qwen35-nextn-layers (PR #543), not main.
At main 57ecdff8 the same run stopped in logit-dump with an exception (the host's parity3.log,
"qwen35moe run failed"), so a replay on a tree without the PR #543 change is not expected to pass;
that replay has not been run here.

Published-weights replay: fixture qwen3_5_35b_a3b_q4_0 (fixture.properties), 20836243264 bytes, so tag model-fixture:
models-bench ArchitectureParityReplayModelFixtureTest (./gradlew :models-bench:architectureParityModelFixtureTest)
from the committed prompts/, sequences.txt and records.txt.
