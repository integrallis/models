qwen3next: Qwen3-Next-80B-A3B-Instruct-Q4_0.gguf (unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF @ 6688872b7a4e),
oracle llama.cpp 7dfa2410 (oracle-build.txt), CPU.
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

No-repack oracle: both runs used LLAMA_ORACLE_NO_REPACK=1, because the 45 GB file needs a 40.5 GB
CPU_REPACK buffer on a 30 GB host (Hetzner, 16 vCPU). The A/A check in ../oracle-repack-aa/README.txt
found that this switch alone moves single oracle rows by up to KL 0.319 and the mean by about 0.004.
The result below clears every threshold by more than that (p99 KL 0.069, max 0.114). The A/A
finding is recorded here and was not used to pass anything.

top level Models at the fix commit (Gated DeltaNet value heads in grouped order): PASS
  top-1 0.9922, mean KL 2.571e-03, p99 KL 6.942e-02, max 1.139e-01, exact sequences 3/4
before/ Models at a267cad6 (Qwen3.5's tiled key-head mapping applied to Qwen3-Next): FAIL
  top-1 0.4375, mean KL 3.329, p99 KL 13.10
Tokenization equal 4/4 in both runs. The oracle logits were byte-identical in both runs
(logits.sha256), and so was the trial-0 completion prompt.

Published-weights replay: fixture qwen3_next_80b_a3b_instruct_q4_0 (fixture.properties), 45.3 GB,
so it runs under the model-fixture tag in ArchitectureParityReplayModelFixtureTest
(./gradlew :models-bench:architectureParityModelFixtureTest) from the committed prompts/,
sequences.txt and records.txt.
