mistral3: Ministral-3-3B-Instruct-2512-Q4_K_M.gguf, oracle llama.cpp 7dfa2410 (oracle-build.txt).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

top level Models at the fix commit (YaRN log multiplier honored): PASS
before/ Models at baf46684 (generic 1 + 0.1 ln f rotary magnitude):        FAIL
The oracle logits were byte-identical in both runs (logits.sha256).
c2bc7dd2/ Models at c2bc7dd2 on the parity host, its own oracle run: PASS (evidence only,
not replayed; c2bc7dd2/README.txt).
Published-weights replay (the protocol's "what passes produces"): fixture
ministral3_3b_instruct_2512_q4_k_m (fixture.properties), replayed by
models-bench ArchitectureParityReplayIntegrationTest (./gradlew :models-bench:architectureParityTest)
from the committed prompts/, sequences.txt and records.txt.
