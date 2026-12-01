A/A check of the parity oracle's weight-repack switch, llama.cpp 7dfa2410, CPU, same binary
(models-bench/oracle at fix/oracle-no-repack), same artifact (LiquidAI/LFM2.5-8B-A1B-GGUF
LFM2.5-8B-A1B-Q4_0.gguf @ 49c148317070), same prompts (the lfm2moe parity prompts), 32 tokens,
16 threads, context 4096. Host: Hetzner cpx62. Only LLAMA_ORACLE_NO_REPACK differs.

Over the 97 of 128 rows whose prefixes are identical in both runs (scored row by row; logits files
too large to commit, SHA-256 in logits.sha256):
  top-1 agreement 96/97, mean KL 0.00404, max KL 0.319, max |logit difference| 3.56
Greedy continuations: sequence 0 diverges at its first generated token (position 154); sequences
1-3 are identical.

What this means for the protocol: the oracle's own kernel layout moves single rows by up to
KL 0.32, above the p99 threshold of 0.25, and its mean by about a fifth of the 0.02 mean
threshold. A Models row compared against either layout carries that noise. It is recorded here,
not used to move any threshold (the thresholds are frozen). The no-repack oracle is used only for
qwen3next, whose 45 GB file needs a 40.5 GB CPU_REPACK buffer on a 30 GB host, and that row's
README says so.
