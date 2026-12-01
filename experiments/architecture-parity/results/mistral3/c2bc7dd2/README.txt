mistral3 re-run: Ministral-3-3B-Instruct-2512-Q4_K_M.gguf on the parity host.
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: c2bc7dd2f080909d87c2d5653881e7a7e01cb3e4 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9922, exact sequences 3/4, KL mean 2.019e-03 median 5.808e-04 p99 1.445e-02 max 1.768e-02, next-token NLL change +7.56e-03
  sequence 0: 32/32 top-1 agree, exact continuation, KL mean 2.950e-03 max 1.036e-02
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 4.179e-04 max 4.605e-03
  sequence 2: 32/32 top-1 agree, exact continuation, KL mean 2.136e-03 max 1.768e-02
  sequence 3: 31/32 top-1 agree, first disagreement after 569 tokens, KL mean 2.570e-03 max 1.569e-02

Evidence only. The replayed run is the top-level one (Models a5a5eaae, laptop oracle),
which the merged ArchitectureParityResultsTest pins; this subdirectory is not discovered
by ArchitectureParityResults, which lists only direct children of results/. Prompts are
byte-identical to the top level; the oracle's greedy continuation of sequence 2 differs
(different host CPU: oracle.json systemInfo), so sequences.txt and logits.sha256 differ.
