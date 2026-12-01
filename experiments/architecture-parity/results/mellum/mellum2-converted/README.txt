mellum (Mellum 2, converted): JetBrains/Mellum2-12B-A2.5B-Instruct Safetensors at
273d9c1c6882ac8e1562e5b7e043857d35a787b6, converted with convert_hf_to_gguf.py (bf16) and
quantized to Q4_K_M with llama-quantize, both at llama.cpp 7dfa2410 (the owner decision in
../../../README.md).
Converted file: 8071293664 bytes, sha256 c663a6258352d32cda2a85f5c9d95d12ed8294b9cee946ae23338fe93cd96884
(dump-meta.json models[0]; the same sha256 is printed by sha256sum in the host batch3.log).
Verdict: PASS (tokenization equal: 4 4; comparison.json lists no failures).
Models: c2bc7dd2f080909d87c2d5653881e7a7e01cb3e4 (clean work tree), as recorded in dump-meta.json source.revision.
Oracle: llama.cpp 7dfa2410 built CPU-only on the parity host (oracle-build.txt, oracle.json systemInfo).
Driver: tools/run_parity.sh, frozen thresholds (top-1 >= 0.95, mean KL <= 0.02, p99 KL <= 0.25).

compare.log, verbatim:
WARNING: Using incubator modules: jdk.incubator.vector
128 prefixes over 4 sequences: top-1 agreement 0.9609, exact sequences 2/4, KL mean 1.421e-02 median 3.368e-04 p99 1.704e-01 max 2.647e-01, next-token NLL change +2.53e-02
  sequence 0: 32/32 top-1 agree, exact continuation, KL mean 2.912e-02 max 1.740e-01
  sequence 1: 32/32 top-1 agree, exact continuation, KL mean 1.020e-04 max 1.030e-03
  sequence 2: 30/32 top-1 agree, first disagreement after 27 tokens, KL mean 2.791e-03 max 2.798e-02
  sequence 3: 29/32 top-1 agree, first disagreement after 57 tokens, KL mean 2.483e-02 max 2.647e-01

Evidence only: no fixture.properties, because a file we produced is not a published
artifact. The CI fixture for mellum is the publisher's Mellum2.1 GGUF in ../.
