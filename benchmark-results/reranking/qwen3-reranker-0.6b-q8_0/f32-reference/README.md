# Which Q8_0 path is closer to the unquantized model? (#355, #583 review)

This is a new, separately labelled measurement, added after the #583 review. It does not replace
the frozen parity result in `../README.md`: the two are reported side by side there.

## Why

The frozen check passed: tokens identical, rank order identical, and the largest |ΔP(yes)| against
llama.cpp 0.0167 against a 0.02 bound, on 18 pairs. A post-hoc probe by the reviewer then ran 54
new pairs through the same llama-server binary (`../posthoc-probe/`). On the 11 mid-range pairs
(llama.cpp P between 0.1 and 0.9) the largest |ΔP| was 0.0435, and 4 of the 11 exceeded 0.02.
Rank order was identical on 8 of 9 queries; the one miss was a near-tie at 0.0005. The difference
in yes/no logit margin ran from -0.20 to +0.31, with a sign that changed between sets.

Both runtimes run the same Q8_0 weights, so their difference alone cannot say which one is off.
An unquantized reference can.

## Protocol (written and committed before any reference score was collected)

**Quantity.** The yes/no margin at the prompt's last position, `m = logit(yes) - logit(no)`. The
score is `P(yes) = 1 / (1 + e^-m)`, so `m` carries the same information without compressing the
extremes.

**Pairs.** All 72: the 18 frozen pairs (`../pairs.json`), plus the reviewer's 30 (`../posthoc-probe/probe`)
and 24 (`../posthoc-probe/probe2`). Every arm scores exactly the token IDs that llama-server
produced for each pair (`llama-server-tokens.json` in each set). Ours equal those on every pair, as
measured in the frozen run and the probe. So the arms differ only in numerics.

**Arms.**
- **Reference:** `Qwen/Qwen3-Reranker-0.6B@e61197ed45024b0ed8a2d74b80b4d909f1255473`, the
  unquantized checkpoint, Apache-2.0. Its weights are stored as BF16 (310 tensors, read from the
  safetensors header before writing this) and are computed in float32. Runtime: Transformers
  4.51.3 (the version in its `config.json`), PyTorch 2.2.2, CPU, `eval()`, no grad,
  `AutoModelForCausalLM`. `m` is read from the full LM-head logits at the last position, for the
  `yes` and `no` token IDs. Those are rows 0 and 1 of the GGUF's `cls.output.weight` by
  construction (`conversion/qwen.py` `_get_cls_out_tensor`), and the script records their IDs.
- **Models (ours):** `GgufDecoderRerankingModel` on the Q8_0 GGUF. `m` is computed in double from
  our final hidden state and the dequantized `cls.output` rows.
- **llama.cpp:** `llama-server --rerank` at `2836c22f` on the Q8_0 GGUF, from its committed raw
  `relevance_score`, which is float32 `P(yes)`: `m = ln(P / (1 - P))`. A pair whose float32 P is
  exactly 0 or 1 has no finite `m`. Such a pair is left out of the llama.cpp arm, counted, and
  listed.

**Decision rule, frozen now:**
1. **Primary: which Q8_0 path is closer to the reference.** Compare the mean |m_arm - m_reference|
   over the pairs where both Q8_0 arms have a finite `m`. Our path counts as *at least as close as
   llama.cpp* if our mean is at most 1.10 times llama.cpp's. Otherwise it is *farther than
   llama.cpp*, and that is the result.
2. Also reported for each arm: the maximum |Δm|, the per-pair values, and how many of the 12
   queries keep the reference's rank order exactly.
3. **Logit-space tripwire for future runs of the llama.cpp parity gate:** |m_ours - m_llama.cpp|
   <= 0.5 on every pair. This bound is set after the review measured -0.20 to +0.31 on the same
   comparison. It is a regression tripwire chosen with that spread in view, not evidence of parity,
   and it is labelled that way wherever it is used.

**Not measured:** speed, and retrieval quality.

**Where it runs.** The shared laptop, locally. That is an exception to `docs/CAMPAIGN-RUNBOOK.md`,
which puts model downloads and oracle runs on bench hosts. It is acceptable here because the run
is free and parity-only, with no timing, and it is recorded as such.

## Results

Written after the run, from the committed raw files.
