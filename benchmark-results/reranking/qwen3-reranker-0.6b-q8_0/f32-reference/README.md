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

## Results (2027-01-01)

**Primary rule: our Q8_0 path is at least as close to the unquantized model as llama.cpp's.** Its
mean |Δm| is 0.1258, and llama.cpp's is 0.1433. Below is the head of `comparison.md`, which
`compare.py` generates from `reference-margins.json`, `models-margins.json` and the three
`llama-server-rerank.json` files. The full per-pair table is in `comparison.md`.

Pairs: 72. Both Q8_0 arms finite on 72; llama.cpp P exactly 0 or 1 on 0 [].

| arm | mean abs(m - m_ref) | max abs(m - m_ref) | queries in the reference's exact order |
|---|---:|---:|---:|
| Models (ours), Q8_0 | 0.1258 | 0.4313 | 10 of 12 |
| llama.cpp, Q8_0 | 0.1433 | 0.4059 | 11 of 12 |

Queries not in the reference's exact order (swapped pairs, with each arm's and the reference's margins):
- Models, probe / best way to learn a new programming language: docs 1/5: ref -7.385 vs -7.533 (gap 0.148), Models -7.408 vs -7.277; docs 3/5: ref -7.349 vs -7.533 (gap 0.184), Models -7.291 vs -7.277
- Models, probe / symptoms of vitamin D deficiency: docs 0/4: ref -3.399 vs -3.682 (gap 0.283), Models -3.468 vs -3.413
- llama.cpp, probe / symptoms of vitamin D deficiency: docs 0/4: ref -3.399 vs -3.682 (gap 0.283), llama.cpp -3.541 vs -3.441

Primary (frozen): ours 0.1258 vs 1.10 x llama.cpp 0.1433 = 0.1576 -> AT LEAST AS CLOSE AS llama.cpp.
Tripwire (set after the review; not evidence): max abs(m_ours - m_llama.cpp) = 0.3384, bound 0.5 -> within.

What the numbers show, and do not show:
- **Which path is closer.** On mean error ours is at least as close: its mean |Δm| is lower by
  0.0175 logits. The paired bootstrap 95% interval for that difference is [-0.0417, +0.0065]
  (10,000 resamples over pairs, seed 355, in `comparison.md`). The interval includes 0, so this
  does not show ours to be closer. On the single worst pair ours is farther: 0.431 against
  llama.cpp's 0.406. On exact rank order it keeps one fewer query in
  the reference's order, 10 of 12 against 11 of 12. Every swap, on either side, is between
  documents whose reference margins differ by 0.15 to 0.28 logits. Those are near-ties relative to
  the 0.13 to 0.14 mean error each Q8_0 path carries.
- **Attribution.** Both Q8_0 paths miss the unquantized model by about the same amount, 0.13 to
  0.14 logits on average and up to about 0.4. So the post-hoc |ΔP| against llama.cpp on mid-range
  pairs is within the error both Q8_0 paths carry, not a defect specific to either. *Believed, not
  isolated:* that the gap is two rounding paths through the same quantized weights, for instance
  ggml quantizing activations to Q8_0 inside its matmuls while we do not. This run did not test
  that mechanism.
- **Margin path and heads.** `head_rows_check.py` confirms that `cls.output.weight` rows 0 and 1
  are byte-identical to the `token_embd` rows of `yes` (9693) and `no` (2152), the IDs
  Transformers reports. So the reference reads exactly the two logits the rank head computes.
  `everyMarginIsTheLogitOfItsScoreAndWithinTheTripwireOfLlamaCpp` pins that our margin is read on
  `score()`'s path, and enforces the 0.5-logit tripwire against llama.cpp on all 72 pairs.
- **Tripwire.** |m_ours - m_llama.cpp| reaches at most 0.338 on these 72 pairs, inside the 0.5
  tripwire. The tripwire was set with the review's spread in view, as the protocol says.
- **Not shown:** anything about retrieval quality, on any dataset, or about speed.

Environment: the shared laptop, run locally (see above). The reference environment is Python 3.11,
torch 2.2.2, transformers 4.51.3 and numpy < 2, with the checkpoint's SHA-256 recorded in
`reference-margins.json`.
