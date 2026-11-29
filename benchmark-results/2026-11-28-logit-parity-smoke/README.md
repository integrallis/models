# Logit parity and canary smoke, 2026-11-28 (#477)

**Smoke evidence for the instruments, not a qualification and not a measurement.** Everything
here ran on a shared, heavily loaded developer laptop: an i7-9750H, 6 cores / 12 threads, AVX2,
no AVX-512, macOS, with load averages of 50-100 during the runs (see `*.meta.json`,
`machine.loadAverageAtStart`). No timing in these files means anything. What the files show
is that the instruments agree with each other.

## Logit comparer against `Match`

- Model: `~/.jvllm/models/Qwen3-1.7B-Q8_0.gguf`, sha256
  `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`
  (`models/dump.json`).
- Oracle: llama.cpp `918fe468dbaae80bcdaf975c1b368023f2578ead`, built CPU-only with
  `GGML_METAL=OFF GGML_BLAS=OFF`. `llama.cpp/oracle-build.txt` records the binary digests.
- Prompts: `prompts/` from `logit-prompts --prompt-file models-bench/prompts/completion.txt
  --iterations 10`. These are the ten measured prompts of a benchmark run. Each prompt was
  decoded greedily for 64 tokens.
- Pure Java dump: `logit-dump` at revision `f023f786`. The 389 MB `logits.f32` files are not
  committed; their SHA-256 values are in `logits-f32-sha256.txt`.
- `Match`: `InferenceBenchmarkCli` on both engines, at revision `da3276d0` (clean tree). The
  pure-java run is `models.json`; the llama.cpp run is `llama.cpp.json`, against llama-server
  built at the same llama.cpp revision. `compare --logits` then wrote `comparison.md`.

| Check | Result |
| --- | --- |
| Rows | 640 prefixes over 10 prompts, each with a KL (`logits.json`) |
| Prompt tokenization | Models equal to llama.cpp on 10/10 prompts |
| SHA-256 output match | Trials 0, 1, 2, 5 (4/10) |
| Exact greedy continuation (logit comparer) | Sequences 0, 1, 2, 5 (4/10) |
| Top-1 agreement on the matched prompts | 64/64 on each |

Summary from `logits.json`: top-1 agreement 0.9813; KL mean 2.148e-03, median 6.841e-04,
p99 1.807e-02, max 1.014e-01; next-token NLL change +2.32e-03.

## Canary

`canary/laptop-forks1-summary.md` is `:backend-java:rerankerCanary -Pcanary.forks=1` on this
laptop against the released 0.5.22. Every speed metric was INCONCLUSIVE: pair noise was 36-40%,
so the run measured nothing, and the rule failed it as designed. Reranker scores and greedy tokens
were identical in all four rounds.
