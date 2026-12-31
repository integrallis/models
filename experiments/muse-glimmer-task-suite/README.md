# Muse Glimmer 1.5 task suite (#573)

**Protocol, frozen before any inference.** This commit fixes the tasks, the scoring, the arms, the
budgets and the decision rule. A result that fails the rule is recorded as a failure. The
thresholds, tasks and arms do not move after data.

## Why

The issue asks for a task suite frozen before inference: 20 executable Java coding/test tasks, 10
grounded questions including abstentions, and 10 structured-output or multi-turn tasks, with
existing qualified controls run on the same host. The architecture parity run
(`experiments/architecture-parity/results/muse-glimmer/`) shows next-token agreement with
llama.cpp over 32 tokens. It does not show that whole answers come out the same, or whether those
answers are any good. This suite measures both.

## Hypotheses

- **H1 (runtime).** On identical rendered prompts, Models' product route (`rust-ffm`) solves the
  same tasks as the publisher's recommended runtime, llama.cpp `llama-server`, running the same
  artifact.
- **H2 (quality, informational).** Muse Glimmer 1.5 30B solves at least as many coding tasks as
  the best of the two qualified controls below.

## Tasks

`tasks.json`, suite id `muse-glimmer-573-v1`, 40 tasks, authored for this suite. The tasks are not
drawn from a public benchmark, so no published number is comparable to these results.

- **20 `coding`.** Each prompt asks for one Java class with exact signatures. Each task has a
  `SolutionTest` main that asserts behaviour, including edge cases. `reference/` holds one
  solution per task. `TaskSuiteScorerTest` proves, with the real compiler, that every test passes
  its reference and fails an empty class.
- **10 `grounded`.** Each is a context passage and a question. Seven are answerable, scored on the
  required facts. Three are not answerable and must be answered with exactly
  `INSUFFICIENT_CONTEXT`.
- **6 `structured` and 4 `multi-turn`.** The structured tasks ask for one JSON object with
  expected values. The multi-turn tasks have a fixed prior assistant turn in the history, and
  their final answer must contain the remembered fact.

The scoring rules are in `models-bench` `TaskSuiteScorer`: compile and run (20 s limit, separate
JVM), required facts, JSON field values, and required strings. They score the user-visible text,
`ChatTemplate.visibleText`. Each task has a fixed output budget in `maxTokens`: 768 for coding,
128 for grounded, 160 for structured and 96 for multi-turn.

## Arms

All arms run on one host in one session. Decoding is greedy (temperature 0). The context is 4096
tokens.

| Arm | Artifact | Runtime | Template |
| --- | --- | --- | --- |
| `muse-models` | Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf @ 916bf4e6737f | Models `rust-ffm`, `RuntimeTextGenerationModel` (the route applications use) | `muse-glimmer-answer` |
| `muse-llama-server` | same file | llama.cpp `llama-server` at the parity oracle's revision, `/completion` with the identical rendered text | `muse-glimmer-answer` |
| `control-gemma4` | `ggml_org_gemma_4_26b_a4b_it_gguf_q4_k_m` (catalog, qualified on `general`) | Models `rust-ffm` | `gemma4` (its catalog template) |
| `control-llama31` | `llama_3_1_8b_instruct_q4_k_m` (catalog, qualified on `general`) | Models `rust-ffm` | `llama3` (its catalog template) |

`muse-glimmer-answer` opens the final message to the user, so Muse answers without reasoning,
within the same budget as the controls. That choice is fixed here and is not tuned afterwards. A
reasoning arm, `muse-glimmer` at the publisher's default xhigh, is out of this protocol: the
budgets above could not hold its reasoning, and raising them for one arm would change the
workload.

## Decision rule

- **H1** holds when, in every category, the `muse-models` pass count differs from the
  `muse-llama-server` pass count by at most `max(1, ceil(0.1 * category size))`: 2 for coding, 1
  for each other category. Task-level disagreements are listed either way.
- **H2** is read off the pass counts and reported as measured, a null included. It is not a
  catalog gate. Catalog qualification is the RAG two-arm run under `docs/CAMPAIGN-RUNBOOK.md`.

**Kill criterion.** If H1 fails, Models is not claimed to execute Muse Glimmer at task level as
llama.cpp does. The disagreeing tasks are then diagnosed, by rerunning their prompts through
`logit-dump` against the llama.cpp oracle, before any quality claim is made.

## Host and timing

The suite measures quality, not time. It runs on the shared-vCPU Hetzner cpx62. The wall times in
the generation files are development-only and are never a qualifying timing.

## Reproduce

```
models-bench task-suite-generate --tasks tasks.json --model MODEL.gguf --backend rust-ffm \
  --template muse-glimmer-answer --label muse-models --output results/muse-models.jsonl
llama-server -m MODEL.gguf -c 4096 -np 1 -t 16 --port 18090 &
models-bench task-suite-generate --tasks tasks.json --backend llama-server \
  --endpoint http://127.0.0.1:18090 --template muse-glimmer-answer --label muse-llama-server \
  --output results/muse-llama-server.jsonl
models-bench task-suite-score --tasks tasks.json --generations results/ARM.jsonl \
  --output results/ARM.score.json
```

## Results

`results/RESULTS.md` is generated by `summarize.py` from the committed score and generation
files. H1 holds. H2 does not hold. The suite turned out to be close to its ceiling for three of
the four arms, so it separates runtimes better than it separates models. That was learned from
the data and changes nothing above.
