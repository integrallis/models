# Dedicated-box measurement campaign: #492, #482, #490, #481, #398

**Status: protocol frozen before any data.** This directory holds no results yet. Everything below
was written, and committed, before the first measured round. A change to a hypothesis, an arm, a
metric, a decision rule or a kill criterion after data exists is a protocol deviation. It gets
recorded as one here, beside the data, and it does not get applied quietly.

`run.sh` is the executable form of this protocol. If the script and this README disagree, the README
is the record, and the disagreement is a defect to report.

## Host and how to run

- **Host:** one dedicated Hetzner `ccx33` (8 dedicated AMD EPYC vCPU, 32 GB), fresh Ubuntu 24.04,
  root shell. Nothing else runs on it during the campaign.
- **Clone:** `github.com/integrallis/models` at the commit of this PR's head. `run.sh` checks that
  the clone's HEAD differs from `61e3752f` (origin/main at freeze time) only in this directory and
  in the test-only per-item output described under q490, and refuses to run otherwise.
- **Code per question.** Each question names the commit it measures:
  - q482 and q490 measure the clone's HEAD.
  - q492 measures two pinned commits.
  - q398 measures the PR #533 head, pinned in `run.sh`. `Q398_REF=<sha>` overrides the pin.
  - q481 measures the PR #526 head, pinned in `run.sh`. `Q481_REF=<sha>` overrides the pin, and
    the override is recorded in `raw/q481/arms.txt`. Measuring any other commit is a protocol
    deviation.
  - Every commit is checked out as its own detached worktree, fetched from `origin` if the clone
    lacks it.
- **Run:** `bash benchmark-results/2026-12-dedicated-box/run.sh <question>`, one question at a time,
  or `run.sh all`, which runs q482, q481, q490, q492 and q398. Each question runs
  `setup` first. `setup` is idempotent. Rerunning a question keeps every round whose raw output is
  complete and runs only the missing ones.
- **Raw output:** `raw/<question>/`, plus `raw/host.txt`. Each question also writes its own
  `host.txt`. `raw/<question>/summary.md` and `summary.json` are generated from the raw files by the
  analysis in `run.sh`. No number is typed by hand.
- **Arms are separate clean worktrees** under `/opt/models-campaign/arms/`, one per arm or question,
  created with `git worktree add --detach`. Raw output lands in the clone. The measured trees stay
  clean, so `RunProvenance` accepts them without `--allow-dirty`, and a native library built for
  one question cannot leak into another question's JVM.

### What `setup` installs

- **apt:** `build-essential` (cc and ld for cargo), `git`, `jq`, `curl`, `zstd`, `python3`,
  `ca-certificates` and `procps`, plus `libfreetype6` and `fontconfig` for the AWT PNG encoding in
  the LLaVA test.
- **JDK:** Temurin 25.0.3+9 from the Adoptium tarball, SHA-256 pinned. Every Gradle toolchain in
  the repository is Java 25, so JDK 21 is not installed.
- **Rust:** `rustup-init` 1.28.2 (SHA-256 pinned) and toolchain 1.96.0, the root
  `rust-toolchain.toml`. Only q482 needs it, for `:backend-native:cargoBuildRelease`.
  - The PTX nightly is **not** installed. models-bench is the only module that depends on
    backend-cuda, so q482 builds it with `-x :backend-cuda:compilePtx -x
    :backend-cuda:preparePtxResources`. Nothing measured here touches CUDA.
- **Stopped for the campaign:** `unattended-upgrades` and the apt timers, so that package activity
  cannot land inside a measurement window.

### Host facts recorded at run time

`host.txt` records:

- UTC date and the smoke flag
- the clone's HEAD, plus the SHA of every arm in `arms.txt`
- `uname -a`, `/etc/os-release`, `lscpu`, `nproc` and `free -b`
- the transparent-hugepage mode, the load average and `df`
- `java -version` and `rustc +1.96.0 --version`

Each q482 report also embeds the provenance `InferenceBenchmarkCli` records: `.meta.json`, with the
source revision and dirty flag, the model SHA-256 and the JVM arguments.

### Pinned inputs (all verified by SHA-256 before use; a mismatch is fatal)

| input | source | sha256 |
|---|---|---|
| LLaVA 1.5 7B Q4_K_M | `second-state/Llava-v1.5-7B-GGUF` @ `ffb5e9a1a317…` | `2687b20a…28a75bf` |
| LLaVA 1.5 7B mmproj f16 | same revision | `50da4e5b…775d9b1` |
| Qwen2.5-1.5B-Instruct Q4_K_M | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` @ `91cad511…` | `6a1a2eb6…4e9407e` |
| Qwen3-1.7B Q8_0 | repository registry `qwen3_1_7b_q8_0` (`downloadQwen317BQ80Model`) | `061b54da…590cb1a` |
| TREC 10 test set (Li and Roth 2002) | `cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label` | `033f22c0…0d0e8e` |
| SNIPS 2017 validation, 7 intents | `sonos/nlu-benchmark` @ `b86ac7f1…`, `2017-06-custom-intent-engines/<I>/validate_<I>.json` | per file, in `run.sh` |

Qwen2.5-1.5B-Instruct is **not** in `model-fixtures.properties`, which has only the Coder and Math
1.5B variants. It is fetched from the official Qwen repository at a pinned revision. Its LFS SHA-256
was read from the Hugging Face API, and it matches a local copy.

### Rules that apply to every speed question

- **ABBA with `AbbaRule`.** Run `models-bench/.../AbbaRule.java` from the clone through the Java
  source launcher, so the rule has one implementation. Its inputs are four rounds of samples in
  A, B, B, A order. It takes the median of each round, and baseline = mean(A₁, A₄), candidate =
  mean(B₂, B₃).
  - **noise** = the larger relative spread within the A pair or within the B pair.
  - **regression** = candidate / baseline − 1.
  - The verdict is INCONCLUSIVE when noise > 5%. Otherwise it is PASS when regression ≤ max(2%,
    2 × noise), and FAIL above that. All the metrics here are lower-is-better times.
- **Speedup** = 1 / (1 + regression), with A as the baseline.
- **One JVM per round.** Every round is a fresh process. q482 runs the installed launcher directly.
  q492 runs a single Gradle `--no-daemon` invocation with `--rerun`, because without it Gradle
  serves an identical test invocation from its up-to-date check and nothing gets measured.
- **Quiet host.** Before every round, `run.sh` waits up to 15 minutes for the 1-minute load average
  to fall to 1.0 or below. It records the load it started at, in `*.load.txt` or `load.txt`.
- **Observable arms.** Each arm proves the route it took, as described per question. A round whose
  route check fails invalidates the comparison. It is not dropped from the comparison.
- **A failure is the result.** A crash, a timeout or a failed gate stops that question. The exact
  error is recorded under `raw/<question>/` and nothing is substituted. No question reruns inside
  this campaign to chase a better noise figure. A rerun would be a new campaign with its own
  frozen protocol.

---

## q492: batched session image prefill (#497) vs the row path it replaced

**Hypothesis.** Routing a session's image rows through the ragged session-batch layers (#497) makes
the real LLaVA 1.5 7B image-prefix prefill faster than the one-row-per-position path from #425.

**Arms.** Both arms run the same JDK, the same Gradle task and the same task-defined JVM settings
(8 GB heap), on the same host.

- **A (baseline, row path):** `166007980e79e2fb10201eb1de4148269a1560a4`, the first parent of
  #497's merge commit. That parent is #496, which descends from the `700e6f80` base the 2026-11-28
  README names.
- **B (candidate, batched):** `92e9296eedd62a95f5c71df35fb1ce59d196fde8`, #497.
- Between A and B, the main sources differ only in `LlamaForwardPass` and in javadoc.

The brief proposed `700e6f80` against the campaign commit. That pair was not used:

- From `700e6f80`, the comparison would also include #496.
- The campaign commit adds ten more backend-java main-source changes, among them #498, #499 and
  #503.
- It also adds #520's native-route test wiring.

Any of these could move the time. The pair used here isolates #497.

**Cell.** `:backend-java:llavaPortablePrefixIntegrationTest`
(`LlavaRealModelPortablePrefixIntegrationTest`) on the pinned weights:

- The prefix is "USER: " + one 336×336 synthetic PNG + "\nWhat is in the image? ASSISTANT:". That
  is 595 positions, 576 of them image rows.
- The cell prints `donorPrefillMs` and `recomputeMs`. Each times the full prefix prefill on its own
  backend instance: tokens, then the CLIP encoder and projector, then the session image rows, then
  tokens.
- No cheaper cell exists that times only `prefillEmbeddings(Session, …)` on real weights, and none
  was written for this campaign. Adding harness code to both arms would make the arms differ from
  the commits they name.

**Command per round.** Run in the arm's worktree:

```
./gradlew --no-daemon --console=plain --stacktrace --offline \
  :backend-java:llavaPortablePrefixIntegrationTest --rerun \
  -Dmodels.fixtures.llavaText=$HOME/.jvllm/models/llava/llava-v1.5-7b-Q4_K_M.gguf \
  -Dmodels.fixtures.llavaProjector=$HOME/.jvllm/models/llava/llava-v1.5-7b-mmproj-model-f16.gguf
```

Before the rounds, each arm runs the same task once online with the weights withheld. The cell
skips at its assumption. This builds the arm and resolves every dependency, so that the measured
rounds can run `--offline`.

**Order, repetition and warmup.**

- One ABBA block: A, B, B, A. That is four JVMs.
- Each round yields two samples, `donorPrefillMs` and `recomputeMs`, so each arm has four samples.
  `AbbaRule` takes the median of each round's two samples.
- There is no warmup round. A single prefill lasts tens of minutes, while JIT compilation settles
  in seconds. The second sample in each JVM shows any first-run effect, and that difference is
  reported.

**Metric.** Prefix prefill wall time in milliseconds (lower is better). Because the metric includes
the CLIP encoder and the text tokens, which are the same code in both arms, it understates the
speedup of the image-row step alone. It measures what a user of the session waits for.

**Route checks (gates).** `jstack` samples every Gradle test worker every 600 s. The counts go to
`frames.json`, and the dumps to `jstack.tar.zst`. A round is valid only if all of the following
hold:

- JUnit reports 1 test, 0 skipped, 0 failures and 0 errors.
- The `LLAVA-PORTABLE` line reports 595 positions, 576 image rows and 623,902,939 payload bytes,
  with `identicalToDonor=true` and `identicalToRecompute=true`.
- No sample shows a frame in `backend.nativekernel`, and the native library is absent from the
  worktree.
- In arm B, at least one sample is in `LlamaForwardPass.prefillSessionEmbeddingsBatched`. In arm A,
  no sample is.

**Decision rule.**

- If any gate fails, the comparison is INVALID.
- If the `AbbaRule` verdict is INCONCLUSIVE (noise > 5%), no speedup is claimed.
- Otherwise, if speedup ≥ 1.10, the claim is "the batched session image prefill is `<speedup>`×
  faster on this host, for this cell". If speedup < 1.10, the null result is published: no speedup
  of 10% or more on this host. A speedup below 1, meaning B is slower, is reported as a regression.

**Kill criterion.**

- Any round that fails, is killed by its 8-hour timeout, or fails a gate stops q492.
- The four-round block is not extended. If noise exceeds 5%, the result is INCONCLUSIVE, and it is
  not rerun inside this campaign.

**What the data cannot show.**

- One host (EPYC Milan, AVX2, 8 vCPU), one image size (576 rows), one model.
- Other thread counts, other prefill-capacity settings, the native-kernel route and Apple Silicon.
- Nothing about exactness. That is #497's own tests and the gate above.
- Nothing about the default sequence's (non-session) image prefill.

**Expected wall time: 5 to 11 h.**

- Two arm builds take about 10 to 15 min.
- The only prior times are two single runs on a developer laptop (i7-9750H) with unrecorded load:
  - row path, 6,418,580 ms per prefill (2026-11-26)
  - batched path, 2,985,318 ms per prefill (2026-11-28)
- Each round runs two prefills plus model loads, so a round takes about 3.6 h on the row path and
  about 1.7 h batched. The block then takes about 10.6 h at laptop speed.
- The estimate assumes that 8 dedicated Milan vCPUs run this at 1.0 to 2.0 times the laptop's speed.
  That is an assumption, not a measurement.

---

## q482: should `PureJavaBackend.load(Path)` take the bundled native kernel by default?

**Hypothesis.** On x86, the bundled Rust batched projection kernel speeds up prompt prefill enough
to justify making it the default for `load(Path)`, without slowing decode.

**Arms.** Both arms come from one build at the clone's HEAD and run in the same process image:
JDK 25, `-Xms8g -Xmx8g`, and the launcher's `--add-modules jdk.incubator.vector
--enable-native-access=ALL-UNNAMED -XX:NativeMemoryTracking=summary`. The thread count is the
JVM's processor count, 8.

- **A (baseline):** `--backend pure-java`, which is `PureJavaBackend.load(Path)` with
  `GgufBatchedMatrixKernel.none()`.
- **B (candidate):** `--backend rust-ffm`, which is `RustFfmBackend.load(Path)`, that is,
  `PureJavaBackend.load(path, config, RustGgufBatchedMatrixKernel.open(bundled library))`. This is
  the same kernel-taking overload the ModelJars route uses.

**Build.** In the q482 worktree:

```
./gradlew --no-daemon :models-bench:installDist -PmodelsBenchNative=true \
  -x :backend-cuda:compilePtx -x :backend-cuda:preparePtxResources
```

The build runs with `--no-daemon`, so no Gradle process outlives it, and the worktree must still be clean afterwards.

**Command per round.**

```
JAVA_OPTS="-Xms8g -Xmx8g" MODELS_BENCH_OPTS=-Dmodels.bench.sourceTree=<worktree> \
  models-bench/build/install/models-bench/bin/models-bench \
  --backend pure-java|rust-ffm --model $HOME/.jvllm/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --prompt-file raw/q482/prompt.txt --max-tokens 32 --warmups 2 --iterations 10 --context 2048 \
  --output raw/q482/round-NN-<arm>-<backend>.json
```

- **Prompt:** the fixed English text in `run.sh`, written to `raw/q482/prompt.txt`. With the CLI's
  per-trial nonce prefix (`sha256-nonce-prefix-v1`), one smoke trial reported 320 input tokens on
  the Qwen2.5 tokenizer. Each report's `inputTokens` records the exact count per trial.
- **Decoding:** greedy (temperature 0, top-k 1, seed 42), with at most 32 new tokens.

**Order, repetition and warmup.**

- Two ABBA blocks: A B B A A B B A, so 8 JVMs.
- Each round runs 2 warmup trials and then 10 measured trials. A round's value is the median of
  its 10 trials.

**Metrics** (per trial, lower is better):

- **Prefill time:** `inputTokens × 1000 / prefillTokensPerSecond`, in ms. The rate is the
  backend's own prefill timer, so tokenization and decode are excluded.
- **TPOT:** `1000 / decodeTokensPerSecond`, in ms.

**Route checks (gates).** The `native-batched-matrix-kernel` diagnostic (added in #498) must be
`DISABLED` in every A round and `ENABLED` in every B round, and every trial must succeed. Whether
the two arms generate the same text is reported but is not part of the decision.

**Decision rule** (speed gate for a default change):

- **CHANGE DEFAULT** only if, in **each** of the two blocks, all of the following hold:
  - the prefill `AbbaRule` noise is ≤ 5%
  - the prefill speedup is ≥ 1.10
  - the TPOT `AbbaRule` verdict is PASS. That means noise ≤ 5% and decode is not slower by more
    than max(2%, 2 × noise).
- **KEEP DEFAULT** if both blocks have noise ≤ 5% on both metrics, and each block shows either a
  speedup below 1.10 or a TPOT FAIL.
- **INCONCLUSIVE**, with no default change, in any other case, including blocks that disagree.

Passing this gate is necessary for a default change, not sufficient. The native route refuses
portable-prefix transfer by design (`MATRIX_KERNEL_UNSUPPORTED`, #520). Discovering the kernel by
default would therefore change what `load(Path)` callers can do, and that is an owner decision this
campaign does not make.

**Kill criterion.** Any failed round, a timeout (1 h per round) or a failed route gate stops q482
with the error recorded. The blocks are not extended.

**What the data cannot show.**

- Apple Silicon, where the partner's 95 against 280 tok/s comparison was made.
- Any other model, quantization, prompt length or thread count, and long contexts.
- Whether a gap to llama.cpp remains. llama.cpp is not an arm here.
- Library discovery and packaging behaviour when the platform jar is absent.

**Expected wall time: 25 to 45 min.**

- The rustup toolchain, the cargo release build of backend-native and installDist take about 10 to
  20 min.
- The 8 rounds take about 15 to 25 min. That figure assumes pure-Java prefill of 40 to 80 tok/s for
  a 1.5B Q4_K_M on 8 Milan vCPU, which comes from two sources:
  - the partner's ~95 tok/s on an M1 Pro
  - 46 to 52 prompt tok/s for Qwen3-0.6B Q4_0 on a ccx33 in `2026-09-08-flattened-ragged-prefill`
- At those rates a trial takes about 8 s, and a round of 12 trials about 2 min.

---

## q490: calibration of the fitted DecisionArtifact path through Spring AI, on published data

**Hypothesis.** The opt-in fitted `DecisionArtifact` path (#506) is better calibrated than the
letter path on the sealed split. Calibration is measured as ECE with 15 equal-width bins, the
definition in `Calibration.expectedCalibrationError`.

**Arms.** These are paired on the same sealed items, in the same JVM and the same run:

- **letter:** `ModelsSpringAiDecisionModel` with the question unregistered.
- **fitted:** the same model with the released artifact registered under the question's name.

Both are produced by `RealModelSealedSetCalibrationIntegrationTest`, through
`SealedSetCalibration.run`. The model is Qwen3-1.7B Q8_0 on `PureJavaBackend.load(Path)`. The
trainer is `LogisticHeadTrainer(400, 0.1, 1.0)` and the split seed is 20261128. The split is
60/20/20 train/calibration/sealed.

**Corpora.** One test run each, on the full corpus with no `calibrationLimit`:

- **TREC 10:** 500 questions, so 100 sealed.
- **SNIPS 2017:** the validation sets, 7 intents × 100 = 700 utterances, so 140 sealed.

**Commands.** Run in the q490 worktree, once with `<corpus>` = `trec` and once with `snips`:

```
./gradlew --no-daemon :models-spring-ai:decisionCalibrationIntegrationTest --rerun \
  -Dmodels.fixtures.calibrationCorpus=<corpus> \
  -Dmodels.fixtures.trecLabels=/opt/models-campaign/corpora/trec/TREC_10.label \
  -Dmodels.fixtures.snipsDirectory=/opt/models-campaign/corpora/snips \
  -Dmodels.fixtures.calibrationItemsOut=raw/q490/<corpus>/items.tsv
```

**Code change in this PR, test-only.** The test printed only aggregate ECEs, and a bootstrap
confidence interval needs per-item values. This PR adds `-Dmodels.fixtures.calibrationItemsOut`:

- `SealedSetCalibration` writes one TSV row per sealed item: the outcome, and for each path the
  predicted label, the exact confidence the ECE bins, correctness and the full probability vector.
- `models-spring-ai/build.gradle.kts` forwards the property.
- Nothing else in the test or in the production code changes.

**Metric and interval.**

- For each corpus, the script recomputes letter ECE and fitted ECE from `items.tsv`, using a
  transcription of the repository's ECE.
- **Consistency gate:** the recomputed values must reproduce the test's printed ECEs, within
  5e-5 for the letter ECE (printed to 4 dp) and 5e-7 for the fitted ECE (printed to 6 dp).
  Otherwise the corpus is INVALID.
- **Interval:** a paired percentile bootstrap of D = letter ECE − fitted ECE over sealed items,
  with 10,000 resamples and `random.Random(20261201)`, giving a 95% CI.
- Accuracies and n are reported beside it.

**Decision rule.**

- Per corpus:
  - If the 95% CI of D lies entirely above 0, the claim is "the fitted path is better calibrated
    than the letter path on <corpus>, for this model".
  - If it lies entirely below 0, the opposite claim is published.
  - Otherwise there is no calibration claim.
- A claim that holds without naming a corpus requires the "better" verdict on **both** corpora.

**Gates and kill criterion.**

- The test's own assertions must pass: the fitted path through Spring reproduces the direct
  artifact bit for bit on every sealed item, and the shared-prefix arm's maximum |diff| is below
  1e-4.
- JUnit must report 0 skipped.
- A failure, a skip, or a timeout of 30 h per corpus stops q490 with the error recorded.

**What the data cannot show.**

- **Training variance.** One model and one split seed. The bootstrap resamples sealed items only,
  so it does not capture the variance from refitting the head on a different split.
- **Small samples.** n = 100 and 140 are modest, and ECE is biased upward at small n. The paired
  difference shares that bias, but does not remove it.
- **The yes/no (`Noul`) path.** Both corpora are choice questions.
- **Other bin counts or calibration metrics.**
- **Whether letter-path confidence is useful in other ways.**
- **The released artifacts** `squad2-noul` and `cuad-noul`, which are not exercised here.

**Expected wall time: 6 to 12 h for both corpora. This is the least certain estimate.**

- The test works through one forward read per harvested item. On top of that, each sealed item
  gets a letter ask, a fitted ask, a direct read and a shared-prefix ask. That comes to about
  900 reads for TREC and about 1,260 for SNIPS, each of 100 to 250 tokens.
- At 15 to 30 tok/s pure-Java prefill for a 1.7B Q8_0 on 8 Milan vCPU, a read takes 5 to 15 s, so
  TREC takes 1.5 to 4 h and SNIPS 2 to 5 h. The rate is the ccx33 Qwen3-0.6B figure scaled by
  parameter count.
- The only direct measurement points much higher: 50 TREC items, 15,841 s, on a laptop at load
  average 6 to 8 (`2026-11-28-spring-ai-fitted-decision-artifact`). That is about 176 s per read.
- If the box is only 3× faster than that laptop, TREC would take about 15 h and SNIPS about 21 h.
  The 30 h per-corpus timeout covers that case.

---

## q481: pool sizing by compute threads (#481, PR #526)

**Hypothesis.** Sizing the encoder, pure-Java DeBERTa reranker and native GLiNER pools by
`VectorUtil.computeThreads()` (performance cores, then physical cores, capped by
`availableProcessors()`) loses nothing against the pre-#481 counts on this 8-vCPU host. The pre-#481
counts are `availableProcessors()` for the encoder and `p > 4 ? p - 2 : p` for DeBERTa and GLiNER.

**Code.** The PR #526 head, `26c9ce9662a11c3756f7661cfbd052fc6dcaa638` (branch
`feat/481-pool-sizing`, parent `61e3752f`), not main. Both arms come from that one build, and the
code path is the same in both. Only the pool's thread count differs:

- `arm=default` clears the pool property, so the pool takes the PR's default.
- `arm=legacy` sets the property to the pre-#481 formula.

**Fixtures.** All are pinned and hash-checked:

- EmbeddingGemma-300M Q8_0, `ggml-org/embeddinggemma-300M-GGUF` @ `0f741b5a…`, sha256 `b5ce9d77…`.
  Only bidirectional embedders reach `EncoderForwardPass`.
- mxbai-rerank-xsmall-v1, fetched by the PR's own `scripts/download-mxbai-reranker-fixture.sh`
  (revision `b5c6e9da…`, with size and SHA-256 per file).
- GLiNER2.5-Decide, `fastino/GLiNER2.5-Decide` @ the revision in
  `experiments/gliner25-decide/snapshot.json`, with SHA-256 per file.

**Build.** `./gradlew :backend-native:cargoBuildRelease :models-bench:jmhJar`, with the two PTX
tasks excluded as in q482.

**Command per benchmark.** Run in the q481 worktree, for `<B>` in `EmbeddingEncoderPoolBenchmark`,
`DebertaRerankerPoolBenchmark` and `GlinerPoolBenchmark`:

```
java -jar models-bench/build/libs/models-bench-<version>-jmh.jar "bench.pools.<B>" \
  -jvmArgs "--add-modules jdk.incubator.vector -Xms2g -Xmx8g -XX:+UseG1GC" \
  -jvmArgsAppend "--enable-native-access=ALL-UNNAMED -Dmodels.native.kernels.library=<lib> \
   -Dmodels.bench.embeddingModel=<eg300> -Dmodels.bench.rerankerDirectory=<mxbai> \
   -Dmodels.bench.glinerSnapshot=<gliner>" \
  -rf json -rff raw/q481/<B>.json
```

The `-jvmArgs` line is the `jvmArgs` of the `jmh` block in `models-bench/build.gradle.kts`, which
the Gradle `jmh` task passed to each fork. The results are written to `raw/q481/<B>.json`, next to
the log. See deviation 1 for why this is not the Gradle `jmh` task.

**Repetition.** The benchmarks' own annotations apply: average time in ms/op, 3 forks × (3 × 5 s
warm-up + 5 × 10 s measurement) per parameter combination. The cells are:

- `embedOne` × sentences {2, 8, 32}
- `pair` and `batchOfSix`
- `classify`

Each cell is run for both arms. JMH runs the `default` forks and then the `legacy` forks. The arms
are **not** interleaved ABBA-style, so slow drift on the host would favour one arm. The quiet-host
wait applies before each benchmark.

**Route check.** Each fork prints
`pool-sizing-481 pool=… arm=… <property>=<n> availableProcessors=… computeThreads=…`. Both arms
must resolve to one consistent count each. If the two counts are equal on this host, that pool
yields **NO DATA here**, not a pass.

**Decision rule** (from the PR, frozen). For each cell, `default` is *slower beyond the error bars*
if `default.score − default.error > legacy.score + legacy.error`, using JMH's 99.9% score error.

- A pool keeps the new default on this host only if none of its cells is slower beyond the error
  bars.
- Any such cell means that pool's default reverts, with the legacy formula placed inside
  `ComputeThreads`.

**Not covered.** #481 also requires no loss on a hybrid P/E-core host, the i9-14900HX. This
campaign has no such host. A "no loss" here satisfies only the 8-core half of the gate, and the PR
must not merge on this campaign alone.

**Kill criterion.** A failed build, a failed benchmark, a 2 h timeout per benchmark or a failed
route check stops q481 with the error recorded.

**What the data cannot show.**

- Hybrid hosts.
- Other models of each kind.
- Concurrency with other pools.
- Soprano TTS and the bare `NativeKernelLibrary.open` change, which have no benchmark here.
- On this host specifically: if `computeThreads()` equals `availableProcessors()` (for example,
  when the VM reports one thread per core), the encoder pool shows NO DATA.

**Expected wall time: 1 to 1.5 h.**

- Builds take about 15 min.
- The measurement takes about 50 to 60 min: 12 cells × 3 forks × 65 s is about 39 min, plus fork
  start-up and model loads.

---

## q398: KV-aware routing, local phase (#398, PR #533)

**This campaign does not restate the protocol.** PR #533's own frozen protocol, `kv-routing-local-v1`,
at `benchmark-results/2026-11-30-kv-routing-qualification/README.md` in the measured commit, is the
record. It owns the hypothesis, traces, arms, controls, metrics, decision rule and kill criterion,
as well as what the phase cannot test. In brief:

- The runner runs 5 ABBA blocks (static, kv-aware, kv-aware, static) plus three control arms, per
  trace, on two replicas of Qwen3-0.6B Q4_0.
- `QUALIFIED` requires at least 10% lower p90 TTFT on turns ≥ 1, at ≤ 5% noise, on MT-Bench or BFCL
  base. It also requires every guard to hold on every trace.
- That README and `KvRoutingComparisonCli` are authoritative where they differ from this summary.

**Code.** The PR #533 head `60ce94afffd54ff0f837bdcf55b8fb485405ef5f` (branch
`feat/398-397-kv-routing`, parent chain to `61e3752f`). `Q398_REF=<sha>` overrides it, for example
with the merge commit once #533 is on main. The override is recorded in `raw/q398/arms.txt`.

**Commands.** These are run verbatim in the q398 worktree. The only addition is the q482 PTX
exclusion, because models-bench depends on backend-cuda.

```
./gradlew --no-daemon :backend-java:downloadQwen306BQ40Model
./gradlew --no-daemon -x :backend-cuda:compilePtx -x :backend-cuda:preparePtxResources \
  -PmodelsBenchNative=true :models-bench:installDist
benchmark-results/2026-11-30-kv-routing-qualification/run-local-phase.sh \
  /opt/models-campaign/kv-routing-workloads /opt/models-campaign/kv-routing-local-v1-<UTC stamp>
```

**Output.** The runner fetches and verifies its own traces and applies its own stop rules: the
first failed or invalid arm, or `MAX_HOURS=14`. It ends with `kv-routing-compare`, which writes
`verdict.json`. `run.sh` then copies the whole output directory to `raw/q398/run/`, failures
included. That covers the reports, `*.meta.json`, logs, `RUN.txt`, `STOPPED` and `verdict.json`.
The runner's console goes to `raw/q398/runner.log` and its exit status to `runner-exit.txt`. A
recorded run is never retried by `run.sh`: as the PR's README says, a rerun is a new commit and a
new output directory.

**Expected wall time: up to 14 h**, bounded by the runner's own `MAX_HOURS`. Builds add 15 to
20 min. There is no rate estimate:

- The runner covers 105 arms: 3 traces × 5 blocks × 7 arms.
- PR #533's own laptop BFCL arm did not finish under load.
- If the cap is reached, the runner writes `STOPPED`, and the verdict is `INVALID`. That is the
  result.

**Smoke.** The runner needs bash ≥ 4 and has frozen constants, so the smoke instead does three
things: it builds the arm, fetches the traces through `fetch-workloads.sh`, and runs one debug arm
(MT-Bench, 1 conversation, 4 tokens), as the PR's README allows.

---

## Total expected wall time for `run.sh all`

| step | estimate |
|---|---|
| setup (apt, JDK, rustup, Gradle distribution, first dependency resolution) | 15 to 30 min |
| q482 | 25 to 45 min |
| q481 | 1 to 1.5 h |
| q490 | 6 to 12 h; up to about 36 h if the laptop pilot's rate applies |
| q492 | 5 to 11 h |
| q398 | up to 14 h (its runner's own cap) plus 15 to 20 min of builds |
| model downloads (about 7.6 GB from Hugging Face) | 5 to 20 min |
| **total** | **about 20 to 40 h; worst case about 64 h** |

The estimate rests on three things:

- the two laptop prefill times for q492, scaled by an assumed 1 to 2× box-to-laptop speed ratio
- for q490, an operation count, at rates scaled from a September ccx33 prefill measurement of a
  smaller model, bounded above by the laptop pilot
- the partner's and the ccx33 Qwen3-0.6B throughputs, for q482

For q481, the JMH annotations fix the measurement time. Only fork start-up and builds are
estimated.

None of these is a measurement of this code on this box. The smoke run below was made on a
developer laptop at a load average of about 900, so its times are unusable for estimates.

## Smoke test (not a result)

`SMOKE=1 CAMPAIGN_WORK=<dir> run.sh <question>` runs each question's whole path at its tiniest
configuration and writes under `<dir>/smoke-raw`, never under `raw/`:

- **q482:** one block, 0 warmups, 1 iteration, 4 tokens.
- **q490:** `calibrationLimit=10` per corpus and 200 resamples.
- **q492:** both arms built, and the cell run with the weights withheld, so that it skips.
- **q481:** one fork, one 1 s warm-up and one 1 s measurement iteration per cell.
- **q398:** the build, the trace fetch and one debug arm, without the frozen runner.

The smoke skips the system install and the quiet-host wait. Its outputs prove that the commands and
the file plumbing work end to end. They are not committed and are not results.

## Deviations

1. **q481 launcher, 2026-12-01.** The frozen command ran the Gradle `jmh` task. On the first full
   run, `EmbeddingEncoderPoolBenchmark` completed: JMH wrote its results and Gradle printed
   `BUILD SUCCESSFUL in 20m 38s`. The Gradle client then failed to exit until the 7200 s round
   timeout killed it, so the runner recorded the round as failed. q481 now runs the JMH jar that
   the same build produces, with the same fork JVM arguments, the same benchmark annotations
   (forks, warm-up, measurement) and the same fixture arguments. Only the launcher changed. That
   first run's log is kept as `raw/q481/EmbeddingEncoderPoolBenchmark.gradle-hang.log`. Its
   numbers are not used; all three benchmarks are re-run with the jar.

2. **q398 trace fetch, 2026-12-01.** `run.sh` fetched the pinned traces (`fetch-workloads.sh`)
   only on the smoke path, so the smoke passed and the full run stopped at the runner's first line:
   `cd: /opt/models-campaign/kv-routing-workloads: No such file or directory`. No arm ran and no
   measurement was taken (`raw/q398/runner.log`, `runner-exit.txt`). Both paths now fetch before
   the runner starts, and the copy step refuses a run that left no output directory. q398 is then
   run once, as frozen.

3. **q490 host, 2026-12-01.** q490 measures calibration (ECE), not time. It ran on the parity host
   (Hetzner cpx62) from the frozen campaign checkout at 9bcfa995, while the dedicated box ran the
   timing questions. Its frozen-path guard had refused the dedicated box's checkout, which carried
   main's later `.github/workflows/model-integration.yml` change (#537). The quiet-host wait
   records the load at start in `raw/q490/`; the metric does not depend on it.

4. **q398 revision 2, 2026-12-01 (owner decision).** Revision 1 (`raw/q398-rev1/`) stopped after
   4.3 h with `java.lang.OutOfMemoryError: Java heap space` in `KvCache.ensureCapacity`, in arm
   `bfcl-multi-turn-base/block-1/c1-no-cache-credit`. MT-Bench block 1 and the three BFCL block-1
   arms before it had completed (130/130 turns each). The runner passed no `-Xmx` to the
   `models-bench` launcher, which sets none, so the JVM took its default of a quarter of the
   32 GB host, 8 GB. Two Qwen3-0.6B replicas each retain up to the 16384-token context, at about
   229 KB of F32 KV per token (28 layers x 8 KV heads x 128 x K and V x 4 bytes), so about
   7.5 GB before growth. Revision 2 changes only the heap: `JAVA_OPTS=-Xmx24g`, recorded in
   `raw/q398/jvm.txt`. Code (`Q398_REF`), runner, constants, traces and decision rule are
   unchanged. Revision 1 is kept and reported; it is not discarded as a retry.

5. **q398 revision 2 result, 2026-12-02: `INVALID` (cap reached).** The runner started at
   2026-12-01T18:26:51Z and wrote `STOPPED` at 2026-12-02T09:13Z ("stopped before
   bfcl-multi-turn-miss-func/block-1/c1-no-cache-credit: past 14 h"), exit status 1. 18 of the
   105 arms completed, all in block 1: the seven MT-Bench arms, the seven
   `bfcl-multi-turn-base` arms, and r1 to r4 of `bfcl-multi-turn-miss-func`. The heap change held:
   no arm failed. Under the frozen rule a run that reaches the cap is `INVALID`; no `verdict.json`
   was written and nothing is concluded about kv-aware routing. Per the kill criterion,
   `prefillTimeWeight` and `OBSERVED_CURRENT_PROMPT` stay opt-in and the default route is
   unchanged. Raw outputs, logs, `RUN.txt` and `STOPPED` are in `raw/q398/`, the box console in
   `raw/q398/console.log`.

6. **q490 result, 2026-12-02: stopped by the budget cap, no measurement.** q490 ran on the
   parity box (cpx62, shared vCPU) and started TREC at 2026-12-01T12:38:33Z. The box's EUR 8
   watchdog deleted it at 2026-12-02T14:27:14Z, 25.8 h into TREC and before TREC's frozen 30 h
   timeout. The test writes `items.tsv` only at the end, so no item was recorded, and the box-side
   logs were lost with it. SNIPS never started. Nothing is concluded about the fitted path versus
   the letter path on either corpus. For comparison, the protocol estimated TREC at 1.5 to 4 h; the
   only direct measurement was a loaded laptop, 50 items in 15,841 s.

