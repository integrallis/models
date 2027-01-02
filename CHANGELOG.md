# Changelog

All notable changes to models are documented here.

## [Unreleased]

### Fixed

- The GGUF parser now makes the consistency checks llama.cpp's reader makes (#592).
  `general.alignment` of any type but uint32 is rejected, where it was ignored and tensors were
  read from the wrong offset; so is an alignment larger than the file. Duplicate tensor names,
  duplicate, empty or NUL-bearing metadata keys, keys and tensor names that are not valid UTF-8,
  tensor names of 64 bytes or more or containing NUL, bool bytes other than 0 and 1, and rows that
  are not a whole number of blocks (`ne[0] % block size`, where only the element total was
  checked) are rejected with `MalformedGgufException`. String values still decode leniently, as
  in llama.cpp. The version is checked before the counts, so a big-endian or version-1 file is
  named as such with the new `UnsupportedGgufException` instead of failing on a tensor count.
  Metadata arrays are stored as their bytes (numbers, bools) or a `String[]` rather than one
  record per element, and parsing charges their heap against a budget (half the maximum heap, or
  `-Dmodels.gguf.metadataBudgetBytes`), so an oversized array fails with
  `MalformedGgufException` instead of `OutOfMemoryError`. `GgufTensorType` adds llama.cpp's
  IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, I8, I16, I32, I64, F64,
  NVFP4, Q1_0, Q2_0 and F8_E4M3 with their upstream ids and block sizes. They parse, and reading
  one without a kernel fails with "unsupported tensor type"; an id llama.cpp removed
  (Q4_0_4_4 and others) is reported as unsupported, not malformed.
- No tracked file names a local account or the coding tool's directories any more. The
  operator's home directory in 229 committed raw logs, fleet and JMH JSON files and recorded
  commands (26 of them gzip-compressed) is replaced with `~`, a flattened `-Users-<name>-` path
  segment with `<user>`, and the tool's worktree and scratch directories in 13 files with
  `<worktree>`, `<worktrees>` and `<scratch>`. Eleven `.tar.gz` evidence archives are repacked:
  ten with the operator's ownership replaced by uid/gid 0 and empty owner names, one with three
  members' home paths redacted. The 30 manifests and `SHA256SUMS` files whose hashes cover those
  files are updated, with a dated redaction note in each record; the compiled
  `2026-11-01-q4k-decode-gap-diagnosis/kernel-ab/kernel_ab` keeps its embedded source paths and is
  listed in that record's note. `scripts/integrity/check-home-paths.py`, run in CI, by
  `complianceCheck` through the new `verifyHomePaths` task, and proved by `mutation-check.py`,
  now fails on any tracked text, gzip-compressed text or tar archive member holding a home
  directory (`/Users/<name>`, `/home/<name>`), its flattened form, Spring's `started by <name>`, a
  known account name, the tool's directories, or an archive member owned by a person's account.
  GitHub's `runner` and `runneradmin`, `ubuntu`, `root`, Jupyter's `jovyan`, the placeholder
  `user` and macOS's `Shared` are allowed. The guard reads every tracked file: UTF-8 and UTF-16
  text, gzip, tar, zip and jar members at any depth, and other binaries as Latin-1, with
  `kernel_ab` kept in `scripts/integrity/home-paths-baseline.json`. It matches upper-case,
  `\`-separated, `C:\Users\`, JSON-escaped, URL-encoded and line-split home paths, and flags a
  `~/` literal that Python, Node, Gradle or a quoted shell assignment would not expand. The 28
  recorded scripts whose home path became `~` now build it at run time (`Path.home()`,
  `os.path.expanduser`, `os.homedir()`, `user.home`, or `$ORTPROF_DIR` in `ab.sh`). Each script
  was run beside origin/main's version and stops at the same point (the Gradle init script's path
  was checked to equal the original literal), and the 9 hashes that cover them are updated. Ported from the memory repository's guard; git history is not rewritten.

### Added

- `SafetensorsPairClassifier` (backend-java) loads a `DebertaV2ForSequenceClassification`
  checkpoint with any number of labels. `labels()` is the configuration's `id2label` in index
  order, and `logits(first, second)` returns one raw logit per label. On
  cross-encoder/nli-deberta-v3-xsmall (three labels) against Transformers 4.46.3, over 13 fixed
  pairs: token IDs identical (truncation included), largest logit difference 3.34e-06 (bound
  0.001), and predictions identical (`benchmark-results/nli/nli-deberta-v3-xsmall`). The one-logit
  reranker's scores are bit-identical to origin/main's (#355).
- `GgufDecoderRerankingModel` (backend-java) scores query/document pairs with a decoder reranker's
  own yes/no rank head: llama.cpp's rank pooling for `qwen3` (`pooling_type = 4`, labels
  `["yes", "no"]`, `cls.output.weight [width, 2]`, the GGUF's `tokenizer.chat_template.rerank`).
  The score is `P(yes)`, the value `llama-server /rerank` returns. `scoreBatch` prefills the shared
  query prompt once and resumes from it per document, and resumed scores are bit-identical to
  fresh-session scores. Measured against llama.cpp `2836c22f` on Qwen3-Reranker-0.6B Q8_0
  (`benchmark-results/reranking/qwen3-reranker-0.6b-q8_0`):
  - **Frozen protocol, 18 pairs:** token IDs identical, rank order identical, and every
    |ΔP(yes)| within the pre-registered 0.02.
  - **Post-hoc review probe, 54 pairs:** that 0.02 bound fails on mid-range scores, with 4 of the
    11 mid-range pairs above it and a largest difference of 0.0435. Rank order is identical on 8
    of 9 queries.
  - **Against the unquantized model in float32, on all 72 pairs, in logit space:** our mean
    yes/no margin error is 0.126 and llama.cpp's is 0.143, so ours is at least as close. The
    bootstrap interval for the difference includes 0. That the gap between the two runtimes comes
    from two rounding paths through the same quantized weights is believed, not isolated.

  Only `qwen3` is accepted, and a pair longer than the context is refused, not truncated. Nothing
  routes to it yet (#355).
- `ChatTemplate.MUSE_GLIMMER` (`muse-glimmer`) and `MUSE_GLIMMER_ANSWER`
  (`muse-glimmer-answer`) render Muse Glimmer 1.5's own chat template. On six conversations they
  match it byte for byte, rendered by Jinja2 without the date line and with the tokenizer
  supplying BOS. The answer form opens the final message to the user. `ChatTemplate.visibleText`
  and `visibleTokens` drop the model's `to=self` reasoning messages, following llama.cpp's Muse
  parser. The LangChain4j, Spring AI and tinystruct adapters and `VirtualChatModel` use them for
  blocking and streamed responses. Every other template is unchanged. Generation stops on
  `<|eot|>`, never on `<|eom|>`. The `models-rag-bench` prompt templates of the same names render
  through these. Tools and media are refused for this family (#573).
- `backend-java` loads `general.architecture = muse-glimmer` (Muse Glimmer 1.5 30B, text only) on
  the Llama graph: unweighted RMS norm on the token embedding, a sigmoid attention output gate
  (`attn_gate`) before the output projection, QK-norm, post-attention and post-feed-forward norms
  at a fixed 1e-8 epsilon, three sliding-window (2048) layers with interleaved-pair RoPE to one
  global layer without RoPE, and a logit multiplier before the tanh softcap. Transcribed from
  llama.cpp `627e27c65`. The `inkling2` pre-tokenizer is the o200k split with `ignore_merges`.
  Caller-supplied embedding rows (the vision path) are refused for this architecture, and a file
  without `attn_gate`, `logit_scale` or an untied `output.weight`, or with unequal key and value
  widths, is refused at load (#573).

### Changed

- `SafetensorsRerankingModel.load` refuses a DeBERTa-v2 checkpoint with more than one label,
  naming its labels, instead of scoring its first logit: an NLI model would have ranked by
  "contradiction" and looked like a working reranker. The DeBERTa-v2 tokenizer accepts the newer
  `tokenizers` spelling of its Metaspace pre-tokenizer, `{prepend_scheme: always, split: true}`
  without `add_prefix_space`, which tokenizers 0.20.3 reads and pre-tokenizes identically to the
  older one; `split: false` is still refused (#355).
- The documented ModelJars version is 0.1.86, the release Maven Central serves; it was 0.1.85.

## [0.5.28] - 2026-12-28

### Added

- `InputTooLongException` (`models-api`), thrown when an embedding, a contrastive encoding or a
  GLiNER classification refuses an input over the model's window. It carries the input's token
  count and the limit, and extends `IllegalArgumentException`, so existing catches still work.
  Last-token and mean pooling over a decoder now refuse such a text before running the model
  (#565).

### Fixed

- An interrupt no longer damages a model that is computing. The embedding encoder, the DeBERTa
  reranker, and the SwiGLU, MXFP4 and PTQ1_0 kernels of `backend-java` threw while their workers still
  wrote into buffers that the next call uses. The Gemma 4 expert loader lost its file, so every later
  load failed. Now the call runs to its end, returns the same result, and leaves the thread's
  interrupt status set. `InferenceBackend` documents it (#564).

### Changed

- Align the dependency chain with published Vectors 0.1.51, including the batch squared-L2
  reduction stability correction. No new pruning default or performance claim is introduced.
- Migrate the bundled router index's manifests to format 6. Corpus, SQ4 codes, document metadata,
  task prefixes and embedding recipe remain unchanged. The migrated archive opens through the
  normal packaged-resource path; no automatic migration of arbitrary user indexes is enabled.
- Existing stored Vectors collections require explicit format migration. Upgrade all readers
  before publishing format-6 generations; published immutable remote generations must not be
  rewritten in place. No inference algorithm or model-quality claim changes in this release.

**`backend-cuda`:** remains opt-in and unchanged. Its last recorded G1 result is exact-token
parity on RTX 4090 at 31.26 tok/s; G4 passed at 6.184x against a 3.00x gate. These are historical
results, not a new qualification of this maintenance release.

## [0.5.27] - 2026-12-26

### Changed

- Align the dependency chain with Vectors 0.1.50: conditional generation publication,
  producer-owned shipping confirmation, persistent IVF segment scoring without a full heap
  copy, and opt-in partial-distance pruning with conservative numerical bounds.
  Pruning remains disabled by default; retained measurements show its overhead exceeded the
  saved distance work. Mapped IVF-flat reduced retained heap but increased local query latency;
  see the [upstream measurements](https://github.com/integrallis/vectors/blob/v0.1.50/scripts/ivf-qualification/RESULTS.md).
  No inference algorithm or model qualification changes in this release.

**`backend-cuda`:** remains opt-in and unchanged. Its last recorded G1 result is exact-token
parity on RTX 4090 at 31.26 tok/s; G4 passed at 6.184x against a 3.00x gate. These are historical
results, not a new qualification of this maintenance release.

## [0.5.26] - 2026-12-22

Maintenance release aligning the family with Vectors 0.1.48. Its persistent unquantized
FLAT/HNSW collections reuse durable payloads for deletion-only commits, with copy-and-fsync
fallback where hard links are unavailable. Append and replacement commits retain their
existing rewrite behavior. The original filtered-search underfill was already corrected
in Vectors 0.1.47; 0.1.48 adds the original downstream workload to upstream regression tests.

No Models inference algorithm or default changes in this release. The model qualification
limits and compatibility notes for 0.5.24 still apply.

**`backend-cuda`:** remains opt-in and unchanged. Its last recorded G1 result is exact-token
parity on RTX 4090 at 31.26 tok/s; G4 passed at 6.184x against a 3.00x gate. These are historical
results, not a new qualification of this maintenance release.

## [0.5.25] - 2026-12-20

Maintenance release aligning the runtime with Vectors 0.1.47. That release supplies opt-in
incremental object-store replication, verified descriptor-pinned restore, coordinated retention,
and fixes for persistent mutations, top-k underfill and restored-producer generation allocation.
Full-generation shipping remains the default; incremental transport requires explicit setup and
a new empty remote prefix. Local vector generation rewriting is unchanged.

No Models inference algorithm or default changes in this release. The model qualification limits
and compatibility notes stated for 0.5.24 still apply. The retained q398/q490 campaign records added
since that release are incomplete or budget-stopped runs, not new performance evidence.

**`backend-cuda`:** remains opt-in and unchanged since 0.5.24. Its last recorded G1 result is
exact-token parity on RTX 4090 at 31.26 tok/s; G4 passed at 6.184x against a 3.00x gate. These are
historical results, not a new qualification of this maintenance release.

## [0.5.24] - 2026-12-01

Fixes Qwen3.5 dropping standalone double quotes when decoding (#493), and pins Vectors 0.1.46 for
its Q5_0 fix on 128-bit hosts such as Apple Silicon. Every architecture in the architecture-parity
results now matches llama.cpp, after tokenizer and graph fixes for USER_DEFINED tokens, Qwen3.5
multi-token-prediction blocks and Qwen3-Next. `PureJavaBackend.load(Path)` takes the bundled native
kernel by default. Adds GLiNER2 entity extraction, fitted decision artifacts to the Spring AI
`DecisionModel`, packed multi-document embedding on every encoder route, and opt-in KV-aware
routing. Read the compatibility notes before upgrading.

**Compatibility:**

- `PureJavaBackend.load(Path)` and every route through it, including `loadAutomatic`,
  `CatalogBackends` and the Spring Boot starter, use the native kernel when `backend-native` and
  its platform jar are on the classpath. A library that is present but fails to open now fails the
  load. `-Dmodels.purejava.nativeKernels=false` restores the Vector API route. Decoder output on
  that route is numerically that of `RustFfmBackend`, not of 0.5.23's `load(Path)`: the native
  kernel quantizes activations for Q8_0 projections, so logits and greedy text can differ on the
  same weights. Embedding backends do not take this route and are unchanged by it.
- On gpt-oss, `<|start|>`, `<|channel|>`, `<|message|>`, `<|constrain|>` and `<|end|>` in ordinary
  text now encode as those tokens, as llama.cpp does, where 0.5.23 encoded them as plain text.
  User text containing them can open a Harmony turn; filter them from untrusted input.
- The embedding encoder pool (`models.encoder.threads`) and the native GLiNER pool
  (`models.deberta.threads`) default to the performance-core rule; the Java DeBERTa encoder keeps
  its previous default. `models.deberta.threads` set to a non-integer is rejected.
- Portable prefixes exported by 0.5.23 are refused on import. The prefix fingerprint now covers
  the decoder's implementation classes, so the refusal fails closed.
- `RoutingContinuity`, `RoutingDecision`, `GenerationMetrics`, `VirtualChatModel.Turn`,
  `MemberState` and `Response` gained record components. The previous constructors remain, so
  compiled callers keep linking. Source that deconstructs these records needs updating, and
  `equals` compares the new fields.
- `models-spring-ai` exposes `models-decisions` as an API dependency.
- `embedAll` on BERT, `gemma-embedding` and EmbeddingGemma 2 now packs documents into one pass by
  default. Each row is bit-identical to embedding the text alone on the synthetic models CI runs.
  The real-weight checks are integration tests outside `check`.
- Qwen3.5 backends now report shared prefixes, so multi-question decisions and the pipeline fork
  a shared prefix on Qwen3.5 where they previously read each prompt whole.

**Not covered by CI:** fitted decisions on a real model (`decisionCalibrationIntegrationTest`), the
starter end to end, `FusedInferenceBackend` beyond a toy backend, and real-weight LLaVA
portable-prefix and bge-m3 parity tests. Fitted artifacts need a backend that exposes hidden
states; `RustFfmBackend` and Qwen3.5 refuse a registration when the adapter is built.

**Qualification:** the published Qwen3.5 qualification records were measured with the tokenizer
that dropped quotes, so they describe output this release no longer produces.

**`backend-cuda`:** remains opt-in and unchanged since 0.5.23. Its last recorded G1 result is
exact-token parity on RTX 4090 at 31.26 tok/s; G4 passed at 6.184x against a 3.00x gate.

### Added

- **Frozen protocol and runner for qualifying KV-aware routing on real multi-turn traffic (part of
  #398).** `models-bench kv-routing-qualification` replays an externally authored trace (MT-Bench
  from FastChat, BFCL v3 multi-turn base and miss-func from gorilla, both Apache-2.0 and pinned by
  commit and SHA-256) through a `VirtualChatModel` of model replicas selected by the shipped
  `VirtualChatRouter`. An arm is a policy (`static`: previous-prompt-length hints; `kv-aware`:
  current-prompt observation with `prefillTimeWeight`) plus three control switches (cache credit,
  prefix reuse, inactive-member warming), and the run fails if a switch had no observable effect.
  Per turn it records TTFT, inter-token and completion latency, predicted and realized reuse,
  routing overhead and the output digest; per run, percentiles, total prefill work including
  inactive members, resident bytes and errors, with `RunProvenance` metadata. `kv-routing-compare`
  applies the frozen ABBA decision rule. The protocol is
  `benchmark-results/2026-11-30-kv-routing-qualification/README.md`; no measurement is included.
- **`VirtualChatRouter.CacheEvidence.NONE`.** Gives the router no cache evidence at all, the
  cache-credit control of the qualification; not a production setting.
- **Replica cache index with lifecycle events for KV-aware placement (#397), opt-in.** New package
  `com.integrallis.models.router.cache`: `CacheCompatibility` (exact model artifact, tokenizer,
  template, adapters, positional configuration, cache layout, tenant) with a deterministic
  fingerprint; `PrefixBlockKeys`, chained SHA-256 keys over rendered token blocks that include
  media content digests, so equal placeholder tokens for different images never match;
  `CacheEvent` (stored, removed, cleared, heartbeat, snapshot) carrying replica, worker epoch and
  sequence; `ReplicaCacheIndex`, a bounded location index that ignores duplicates and old epochs,
  reorders within a window, treats lost events, overflow and silence as stale or expired, and
  gives unknown state no credit until a snapshot; `ReplicaPlacement`, which ranks replicas of an
  already chosen model by pending work plus uncached prefill and charges the choice immediately;
  and `ReplicaCacheWorker`, which serves requests from a bounded session pool, reuses only state
  of the request's exact compatibility, recomputes when block keys cannot prove reuse across
  media, pins the session for the whole request so eviction or reset never release it, and
  publishes the events. The worker's lock guards only its bookkeeping: tokenizing, opening,
  resetting and closing sessions run outside it, so a long generation never stalls `heartbeat()` or
  `snapshot()`, and `close()` during a request lets that request finish first. The index evicts the
  least recently stored or matched block, tail before head; drops empty per-tenant scopes and
  expired replicas holding no blocks; and withdraws a replica's credit when an announcement reuses
  its epoch (`Counters.epochReuses`). `ReplicaPlacement` charges that are never released stop
  counting after a reservation timeout, five minutes by default. Default routing is unchanged;
  nothing creates these types by default.
- **`PreparedPrompt.tokenIds()`** returns a copy of the prepared token IDs.
- **GLiNER2 entity extraction (`EntityExtractionModel`).** New `models-api` interface:
  `extract(Request)` takes a text, caller-declared `EntityType`s (name, optional description) and
  a threshold, and returns `Entity` spans (label, text, `char` offsets, score) grouped by type in
  request order, each group by descending score, with no overlaps within a type.
  `RustGlinerClassificationModel` implements it next to `SchemaClassificationModel`, on the same
  encoder path. The loader now accepts the publisher's legacy `model_type: extractor` config with
  no `architecture`, which gliner2 resolves to a span checkpoint, so `fastino/gliner2-base-v1`
  loads. Extraction runs for checkpoints whose `counting_layer` is `count_lstm_v2`; others throw
  `UnsupportedOperationException` from `extract`, and classification is unchanged. The heads and
  decode are translated from gliner2 2.2.0 (Apache-2.0). On the architecture-parity GLiNER2 row
  (ten WNUT-17 sentences, CPU float32, against gliner2 2.2.0) Models predicts identical spans and
  labels on 10/10 sentences, with a maximum score delta of 1.37e-6 against the 1e-3 rule
  (`experiments/architecture-parity/results/gliner2/comparison.json`).
  `:backend-java:glinerEntityExtractionIntegrationTest` replays those predictions on the pinned
  snapshot; it is a model-fixture test outside `check`.
- **`models-bench` replays agent sessions beside cold prefill, and measures decode gaps under
  concurrent prefill (#475, #478 step 1).** `replay-session` plays a session file
  (`models-bench-session/v1`: per turn the exact `ModelPrompt` segments, optional recorded output
  and token counts, and provenance that must say `recorded` with client, version, task, model and
  recorder, or `synthetic` with its generator) turn by turn through `TextGenerationSession`. The
  replay arm keeps the session (rewind reuse) or goes through the prompt-prefix cache
  (`--reuse prefix-cache`); the cold arm clears the context before every turn; arms alternate
  order turn by turn in one process and every turn's output hash is compared. Per turn it reports
  TTFT, prompt tokens, tokens reused, tokens prefilled, decode tok/s and output SHA-256, with
  per-session totals; `--concurrency N` plays N conversations through the continuous-batching
  scheduler. `synthesize-session` writes a growing conversation (2K to 32K tokens by default),
  labelled synthetic. `decode-churn` runs N decoding sessions while long prompts arrive, once per
  `--chunk-tokens` setting. Arrivals are queued while the scheduler is held at a decoder's gate
  token and decoders stop a few tokens after the last arrival completes, so the overlap follows from
  the scheduler's step order, not from thread timing. It keeps every decoder's raw token times and
  reports gap percentiles
  (all, contended, uncontended), arrival TTFT, aggregate tok/s, and the decode steps each decoder
  took during each arrival's prefill. Reports carry the git commit and a dirty flag. No recorded
  corpus is included (`benchmark-results/agent-replay/README.md` gives the format and provenance
  rules) and no measurement is claimed. `SessionReplayCliTest` shows on the nano GGUF that the
  replay reuses exactly the common token prefix, the cold arm reuses nothing, and greedy outputs
  match, sequentially, through the prefix cache and through the scheduler; `DecodeChurnCliTest`
  shows the gap count, that the arrival prefills while decoders decode, and that the decoders take
  about one step per prefill chunk.
- **`NanoGgufModel.writeHalfPrecisionProjections(Path)` in `models-test`.** The nano llama fixture
  with its per-layer projection matrices stored as F16, which the pure-Java backend batches; the F32
  fixture has a session batch capacity of one and cannot exercise the continuous-batching scheduler
  with several sessions. `NanoGgufModelTest` checks both capacities.
- **Backend diagnostics name the prefill kernels a backend was given (#482).**
  `PureJavaBackend.diagnostics()` now carries `native-batched-matrix-kernel` and
  `native-batched-attention-kernel` decisions: ENABLED with the kernel's implementation when one
  was supplied at load, DISABLED when it was not. `load(Path)` and `load(Path,
  BackendConfiguration)` take the native projection kernel when its library is present (see the
  #482 entry under Changed), reported as `source=discovered`, and the Vector API kernels otherwise,
  reported with the reason; they never supply the native attention kernel, so
  `native-batched-attention-kernel` reads DISABLED on that route. A published comparison can now
  say which route it measured. `NativeKernelRouteDiagnosticsTest` covers supplied kernels, the
  discovered kernel, the fallback without a library and the opt-out switch; the discovered-kernel
  case runs only in `testWithNativeKernels`.

- **Virtual-chat routing can observe the current prompt's reusable prefix (#394, #395, #396).**
  `TextGenerationSession.preparePrompt` tokenizes a prompt with the session's own tokenizer and
  compares it with the token lineage the execution path retains, without prefilling, rewinding,
  resetting, allocating or generating. `generate(PreparedPrompt, ...)` executes it without
  tokenizing again, and execution still recomputes reuse from the state it holds, so a stale
  prediction costs recomputation, never a different answer. Every session generation now takes this
  one path. `VirtualChatModel.Turn.observeReuse` gives a selector that observation per member,
  rendered through the member's own projection and template; the selected member executes the
  prompt its observation prepared. Each `Response` carries `RouteTelemetry`: predicted versus
  realized reused/computed tokens, a miss reason (`MATCHED`, `STALE`, `DIVERGED`, `IN_FLIGHT`,
  `NOT_OBSERVED`), observation, rendering and selector time. `MemberState` keeps served and
  inactive-warming prefill work apart, and `GenerationMetrics.queueDelay` is reported where it is
  measured and empty, never zero, where it is not. `TextGenerationSession.residentStateBytes`
  counts a shared-prefix fork's storage once. In the router, `RoutingContinuity.prefixObserver`
  observes only candidates that passed eligibility and continuity locks, and
  `AdaptiveRoutingOptions.prefillTimeWeight` enables an experimental ranking by estimated time
  (pending work plus uncached tokens times each destination's measured prefill rate), charging
  work through a releasable `WorkReservation`; absent or stale measurements are unknown and keep
  the existing terms. Only `ModelRouter.routeAndReserve` charges work, and only the paths that
  release it in `finally` use it: `ModelFleet.execute` (moving the charge to a fallback) and
  `VirtualChatRouter` (released on success, failure, an unknown member, the next selection and
  close). Plain `route`, `ModelFleet.route`/`decide` and the streaming adapters charge nothing, so
  nothing can leak; streamed work is therefore not counted as pending. **Both are opt-in**:
  `VirtualChatRouter` still defaults to previous prompt lengths, and the time weight defaults to
  zero, until real multi-turn qualification (#398) compares them. Tests:
  `PromptReuseObservationTest` (sequential and continuous batching, reset, early edit, concurrent
  invalidation, cancellation, close, shared-prefix forks), `VirtualChatReuseObservationTest`,
  `PrefillCostRoutingTest`, `ReservationLifecycleTest`. Selection tests use synthetic inputs; no
  latency benefit is claimed.

  Compatibility, on the default path as well:
  - On sequential sessions, prompt tokenization now runs under the session's own lock but outside
    the pipeline's shared execution lock, as continuous batching already did. This assumes
    `Tokenizer.encode` is thread-safe. Checked by reading the fields of `GgufTokenizer` (with
    `UnigramTokenizer` and `BpePreTokenizer`) and `CactTokenizer`: all are final and populated at
    construction, and `RustFfmBackend` delegates to a pure-Java tokenizer. This is a code reading,
    not a concurrent stress test. A third-party `Tokenizer` with mutable encode state would need
    its own synchronization.
  - New record components change `equals`, `hashCode` and `toString` and break record
    deconstruction patterns written against the old shapes: `GenerationMetrics.queueDelay`,
    `VirtualChatModel.Turn.reuseProbe`, `MemberState.servedWork`/`inactivePrefillWork`,
    `Response.telemetry`, `RoutingDecision.destinationCosts`/`reservation` and
    `RoutingContinuity.prefixObserver`. Every previous canonical constructor is kept.
  - In `VirtualChatModel`, the member's `ConstraintFactory.create` now runs after the prompt is
    rendered and tokenized instead of before. An unknown member returned by a selector now reaches
    `Selector.recordFailure`; `VirtualChatRouter` then only releases its reservation and records
    no model failure.
  - Exceptions keep the previous contract: constrained generation rethrows the original
    `RuntimeException`/`Error` on both session kinds, and unconstrained sequential generation still
    wraps it in `RuntimeException("Generation error")`.

- **Prompt-state lifecycle telemetry and per-member resident bytes for virtual chat (#395), opt-in.**
  `TextGenerationSession.promptStateLifecycle()` returns a `PromptStateLifecycle` that counts
  resets (`resetContext`) and discards (a failed or cancelled generation, prefill or scoring call
  that drops the retained lineage) with the prompt tokens each dropped, on the sequential and
  continuous-batching paths; prefix edits and rewinds are not counted, since the reuse counters
  report them. `VirtualChatModel.Builder.lifecycleTelemetry(true)` adds to each response's
  `RouteTelemetry` the `LifecycleEvent`s (`RESET`, `DISCARD`) of every member since the previous
  response, so a stale or missed prediction carries its cause; without it the field is empty, not
  an empty list, and routing is unchanged either way. `VirtualChatModel.Session.residentBytes()`
  reports each member's allocated state and its shared-prefix part, and a total that counts a
  shared immutable prefix once; the total is unknown, never zero, when any member cannot measure.
  Tests: `PromptStateLifecycleTest`, `VirtualChatLifecycleTelemetryTest`.


- **Validation instruments against llama.cpp and the released build (#477).** Four harness
  changes; no kernel and no catalog policy changed.
  - *Next-token logit parity beside `Match`.* `models-bench logit-prompts` writes the prompt set a
    benchmark row measures (the same per-trial nonce prefix); `models-bench/oracle/llama-logits-oracle`
    (C++, links an independently built llama.cpp; `oracle/build.sh` records the revision and
    binary digests) greedily decodes each prompt and dumps the logits of every step;
    `logit-dump` scores the same prefixes on Models along the generation path (one prefill, then
    one `forwardTransient` per token) and checks that our tokenizer reproduces llama.cpp's prompt
    tokens; `logit-compare` reports, in binary64, top-1 agreement, mean/median/p99/max KL, the
    next-token NLL change, a KL for every row, and per prompt whether every step agrees, which is
    exactly the condition for the SHA-256 output match. `--min-top1`, `--max-mean-kl` and
    `--max-p99-kl` make it a gate (exit 1). `compare --logits` reports it beside `Match`
    (`ComparisonReport` schema 3), and `run-controlled-inference-benchmarks.sh` runs it when
    `LLAMA_LOGITS_ORACLE` names the oracle. The dump layout is Splash's (`sequences.txt`,
    `records.txt`, `logits.f32`), so either tool reads the other's dumps. Tests:
    `LogitComparisonTest` (hand-computed KL, NLL change, shift invariance, numpy-style
    percentiles, bounds, the foreign layout) and `LogitParityCliTest`.
  - *An ABBA speed rule that fails on noise.* `AbbaRule`: four rounds baseline, candidate,
    candidate, baseline, each a median; noise is the larger relative spread of the two pairs; a
    regression passes up to max(2%, 2 x noise); noise above 5% is INCONCLUSIVE, which fails. It is
    now the reranker canary's speed criterion (five JVMs a round), replacing "candidate/released
    <= 1.15" with escalating rounds; the ratio is still printed. On GitHub-hosted runners the pair
    noise measured 5.7-12.7% (PR #501), above the 5% limit, so the workflow runs with
    `-Pcanary.inconclusive=report`: an INCONCLUSIVE metric is reported (summary and a warning
    annotation) without failing the job, while a demonstrated regression and any output mismatch
    still fail it. The task's default, `canary.inconclusive=fail`, is for the registered host
    class, the only place the speed verdict is meaningful. `models-bench compare-builds`
    applies it to four `InferenceBenchmarkCli` reports (TTFT, prefill and decode milliseconds per
    token). Tests: `AbbaRuleTest` (hand-computed verdicts, the same build passing, a 3% slowdown
    caught at the 2% floor, noise above 5% failing a faster candidate) and
    `BuildComparisonCliTest`. `-Pcanary.injectSlowdown=0.03` (or the workflow's dispatch input)
    spins that share of every timed call on the candidate arm, the issue's acceptance check.
  - *Token-exact regression against the released artifact.* The canary compares the reranker's
    exact scores and ranking (previously a six-decimal checksum) and the greedy tokens of
    Qwen3 0.6B Q4_0 on three fixed prompts (`GreedyOutputCanaryExperiment`), within each build
    across all its rounds and between the builds. A change meant to alter output declares it with
    the PR label `expect-output-change` (or `-Pcanary.expectOutputChange=true`, which replaces
    `-Pcanary.allowScoreChange`); each build must still repeat itself and the difference is
    printed. `compare-builds --expect-output-change` applies the same rule to benchmark reports.
  - *Refuse unidentifiable measurements.* The benchmark run and `logit-dump` record the git
    revision of the tree the harness was built from and refuse a dirty tree, or one they cannot
    find, unless given `--allow-dirty`. Every run writes a meta record beside its results
    (`<report>.meta.json`, or `meta.json` in a dump directory): revision and dirty state, command
    and arguments, JDK and JVM arguments, host, CPU model, physical and logical cores, CPU
    feature flags, memory, OS build, load average at the start, and the model digests: what the
    hand-written `machine.txt` files held. `RunProvenanceTest` uses a real git repository.
    Every other `models-bench` subcommand that takes a measurement now does the same (#532): the
    profilers, `replay-session`, `decode-churn`, `determinism`, `triage-decisions`, the
    qualification and `activated-*` commands, `embedding-equivalence`, `cuda-kernel-gate`,
    `vision-qualification`, `task-index evaluate` and the `logit-fusion` run and gate actions. The
    dispatcher classifies every subcommand as measuring or not, and a test reads it so a new
    subcommand cannot skip the decision.
- **Architecture-parity replay against published weights (#541, #549).** Every
  `experiments/architecture-parity/results/<architecture>/` directory whose committed artifacts
  record a pass and that names a pinned fixture is replayed: the committed prompts must tokenize to
  llama.cpp's committed ids, and Models, teacher-forced on llama.cpp's committed greedy
  continuation, must agree on top-1 at 0.95 of positions or more. Fixtures below 3 GB run under
  `:models-bench:architectureParityTest` and the Architecture Parity Replay workflow; larger ones
  under `:models-bench:architectureParityModelFixtureTest`, outside CI. The committed directories
  and their pinned fixtures cover the passing architectures.
- **Spring AI `DecisionModel`: fitted `DecisionArtifact`s per question name, opt-in (#490).**
  `ModelsSpringAiDecisionModel` takes a map from Spring AI question name to `DecisionArtifact`. A
  question asked under a registered name is answered by the artifact: the prompt is the one the
  letter path reads (input, then `LetterDecisionEvaluator.questionSuffix` of the question), the
  artifact's head reads the final hidden state at its last token, and its own temperature applies.
  The question must be the one the artifact was fitted for, rubric included, or the call is
  refused with its name. An artifact that records its base's SHA-256 is checked once, when the
  adapter is built, against the file the backend loaded (new `InferenceBackend.weightsFile()`,
  which `PureJavaBackend` answers for a GGUF or CACT file); a mismatch, or a backend that cannot
  name its file, is refused there. Unregistered names keep the letter path (whose multi-question
  reads change only as the Fixed entry above describes), and fitted
  and letter questions still share one read of the input (`LetterDecisionEvaluator.evaluate` gains
  an overload taking the artifacts by question index). Every answer's Spring AI result metadata is
  `AnswerPath.FITTED_ARTIFACT` or `AnswerPath.LETTER_DISTRIBUTION`, read with
  `ModelsSpringAiDecisionModel.answerPath(response, name)`, so a caller can tell a calibrated
  probability from a letter distribution. The starter wires the map from
  `integrallis.models.decision.artifacts.<question-name>=<path>` and fails startup naming the
  property when a file cannot be read or was fitted against another base. `models-spring-ai` now
  exposes `models-decisions` as an `api` dependency, since the constructor takes its type.
  `FittedDecisionArtifactTest` and `ModelsDecisionArtifactsAutoConfigurationTest` cover each rule
  through Spring AI's own types; `SealedSetCalibrationTest` runs the `models-decisions` seal-set
  protocol (fit on train, temperature on calibration, sealed split read once) and requires the
  sealed-split probabilities and ECE through the `DecisionModel` to equal the direct artifact
  result exactly; `RealModelSealedSetCalibrationIntegrationTest`
  (`:models-spring-ai:decisionCalibrationIntegrationTest`) runs the same protocol on a real GGUF
  and a published corpus.
- **Complete Qwen3.5 checkpoints are portable.** Qwen3.5 backends now report portable prefixes
  with `RETAINED_CHECKPOINTS` truncation, meaning only a boundary that was actually captured can
  be offered. The payload carries attention KV, convolution history, recurrent state and the exact
  token history. Imports check identity, layout, size and checksum, and that the token history
  agrees with the envelope (`PortablePrefixInferenceBackend.validatePrefixTokens`, a default
  no-op for attention-only providers), all before anything is published. Forks share the immutable
  attention blocks and keep private recurrent state; reset restores the checkpoint without
  replaying it. The Llama wire format is unchanged. Qwen mixture-of-experts, Qwen3-Next,
  activated-adapter and memory-anchor variants remain outside this implementation. Tests: a
  synthetic hybrid graph (continuation across independent graphs, history and identity
  validation, malformed layouts and budgets refused before any tensor read, donor closure,
  different weights refused); the host native wrapper in every `check`; and the pinned
  Qwen3.5 4B Q4_K_M artifact through the native wrapper (`portableQwen35ModelTest`, which needs
  `-Dmodels.qwen35.portable.model`).

- **Prefixes that hold images move between LLaVA backends, bound to their content (#425).**
  `PureJavaBackend.prefillEmbeddings(InferenceSession, ...)` reads projected image rows into a
  session (row by row, so the result can be frozen and forked); `LlavaBackend` gains sessions that
  record their content, `freezePrefix`, `fork`, `writePrefix` and `readPrefix(input, maxBytes,
  expected)`, and `MultimodalContent`, the ordered token runs and image digests a prefix holds.
  An import is refused unless it holds exactly the content the receiver expects, so a different
  image behind identical placeholders is caught; the fingerprint binds the text model, the
  projector file, the preprocessing and projection code and the image layout. Content reads are
  bounded before allocation. Tests on a synthetic projector and two independently loaded backends:
  text-image-text-image-text prefixes continue exactly as the donor and as a recomputation, the
  images measurably change the logits, a changed image, changed tokens, a tampered digest, a
  different projector, a wrong format and an over-budget payload are each refused, and closing a
  fork, freezing a session and foreign-backend use behave as documented. Transfer needs the Vector
  API route: when `backend-native` and its library are present, `LlavaBackend.load` takes the
  native image-prefill kernel from ServiceLoader, whose cache transfer is not qualified, so
  `portablePrefixCapabilities()` reports `MATRIX_KERNEL_UNSUPPORTED` and export is refused before
  anything is written. `check` now also runs `backend-java`'s default tests with the native library
  discoverable (`testWithNativeKernels`), the route the release build takes; the 0.5.24 dry run
  failed on four of these tests that assumed the Vector API route. The new task also runs a native
  attention round-trip test that had been skipped in every run and opened the image-prefill kernel;
  it now pairs that attention with the plain native matrix kernel.


- **`DecisionModel` auto-configuration in `models-spring-boot-starter` (#463).** On Spring AI 2.1
  or later, `integrallis.models.decision.enabled=true` contributes `modelsDecisionModel`, a
  `ModelsSpringAiDecisionModel` over the same `InferenceBackend` as the chat model (the single or
  `@Primary` one, or the `integrallis.models.catalog-model` one), or over the bean named by
  `integrallis.models.decision.backend`; `model-name` and `temperature` (default 1.0) configure it.
  An application `DecisionModel` is kept. A request that cannot be met (no backend, several with
  no choice, an unknown name, a backend that is not a `SharedPrefixInferenceBackend`, a
  non-positive temperature) fails startup with the reason. The configuration lives in a source set
  compiled against Spring AI 2.1 and packed into the starter jar, guarded by class name, so on 1.1
  and 2.0 it is never loaded; a test imports it from the jar's `AutoConfiguration.imports` the way
  Boot does and checks both outcomes on whatever line the build runs. The jar's
  `spring-configuration-metadata.json` now merges both source sets' properties, and a build check
  fails if the class, its imports entry or its metadata is missing. Through Boot on Qwen3 1.7B Q8_0
  the auto-configured bean returns the same probabilities as the adapter constructed directly on
  the same backend (`decisionAutoConfigurationIntegrationTest`). The Spring AI 2.1.0 compatibility
  cell now runs both modules' 2.1 test source sets.
- **Gated-fusion S1 ran on real weights and every gate passed.** On a Hetzner cpx62 at Models
  `05cbefc6`, pure-Java backend, the Qwen2.5 Coder / Math / Instruct 1.5B members at Q4_K_M: G0
  tokenizer identity (after removing the one key the converter adds and the official files lack,
  recorded as a first-attempt FAIL), G4 scorers 1319/1319 and 500/500 on gold, G8 catch-up by one
  prefill bit-identical to stepping (240 comparisons, worst max |Δlogit| 0.0), G1-gated 40/40
  identities. `models.json` now carries the members' sha256 and byte counts, the llama.cpp commit
  and the tokenizer identity hash; `RESULTS-LOG.md` and `evidence/s1-cpx62-2026-11-25/` hold the
  reports. No accuracy, speed or survival claim follows; S2 is the pilot.
- **`models-bench logit-fusion` gains the S1 gates of the gated-fusion protocol.** `gate g1-gated`
  checks, token for token at T = 0, that the runtime's gated backend equals the lead alone when the
  gate never fires and equals the every-token `FusionDecoder` reference when it always fires;
  `gate g8` checks that an auxiliary catching up over `d` tokens in one prefill produces the same
  logits as stepping them one forward at a time, per member, at `--deltas` (default 1,2,7,31)
  within `--tolerance` (default 1e-3 per logit). Both write schema-v1 reports. The checks are pure
  functions over members (`GatedGates`), proven on toy members, including one whose prefill drops
  the delta's last token, which G8 catches. `benchmark-results/2026-11-25-gated-logit-fusion/`
  gains `models.json` (repositories, revisions and files pinned; sha256 filled at S1),
  `convert-math.sh` (the Math member from the official safetensors with llama.cpp v1.0.0, because
  no official GGUF exists) and `REPRODUCE.md`. No gate has run on real weights yet.
- **`FusedInferenceBackend`: several same-tokenizer models as one backend, with a gate.** The lead
  always steps; the auxiliaries are consulted only when an `EnsembleGate` says so (the shipped gate
  is `EntropyGate`, a threshold on the lead's Shannon entropy in nats; the published recipe's value
  is 0.65). When consulted, each auxiliary catches up over the tokens it has not seen in one
  `prefill` call, the batched prompt path, and the members' distributions are combined under a
  `FusionRecipe` (`FusionRule.POE`, `MIXTURE` or the raw-logit `ARTICLE` rule, weights on the
  simplex). A gate that never fires returns the lead's own logits, so the backend is then the lead
  alone. Members keep their own weights and KV; nothing is shared physically. Every member's
  token ids must decode to the lead's texts, with the same BOS and EOS ids. It is the runtime
  form of a hybrid recipe (`gated-logit-fusion`) that shares no architecture with the activated-LoRA
  recipe. Rewinding needs every member rewindable. `FusionMetrics` counts steps,
  consultations, catch-up tokens and time per role; a `FusionStep` trace reports each step.
  Measured on toy members only so far: a never-firing gate equals the lead token for token, an
  always-firing gate equals the September 2026 every-token `FusionDecoder` reference token for
  token, and auxiliaries catch up over exactly the unseen delta. No accuracy or speed is claimed;
  `benchmark-results/2026-11-25-gated-logit-fusion/PREREGISTRATION.md` is the frozen protocol for
  measuring both.
- **`models-bench logit-fusion` gains a `gated:` arm** (`gated:<lead+aux..>:<rule>:<weights>:<nats|inf>`)
  that drives the runtime's fused backend through the bench's own single-member loop and records
  the gate's counts in each item's `aggregations` (`gate.steps`, `gate.consulted`,
  `gate.consultRate`, `gate.catchUpTokens`, `gate.leadMillis`, `gate.auxiliaryMillis`,
  `gate.fusionMillis`), so what the study measures is what a composition would ship.

### Changed

- Size the embedding encoder (`models.encoder.threads`) and GLiNER (`models.deberta.threads`)
  pools, a bare `NativeKernelLibrary.open(Path)` and Soprano's native pool from the 0.5.13
  performance-core rule instead of `availableProcessors()` (#481). Explicit properties still win
  and now parse the same way everywhere: `models.deberta.threads` set to a non-integer is rejected
  for GLiNER instead of being silently ignored. A source sentinel test fails on any new
  `availableProcessors()` read in `backend-java`, `backend-native` or `models-audio`. The timing
  gate on a dedicated CCX33 (8 logical processors; `benchmark-results/2026-12-dedicated-box/raw/q481/`)
  found no loss for the encoder and GLiNER pools. The DeBERTa reranker lost with the rule's 4
  threads against its old 6 (pair 24.11 against 21.26 ms, batch of six 171.12 against 138.00 ms),
  so it keeps its old default of two fewer than the logical processors above four. A hybrid host
  was not measured.
- **`PureJavaBackend.load(Path)` and `load(Path, BackendConfiguration)` take the bundled native
  batched-matrix kernel by default (#482).** When `backend-native` and its
  `models-kernels-<platform>` jar are on the runtime classpath, or `models.native.kernels.library`
  names a library, these loaders open the Rust projection kernel that `RustFfmBackend.load(Path)`
  opens, with the same library lookup and settings. Every route that ends in them takes it too,
  including `PureJavaBackend.loadAutomatic` and `CatalogBackends`, and with them the Spring Boot
  starter. When the library is absent they fall back to the Vector API kernels. The
  `native-batched-matrix-kernel` diagnostic reports `ENABLED` with `source=discovered`, or
  `DISABLED` with `source=unavailable` or `switched-off` and the reason. A library that is present
  but fails to open fails the load with an error that names the opt-out. Opt out with `-Dmodels.purejava.nativeKernels=false` (any value
  other than `true` or `false` fails the load), or pass `GgufBatchedMatrixKernel.none()` to a
  kernel-taking `load` overload. `models-bench --backend pure-java` and the other bench arms named
  `pure-java` pass `none()`, so they still measure the Vector API route. Measured in the q482 timing
  gate on a dedicated Hetzner CCX33 with Qwen2.5-1.5B Q4_K_M and 8 threads, `load(Path)` without
  the kernel against `RustFfmBackend.load(Path)`: prefill 27.9 s against 2.47 s (11.3x and 11.8x in
  the two ABBA blocks), time per decoded token 78% lower, noise at most 2.5%. Raw data:
  `benchmark-results/2026-12-dedicated-box/raw/q482/`; protocol: the q482 section of
  `benchmark-results/2026-12-dedicated-box/README.md`.
- **Portable prefixes work on the native matrix-kernel route (#482).** The kernel's prefix identity
  is now the SHA-256 of the library bytes read when it opened, rather than of whatever the path
  holds when a prefix is exported, plus the native ABI version, the Q8_0 activation mode, the
  worker and decode-worker counts, the poll budget and the vector capabilities that select its BF16
  and DeltaNet routes. A kernel whose library bytes could not be read reports
  `NATIVE_IDENTITY_UNAVAILABLE`, through the new `GgufBatchedMatrixKernel.portablePrefixBlocker()`.
  Prefixes move between backends on the same library and settings, and are refused between
  different libraries, different settings, and the native and Vector API routes in either
  direction. The LLaVA image-prefill kernel still reports `MATRIX_KERNEL_UNSUPPORTED`. Prefixes
  exported by earlier releases from a native kernel are refused on import.
- **`embedAll` embeds independent documents together on every encoder route, in bounded batches
  (#390).** `GgufEmbeddingBackend.embedAll` called `embed` once per text on every model that pools
  internally (BERT, `gemma-embedding` such as EmbeddingGemma 300M, EmbeddingGemma 2), and a decoder
  with more texts than its session capacity also fell back to one text at a time. Encoders now
  pack a batch of documents end to end through one pass (`SequenceEncoder.encodeAll`,
  `PureJavaBackend.embedSequences`): projections run over every row, while rotary positions,
  attention, sliding windows and pooling stay inside each document. The decoder route keeps one
  session per document and now splits long lists into batches instead of abandoning batching.
  Batches close at `maxBatchDocuments` (default 16, and never more than a decoder's session
  capacity) or `maxBatchTokens` (default: 4096 or the model's context capacity, whichever is smaller, so
  a batch never holds more tokens than one full-length document already may); a longer document runs alone. Each
  row is bit-identical to embedding that text alone, regardless of batch neighbours or order, on
  synthetic models for all three encoder passes and the decoder route
  (`MultiDocumentEmbeddingTest`, `BertForwardPassRaggedBatchTest`), and on real weights with the
  Java projections and the Rust kernel (`multiDocumentEmbeddingModelTest`). The single-sequence
  BERT, `gemma-embedding` and EmbeddingGemma 2 paths are now the packed pass with one document,
  and BERT's attention scores are sized to the longest document rather than the square of the
  packed length. LFM2 encoders keep one-at-a-time encoding: their centred convolution is not yet
  segment-aware. Mean and CLS pooling over a decoder have no batched route and say so. No speedup
  is claimed: dedicated-host throughput and peak-memory measurement remain.

- **Session image rows are prefilled in batches (#492).** `prefillEmbeddings(Session, ...)`, the
  path #425 added so an image can sit in a portable session prefix, read rows one position at a
  time, one matrix-vector product per row and layer. With batched prefill configured, it now takes
  the session's ragged batch path, the one session token prefill already uses. Each row's
  key/value state is stored before any row of its chunk attends, so the causal boundary is
  unchanged. An image row gives exactly what a token with that embedding gives on the same path
  (`LlamaHiddenStatePrefillTest`), within reduction tolerance of the row path. No speedup is
  claimed until it is measured under a frozen protocol.


- **`FusionMath` and `FusionRule` moved from `models-bench` to `models-runtime`**
  (`com.integrallis.models.runtime.fusion`), unchanged in behaviour, so the runtime backend and the
  bench share one implementation. `FusionMath.entropyOfLogits` is new: the entropy of
  `softmax(logits)` in one pass without materialising the log-probability vector.

### Fixed

- **Spring AI `DecisionModel` and `ChatModel` calls over one backend take turns.** The decision
  adapter serialised its own calls on a private lock while the chat model, through
  `RuntimeTextGenerationModel` and `InferencePipeline`, holds the backend's monitor, so with the
  starter's `integrallis.models.decision.enabled=true`, which puts both on one backend, a
  concurrent chat and decision request could run on the backend's shared scratch memory at once.
  The adapter now holds the backend's monitor too.
- **Tokenizer BOS follows llama.cpp on raw text (architecture parity).** A byte-level BPE model
  whose GGUF declares no `add_bos_token` gets a BOS on raw text only for llama.cpp's listed
  pre-tokenizers (`llama-bpe`, `llama3`, `lfm2`, `tekken`, `pixtral`, `chameleon` and the rest of
  `src/llama-vocab.cpp`'s list) or Gemma 4. A model whose own chat template opens with `bos_token`
  still gets one on template-rendered prompts, never a second one. Before, such a template also put
  a BOS on raw text: Hunyuan 0.5B encoded every raw prompt with a BOS llama.cpp does not add, and
  every rendered chat prompt with two. Of the local byte-level GGUFs, only Hunyuan changes.
- **`deepseek-v3`, `hunyuan-dense`, `hy_v4` and `joyai-llm` pre-tokenizers.** They fell back to no
  pre-splitting, so numbers split differently from llama.cpp. They now use llama.cpp's three-regex
  group (digits in runs of at most three, CJK and kana runs, then words and punctuation).
- **USER_DEFINED tokens are split out of ordinary text, as llama.cpp does.** llama.cpp cuts every
  token whose final attribute is USER_DEFINED out of the text before SentencePiece or BPE runs,
  whether or not special tokens are parsed (`src/llama-vocab.cpp:3657` at 7dfa2410). Models did
  this only for template text. Gemma 3 vocabularies type runs of 2 to 31 spaces, tabs and newlines
  USER_DEFINED, so EmbeddingGemma encoded a five-space indent as four single-space pieces, and its
  embedding of the parity code prompt reached cosine 0.985 against llama.cpp. With the fix, all
  four parity prompts tokenize identically and every cosine is at least 0.99960
  (`experiments/architecture-parity/results/gemma-embedding/`). Tags such as Gemma's `<b>` and
  gpt-oss's `<|channel|>` in raw text now map to their tokens too. Texts llama.cpp forces to
  CONTROL, such as `<end_of_turn>`, stay ordinary text. Each search is bounded to its text
  fragment, so the split runs in linear time in the input.
- **Qwen3.5 multi-token-prediction blocks are no longer loaded as decoder layers.**
  Qwen3.5-35B-A3B declares `block_count` 41 with `nextn_predict_layers` 1, where block 40 is the
  MTP head with `nextn.*` tensors and no attention projection. Models counted it as a 41st layer
  and failed to load (`Tensor not found: blk.40.attn_qkv.weight`). It now runs `block_count`
  minus `nextn_predict_layers` layers, as llama.cpp does, and does not run the MTP block.
- **Qwen3-Next GGUFs without `full_attention_interval` load.** The published
  Qwen3-Next-80B-A3B GGUF carries no `full_attention_interval`; llama.cpp then uses 4, and Models
  refused the file. Models now uses 4 too. A per-layer `attention.recurrent_layers` array, which
  llama.cpp prefers, is checked against the interval and a disagreement is refused.
- **Qwen3-Next reads its Gated DeltaNet value heads in grouped order (architecture parity).**
  Qwen3-Next keeps the checkpoint's grouped order, where value head `v` reads key head
  `v / (value heads / key heads)`, and llama.cpp repeat-interleaves query and key for it
  (`src/models/qwen3next.cpp:503-525` at 7dfa2410). Qwen3.5's conversion reorders the value-side
  tensors to tiled order so the recurrence can read key head `v % key heads`, and Models applied
  that tiled mapping to Qwen3-Next as well, pairing half of the 32 value heads with the wrong key
  head while still producing fluent text. On the parity protocol Qwen3-Next-80B-A3B Q4_0 read
  top-1 0.4375, mean KL 3.329 and p99 KL 13.10 before, and passes after with top-1 0.9922, mean
  KL 2.571e-03 and p99 KL 6.942e-02 against byte-identical oracle logits
  (`experiments/architecture-parity/results/qwen3next/`, no-repack oracle). Qwen3.5,
  Qwen3.5-MoE and EdgeRock are unchanged. Grouped decisions refuse a grouped-order file.
- **DeepSeek-V2 applies the rotary magnitude llama.cpp's graph applies, and rounds the YaRN
  correction bounds (architecture parity, #536).** `Deepseek2Config.ropeAttentionFactor()` returned
  `1 / (1 + 0.1 ln(factor))`, the factor llama.cpp passes to ggml, without the `1 + 0.1 ln(factor)`
  that ggml's `rope_yarn` multiplies back in. For DeepSeek-V2-Lite (factor 40) that scaled the
  rotary cosine and sine by 0.7305 and every rope-part query-key product by 0.53. The magnitude is
  now 1.0 whenever the file publishes a YaRN log multiplier, as the V2-Lite files do, and
  `1 + 0.1 ln(factor)` when it does not. `attentionScale()` now includes that magnitude; for
  V2-Lite it stays 0.114721, because the magnitude there is 1.0. `Deepseek2ForwardPass` now rounds
  the YaRN correction bounds outward, as ggml does unless a graph turns it off. Every
  `deepseek2` output with rope scaling changes; before, the model emitted only newlines once
  prompted with its own chat template. DeepSeek-V2-Lite-Chat Q4_0 now passes the parity protocol
  with top-1 0.9844 and mean KL 1.275e-02 (`experiments/architecture-parity/results/deepseek2/`).
- **Gemma 3n rotates its sliding layers at the right rope base and scales the per-layer embedding
  (architecture parity, #525).** Every layer rotated with `gemma3n.rope.freq_base` (1000000 on
  E2B). The published files carry no `gemma3n.rope.freq_base_swa`, and llama.cpp then rotates the
  sliding-window layers at its default of 10000; Models now does the same
  (`Gemma3nConfig.DEFAULT_SLIDING_ROPE_THETA`), and reads `rope.freq_base_swa` when a file declares
  it. The per-layer token embedding row is now multiplied by the square root of the per-layer
  width (16 on E2B), as llama.cpp's `build_inp_per_layer` does. Before, Gemma 3n produced
  corrupted text on published weights. Gemma 3n E2B-it Q8_0 now passes the parity protocol with
  top-1 0.9922 and mean KL 1.660e-03 (`experiments/architecture-parity/results/gemma3n/`). The
  public record `Gemma3nConfig` gains a `slidingRopeTheta` component; the previous constructor
  remains and gives the sliding layers `DEFAULT_SLIDING_ROPE_THETA`.
- **YaRN models on the Llama graph honour `rope.scaling.yarn_log_multiplier` and
  `rope.scaling.attn_factor` (architecture parity, #535).** The rotary magnitude was always
  `1 + 0.1 ln(factor)`, and both keys were ignored. It is now llama.cpp's
  `get_yarn_attn_factor`: `mscale(factor, 1) / mscale(factor, multiplier)` when the file declares a
  multiplier, `mscale(factor, 1)` otherwise, times `attn_factor`
  (`LlamaConfig.yarnMagnitude`). Ministral 3 declares a multiplier of 1.0, so its rotation is now
  unscaled. A YaRN file that declares no multiplier and no `attn_factor` other than 1.0 is
  unchanged. Ministral 3 3B Instruct 2512 Q4_K_M read top-1 0.8359 and mean KL 0.1850 before
  and passes after with top-1 0.9844 and mean KL 1.918e-03 against byte-identical oracle logits
  (`experiments/architecture-parity/results/mistral3/` and its `before/`). A YaRN file that declares
  `rope.scaling.yarn_ext_factor` other than 1.0 now fails to load with `Unsupported
  rope.scaling.yarn_ext_factor`; before, the key was ignored.
- **Gemma 1 Q4_0 loads again: the planner and the decoder read one architecture list (#527).**
  `ModelTopology` kept the Llama-only staged FFN and final-layer pruning off only for `gemma3`,
  while `LlamaForwardPass` refuses them for every Gemma architecture and Granite. Gemma 1.1 2B
  Q4_0 got the staged plan and failed at load with "execution plan selected Llama-only layer
  shortcuts for GEMMA". `DecoderArchitecture.usesStandardLlamaLayerSemantics()` now holds the list
  (`gemma`, `gemma2`, `gemma3`, `gemma-embedding`, `granite`) and both sides read it, so no file of
  these architectures is given that plan. Gemma 1.1 2B-it Q4_0 passes the parity protocol
  (`experiments/architecture-parity/results/gemma/`).
- **Phi-3 drops whitespace after its special tokens, as llama.cpp does (#527).** llama.cpp gives
  every special token of a file whose `general.name` contains `phi3` or `phi-3` the right-strip
  attribute, except `<unk>`, `<s>` and `<|endoftext|>`. Models encoded the newline after
  `<|user|>`, `<|end|>` and `<|assistant|>`, and the text after `<|user|>` took a dummy-prefix
  space, so Phi-3's rendered chat prompts tokenized differently from llama.cpp. Whitespace after
  such a token in template text is now dropped, and the strip carries into the next prompt
  segment, so leading whitespace of an ordinary segment that follows one is dropped too. Phi-3
  prompt tokens change; Phi-3 mini 4k instruct Q4 now tokenizes all four parity prompts as
  llama.cpp does (`experiments/architecture-parity/results/phi3/`).
- **Template text splits the token texts llama.cpp forces to CONTROL (#527).** llama.cpp marks
  end-of-turn, end-of-message, fill-in-the-middle and end-of-generation texts as CONTROL whatever
  type the file declares, and splits them out of template text. Models now does the same for the
  63 texts in `GgufTokenizer.LLAMA_CPP_FORCED_CONTROL_TEXTS` (among them `</s>`, `<eos>`,
  `<end_of_turn>`, `<|im_end|>`, `<|endoftext|>`, `[PAD]` and the FIM markers), plus Flint's
  `<|user|>` and `<|observation|>`, and leaves `</s>` ordinary in vocabularies llama.cpp exempts
  (those containing `<rfl:parameter name="`, `<|tool_response>` or `<|plamo:eos|>`). Gemma 1.1
  types `<end_of_turn>` NORMAL, so Models spelled it out where llama.cpp emits token 107; Qwen's
  NORMAL-typed `</s>` in a control segment is now one token, and is still not a terminator. Raw
  text is unchanged. Where a vocabulary carries two spellings of one category, llama.cpp
  forces only the first it meets; that case is not reproduced.
- **`logit-dump` compares prompt tokenization as an application tokenizes:** raw prompts through
  `encode(String)`, template text through `encodeControl`, with the first differing index reported.

- **The reranker canary now runs the release it names (#507).** In a configuration of
  `:backend-java`, Gradle resolved `com.integrallis:backend-java:<release>` to the project itself,
  and the release's `models-api` to the `:models-api` project. From the canary's introduction
  (2026-11-14) its "released" arm therefore ran this build's jars, so every speed ratio and every
  token-exact check compared the build with itself, and a passing canary said nothing about the
  release. The lock also forced this build's Vectors onto the baseline. The baseline is now a
  detached, unlocked configuration with every in-build project substituted by its released
  module, so it resolves `backend-java-0.5.22.jar`, `models-api-0.5.22.jar` and
  `vectors-core-0.1.36.jar` from Maven Central. Both arms now run runtime jars followed by this
  build's test output, where the candidate used to run from loose main class directories.
  The ABBA order now applies within each pass of JVMs, not once over whole rounds of five: two
  arms running the same jars read cold load up to 9% apart at under 2% noise when each round's
  JVMs ran back to back. `-Pcanary.selfTest=true` runs this build in both arms to measure the
  instrument's own bias.
- **bge-m3 (XLM-RoBERTa) loads on the BERT path (#483).** `gpustack/bge-m3-GGUF` stores its
  single token-type row as the one-dimensional `token_types.weight [1024]`, and `BertWeights`
  accepted only `[dim, n]`, so the model could not be loaded. A one-dimensional table is now read
  as one row, as llama.cpp reads it; `BertWeightsTokenTypesTest` fails without the change and
  shows the two layouts encode identically. On the pinned Q8_0 the runtime then matches llama.cpp
  `918fe468` at min cosine 0.99976 on the committed 8 probes and 0.99953 on 44 WMT24++ sentences in
  ten languages, with token ids identical to llama.cpp and to BAAI's `tokenizer.json` on all 52;
  the GGUF's position table is HF's shifted by two rows, bit for bit
  (`benchmark-results/2026-11-28-bge-m3-intake/`). Against BAAI's PyTorch model
  (`BAAI/bge-m3@5617a9f6`, float32 on CPU) the Q8_0 reads min cosine 0.99937 on the 8 probes and
  0.99870 on the 44 sentences, with llama.cpp at 0.99935 and 0.99902 (#530,
  `pytorch-compare-standard8.txt` and `pytorch-compare-wmt24pp.txt` in the same directory). The
  models-bench `embedding-equivalence` gate
  gains a bge-m3 reference and `--probes`/`--reference` to run a caller's probe file against the
  reference generated from it, with the same digest checks. `BgeM3EmbeddingModelFixtureIntegrationTest`
  (`:backend-java:bgeM3EmbeddingIntegrationTest`) runs when the fixture is installed.
- **A decision asked beside others now reads the same tokens as when asked alone (#490).**
  `LetterDecisionEvaluator` encoded the state alone, froze it, and appended each encoded suffix.
  A byte-pair tokenizer can merge the state's last token with the suffix's leading newline: on
  Qwen3 1.7B, `" ?"` is token 937 alone, and `" ?\n"` is token 17607 in the whole prompt. So with two or
  more questions, every question read a token sequence it never reads alone, and its answer
  depended on what else was asked. On the letter path that moved the distribution. On the new
  fitted path, it fed the head a hidden state it was not harvested on: 10 of 10 TREC sealed items
  differed, by up to 0.423. The shared prefix now stops at the longest prefix of the state's tokens
  that every whole-prompt encoding starts with, and each question reads the rest of its own
  whole-prompt tokens. The state is still read once. `sharingThePrefixFeedsEachQuestionTheTokensItReadsAlone`
  (a scripted tokenizer that merges `?\n`) fails on the previous code.
- **Qwen3.5 no longer loses standalone double quotes when decoding (#493).** A GGUF that
  declares neither `tokenizer.ggml.bos_token_id` nor `cls_token_id` was given BOS id 1, and every
  decode path dropped that id. In Qwen3.5's vocabulary id 1 is an ordinary `"`, so a quote before
  a newline or at the end of the text vanished and pretty-printed JSON did not parse. The fallback
  to 1 now applies only when token 1 is not an ordinary token (as `<s>` is not), and decode drops
  the BOS id only when it is a control or unknown token, as llama.cpp's detokenizer does.
  `Tokenizer.bosToken()` returns `-1` for a vocabulary with no BOS, and embedding an empty input
  on such a model uses the EOS token. The other six local GGUF tokenizers (LFM2, LFM2.5, Laya,
  Qwen3, Qwen2.5, MiniLM) decode and encode as before.
- **A portable session prefix no longer carries native attention state (#425).** The batched
  attention kernel serves only a backend's default sequence; sessions run on the Java KV cache.
  Since 0.5.20 `writePrefix` bundled the kernel's retained store (the default sequence's) with a
  session prefix, and `readPrefix` wrote it over the receiver's live default-sequence store. Export
  now writes a zero attention length, import refuses any other value before touching the receiver,
  and `portablePrefixBytes` no longer counts the store. `PortablePrefixAttentionOwnershipTest`
  reproduces the defect without the native library (a kernel that retains state and records
  exports and imports) and fails on the previous code.

### Documentation

- **The README and the Using Models guide name the two GGUF loaders' prefill routes (#482).**
  `PureJavaBackend.load(Path)` installs the bundled Rust projection kernel when `backend-native`
  and its platform jar are on the runtime classpath and otherwise runs on the Vector API, with
  `-Dmodels.purejava.nativeKernels=false` or `GgufBatchedMatrixKernel.none()` keeping it there;
  `RustFfmBackend.load(Path)` installs the same kernel, fails when the library is missing, and is
  what ModelJars uses for artifacts qualified on `backend-native`. Both pages point at the
  diagnostics decisions that report the route.
- **The Spring AI and Spring Boot pages document fitted decision questions (#490):** registering a
  `DecisionArtifact` by question name, the `integrallis.models.decision.artifacts.<question-name>`
  property, the checks made at construction and at call time, and the `AnswerPath` each answer
  carries.
- **The `models-bench` README documents `replay-session`, `synthesize-session` and `decode-churn`
  (#475, #478).**
- **The README lists supported architectures instead of models.** "Supported Models" is replaced
  by "Supported Architectures": those with a test on published weights, then those checked against
  llama.cpp under the architecture-parity protocol (#552). The README and the Model Support page no
  longer list `deepseek2`, `gemma3n` and `qwen3next` as having open defects on published weights,
  and name the fixes. The README also states that Qwen3.5 mixture-of-experts dispatches to the
  Qwen3.5 forward pass, lists the executable GGUF tensor types and the published modules
  `models-tinystruct`, `models-decisions`, `models-audio` and `models-semantic-order`, and redraws
  the module diagram.

## [0.5.23] - 2026-11-22

### Added

- **`ModelsSpringAiDecisionModel`: Spring AI 2.1's `DecisionModel` over a local backend.** Yes/no,
  choice and score questions map onto `Noul`, `Choice` and `Score` with their criteria, and are
  answered by reading the model's distribution over lettered options, so any set of options can
  be asked. Several questions in one prompt share one read of the input when the model family can
  share a KV prefix, and the response metadata says whether they did. Text, fields and
  conversation inputs are supported; non-text parts are refused. Run end to end on Qwen3 1.7B
  (shared prefix proven) and Qwen3.5 4B (no shared prefix); no accuracy or latency is claimed for
  it. No auto-configuration yet. Single-session families such as LFM2 are not supported.
- **`PromptPrefixCacheOptions`: an opt-in prompt-prefix cache on `InferencePipeline` (#474).**
  Every `generate` call looks its prompt up against the prompts before it, forks the longest
  matching immutable KV prefix, evaluates only the tokens that are new, and publishes the prompt
  less its generation cue for the calls after it; a match that stops inside an entry uses a
  truncated view where the backend has portable prefixes. Entries are dropped least recently used
  when their reported bytes exceed the budget; `promptPrefixCacheMetrics()` reports lookups, hits,
  tokens reused and evaluated, entries and bytes. On Qwen3 1.7B Q8_0, a three-turn conversation
  and a sibling conversation sharing its system prompt produced the same greedy answers as cold
  evaluation; turn two reused the 118 tokens of turn one's published prefix and evaluated its 43
  new ones, turn three reused 160 and evaluated 41, and the sibling reused the 98 tokens of the
  shared head and evaluated 18: 376 of 597 prompt tokens in all (`promptPrefixCacheIntegrationTest`).
  No speed is claimed: the fixture test prints this machine's times as smoke, and the cost the
  cache adds to a cold first turn is unmeasured until it runs on a quiet host. The cache is off unless requested, is not combined with continuous batching, and
  publishes at the prompt end only, so an answer's tokens are evaluated again on the next turn.
  The design follows the replay point of Inco's Splash engine.
- **`LetterDecisionEvaluator` in `models-decisions`.** The lettered-prompt decision path as one
  class: the prompt layout, the letter tokens, and the shared-prefix orchestration.
  `ModelsTypesafeClient` now builds its prompt through it, so the two entry points cannot word the
  same question differently.

### Changed

- **Vectors dependency upgraded to 0.1.45** (from 0.1.36), with every module lockfile updated.
  Nine releases sit between the pins and none of them touches `vectors-core`, the one Vectors
  module `backend-java` uses: its main and test sources are identical at the two tags, so the
  GGUF kernels Models runs on are unchanged. What moved is in the modules behind the stores and
  the adapters. `vectors-storage` and `vectors-db`: Azure Blob Storage as a durable tier, a
  filesystem sandbox and a sync policy for the local backend, a listing that no longer fails on an
  entry that vanishes mid-walk, and a supplied content hash that now survives the collection, which
  introduces `metadata.bin` format version 2 for a collection holding a hash that cannot be derived
  from stored text (a recipe collection is one); such a collection cannot be opened by Vectors
  0.1.44 or earlier. `vectors-spring-ai`: Spring AI 2.1 `upsert` and query-vector search through
  the framework's template methods, corrected in 0.1.45 after 0.1.44 had bypassed them. The
  reranker canary's released baseline stays 0.5.22.
- **`models-spring-ai` depends on `models-decisions`** (which brings nothing beyond `models-api`),
  and its jar carries one class compiled against Spring AI 2.1. The rest of the artifact is still
  compiled against the 2.0 baseline and still runs on 1.1.x and 2.0.x, where that class is never
  loaded.
- Vectors is pinned to 0.1.45 (see the entry above). No unreleased Vectors runtime change is
  required.
- `backend-cuda` remains opt-in and unchanged (only its lockfile moved since 0.5.20). Its last
  recorded G1 result is exact-token parity on RTX 4090 at 31.26 tok/s; G4 passed at 6.184x against
  a 3.00x gate.

### Fixed

- **The Pure-Java Determinism audit's stale exemption for HuatuoGPT-o1-7B Q4_K_M is removed
  (#472).** The scheduled audit had been red on four of its five variants every Monday since
  2026-11-02 on its own guard: the model, listed as activation-exempt since #306, came out
  deterministic on every Panama variant three audits running. The exemption map is empty and the
  guard stays. Dispatched after the merge, the audit is green on all five variants (run
  45060998892).

### Qualification and dependencies

- **The 2026-11-08 reference-arithmetic attempt for LLaVA 1.5 7B is now in the record**, under
  `experiments/vision-catalog-qualification/results/reference-full-2026-11-08/`. It was the only run
  of runtime `78528c14` to exercise all eight backend gates, on the registered `m6a.4xlarge` EPYC
  7R13 class with eight threads and 1024 context, one worker per quantization. The 2026-11-09
  qualified run ran the six task gates against the F32 reference only, and the Milan README of that
  day records that nothing under `results/` referenced this runtime. Both quantizations match the
  fresh reference on all 80 cases and reproduce its dataset scores. Q4_K_S passes every gate.
  Q4_K_M fails only `strongestReferencePerformance`: F16-reference decode on `textvqa-37476` at
  1.1202 against the 1.10 ceiling, with its initial integration confirmation at 1.1219 and the
  longer confirmation passing at 1.0500. The result is retained unchanged as a failure, as the
  protocol requires. The published-0.5.18 admission already on main shows the same gate failing on
  `vqav2-132415014` at 1.1028, and the 0.5.19 admission passing at a worst of 1.0016 after the F16
  KV store change, so this record is the earlier of the two measurements before that change. No
  gate, threshold or admission changes. The candidate's raw logs stayed in the fleet archive, now
  past its deletion deadline; the committed subset is what survives, as for the sibling
  `arithmetic-full-2026-11-08` record.

## [0.5.22] - 2026-11-14

### Changed

- **Vectors dependency upgraded to 0.1.36** (from 0.1.35), with every module lockfile updated.
  0.1.36 restores k-means as the default IVF centroid trainer (0.1.35 had switched every IVF index
  to e-means unmeasured; measured, it was 2–16% slower at matched recall on the audit corpus —
  e-means stays available as `IvfBuildParams.withTrainer(CentroidTrainer.E_MEANS)`), fixes a
  0.1.34 regression where a persistent recipe collection could not be created at a storage path
  that did not exist yet, adds the upstream MIT notice for the FAISS e-means port, makes the
  vectors recall gate uncacheable, repairs its benchmark-comparison tooling and records the 0.1.35
  measurements in its CHANGELOG. None of it touches the GGUF kernels Models runs on: the
  batched-matmul path measured 0.986–1.045× between vectors 0.1.34 and 0.1.35 and is unchanged in
  0.1.36. The reranker canary's released baseline stays 0.5.21.

## [0.5.21] - 2026-11-14

### Added

- **`models-tinystruct` integration module.** Tinystruct and TypeSafe adapters for semantic
  dispatch, chat, embedding and reranking: `ModelsTinystructChatModel`,
  `ModelsTinystructEmbeddingModel`, `ModelsTinystructReranker`, `ModelsTypesafeClient` and
  `ModelsTypesafeRuntime`, with routed variants. This is a **new published artifact** on Maven
  Central, `com.integrallis:models-tinystruct`, alongside the existing integration modules.

- **Portable batched reranking.** `BertForwardPass.encodeBatchCls` accepts ragged rows - documents
  of different lengths - and `RerankingModel.scoreAll` routes to `scoreBatch` by default, with
  implementations free to override. `GgufRerankingModel` implements it as described under
  Performance below.

### Changed

- **Vectors dependency upgraded to 0.1.35** (from 0.1.34), with every module lockfile updated.
  Consumers resolving models transitively pick up that release, which is largely allocation
  elimination across the HNSW, Vamana and collection search paths, and which also adds
  `SearchResult.rawScoreOf()` / `SimilarityFunction.rawScoreOf()`, runtime-queryable dispatch
  counters with per-route latency histograms, and an actionable error when the
  `jdk.incubator.vector` module is missing.

- **Opt-in compact F16 KV cache storage for the Java path (#438).** When
  `models.purejava.halfPrecisionKvCache` is enabled, `KvCache` stores F16 bit patterns in
  `short[]` - two bytes an element rather than four - instead of rounding through F16 and retaining
  `float[]`; `key()`, `value()`, `keySlice()`, `valueSlice()` and attention views widen on read, and
  `KvStorage.readInto` (#447) fills caller buffers without a per-slot allocation. The default F32
  path is unchanged. No speed figure is claimed for this option; none was measured.

- **Reranker `scoreBatch` no longer synchronizes on the model instance (#448).** Only `score()` and
  `close()` hold the instance lock; the forward pass serializes inside `BertForwardPass`. The
  `closed` flag is an `AtomicBoolean`. A behavioural change, not a measured one.

- **`GgufTokenizer` builds token ids into an `int[]` instead of boxing them (#435, #437).** The
  WordPiece trie those issues also introduced on `main` before release is **not** in 0.5.21: its
  load cost measured +62 ms on every model load and its hot-path benefit was never measured, so the
  v0.5.20 longest-match returns (see `benchmark-results/2026-11-14-reranker-path-fix`).

### Fixed

- **`scoreAll` threw on any batch of documents with unequal lengths (#455).** The batched BERT
  pass masked padded positions as keys and as queries with one condition and then ran softmax over
  every row, so a padded query row had no finite input. The pinned MS MARCO MiniLM reranker threw
  on its own integration test's six documents. Bisected to `v0.5.20..main`; fixed in #456 and then
  made unconstructible by the packed layout below. A unit-tagged test drives the real forward pass
  with ragged lengths and fails without the fix.

- **Tokenizer no longer exposes its internal arrays (#436).** `GgufTokenizer` returned references
  to internal state (SpotBugs `EI_EXPOSE_REP`), letting a caller mutate a tokenizer's data through
  a returned array. Also corrects the BERT F32 projection path.

### Performance

- **Batched reranking packs documents end to end instead of padding (#457).**
  `BertForwardPass.encodeBatchCls` lays the batch out with no padding: projections run over exactly
  the real tokens, each weight block dequantized once for every token of every document, and
  attention runs per document over its own tokens with the same operations as the single-sequence
  pass. Measured on the registered host class against released 0.5.20 with the pinned MS MARCO
  MiniLM-L6 Q4_K reranker, five interleaved rounds
  (`benchmark-results/2026-11-14-reranker-path-fix`): `scoreAll` p50 **0.977x** (447.6 -> 437.3 ms),
  `scoreAll` p95 **0.681x** (642.9 -> 437.7 ms), `score()` p50 0.989x, cold load **1.001x**, scores
  identical to nine decimal places. This replaces the padded batch that reached `main` with #440,
  which measured **1.31x slower** than the sequential loop it replaced and 1.39x slower to load;
  neither of those shipped.

- **Opt-in: K-quant BERT projection weights pre-dequantized to F32 at load (#360, #452).**
  `-Dmodels.purejava.bert.preDequantizeKQuant=true` widens Q4_K/Q5_K/Q6_K **projection**
  weights to F32 when loading, so pure-Java scoring runs F32 dot products instead of
  dequantizing on every token. **Default off.** Measured on the registered host class with the
  pinned MS MARCO MiniLM-L6 Q4_K reranker (`benchmark-results/2026-11-14-reranker-predequantize-ablation`):
  warm scoring **1.33x faster** (pair p50 79.9 -> 59.0 ms, batch p50 597 -> 450 ms), cold load
  **1.77x slower** (222 -> 393 ms), **+12.2 MB** for that model's six Q4_K projections, and
  **scores move past the model's qualification tolerance** - up to 0.038 on the probe's six
  documents, ordering preserved, and the pinned ONNX equivalence test fails by 0.075 against its
  0.05 tolerance - because F32 matmul on widened weights is different arithmetic from the
  quantized-activation K-quant matmul. A qualified model's record is a claim about exact outputs,
  so this is selectable and not the default. Never applied to the `token_embd`/`position_embd`
  tables (row lookups, not multiplications), and never when a batched matrix kernel accepts the
  quantized type, so the native `bert`/`nomic-bert` path keeps its quantized route whatever the
  property says.

## [0.5.20] - 2026-11-12

### Added

- **Portable-prefix serialization for native attention kernels (#425).**
  `BatchedCausalAttentionKernel` gains `supportsPortableState()`, `retainedStateBytes()`,
  `writeRetainedState()` and `readRetainedState()`. `NativeCausalAttention` implements full
  F16 bit-pattern round-trip through `HeadMajorKvStore`; the native KV store supports
  `restore()` in both F32 and F16 layouts. The `ATTENTION_STATE_UNSUPPORTED` guard in
  `PureJavaBackend.portablePrefixCapabilities()` is removed and replaced by a granular
  capability check: any kernel that advertises portable state is accepted. An end-to-end
  integration test (MHA synthetic model, donor native-attention → export → receiver
  native-attention) verifies exact continuation parity.

- **Atomic block-range assembly for portable prefix transfer (#428).**
  `PortablePrefixBlock` records and `PortablePrefixInferenceBackend.writePrefixBlock` /
  `readPrefixBlocks` support exporting arbitrary, possibly overlapping token ranges and
  assembling them into a single prefix. The assembly path in `PureJavaBackend` reconstructs
  the KV cache from supplied blocks, detects gaps and duplicates, enforces the advertised
  budget, and re-exports the assembled prefix so the returned `SharedPrefix` has the
  correct runtime type. Edge-case coverage: exact continuation, overlap, missing head,
  reordered blocks, duplicate blocks, wrong identity, budget too small, negative start,
  end beyond token count, and invalid export range.

- **Batched multi-document embedding with LAST_TOKEN pooling (#390).**
  `GgufEmbeddingBackend.embedAll` now uses `prefillBatchHiddenStates` when the backend
  supports batch prefill, the model uses LAST_TOKEN pooling, and the document count fits
  within the backend's `maxBatchSize()`. Each document receives an isolated session; hidden
  states are extracted per document and cleaned up. Fallback to sequential `embed()` is
  preserved for MEAN/CLS pooling, backends without batch support, single documents, and
  batches exceeding capacity.

### Release validation

- Vectors remains pinned to 0.1.34. No unreleased Vectors runtime change is required.
- `backend-cuda` remains opt-in and unchanged. Its last recorded G1 result is exact-token
  parity on RTX 4090 at 31.26 tok/s; G4 passed at 6.184x against a 3.00x gate.

## [0.5.19] - 2026-11-10

### Changed

- Store the native vision attention cache as F16 bits instead of widened F16 floats,
  halving its retained K/V storage. Widening loads preserve the operands and accumulation
  order; parity tests cover nine attention shapes and every binary16 encoding. ARM uses
  shared scalar reductions without per-position staging allocations.
- On the registered EPYC 7R13 host class with eight threads, the source-candidate integration
  confirmation decode ratio improved from 1.10080 to 0.98727 against a 1.10 ceiling.
  Raw candidate median decode improved 1.088x initially and 1.097x on confirmation;
  candidate/reference ratios improved 1.088–1.115x across two schedules and two reference
  KV formats. Greedy tokens matched exactly. Raw evidence and the table generator are in
  `experiments/vision-catalog-qualification/results/2026-11-10-f16-kv-store/`.
  These integration results do not establish catalog admission: both LLaVA quantizations
  still require the complete eight-gate run against the released artifacts, and Q4_K_M
  must also clear its strongest-reference task-performance gate.

### Release validation

- Vectors remains pinned to 0.1.34. Its only subsequent main-branch change updates the
  Apple topology probe workflow; no unreleased Vectors runtime change is required here.
- `backend-cuda` remains opt-in and unchanged. Its last recorded G1 result is exact-token
  parity on RTX 4090 at 31.26 tok/s; G4 passed at 6.184x against a 3.00x gate. No fresh
  device measurement is claimed for this release.

## [0.5.18] - 2026-11-10

### Added

- **LLaVA 1.5 7B Q4_K_S and Q4_K_M pass every task gate of the frozen vision qualification.**
  Token agreement is **1.000 with zero disagreements** on both variants -- all 64 nonblank
  generated sequences match the independent reference exactly -- and dataset score loss is
  **+0.0000** on both VQAv2 and TextVQA. Decode runs **11-14% faster** than the reference on every
  measured case, with worst-case latency ratios of **0.9546** (Q4_K_S) and **1.0113** (Q4_K_M)
  against a 1.10 ceiling.

  Measured on an AWS `m6a.4xlarge`: AMD EPYC 7R13, 16 logical / 8 physical cores, AVX2 only, eight
  threads, 1024 context, F32 KV, against an independently built llama.cpp at the recorded oracle
  commit. Full artifacts, receipts and per-case timings are retained under
  `experiments/vision-catalog-qualification/results/2026-11-09-qualified-m6a-epyc7r13/`.

  **The host class decides the performance gates.** The identical runtime measured decode ratios of
  1.44 to 1.67 on two hosts whose physical core counts differed from the registered class; those
  runs are retained as failed evidence rather than deleted.

  **The arithmetic itself is host-portable.** Four hosts produce byte-identical token sequences --
  EC2 EPYC 7R13, Hetzner EPYC-Milan, and an EPYC-Genoa box both with AVX-512 exposed to the JVM and
  with the JVM capped to 256-bit vectors, 0 of 80 cases differing in each comparison. A single
  earlier Genoa run reporting 0.96875 / 0.984375 is unreproducible and withdrawn; its artifacts were
  not retained, so its cause cannot be established. Evidence for the retraction is committed under
  `experiments/vision-catalog-qualification/results/2026-11-10-host-portability-genoa/`.

  A passing backend result is necessary but not sufficient for catalog admission, which additionally
  requires ModelJars to verify both files through its installer and answer an image question through
  its public API.

### Changed

- **Vectors pinned to 0.1.34**, which caps an explicit `vectors.gguf.threads` override at the
  machine's compute-thread count rather than at its processor count. Measured on an 8-logical /
  4-physical box, decode ran 10.13 tok/s at four threads against 7.20 at eight: honouring a pinned
  eight literally cost **29%**.

### Fixed

- **The native attention kernel grows its retained KV store instead of allocating the declared
  context.** It keeps its own K and V and allocated `heads * width * capacity` floats for each of
  them per layer on the first token touching that layer, where capacity is the declared context: for
  a 32-layer MHA 7B at its declared 4,096 that is 128 MiB per layer and **4 GiB** held before a
  sequence reaches a tenth of it, on top of the `KvCache` holding the same positions. Present in
  0.5.15 through 0.5.17. Growth follows `SequenceGrowth`, the definition the Java caches already
  use; head-major means the per-head stride is the allocated position count, so growing restrides
  each head's run.

  The arithmetic is unchanged: the per-element F16 round trip keeps the same operand, order and
  conversion pair, and only the destination offset moves from the ceiling to the allocated stride.
  `Session.allocatedStateBytes()` now includes the kernel's retained bytes, which its javadoc
  already promised and which were omitted on the native route -- roughly half the truth.

- Reuse the Needle 2 lane scratch instead of allocating two lane-count arrays and a
  lane-count-by-model-width array on every layer of every token. The lane buffers alternate rather
  than being shared, because `executeLayer` returns the buffer that becomes the next layer's input
  and computes each output lane from every input lane, so one buffer would have the mixing read
  lanes it had already overwritten.

- Grow DeBERTa's relative-index buffers on demand. They were already cached per sequence length, so
  the cost was discarding a `sequenceLength^2` array whenever the length changed -- which a
  reranker sees constantly across query-document pairs.

- **Report reranker pair truncation instead of dropping tokens silently.** Both qualified rerankers
  truncated query-document pairs to their window with no record, so a score computed on a prefix was
  indistinguishable from one computed on the whole pair; on conversational memory about one candidate
  in eight is truncated. `TokenizedPair` now carries `droppedTokens`, and `GgufRerankingModel` and
  `DebertaV2Engine` expose a cumulative `TruncationReport`. Truncation behaviour itself is unchanged,
  because changing the strategy would change scores and invalidate the reranking qualifications.

- Retry the JJava kernelspec fetch when the notebook image is built. `wget` aborts on a
  network-layer failure rather than retrying it, so one brief GitHub-releases outage failed the
  notebooks job on `main` and on an unrelated pull request in the same minute, after 23 consecutive
  passes.

- `profile-decode` can measure the production route. It loaded through a path that passes no kernel,
  so every decode profile it produced described the pure-Java Panama path: an eight-thread LLaVA
  profile taken that way spends 9,780 of 11,204 samples in `ggufQ4_KQ8_KLongOffsetRowDot` and 43 in
  native frames, because the Rust kernel was never opened. `--native true` injects the installed
  kernel through the same `ServiceLoader` selection the LLaVA backend performs, and refuses with a
  named error when no provider answers rather than quietly measuring Java. The difference is
  material: native decode runs 10.13 tok/s at four threads where the pure-Java path runs 2.23.

## [0.5.17] - 2026-11-08

### Fixed

- Forward the native matrix kernel supplied to the public EmbeddingGemma 2 loader
  into its encoder. Eligible projections now reach the supplied kernel; unsupported
  types and shapes retain the existing Java implementation and backend ownership.

### Changed

- Partition EmbeddingGemma 2 attention over independent heads using the existing
  Java GGUF worker pool at 128 or more tokens. Shorter inputs use the same arithmetic
  inline. The dedicated ccx33 512-token comparison measured 3.34 seconds versus
  9.08–9.13 seconds for the published Models control and 6.42 seconds for the 300M
  embedding control, with bit-identical vectors. Exact revisions, raw results,
  scheduling comparisons and rejected experiments are recorded in
  `experiments/embedding-throughput-390/RESULTS.md`.

### Qualification and dependencies

- Preserve the existing embedding oracle gate and all catalog qualifications.
  Memory's proposed stricter accuracy/latency targets, bulk ingest and retrieval
  acceptance remain separate work; these component measurements do not establish
  a newly qualified memory default. ModelJars must consume this release before
  released-API performance can be claimed.
- Retain released Vectors 0.1.33; no unreleased Vectors changes are required.
- `backend-cuda` remains opt-in and its numeric path is unchanged. The last recorded
  G1 result is exact-token parity on RTX 4090; G4 is 6.184x against a 3.00x gate.
  Device gates were not rerun for this release; the prior evidence remains under
  `benchmark-results/2026-10-07-g4-dualpath`. No CUDA qualification for
  EmbeddingGemma 2 is claimed.

## [0.5.16] - 2026-11-08

### Fixed

- Reduce CLIP normalization roundoff by accumulating moments in double precision.
  Match the upstream QuickGELU reciprocal-then-multiply operation order in both
  the Java fallback and native implementation. A pinned PyTorch float32 fixture
  covers the activation independently of model outputs.

### Changed

- Store native LLaVA causal-attention keys and values by head while retaining F32
  arithmetic, and remove redundant bounds checks through fixed-size Q4_K block
  views. The same-host caption measurements preserve every generated token and
  show 2.99–3.09% lower decode latency for the cache layout, with a further
  0.80–1.01% from the Q4_K views. These are component diagnostics, not catalog
  qualification claims. Rejected arithmetic and performance experiments remain
  evidence only and are not included in the runtime.

### Qualification and dependencies

- Catalog admission remains separate from this library release. It requires the
  complete paired task and performance results, public ModelJars API execution,
  and verification of the actual released artifacts. The original qualification
  reports remain immutable; publishing this library does not change their verdicts.
- Retain released Vectors 0.1.33. No unreleased Vectors changes are required or
  included in this runtime.
- `backend-cuda` remains opt-in and its numeric path is unchanged. The last recorded
  G1 result is exact-token parity on RTX 4090; G4 is 6.184x against a 3.00x gate.
  Device gates were not rerun for this release; the prior evidence remains under
  `benchmark-results/2026-10-07-g4-dualpath`.

## [0.5.15] - 2026-11-08

### Added

- LLaVA 1.5 image-question inference through `ImageInferenceBackend`,
  `LlavaBackend.load(textGguf, mmprojGguf)` and a two-file `PureJavaBackend.load`
  overload. The supported profile is the converted 23-block CLIP encoder with an
  MLP projector. Image preprocessing, projection, decoder prefill and model ownership
  use the public runtime path. Incompatible projectors, including Qwen3-VL, are rejected.
- Reproducible vision qualification with pinned public VQAv2/TextVQA subsets, paired
  blank-image controls, independent PyTorch encoding and external llama.cpp decoder
  comparisons. The comparator is not linked into or distributed with the runtime.

### Changed

- Retain native dense vision projections and attention, packed Q4_K rows with the
  original reduction contract, tiled Q6_K prefill, shared activation preparation and
  coordinated worker pools. Remove the rejected load-time Q8 conversion path.
- Reuse Qwen3.5 decode scratch across a session instead of allocating it per token
  (#374). Resolve byte-fallback tokens once and skip impossible tokenizer probe
  lengths (#375).
- Separate preprocessing, weight loading, prefill and benchmark orchestration, and
  strengthen native attention input validation and load-failure cleanup.

### Qualification and dependencies

- **This library release does not qualify the LLaVA catalog candidates.** On the
  frozen pre-merge workload, both quantizations pass answer-accuracy gates but fail
  the 99% token-sequence agreement and faster-reference decode-performance gates.
  All measured results and the crossed diagnostics remain in
  `experiments/vision-catalog-qualification/results/2026-11-08`. No public model
  admission or released-runtime qualification is asserted by shipping the API.
- Retain released Vectors 0.1.33, whose Central JAR matches the measured dependency.
  Later Vectors main-branch changes are outside this release and are not needed by
  this runtime. No source-composite dependency is published.
- `backend-cuda` remains opt-in and its numeric path is unchanged. The last recorded
  G1 result is exact-token parity on RTX 4090; G4 is 6.184x against a 3.00x gate.
  Device gates were not rerun for this release; the prior evidence remains under
  `benchmark-results/2026-10-07-g4-dualpath`.

## [0.5.14] - 2026-11-04

### Fixed

- **The default session context is the model's declared maximum again, and the caches grow**
  (#357, replacing the fix shipped in 0.5.13). 0.5.13 capped the default capacity at 8192. That
  was the wrong fix: the cap was a figure chosen here rather than measured from anything, and it
  traded a crash for the quieter failure of refusing, at 8193 tokens, a prompt the model accepts.

  A declared context states what a model can attend to, and a caller is entitled to all of it.
  What a session must not do is allocate it at open, which is where the original heap exhaustion
  actually came from. `KvCache` and `LayeredKvCache` already grew from 16 positions by doubling,
  so the llama, Gemma 4, GPT-OSS, MobileMoE and Flint key-value caches were never affected. Four
  architectures route through neither and held their caches eagerly -- Qwen3.5 (the reported
  crash), DeepSeek-V2, LFM2 and Needle2 -- and all four grow now. Score buffers sized from the
  ceiling are fixed on every path, including those whose caches were already lazy, and two
  write-only buffers in the llama pass are deleted. The growth policy is one class,
  `SequenceGrowth`, shared by all eleven call sites including both caches, because it existed in
  eight copies in the first draft of this change and that divergence is what let #357 hide.

  A session opened at a declared 262,144 holds about a thousandth of that until a sequence reaches
  further. `models.purejava.maxContextLength` and a per-model recommendation keep their real use:
  capping how far growth may go, for a deployment that wants a hard refusal rather than a cache
  that keeps growing.

- **Plan settings resolve through three tiers, so a caller can outrank a deployment property**
  (dependency for ModelJars#277, which asks for a per-runtime context bound). Settings resolved
  through two tiers, the deployment map beating the recommendations map, and the deployment map is
  built inside `fromSystemProperties` from the JVM's own system properties -- no caller could
  contribute to it, and `BackendConfiguration.environment` is diagnostics that reaches no planning
  decision. A ModelJars caller could therefore bound a session's context only through a JVM-global
  property, which is the complaint #357 was filed about.

  Resolution is now `overrides` > system properties > `recommendations`. A recommendation is what a
  ModelJar says about itself and rightly loses to a deployment-wide setting; an override is what the
  caller asked for on this one load and beats it. `BackendConfiguration` gains an `overrides`
  component, with its three-argument constructor retained and deprecated so callers compiled against
  the old record keep linking. Behaviour is unchanged until a caller supplies overrides, and none
  does yet: every existing path passes an empty map and falls straight through to the tier it used
  before.

## [0.5.13] - 2026-11-04

- **Size the GGUF and native kernel pools from the machine's performance cores instead of
  `Runtime.availableProcessors()`, on Vectors 0.1.33.** One typed decision on Qwen2.5-1.5B Q4_K_M
  cost 2530 ms on an i9-14900HX (8 performance cores with 2 threads each plus 16 efficiency cores,
  32 logical) and 877 ms at the eight threads the machine implies: **2.88x**, within 1% over three
  repeats, with identical accuracy in every arm. `availableProcessors()` counts efficiency cores as
  equals and counts two hardware threads of one core as two cores, and a pool that divides work
  evenly and meets at a barrier costs whatever its slowest member costs, so one efficiency-core
  thread held up all thirty-two. The native pool now asks `VectorUtil.computeThreads()` for the
  same number the Vectors executor uses, rather than reading the machine independently; a
  non-positive answer degrades to the processor count rather than becoming a thread count.

- **The execution planner asks whether an executor retains a stage publication, not what it is
  called.** Eight sites compared against the literal `"persistent"`, so Vectors 0.1.33's new
  `countdown` default silently switched off every staged-quantized optimisation -- correct output,
  quietly slower. `RuntimeFingerprint.sharesStagePublication()` is now the single place that knows
  executor names, and an unknown executor answers false, so a new one is opted in deliberately.

- **Claim kernel work per row chunk and per query head instead of splitting it by worker index.**
  The native pool divided every job evenly by index, which costs whatever the slowest partition
  costs on a machine whose cores are not interchangeable; rows are now chunked four times finer than
  the partition count and claimed from one counter, worth 1.07x at 32 threads on the hybrid part
  measured with the published Java and only the library swapped. Attention had the same defect
  twice over and worse: it split over `num_kv_heads`, so a grouped-query model with two KV heads
  used two threads however many the pool had, and it refused to partition at all when
  `num_kv_heads == 1`, running every query head of a multi-query model on the calling thread. Query
  heads are independent and are claimed individually now, four to sixteen times more parallelism.
  Which thread folds a row or head cannot change its value, so both are bit-identical to the splits
  they replace by construction, and tested across thread counts with a sentinel that makes an
  unclaimed row visible as itself.

- **A session no longer allocates the model's full declared context at open** (#357). Opening
  Qwen3.5 4B exhausted an 8 GB heap before answering anything: a session allocated its whole key
  and value cache up front, and 262,144 declared positions is about 17 GB of fp32. **352 of the 461
  catalog models that declare a context declare more than 8192**, the largest at 1,024,000, so this
  was not one model's problem. The default capacity is `min(declared, 8192)`, resolved in the one
  method every architecture's capacity goes through, and it logs once when it bounds, naming the
  three ways to raise it. A model already at or below the bound is unaffected.

  **Superseded by 0.5.14**, which replaces this cap rather than keeping it. See that entry.

- Close most of the ONNX executor's per-operator gap to onnxruntime on Paradee-8M
  (`benchmark-results/2026-11-03-onnx-executor-parity`): Transpose, Slice, Concat, Gather, Expand,
  Pad and Resize copy whole rows instead of single elements; Pow by 2 and 3 is a product; exp,
  tanh, logistic and erf use onnxruntime's MLAS approximations (MIT), as new Rust exports
  (`jmodels_onnx_{exp,tanh,logistic}_f32`, ONNX kernel ABI 2) with a bit-identical Vector API
  fallback, replacing the per-element `libm` erf and the `libm` dependency; the LSTM input side is
  one matrix product; a broadcast scalar on the left of float arithmetic is vectorized; MatMul
  folds a batch over a shared right-hand matrix. Operator time on 50 Harvard sentences fell from
  14.92 s to 9.45 s against onnxruntime's 7.56 s on the loaded dev box; seeded parity holds on both
  routes (40 of 40, worst 61.43 dB native, 60.87 dB pure Java). The throughput gate itself is
  measured on a quiet box against a released library.

## [0.5.12] - 2026-11-02

- Run the ONNX executor's matrix products, sines and erf on Models-owned Rust kernels when the
  bundled native library is present: `NativeOnnxKernels` in `backend-native` implements the new
  `OnnxKernels` interface of `models-backend-onnx` with a single-threaded `matrixmultiply` sgemm
  (every MatMul and Gemm, the im2col form of every Conv, the wide ConvTranspose path), an AVX2/FMA
  sine evaluated in double precision with exact range reduction, and an erf from `libm`.
  `ParadeeTextToSpeechModel.load` uses them by default and reports the route as `onnx-kernels` in
  its diagnostics, falling back to the pure-Java kernels (and saying why) where the platform has
  no library. Seeded parity against onnxruntime holds on the new route: 40 of 40 cases, cosine
  1.000000, worst 62.10 dB. The executor also gains faster float Clip, contiguous Less and
  bool-to-float conversion. No speed figure is claimed here; the dev machine was saturated, and
  the throughput gate is measured on a quiet dedicated box against the released library.

- This focused release is based on 0.5.11, as 0.5.11 was on 0.5.10; the main-branch GGUF
  tokenization and decoder changes remain deferred.

## [0.5.11] - 2026-11-02

- Execute ONNX graphs in process, in pure Java, with no ONNX Runtime: `models-backend-onnx` gains a
  protobuf wire reader, a tensor type with float, double, 64-bit integer and byte stores, an eager
  graph executor with constant folding and an injectable noise source, and the 56 operators the
  Paradee-8M graphs use (1-D `Conv` and `ConvTranspose`, bidirectional `LSTM`, `MatMul`, `Gemm`,
  `LayerNormalization`, `InstanceNormalization`, nearest `Resize`, reflect `Pad`,
  `DequantizeLinear`, `RandomNormalLike`, and the elementwise, structural and reduction set). A
  structural integration test checks the decoded Paradee-8M v1.2 graphs against their header
  triage: 2,117 nodes over 53 operator types in fp32 and 2,535 over 56 in int8, with 8,581,449 and
  7,867,227 initializer elements. Operators are implemented in scalar Java and are not yet
  optimized; no throughput claim is made. The module is published as
  `com.integrallis:models-backend-onnx`, because `models-audio` now depends on it.
- Add a Java port of misaki's English grapheme-to-phoneme path
  (`com.integrallis.models.audio.phonemizer`): the gold and silver dictionaries at misaki revision
  `fba1236`, the stem, number, currency and stress rules, and compound handling. The spaCy
  tokenizer and tagger are replaced by a rule-based approximation and there is no eSpeak fallback,
  because eSpeak NG is GPL-licensed; unresolved words are reported rather than guessed. Agreement
  with misaki itself is to be measured in the Paradee qualification record, not assumed. The four
  dictionaries ship inside `models-audio` under `META-INF/models/misaki/en/`, byte-identical to
  the misaki 0.9.4 wheel's files (Apache-2.0; digests in the jar's `META-INF/NOTICE`), so
  `ParadeeTextToSpeechModel.load(onnx, config)` needs nothing beyond the published artifact.
- Add `ParadeeTextToSpeechModel`, the publisher's own pipeline for Paradee-8M v1.2 over the two:
  sentence splitting, accent-matched phonemization, a 510-phoneme cap with pad tokens, the `speed`
  and `voice` inputs, sentence-level streaming, a seedable noise draw, and a phoneme-level entry
  point for feeding the publisher's phonemes. Paradee is **not qualified** by this change: the
  frozen protocol in `experiments/paradee-8m-tts/README.md` names the comparator arm, the judge
  and the gates, and none of its numbers exist yet.
- Pronounce the words misaki's lexicon path cannot: `models-audio` bundles two small
  letter-to-phoneme models (`g2p-us.onnx`, `g2p-gb.onnx`, about 2 MB together) trained on
  misaki 0.9.4's own dictionaries with a CTC objective and run by `models-backend-onnx`, so the
  Paradee phonemizer no longer drops out-of-vocabulary words where the publisher's pipeline would
  hand them to eSpeak NG (GPL, not bundled). For American English a dictionary tier answers first:
  the 77,064 CMUdict words misaki's dictionaries lack (`cmudict-us.json`, BSD-2-Clause, converted
  to misaki's spelling), with possessives and plurals inflected by misaki's suffix rule.
  `LetterToPhonemeFallback` is the API; the phonemizer still reports the words it had to guess. The tagger now reads complementizer `that`
  as misaki's tagger does and treats all-caps words in mixed-case text as proper nouns.
- This focused release is based on 0.5.10, as 0.5.10 was on 0.5.9: the GGUF tokenization and
  decoder changes of the main-branch campaign are deferred until their qualification records
  are re-run, and existing generation behavior is unchanged. Paradee-8M is **not qualified** by
  this release; the catalog decides that from the frozen protocol's evidence, measured on the
  Paradee sources this release carries.
- `backend-cuda` is unchanged. Its last recorded G1 result is exact token parity on RTX 4090 at
  31.26 tok/s; G4 is 6.184x against the 3.00x gate. No new device measurement is claimed.

## [0.5.10] - 2026-10-31

> The 0.5.10 published to Maven Central on 2026-11-02 was a focused release of the GLiNER
> classification runtime on the 0.5.9 baseline (branch `release/gliner-0.5.10`), not this section.
> The items below were prepared on `main` under this number and have **not shipped**; they stay
> deferred until the twelve `llama3` qualification records they invalidate are re-run.

- Restore the publisher's default beginning-of-sequence token for GGUF Llama 3 BPE
  tokenizers when the optional `add_bos_token` flag is absent. Explicit flags still win.
  Paired Linux CPU checks on Llama 3.2 1B Q5_K_M and Q6_K now have matching input-token
  counts; both stop inventing facts on the two unsupported-context diagnostic questions.
- **This changes tokenization for the models it affects, so their existing qualification
  records are not reproducible on this version.** Twelve catalog entries are qualified
  under the `llama3` prompt template; of those, all three whose artifacts are cached
  locally declare `tokenizer.ggml.pre = llama-bpe` with `tokenizer.ggml.add_bos_token`
  absent, so they take the new default and their input-token counts move by one. Those
  records were measured on the previous tokenization and need re-running against 0.5.10.
  Which of the remaining nine are affected has not been checked, because it needs their
  artifacts; the population to check is those twelve.
- Add the publisher conversation envelopes for Mistral 7B Instruct v0.3, Mathstral 7B
  v0.1, and DeepSeek R1 Distill. These text templates do not claim tool qualification.
  Existing RAG template identifiers are unchanged.
- `backend-cuda` is unchanged. Its last recorded G1 result is exact token parity on
  RTX 4090 at 31.26 tok/s, and G4 is 6.184x against the 3.00x gate. No fresh device
  measurement is claimed for this release.

## [0.5.9] - 2026-10-31

- Serve EdgeRock-4B GGUF through the Qwen3.5 hybrid decoder as a fourth architecture name. The
  published artifact is dual-keyed -- it carries a complete `qwen35.*` metadata set beside its own
  `edgerock.*` -- and every one of its 546 tensor names is one the Qwen3.5 weight loader already
  resolves, so what is new is a memory module on each of the eight full-attention layers rather
  than a decoder. Rock Memory Anchors are implemented as a fixed-capacity learned memory read
  alongside a 1024-token sliding window: a residual SwiGLU writer, a rank-256 detached admission
  scorer, a bounded read gate, a stable top-k selection per key/value group, and an
  all-or-nothing commit every 256 tokens.
- Qualify the pinned EdgeRock-4B Q4_K_M artifact on the measured Linux CPU RAG `general` workload
  through the publisher-reference policy, against the publisher's own patched llama.cpp serving the
  identical file on the same host in the same session: 13.02 median tokens/second, 92.7% of that
  control's decode and 0.774 times its p95 end-to-end latency, with a time-to-first-token ratio of
  1.265. Model-answered 66.7% of questions with 100% of those correct, over 27 attempts with no
  failures; the absolute tier is `PERFORMANCE_REDUCED`. `correctAnswerRate` of 1.0 scores the
  pipeline rather than the model, because screened generations fall back to extracted text on 22.2%
  of answers, and the raw visible-answer rate is 0.889.
- Pass the publisher's own functional cases, including the two that cannot be answered without
  working memory: the asked-for identifier appears once, roughly ten thousand tokens before the
  question and far outside the sliding window, with a competing key updated in between.
- Fix independent per-group memory selection. `admission_up` emits one admission score per
  key/value group, so the groups keep different anchor sets; a single shared selection left the
  records of one group addressed by another group's slots, which retrieved a real anchor holding
  the wrong contents. Reads and commits are now per group.
- Read `attention.window` as either integer width and refuse a present-but-unreadable value. It
  was read as uint32 with a zero default, so a width stored as int32 was silently served as full
  attention.
- Refuse rather than mis-serve: the graph will not construct for an architecture that declares
  memory anchors unless they are present, `captureLinearState` refuses on such a model because the
  snapshot cannot carry the bank, and grouped decisions are refused because the bank is not
  branch-scoped.
- Batch EdgeRock's prefill, with the memory contribution wired into the batched path and the
  sliding window applied per row, proved against one-token-at-a-time decoding across a commit
  boundary on real weights.
- `backend-cuda` is unchanged in this release. Its numeric state is as recorded: on the RTX
  4090 comparison it reached exact token parity (G1) and 31.26 tok/s decode, and G4 passes at
  6.184x against a 3.00x gate from `benchmark-results/2026-10-07-g4-dualpath`. No device run was
  made for this release, so that remains the last recorded result rather than a fresh one.

## [0.5.8] - 2026-10-30

- Add Flint GGUF execution through pure Java and Rust FFM: sigmoid MoE routing, shared experts,
  Q/K normalization, attention sinks, per-layer sliding/rotary patterns, and Flint tokenization.
  Independent numerical fixtures and pinned-checkpoint parity cover both backends.
- Accelerate Flint with grouped native projections and experts, ordered Q4_K accumulation,
  vector attention, parallel independent heads, and immutable F32 router snapshots capped at
  128 MiB per model. Older native libraries retain the Java fallback for ordered Q4_K.
- Qualify the pinned Flint Q4_K_M artifact for the measured Linux CPU RAG workload: 11.93 median
  tokens/second, 83.39% of the same-host Ollama control, and 1.450 times its p95 end-to-end latency.
  All 27 visible answers pass across nine questions, and all 16 held-out answers pass, including
  both unsupported-question abstentions. The measured profile uses eight native
  workers and a 512-token output budget; the absolute tier is `PERFORMANCE_REDUCED`.
  Raw reports, failed development attempts, output reviews, and checksum-bound regression tests
  are retained in [the qualification evidence](benchmark-results/2026-10-30-flint-qualification/README.md).
- Add schema-aware Flint tool envelopes to the runtime, Spring AI, and LangChain4j adapters.
  An opt-in grammar constrains declared argument structure; tool task accuracy has not passed
  qualification and is not included in the RAG claim.
- Correct tool-result follow-up scoring to exclude reasoning blocks and retain the previous
  reports. Follow-up token budgets are explicit, preserving the existing 96-token default.
- Version grounding as v24: accept second-person address and redundant negative-answer prefixes,
  reject unfinished conditionals, and check polarity against matching evidence. Add a separate
  raw visible-answer audit and a 16-question answer-reliability workload; original scores remain
  in every report.

## [0.5.7] - 2026-10-27

### Dependencies and device evidence

Consumes released Vectors **0.1.32**, up from 0.1.31. That release makes activations reproducible
on every platform rather than only on aarch64 at a 128-bit float species.
`lanewise(VectorOperators.EXP)` changes its rounding once HotSpot intrinsifies the call, so the
same input could previously produce a different answer depending on where in a run it was
evaluated — on all of x86-64 and on aarch64 above 128 bits.

**Activation output values change on x86-64.** The previous values came from an implementation that
was not reproducible, so making them reproducible means settling on one set. aarch64 at 128 bits is
unaffected.

Measured upstream on x86-64 AVX2 with HuatuoGPT-o1-7B-Q4_K_M, eight alternating pairs on an
isolated host: decode throughput ratio 1.0026 on the median and 1.0039 against the compilation mode
the previous build selects in six runs of eight. Task impact over 120 JevBench decision cases,
decoded with the model's own vocabulary: 85/120 correct before, 84/120 after — 0.20 of one standard
error at that sample size, McNemar exact p = 1.000, so no measurable change.

No CUDA numeric path changed and device gates were not rerun. The last G1 result remains 1280/1280
exact token IDs on RTX 4090, Granite 4.1 3B Q4_K_M (`benchmark-results/2026-10-07-g1-parity`); G4
remains 6.184x on that host/model (`benchmark-results/2026-10-07-g4-dualpath`). No model
qualification changed in this release.

## [0.5.6] - 2026-10-26

### Changed

- Gate the determinism audit on the contract the library actually makes. The audit asserted an
  activation cold/hot guarantee that `vectors-core` deliberately does not make outside aarch64 with
  a 128-bit float species, so it failed on every x86 runner for a documented gap rather than for a
  defect. Outside that configuration it now records the divergence, prints what was traded, and
  exits zero; inside it, it gates as before. This brings the end-to-end audit in line with
  `ActivationColdHotTest`, which already scoped its assertions this way. (#306)

### Dependencies and device evidence

Consumes released Vectors **0.1.31**, up from 0.1.30. That release gives the F32 reductions on the
GGUF model-inference paths an order the compiler cannot choose, so a projection produces the same
bits before and after HotSpot compiles the method — ten call sites in `ggufF32MatVecDot` and the
Q8-to-F32 matrix. Cosine similarity and the integer reductions are unchanged there, and activation
arithmetic is unchanged: the platform vector exponential is still used everywhere except aarch64 at
a 128-bit float species.

No CUDA numeric path changed and device gates were not rerun. The last G1 result remains 1280/1280
exact token IDs on RTX 4090, Granite 4.1 3B Q4_K_M (`benchmark-results/2026-10-07-g1-parity`); G4
remains 6.184x on that host/model (`benchmark-results/2026-10-07-g4-dualpath`). No model
qualification changed in this release.

## [0.5.5] - 2026-10-25

### Fixed

- **Models in one process share one open kernel library, and so one worker pool.** Every
  `RustFfmBackend.load` opened its own `NativeKernelLibrary`, and each library's worker pool holds
  one thread per logical CPU. Two resident native models on a twelve-core host therefore ran 24
  workers against 12 cores and three ran 36. 65 of the catalog's 68 qualifications resolve to this
  backend, so any process holding two of them — a chat model and a decision model, a chat model and
  `models-audio`'s text-to-speech, a router over several — paid it. No answer was ever wrong because
  of it; the cost is threads, and latency only while more than one model is actively computing.

  Libraries opened with the same path and the same worker, decode and poll settings now return one
  reference-counted instance. The native context is destroyed and the library unloaded when the
  last holder closes it, never before: a worker thread must not outlive the mapping it runs in, and
  that ordering is why the sharing lives here rather than inside the kernel. Models asking for
  different settings still get their own library and their own pool, because the pool they want is
  not the same pool.

  Measured on this 12-core host by `:backend-native:sharedWorkerPoolOversubscriptionTest`, one extra
  resident model costs 20 process threads with a library each and 10 with one shared: a difference
  of 10, which is a twelve-thread pool's spawned workers. What it is worth in latency is **not**
  claimed here — this host could not hold a quiet enough baseline to measure it, and that belongs to
  a gated harness rather than to a release note. `-Dmodels.native.kernels.sharedLibrary=false`
  restores a library per model, which is how the two arms above were measured against each other.

- **Reproducible decision qualification evidence.** JevBench reports sort per-type keys and keep
  wall-clock timing in a sibling `.json.timing.json` report outside the evidence digest, so identical
  measurements retain the same `reportSha256` across elapsed times and map iteration orders.

## [0.5.4] - 2026-10-23

### Added

- **A typed-decision decoder for `modern-bert` artifacts.** `ModernBertDecisionModel.open(Path)`
  reads a ModernBERT GGUF that declares a decision head and answers one typed question about one
  state in a single non-autoregressive pass: `decide(QuestionType, String instructions,
  List<Option> options, String state)` returns the chosen option, the probabilities over options,
  and whether those probabilities are calibrated at all.

  It is deliberately **not** a `TextGenerationModel` and not an `InferenceBackend`. There is no
  continuation to stream, so there is nothing for a generative interface to expose, and
  `PureJavaBackend` does not dispatch `modern-bert` — this is reached by its own facade from an
  artifact path, not through the generative runtime. An artifact with no decision head is refused
  at `open` rather than silently answering from an untrained head.

- **`ModernBertDecisionAnswer.uncalibrated()`, which is the part to read before the probability.**
  Turning option logits into a probability needs the temperature for that question's
  `type:option-count` bucket, and that is where a decision model is most easily misreported. The
  `ggml-org/Laya-GGUF` artifact declares `choice:11+ = 0.100583`, a temperature that sharpens the
  logits roughly tenfold; the model's own reference implementation refuses it, clamps to 0.5 and
  warns. A twelve-option question here therefore yields a *ranked* answer whose probability nobody
  fitted, and this record says so instead of publishing the number as though it were calibrated.

- **`DecisionUseCaseTier` and `DecisionCalibrationQualification`**, a decision-shaped
  qualification. `CALIBRATED_DECISION` exports a confidence quality a caller may threshold;
  `RANKED_DECISION` publishes its accuracy and exports none; `UNQUALIFIED` does not publish. The
  accuracy gates are measured against the cohort's own chance floor, because a cohort mixing
  2-option and 12-option questions has chance floors that differ by more than any fixed pass mark
  would mean.

### Measured

- **Laya-Q8_0 qualifies at `RANKED_DECISION`**: accuracy **0.7833** against a chance floor of
  **0.3004** over the 120-case JevBench v1.1 cohort — 0.7917 on `choice` (n=72, chance 0.2090),
  0.7778 on `noul` (n=36, chance 0.5000), 0.7500 on `score` (n=12, chance 0.2500). Expected
  calibration error **0.1638**, which fails the 0.10 gate, so no confidence quality is exported and
  the limitation travels with the record. Report:
  `experiments/laya-modern-bert/evidence/jevbench-120-decision-calibration-v2.json`, which binds
  its own artifact digest, cohort digest and machine specs.

- **A null worth recording: refitting the temperatures does not rescue the calibration.** One
  scalar per bucket, fitted out-of-fold, moved held-out ECE from 0.1802 to 0.1300 — a 28%
  improvement that still fails. It helped `choice:3-5` (−0.259 → −0.026, 30 fit cases) and made
  `noul:2` *worse* (−0.081 → −0.144, 18 fit cases), which shows the pre-registered ≥10-case floor
  for fitting a bucket was too permissive. It was not retuned after seeing that.

- **Three defects in the forward pass, each corrected against the reference implementation rather
  than guessed**: the decision MLP needs a ReLU, the decision blocks take no rotary embedding, and
  they are isolation-free; the sliding window is computed on position ids, not token indices. Two
  of them partially cancelled, so the earlier claim that eleven refuted hypotheses had validated
  the graph was wrong — they were masking each other.

## [0.5.3] - 2026-10-22

### Added

- **A catalog can say where its weights are, and `models` can open one by id.**
  `ModelCatalogProvider` has always reported *what* is installed, and the router has always consumed
  it — but opening a catalogued model still meant application code naming a file the catalog already
  knew. `ModelCatalogProvider.locate(String)` closes that: it returns the artifact path when the
  model is on disk and `Optional.empty()` otherwise. It is a **default method returning empty**, so
  a provider written against an earlier release keeps compiling and keeps meaning exactly what it
  meant — it describes models and locates none.

  `locate` reports only what is already on disk. It must not download, unpack or block on the
  network, because a lookup that quietly pulled gigabytes would make an acquisition decision on the
  caller's behalf. A hosted catalog, and on-device platform intelligence whose weights no process
  may point at, both return empty.

- **`CatalogBackends` in `backend-java`** resolves a catalog id across the installed catalogs and
  opens it with `PureJavaBackend.loadAutomatic`, so a catalog says where the weights are and the
  Java decoder runs them, with the native shims picked up underneath through the existing
  `PureJavaBackendProvider` seam. There is deliberately **no engine-selection parameter**: an engine
  chosen at the call site is a measurement seam, and the shipped path has to be the one the
  qualification measured.

  An id held by two installed catalogs is refused naming both rather than resolved. It is not a tie
  to break — whichever won, a later run with the providers loaded in a different order would open
  different weights under one name. Anything that cannot be opened gets one refusal listing the ids
  that can, scoped to the providers the lookup actually consulted.

- **`integrallis.models.catalog-model` names an installed catalog model in configuration**, so a
  Spring Boot application no longer has to write Java to open one. The value is a catalog id, not a
  file path and not a Maven coordinate. An application-supplied `TextGenerationModel` or
  `InferenceBackend` bean always wins: configuration is the convenience, never an override. The
  opened backend's lifecycle belongs to the context, which closes it.

- **The starter contributes a Spring AI `ChatClient.Builder`.** Spring AI supplies one from its own
  model starters, so an application assembled from `spring-ai-model` alone got none and had to build
  it by hand. It is **prototype-scoped** — a builder carries mutable defaults, so a singleton would
  let one injection point's `defaultSystem` leak into every other — and every
  `ChatClientBuilderCustomizer` bean is applied in order, which is precisely what gets dropped when
  each application hand-rolls its own. A builder the application or another auto-configuration
  supplies is left alone, and nothing is registered when there is no local chat model.
  `spring-ai-client-chat` stays an optional dependency: absent it, nothing is registered and nothing
  fails.

- **`RoutingRequirements.minimumContextWindow`** lets a fleet declare a context floor that holds for
  every request rather than only for the prompt in hand. Measured: without it, a fleet whose
  requirement was satisfied by the current prompt could select a model too small for the next one in
  the same conversation.

### Changed

- **Seven `GroundedAnswerPolicy` members are package-private** instead of private, with no
  behaviour change, so each screening predicate can be evaluated individually by a replay test over
  recorded fleet generations.

### Fixed

- **Nothing is claimed for `modern-bert`.** The Laya encoder work is on its own branch and
  deliberately not in this release: its forward pass is unimplemented, five of its eight gates are
  open, and `PureJavaBackend` does not dispatch the architecture. A published jar does not carry
  unreachable code for an unimplemented feature.

## [0.5.2] - 2026-10-20

### Changed

- **One `quality` key in the score breakdown, not two.** 0.5.0 reported an unmeasured task's
  neutral prior under a new key, `quality-unmeasured`, and 0.5.1 had to reserve that name to stop a
  caller's scorer from silently overwriting it. Both were the wrong shape of fix: a patch release
  reserved a scorer name that had been legal in every prior release, so a fleet that happened to
  register a scorer called `quality-unmeasured` stopped booting on a patch upgrade, and every fleet
  reading `scoreBreakdown().get("quality")` had to learn a second key to find a number that was
  always a quality score.

  The prior is now reported under `quality`, the key the breakdown has always had, and
  `quality-unmeasured` is a legal scorer name again. Nothing is lost: the distinction between "no
  measurement" and "measured zero" is available where it belongs, in the typed
  `ModelCandidate.measuredQualityFor`, which returns an empty `OptionalDouble` rather than a
  number, and in `withMinimumQuality`'s refusal, which still says which of the two happened.

  `scoreBreakdown()` therefore has the same keys in 0.5.2 as it did in 0.4.3, and the score itself
  is unchanged from 0.5.1.

  Removing a key that 0.5.0 added is a breaking change, and under this project's 0.x convention it
  would argue for a minor bump. It is a patch on purpose: 0.5.0 and 0.5.1 were three hours old, the
  change restores the key shape every release before them had, and the alternative -- a third
  version in a day, or keeping both keys forever to protect an afternoon -- serves nobody who has
  to consume this library. A fleet that reads `quality-unmeasured` from 0.5.0 or 0.5.1 reads
  `quality` instead, which is where it read the same number before 0.5.0.

### Added

- **`RoutingPolicy.withUnmeasuredQuality(ZERO)`** pins the scoring every release up to 0.4.3 used,
  for a fleet that has to reproduce a previous release's routes while it measures its own models.
  The default is `NEUTRAL_PRIOR`, the corrected scoring: a defect whose fix has to be opted into is
  a defect that ships twice. `RoutingPolicy`'s nine-argument constructor still compiles and selects
  the default.

## [0.5.1] - 2026-10-20

### Fixed

- **`quality-unmeasured` is a reserved scorer name.** 0.5.0 added that score-breakdown key and did
  not add it to `ReservedNames`, which is the only thing stopping a caller's custom scorer from
  colliding with a built-in part. A collision is a silent overwrite in the parts map rather than an
  error, so a fleet registering a scorer by that name would have lost either its own score or the
  router's, with nothing reported.

  The reserved list had no test, which is why the omission shipped. The new test asserts the
  invariant rather than the membership: every key the router actually emits must be refused as a
  scorer name, whatever it is called. A future key added without reserving it now fails in this
  suite instead of in somebody's fleet.

### Added

- `:modeljars:routerQualityIntegrationTest` in the ModelJars repository proves the
  catalog-to-router seam against the artifacts cached on the machine running it. models-router
  carries no ModelJars dependency by design, so its own tests can only reach a catalog they fake,
  and the behaviour 0.5.0 changed lives exactly at that seam. Four tests cover absence surviving
  discovery, an unmeasured task scoring the declared prior under its own key, a floor refusing what
  nobody measured with the reason that distinguishes it from a measured miss, and a floor still
  admitting a candidate whose measurement clears it.


## [0.5.0] - 2026-10-20

### Changed

- **An unmeasured model is no longer scored as a model that scored zero.** `ModelCandidate.qualityFor`
  returned `0.0` for a task with no measurement, and the router scored that zero against a quality
  weight of 0.40. `ModelJarsCatalog` leaves unmeasured quality absent on purpose -- "missing
  measurements remain absent so the router can distinguish unknown from measured zero" -- and the
  scoring layer erased exactly the distinction the catalog was preserving.

  The consequence was not theoretical. A catalog that refused to guess could not win a route, so an
  operator who wanted local routing had to type quality numbers in by hand. MEASURED 2026-10-20
  against `gpt-5.1` on four public datasets, one demo's typed-in numbers were optimistic by 16 to 35
  points: a 1B model declared at `0.70` for grounding scored 37.0 exact match on HotpotQA against
  the frontier model's 60.0, and produced none of the 50 abstentions it was asked for. The library
  asked for guesses and got them.

  An unmeasured task now scores `ModelRouter.UNMEASURED_QUALITY_PRIOR`, a declared neutral `0.5`,
  under its own `scoreBreakdown` key: `quality-unmeasured`. The separate key is the evidence trail,
  because a bare `quality: 0.5` cannot say whether a number came from a measurement or from nobody
  measuring. **This changes selections** for any fleet with partially measured candidates, which is
  why it is a minor release: a candidate that was silently losing on an unearned zero now competes
  on the evidence that exists.

  Two other designs were tried and rejected against the new tests. Scoring absence as zero is the
  defect. Dropping the quality term renormalises the remaining weights upward, which rewards
  absence -- an unmeasured candidate beat a measured one outright, and the test that caught it is
  kept as `droppingTheTermWouldHaveRewardedAbsence`. The neutral prior does neither, and matches
  what the router already did for an unknown residency.

- **`RoutingPolicy.withMinimumQuality` fails closed on an unmeasured candidate**, with a reason that
  says which case applies. The old behaviour refused it too, by way of the unearned zero, and
  reported that it had missed the floor. The distinction is what an operator acts on: "nobody
  measured this model on this task" is fixed by measuring, and "it scored below the floor" is fixed
  by routing elsewhere.

### Added

- `ModelCandidate.measuredQualityFor(taskType)` returns `OptionalDouble`, empty when there is no
  measurement. `qualityFor` remains for callers that need a primitive, documented as lossy.

- `UnmeasuredQualityDiscoveryIntegrationTest` exercises the whole path rather than a hand-built
  candidate: a provider registered through the real `ServiceLoader` file, the real
  `CatalogDiscovery`, and a routing decision. models-router carries no ModelJars dependency by
  design, so a real GGUF-derived catalog is covered by an integration test in that repository.


## [0.4.3] - 2026-10-17

### Added

- `ModelCandidate.maxInputTokens`, `effectiveMaxInputTokens(fallback)` and a builder setter, and
  `RoutingExecution` now holds a candidate to its own prompt ceiling where it declares one.

  This is the mirror of what 0.3.60 did for completions, and it was left half-done. The post-call
  guard already read `candidate.effectiveMaxOutputTokens(...)` for the output side but the
  fleet-wide `tokenBounds().inputTokens()` for the input side, so a mixed fleet could not admit one
  large prompt. Raising the fleet-wide bound is not a workaround: `RoutingExecution.account` takes
  `inputTokens + outputTokens` as the context every request must fit, so a bound of 200,000 makes a
  one-token liveness check demand a 200,512-token context window and match nothing local. With a
  budget attached, bounds are mandatory, so there was no configuration that both admitted a
  147,011-token prompt and left small requests routable.

  A candidate that declares nothing still defers to the execution's bound, so existing fleets are
  unaffected.

### Dependencies and device evidence

Consumes released Vectors 0.1.30. No CUDA numeric path changed and device gates were not rerun.
The last G1 result remains 1280/1280 exact token IDs on RTX 4090, Granite 4.1 3B Q4_K_M
(`benchmark-results/2026-10-07-g1-parity`); G4 remains 6.184x on that host/model
(`benchmark-results/2026-10-07-g4-dualpath`). No model qualification changed in this release.

## [0.4.2] - 2026-10-16

### Added

- `DiscoveredModel.features()`, `ModelCandidate.features()` and
  `RoutingRequirements.requireFeature(String)` / `excludeFeature(String)`, with a matching filter in
  `ModelRouter.eligible`.

  A catalog knows more about a model than what it can be asked to do. ModelJars declares
  `long-context` on seven entries, `noncommercial-research-license` on one and
  `medical-use-warning` on another, as *features* rather than capabilities -- a capability is what
  you can ask of a model, a feature is something true about how it was built, quantized or
  licensed. `DiscoveredModel` had no field for them, so every one was dropped at the discovery
  boundary and no application could route on them. The only way to express "this needs a long
  context" was to invent a capability name and hand-declare it, which is a label rather than a fact.

  `excludeFeature` exists because the useful predicates are often negative: routing away from
  `noncommercial-research-license` cannot be expressed by an allow-list without enumerating every
  acceptable feature a catalog might ever add.

  Populating the field needs a catalog provider that supplies it; ModelJars does so from 0.1.61.
  Both previous `DiscoveredModel` arities and the previous `RoutingRequirements` arity remain, so
  nothing breaks.

### Dependencies and device evidence

Consumes released Vectors 0.1.30. No CUDA numeric path changed and device gates were not rerun.
The last G1 result remains 1280/1280 exact token IDs on RTX 4090, Granite 4.1 3B Q4_K_M
(`benchmark-results/2026-10-07-g1-parity`); G4 remains 6.184x on that host/model
(`benchmark-results/2026-10-07-g4-dualpath`). No model qualification changed in this release.

## [0.4.1] - 2026-10-16

### Added

- `ModelCandidate.toBuilder()` returns a builder initialised from every component of an existing
  candidate, and `ModelCandidate.Builder.addCapabilities(String...)` adds capability names to the
  ones already set instead of replacing them.

  `CatalogDiscovery` exists so that using the router does not begin with writing out a model's
  context window, latency and quality by hand, and it already reports identity, locality, the
  context window read from the artifact, and measured or estimated throughput. What it cannot
  report is an application's own capability names -- `liveness`, `grounding` -- or its per-task
  quality weights, because neither is a fact about the model. Adding either to a discovered
  candidate meant rebuilding it component by component and keeping that copy in step by hand, and
  since that costs more than declaring the model from scratch, the rational response was to stop
  discovering and hand-write figures the catalog had already read correctly. The derivation is the
  missing half of discovery, not a convenience.

  Capabilities carry over as an explicit choice, so calling `tags(...)` on a derived builder does
  not silently replace capabilities the candidate already had -- on a fresh builder `tags` seeds
  `capabilities`, and on a derived one that would discard what the application just added.

### Dependencies and device evidence

Consumes released Vectors 0.1.30. No CUDA numeric path changed and device gates were not rerun.
The last G1 result remains 1280/1280 exact token IDs on RTX 4090, Granite 4.1 3B Q4_K_M
(`benchmark-results/2026-10-07-g1-parity`); G4 remains 6.184x on that host/model
(`benchmark-results/2026-10-07-g4-dualpath`). No model qualification changed in this release.

## [0.4.0] - 2026-10-16

### Added

- `PricingTier` and `ModelCandidate.pricingTiers`, so a candidate can declare a rate that applies
  from a prompt size upwards. A single pair of rates cannot describe a provider that charges in
  steps: Anthropic's Haiku 5.5 is $0.10 and $0.50 per million below a 100,000-token prompt and
  $0.50 and $2.50 at or above it. Declared flat, a 150,000-token request is priced five-fold low,
  and because `RoutingBudget` charges what `ModelCandidate.costOf` reports, a budget declared that
  way stops spending later than it was told to.
- `ModelCandidate.tierFor(inputTokens)` returns the tier in force, and `costOf` applies it.
  Crossing a threshold reprices the whole request, output included, rather than only the tokens
  above the threshold. Thresholds are inclusive, so a provider's "above 100,000 tokens" is declared
  as `100_001`; token counts are integers, which is why no separate inclusive/exclusive flag is
  needed. Tiers are stored in threshold order whatever order they were declared in, and two tiers
  may not start at the same size.

### Unchanged on purpose

- `blendedCostPerMillionTokens` still reports list price and routing still scores on it. Scoring
  normalises cost across the eligible candidates, so a rate that moved with prompt size would make
  a candidate's score jump at its threshold and its rank non-monotonic in the size of the request.
  Accounting is where the actual tier must be right. This is the same line other gateways draw:
  a dispatch is billed at the tier that served it while routing continues to score on list price.
- Prices remain the operator's declaration. This library does not fetch a price map at startup;
  that trades a network dependency and a third-party trust boundary for freshness, and the decision
  belongs to the deployment rather than to the library.

Consumes released Vectors 0.1.30. No CUDA numeric path changed and device gates were not rerun.
The last G1 result remains 1280/1280 exact token IDs on RTX 4090, Granite 4.1 3B Q4_K_M
(`benchmark-results/2026-10-07-g1-parity`); G4 remains 6.184x on that host/model
(`benchmark-results/2026-10-07-g4-dualpath`). No model qualification changed in this release.

## [0.3.60] - 2026-10-15

### Added and fixed

- `ModelCandidate.costOf(inputTokens, outputTokens)` prices usage against a candidate's declared
  rates. This is the arithmetic the shared routing budget already charged, which was reachable only
  from inside the package, so an application keeping its own token ledger had to reimplement it and
  then keep the two in step by hand. `RoutingBudget` now delegates to the accessor, and a test
  asserts that agreement rather than assuming it.
- `PretrainedTaskClassifier.match(query)` returns the nearest task and its similarity whether or not
  it clears the classifier's floor, and `admits(match)` reports whether `classify` would have
  returned it. `classify` answers with a task or with nothing, which cannot separate a prompt unlike
  every exemplar from a weak but real match; short conversational traffic sits in the second group
  against an index of work-shaped prompts. `classify` is now expressed in terms of both, so the
  three cannot diverge.
- `ModelCandidate` accepts an optional `maxOutputTokens`, and `effectiveMaxOutputTokens(fallback)`
  prefers it over the execution-wide bound. One `RoutingExecutionOptions.tokenBounds` pair cannot
  describe a mixed fleet: a 360M model answering a liveness check in twenty tokens and a reasoning
  model that bills its reasoning as completion do not share an output ceiling. The previous arity
  remains as a constructor overload.
- A token bound refused after a provider call no longer discards the completion that call was
  billed for. `RoutingExecution.Attempt.settle` recorded the cost and threw, so
  `ModelFleet.execute` never reached its result and the spend bought nothing.
  `RoutingBudgetExceededException` now carries `billedResult()`, `billedUsage()` and `billedCost()`.
  Fail-closed behaviour is unchanged: it still throws, still cancels the execution and still records
  the cost. A bound refused *before* an attempt is unaffected and still costs nothing.

Consumes released Vectors 0.1.30. No CUDA numeric path changed and device gates were not rerun.
The last G1 result remains 1280/1280 exact token IDs on RTX 4090, Granite 4.1 3B Q4_K_M
(`benchmark-results/2026-10-07-g1-parity`); G4 remains 6.184x on that host/model
(`benchmark-results/2026-10-07-g4-dualpath`). No model qualification changed in this release.

## [0.3.59] - 2026-10-14

### Added and fixed

- Correct native Q4_K batch rounding, disjoint attention/recurrence worker views, and the
  shrinking-group DeltaNet state slot. Stage the corrected sequential recurrence on compatible
  FMA hosts and dimensions; remove the approximate chunked implementation and revise the native
  ABI. Whole-model release qualification remains pending.
- Remove the unreachable grouped Q5_0 capability and dispatch after reproducing slowdown and
  divergent x86 continuations. Reserve the retired capability bit; preserve single Q5_0 kernels.
- Route Q5_1 prefill and ARM execution through improved Java arithmetic; retain native x86
  single-token execution as the measured candidate. Share the stateless Java decoder rather
  than relying on escape analysis to remove per-row allocations.
- Avoid recurrence eligibility diagnostics on every call and adapt array arguments inside the
  native method handle. Component checks preserve full recurrent state and output while
  eliminating measured call allocations; final whole-model resource gates remain pending.
- Correct shared-prefix FFN dispatch for single-row tails. Real adapter fixture tasks now use
  JUnit Platform and reject repeated tool calls immediately; missing adapters remain explicit.
- Add a native-shim dispatch/evidence inventory and mutation checks. Unresolved JVM-cause proof
  remains labelled unproven rather than inferred from historical native speedups.
- Native PTQ1_0 projections for Bonsai, with independent Java/Rust scalar/SIMD conformance tests.
  Both production backends now use Q8_0 activations with binary16-rounded scales and a pinned FMA
  order. This changes the earlier float-activation arithmetic; loading a native library preserves
  the new Java contract. Signed Hadamard transforms, the graph and recurrent state remain in Java.
- Batched Hadamard/PTQ prompt processing, with real-weight session isolation and exact full-logit
  parity across sequential and batched prompts **where the native activation route is present**;
  see the activation-determinism note below for what x86 guarantees instead. Native
  activation-scale scratch now follows the activation block width independently of the weight
  format's block width.
- SIMD Q8 fallback and ARM NEON PTQ products preserve exact scalar outputs. The ARM repair passes
  same-host component and whole-model comparisons against both scalar native and Java SIMD;
  native real-weight CI now exercises Linux x86 and ARM.
- Native SLEEF activations (`sigmoid`/scaled-softplus and the causal convolution) on aarch64,
  which makes a model's full logits reproducible from one session to the next on that platform.
  **Full-logit session and batched/sequential determinism is guaranteed only where that route is
  advertised.** On x86 the activations keep the released Vectors Java bodies, and
  `sigmoidAndScaledSoftplus` is not bit-stable across HotSpot's compilation of it: it computes
  softplus through the vector LOG and EXP operations, whose interpreted results differ from the
  compiled intrinsic. Measured as 3 differing lanes of 320 on two separate runners (AMD EPYC 7763
  and EPYC 9V45, both at `activeVectorBits=256`), while `swiGlu` was bit-identical on the same
  hosts. This is not a change from `v0.3.58`, which carries no native activations on any platform
  and therefore ran the same Java route on x86; it is the same narrowing Vectors 0.1.30 states for
  its own cold/hot activation contract, surfaced here by new tests. Greedy token continuations are
  exact on every platform and are asserted as such; where the bit contract is not guaranteed the
  real-weight tests report the differing-lane counts rather than asserting zero.
- The native SwiGLU kernel is advertised on aarch64 only. Its fused operations correspond to the
  Java float polynomial rather than to the vector EXP intrinsic that x86 keeps under Vectors
  0.1.30, so while it was advertised on x86 the two routes disagreed by 1 ULP. x86 keeps the Java
  route it ran before the kernel existed, and the unreachable x86 algorithm is removed rather than
  left in place.
- Explicit, artifact- and revision-bound publisher-reference RAG policy for Bonsai. It retains the
  0.80 relative decode floor, 1.5 latency ceiling and existing quality/contribution gates. Historical
  v6 qualifications are unchanged. Reject nonfinite decode ratios instead of letting an invalid
  comparator measurement pass the relative floor.
- The publisher comparison client ignores SSE keepalive comments during long prefills while
  retaining the first generated token as its time-to-first-token measurement.
- Bonsai catalog admission and public QA are still pending in this release preparation; the
  measurements and unsuccessful kernel experiments are retained under
  `benchmark-results/2026-10-11-bonsai-production`.

### Dependencies and device evidence

Consumes released Vectors 0.1.30. No CUDA numeric path changed and device gates were not rerun.
The last G1 result remains 1280/1280 exact token IDs on RTX 4090, Granite 4.1 3B Q4_K_M
(`benchmark-results/2026-10-07-g1-parity`); G4 remains 6.184x on that host/model
(`benchmark-results/2026-10-07-g4-dualpath`). This does not qualify Bonsai on CUDA.

## [0.3.58] - 2026-10-11

### Added

- Native Java text execution for EmbeddingGemma 2 Q8_0: bidirectional symmetric-window attention,
  per-layer projected inputs, and mean-pooled 768-dimensional output. The exact 309,855,456-byte
  GGUF passes all eight `oracle-equivalence-v1` probes (minimum cosine 0.9998087). This does not
  provide image, audio, or video embedding support.
- Exact-artifact Bonsai 2 27B PTQ1_0 text compatibility, including signed blockwise Hadamard
  projections, inverse token-embedding restoration and recurrent value-head permutation. The
  5,946,648,928-byte artifact matches eight greedy continuation tokens from the pinned Prism
  reference. Production RAG qualification remains pending: the current policy requires an Ollama
  or Transformers comparator, and the PTQ1_0 artifact requires Prism's runtime.
- Pinned fixture acquisition, real-model integration tasks and CI coverage for both artifacts;
  independent scalar checks for the SIMD PTQ1_0 dot product and attention-window boundary tests.

### Dependencies and device evidence

Consumes released Vectors 0.1.29. No CUDA numeric path changed and device gates were not rerun for
this release. The last G1 result remains 1280/1280 exact token IDs on RTX 4090, Granite 4.1 3B Q4_K_M
(`benchmark-results/2026-10-07-g1-parity`); G4 remains 6.184x on that host/model
(`benchmark-results/2026-10-07-g4-dualpath`). Neither result qualifies the two new artifacts on CUDA.

## [0.3.57] - 2026-10-10

### Fixed

- The default smoke worker loads Qwen2.5 BF16 as a complete Safetensors snapshot. It verifies the
  weights, configuration and tokenizer files against their declared SHA-256 and size before passing
  the directory to the pure-Java runtime. The previous worker downloaded only the weights as GGUF.
- Continuous-batching token, completion and error callbacks can read session metrics and state
  without deadlocking the waiting generation caller. Mutating session or pipeline operations from
  the scheduler callback thread fail promptly; cancellation remains available through TokenStream.
- Remove unused private helpers in the Gemma 4 parser, grouped-query attention kernel, Qwen 3.5
  forward pass and router fleet. Active numeric kernels are unchanged.

### Build and dependencies

- Consume released Vectors 0.1.29. Verify actual upstream JAR manifests, internal dependency direction,
  resolved versions and the shared external policy for every published module.
- Align Jackson to BOM 2.22.3 and SLF4J to 2.0.20, with clean staged and Central Maven/Gradle consumers.

### CUDA device evidence

No CUDA numeric path changed and device gates were not rerun for this patch. The last G1 result is
1280/1280 exact token IDs across 20 prompts on an RTX 4090 (capability 8.9), Granite 4.1 3B Q4_K_M,
2026-10-07 (`benchmark-results/2026-10-07-g1-parity`). The same host/model's G4 result is 6.184x,
31.26 versus 5.06 tok/s (`benchmark-results/2026-10-07-g4-dualpath`). These results do not establish
parity on A40 or L40S. The opt-in artifact and kill switch remain unchanged.

## [0.3.56] - 2026-10-09

### Added

- **Q4_1 projections load.** Four catalogued models were unloadable because of three tensors each.
  Q4_1 is a 20-byte, 32-weight block carrying an f16 scale and an f16 minimum with unsigned 0..15
  nibbles (`q * d + m`), not the centred `-8` bias of Q4_0, and it appears in otherwise
  K-quant files for a handful of tensors — 2.5% of weights in yi-coder — which was enough to
  refuse the whole file. `Q4_1Dequantizer` and the batched projection path are added, and the
  single-token path now routes through the same batched routine as Q5_1 so a decoder and an
  embedder on the same weights agree exactly rather than closely.

  Verified against llama.cpp **token for token**, not by cosine: on the same prompt and greedy
  settings both runtimes produced the identical continuation. The exact path is also measured,
  and the measurement is not flattering — **3.3x slower at decode** and 0.70x (faster) at prefill
  than the K-quant routes around it. At 2.5% of weights that is roughly 6% end to end, which is
  not the explanation for yi-coder's throughput and was wrongly offered as one before it was
  measured. A shared Q8_1 activation path would recover the decode cost and is not in this
  release. See `benchmark-results/2026-10-09-q4-1-support/NOTES.md`.

- **Whisper's log-mel frontend, in `models-audio`.** `WhisperMelFrontend` implements the signal
  frontend that whisper-family artifacts specify in their own GGUF headers: periodic Hann, Slaney
  mel scaling, magnitude rather than power spectra, the dropped final STFT frame, and the global
  `max - 8` log floor. `Dft` supports it with radix-2 for power-of-two sizes and a direct
  transform otherwise, because whisper's `n_fft = 400` is not a power of two.

  It is validated against the tensors the artifact itself ships, not against a reimplementation:
  `whisper-tiny-Q5_K_M.gguf` carries `frontend.window` and `frontend.mel_filterbank` as real
  tensors, and both the computed window and the computed filterbank agree with them to better
  than **1e-6**. That oracle also settles the choice that most easily goes wrong — a symmetric
  Hann window instead of a periodic one is asserted to be measurably off, by more than 1e-4,
  which is orders of magnitude worse than the agreement above.

  **This is the frontend only and is not speech-to-text.** There is no whisper encoder, no
  cross-attention and no decoder in this release; nothing in the catalog is served by it yet. It
  is published because it is complete, verified and independently useful, not because the feature
  it belongs to is done.

### Unchanged — `backend-cuda` device gates

`RELEASING.md` requires a release to state `backend-cuda`'s numeric state rather than let its
presence imply one. `backend-cuda` has **zero file changes** in 0.3.56, and its gates were **not
re-run for this release**. Where they last ran:

| gate | result | when and where | evidence |
| --- | --- | --- | --- |
| G1 token parity (no tolerance) | **passed** — 1280/1280 token ids identical across 20 prompts | 2026-10-07, RTX 4090 at compute capability 8.9, Granite 4.1 3B Q4_K_M | `benchmark-results/2026-10-07-g1-parity` |
| G4 decode speed | **passed** — 6.184x against a 3.00x gate, 31.26 vs 5.06 tok/s | same host and model | `benchmark-results/2026-10-07-g4-dualpath` |

Two limits carried forward verbatim from that evidence rather than softened. **One host and one
model**: the `sm_80` module serves compute capability 8.0 and above, but G1 has no tolerance and a
single host does not establish hardware independence — it has not been re-run on an A40 or L40S,
so G1 is not established across the qualifying profiles. And shipping the jar does not activate
anything: there is no `META-INF/services` entry, a consumer has to call
`CudaGgufBatchedMatrixKernel.open()` and inject the kernel, and `-Dmodels.cuda.disabled=true` is a
kill switch on top of that.

## [0.3.55] - 2026-10-09

### Added

- **LFM2.5-Embedding-350M loads and qualifies.** All seven published artifacts were unservable: five
  were refused because the `lfm2` decoder exposed no hidden state, and the F16 and BF16 pair was
  refused at `Lfm2Weights.MATRIX_TYPES`. Both are fixed, but loading them only revealed the real
  cause — the artifact declares `lfm2.attention.causal = false` and `lfm2.pooling_type = 2`, and
  llama.cpp reads the causality key generically for every architecture
  (`src/llama-model.cpp:1069`, default `true` at `src/llama-hparams.h:182`), so the oracle runs
  this file bidirectionally. The causal decoder returned worst-probe cosine **0.03** on all seven.
  `Lfm2SequenceEncoder` now runs a non-causal `lfm2` layer-major over the whole sequence, and
  `Lfm2ShortConv.applyCentered` implements the centred window with symmetric zero padding that
  llama.cpp's `build_shortconv_block` uses when causality is off — a different operator from the
  causal shift register, not a batched form of it. F16 reproduces at **0.9999994**, BF16 at
  0.9999915, Q8_0 at 0.9997380 and Q4_0 at 0.9997358. The three K-quant artifacts remain
  NOT_REPRODUCED at 0.9983-0.9987; the floor was not moved to admit them, and two explanations for
  the gap were measured and refuted. See
  `benchmark-results/embedding/2026-10-08-lfm2-bidirectional/NOTES.md`.

- **Q5_1 projections, in Java and in the Rust shim.** Q5_1 appears as the dominant matmul type in
  the `Q5_K_S` and `Q5_K_M` builds of several embedding artifacts — 30 of 37 matmul tensors, 65.5%
  of matmul weights in all-MiniLM-L6-v2 Q5_K_S — and was previously unloadable, so those files
  could not be qualified at all. The single-token and batched Java paths are one routine, so a
  decoder and an embedder on the same weights agree exactly rather than closely. The shim
  reproduces the Java arithmetic bit for bit instead of approximating it, and publishes a kernel
  speedup of 1.4-2.2x together with the finding that it has **no observable end-to-end effect** on
  short-probe embedding. See `benchmark-results/2026-10-08-q5-1-rust-shim/NOTES.md`.

## [0.3.54] - 2026-10-08

### Changed

- **The library default is now the fastest route it has, on every path.** Ten of the eleven
  pure-Java plan optimizations are enabled when unset, against four before, and the Rust shim serves
  every tensor type it reports a capability for at every batch size. Previously a faster route
  existed behind a setting that defaulted to off, and the only thing that could turn it on was an
  exactly-matching ModelJars performance profile — every published profile pins an exact
  `cpu-model`, `processors` and usually an exact `vm-version`, and the published set covers two EC2
  CPU models on Linux/amd64, so an ordinary host matched nothing and ran the slow route.

  Routing single-token decode to the Java path instead of the shim measured **6.2x slower** on one
  host and harness: 2.52 against 15.72 tok/s, OFFLINE against USABLE
  (`benchmark-results/2026-09-23-prefill-budget/NOTES.md`). Worse, the qualification harness forced
  that setting on, so every certified tier described a route users did not get. The measured path
  and the shipped path are now the same one.

- **`models.purejava.batchedAttentionScores`, `batchedAttentionValues`, `stagedQuantizedFfn`,
  `stagedQuantizedLayer`, `blockMajorQ8Activations` and `parallelQ8FfnPreparation` are enabled when
  unset.** Each was adopted on a measurement, not an assumption: greedy tokens were compared with
  the setting on and off on Q4_0, Q8_0 and Q4_K artifacts, and for the two attention settings on
  both the pure-Java and the `rust-ffm` path. All six generate **byte-identical tokens** either way,
  so the faster route is free. Reproduce with `./gradlew :backend-java:defaultOffParityTest` and
  `:backend-native:nativeAttentionParityTest`, each pointed at an artifact with
  `-Dmodels.parity.model`. Both arms assert the planner reported the expected status before
  comparing, so a setting that silently does nothing cannot pass as parity.

- **`models.purejava.fusedGroupedAttention` stays off, and now says why from measurement.** The same
  harness found it byte-identical on Q8_0 and Q4_K but **divergent at token 14** on
  qwen2.5-coder-0.5b Q4_0. Greedy decoding is a discrete argmax, so the 1.4e-6 agreement its javadoc
  already described flips a token whenever the top two candidates sit inside it. Adopting it is an
  epoch change — every pinned greedy oracle re-run and the tier bands re-derived — not a default to
  flip.

- **`PureJavaPlanConfiguration.defaults()` delegates to the resolvers** instead of carrying a second
  hand-maintained copy of every default. The two drifted the moment one moved.

### Removed

- **`models.native.quantizedDecode`, `models.native.q5_0.grouped`, `models.native.gatedDeltaNet`,
  `models.native.loadWarmup` and `models.native.groupedAttention` are gone.** Each vetoed a Rust
  kernel the shim had already reported a capability for. `models.native.kernels.threads` is now the
  only native setting a deployment chooses.

  **Setting a removed property is accepted and ignored, never rejected**, and the backend records it
  under `native-ignored-removed-settings` so a report names it rather than leaving a reader believing
  it still has an effect. Twenty-five published ModelJars profiles recommend `quantizedDecode=true`,
  and a marker jar embeds its profile, so rejecting them would stop those models loading with no
  catalogue edit able to reach a marker already on Maven Central.

- **The `loadWarmup` prefill is gone with its setting.** Its experiment returned VOID
  ([historical decision](docs/findings/historical-experiment-decisions.md)), so it bought no measured speed while costing load
  time against the readiness gate.

- **Q5_0 projections always run independently**, and that is a decision rather than a setting:
  grouping them decoded at 37.33 against 38.94 tok/s on the controlled Qwen2.5-0.5B x86-64 profile.
  Those figures have no committed raw artifact and are due a re-run under protocol, after which the
  grouped Q5_0 kernel is either adopted or deleted.

- **MobileMoE's three `prefillInt8*` settings are gone.** Int8 activations are unconditional for the
  attention-output and shared-expert projections, where they were already the default. QKV keeps f32
  because making int8 unconditional there broke the 5.0e-4 batched-prefill against sequential-decode
  agreement that `compactPackedLayoutExecutesWithoutPreparedWeights` holds — faster and wrong is not
  a route. MobileMoE behaviour is unchanged.

### Fixed

- **The comparator no longer ranks on an engine's self-reported prefill counter.**
  `RagComparatorAssessment` carries `timeToFirstTokenRatio`, taken by this harness on both arms.
  Ollama's `prompt_eval_count / prompt_eval_duration` reports the whole prompt over the duration of
  only the tokens left after prefix-cache reuse, which on 14 of 31 certified two-arm models implies a
  throughput above the host's peak FLOP rate — 10.6x peak at worst. A ratio built on it measured
  caching policy, not speed. Full audit in `benchmark-results/2026-10-08-prefill-metric-audit/`.


## [0.3.53] - 2026-10-07

### Removed

- **`backend-tornado` is removed.** Models ships one GPU implementation, and this was the weaker of
  two. Measured on the same RTX 4090 and the same model on the same day: `backend-cuda` reached
  exact token parity (1280 of 1280 token ids identical) and **31.26 tok/s** decode against a
  **5.06 tok/s** Vector API control, with 344 ms readiness and no device errors. The TornadoVM arm
  managed **6.49 tok/s** -- barely above the CPU path it exists to accelerate -- over **36 failed
  `cuLaunchKernel` calls** (`CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`) that its report did not record,
  with 32,171 ms readiness. It also could not be self-contained: the Maven artifact cannot carry
  TornadoVM's device runtime, so an application had to install a matching distribution and launch
  through its own launcher, which defeats "add a dependency and get acceleration". Evidence:
  `benchmark-results/2026-10-07-tornado-removal`.
- Removed with it, because they existed only to serve it: the `accelerator-profile` command of
  `models-bench`, the TornadoVM benchmark arm in `models-accelerator-bench`, the `tornado-api` and
  `tornado-runtime` dependencies, and the release precondition in `RELEASING.md` that required a
  loader and parity gate on each NVIDIA profile under `models-accelerator-bench/results/`. That
  precondition existed for `backend-tornado`; `backend-cuda`'s gates are
  `cuda-kernel-gate --mode capability|parity|decode` and need no external runtime.
- The KV-ridge experiment in `models-accelerator-bench` is unaffected, and the August measurement
  records that name `backend-tornado` are kept as written -- they are what was measured then.

### Added

- `backend-cuda` is now published. It ships one `sm_80` PTX module serving every device of compute
  capability 8.0 or above, carried in the jar under `META-INF/models/cuda/` with a SHA-256 the Java
  loader recomputes. **It is opt-in and nothing activates it by accident**: there is no
  `META-INF/services` entry, so no `ServiceLoader` discovers it, a consumer has to call
  `CudaGgufBatchedMatrixKernel.open()` and inject the kernel, and `-Dmodels.cuda.disabled=true` is a
  kill switch on top of that. Having the jar on the classpath does not route anything to a device.
- `CudaRoutingCounters.declined(type, stage, reason, rows, cols)`, with the shape in the key, and
  `declinedProjections` / `totalDeclinedProjections` in the gate report. A projection that answered
  no to `isEligible` and left through the Java branch previously incremented nothing, so an empty
  refusals map read as "everything ran on the device" when it only meant "nothing hit an explicit
  refusal path".

### Fixed

- **The FFN gate and up projections never reached the device.** `CudaGgufBatchedMatrixKernel` did
  not override `multiplyDual`, so `isDualEligible` inherited the SPI default of `false` and
  `LlamaForwardPass.dualMatmulDispatch` sent both to `TensorOps.ggufDualMatmul` on every layer of
  every token. On Granite 4.1 3B they are 8192x2560 each -- 53.3% of a layer's projection
  arithmetic. The triple path for query, key and value was implemented; the dual path was not, and
  nothing recorded the asymmetry.

### Measured

Both device gates pass, on an RTX 4090 at compute capability 8.9, Granite 4.1 3B Q4_K_M, 20 prompts:

| gate | result | evidence |
| --- | --- | --- |
| G1 token parity | **passed** -- 1280 token ids identical | `benchmark-results/2026-10-07-g1-parity` |
| G4 decode speed | **passed** -- 6.184x against a 3.00x gate | `benchmark-results/2026-10-07-g4-dualpath` |

G4 moved from 1.788x to 6.184x, decode from 9.02 to 31.26 tok/s, with a control arm that moved
0.2% and a byte-identical PTX module either side. Routing the two projections raised dispatch --
launches 241 to 321, transfers 402 to 522 per decode step -- and it did not matter. The earlier
reading of 1.788x as a dispatch ceiling was wrong; the binding constraint was the unimplemented
path.

**One host and one model.** G1 has no tolerance, so each qualifying hardware profile and each
architecture family earns its own run before the claim generalises.

The published surface changes in two ways and no others: `backend-cuda` is added and
`backend-tornado` is removed. No remaining published module's Java behaviour changed -- the rest of
`v0.3.52..HEAD` touches only benchmark applications and evidence.


## [0.3.52] - 2026-10-06

### Fixed

- Gemma 4 E2B failed every default-configuration case with `Vector dimensions differ: 12288 != 6144`.
  Its GGUF header declares `feed_forward_length = [6144 x15, 12288 x20]` and carries no
  `expert_count`, so it is dense with a per-layer feed-forward width: one activation buffer sized for
  the widest layer hands a 12288-long buffer to a 6144-column projection. Vectors' quantized GEMV
  rejected that while its float GEMV accepted it, which is why the model qualified with native
  quantized decode enabled and failed on library defaults. Fixed in Vectors 0.1.28, which this
  release consumes.
- The weekly `Pure-Java Determinism` workflow had failed every run since 2026-08-31 -- six
  consecutive, last green 2026-08-24. It builds `:models-bench:installDist`, which pulls in
  `:backend-cuda:compilePtx`; that crate builds with `-Zbuild-std` and needs `rust-src`, and a
  toolchain rustup auto-installs on first use arrives without it. It was the only workflow building
  `backend-cuda` without installing the pinned nightly's components explicitly.

### Changed

- Consumes Vectors 0.1.28, which also fixes int8 scalar decode sizing its output by the encoded
  buffer's length rather than the quantizer's dimension.

### Testing

- The Gemma 4 route fixture can now build the dense shape (no expert keys, no `*_exps` tensors), a
  per-layer feed-forward width, and quantized feed-forward tensors. Varying any one of those axes
  alone passes; all three together reproduce the E2B failure in seconds without a model download.

## [0.3.51] - 2026-09-30

The catalogue goes from 47 to 76 qualified models. Most of that came from fixing decoders and the
grounding policy rather than from running more models: five defects each turned a model that looked
worthless into one that qualifies.

### Fixed

- **deepseek2 applied the wrong rotary layout.** It used the split-half NeoX form where the reference
  maps `LLM_ARCH_DEEPSEEK2` to `LLAMA_ROPE_TYPE_NORM`. Rotating the wrong pairs at the right angles
  scrambles position, and the decoder emitted nothing but newlines. Two things hid it: the scalar
  reference paired the halves the same wrong way, so it reproduced the graph's error instead of checking
  it, and the toy fixture pinned the rotary width to two, where NORM pairs `(0,1)` and NeoX with
  `half == 1` pairs `(0, 0+1)` -- the same elements. The one axis that mattered was held at the one value
  where it collapses. The fixture is now four wide, and reverting the graph fails the comparison.
  Measured afterwards on DeepSeek-Coder-V2-Lite: a 0.444 model-answer rate, correct every time.

- **LongRoPE was ignored on the Llama path.** Phi-3.5-mini answered nothing at all across 27 cases while
  Phi-3-mini-4k, the same architecture on the same template, was fine. 3.5 reaches 128K context through
  LongRoPE and publishes `rope_factors_long`/`rope_factors_short` and `rope.scaling.attn_factor` with no
  `rope.scaling.type` at all, so the presence of the tensors is what identifies the layout. None of it
  was read. `RotaryTable` already had per-pair divisors and an attention magnitude, so this is wiring:
  the divisors are loaded, the trained context is retained on the linear branch too, and selection
  mirrors `llama_model::get_rope_factors`. Phi-3.5-mini now qualifies.

- **Grounding v21 to v23, twice for the same class of bug.** A reasoning trace whose *opening* token came
  from the prompt survived screening and was judged as the answer. v22 handled Gemma 4's channel closer;
  it also anchored on the last closer unconditionally, which deleted the entire answer of a model that
  emits the closer last, and that regression was caught against the captured completion before it
  reached any published record. v23 requires content after a closer, removes a trailing one, accepts a
  bare `</think>`, and cuts a completion at the model's own stop token -- DeepSeek-Coder 6.7B answered
  correctly and then invented a whole further exchange past `<|eot_id|>`, filling the budget. Gemma 4
  E2B went from a 0.000 model-answer rate to qualifying at a 0.953 decode ratio.

- **The catalogue recorded capabilities it had not measured.** A qualified model declaring `tool-calling`
  with no tool-calling qualification is now rejected by the build, and the importer drops the claim
  rather than publishing it. A RAG run says nothing about tool use.

### Added

- **A summarization workload**, so a router can select a model for the most common request there is.
  Every chat model can summarize; none could declare it, because a capability comes from a qualification
  and a qualification needs a workload. Alongside it, `RagCorpusTest` now screens every corpus through
  `GroundedAnswerPolicy.assess` itself rather than a restatement of the rule -- written after this
  workload failed all nine cases with retrieval working perfectly, because each question began with the
  capitalised word "Summarize", which counts as a named entity and appeared in no document.

- **`framework-exercise`**, which sends five ordinary requests through the plain Java runtime, the
  LangChain4j adapter and the Spring AI adapter and reports whether the three agree. Greedy, with the
  backend reset between prompts, so a disagreement is an adapter defect rather than sampling noise. The
  qualification gate measures grounded answering over a pinned corpus and says nothing about whether a
  model is coherent when someone simply asks it something.

- **A `gemma4-answer` prompt template**, the Gemma 4 envelope with the answer channel prefilled, for a
  model that opens with a prose reasoning preamble. The envelope is unchanged and matches the published
  chat template; only the prefill is added.

- **Per-job workload and decode-thread selection on the fleet worker**, so the harness's other nine
  corpora are reachable and a thread count can be chosen per model rather than imposed on a shard.

### Changed

- **Matrix partitions are sized by the work they carry, not by the pool width.** Any job above 64 output
  elements was split across every worker, however little it streamed; within one model an attention
  projection carries about 1.2MB of Q4_K where the feed-forward pair carries nearer 4.7MB, and decode
  runs on the order of two hundred dispatches per token with no batch to amortise them. Partitions are
  now weight bytes over a minimum, clamped to the pool. The threshold lives on the context and is
  settable, and the default is deliberately low so it cannot slow a job the whole pool already served.
  **This is measured on unit tests and not yet on x86**; no throughput claim is made for it here.

- **Decode thread count is chosen per model from a measured sweep.** Across 16, 8 and 4 threads on one
  instance type, every K-quant model was faster at 8 than at the full pool -- 26% at 0.32GB, 3% at
  1.28GB, 11% at 2.39GB -- while the one Q4_0 model was slower at 8 and collapsed 43% at 4. Ollama's arm
  held flat, which is what says the variable was isolated. Phi-3.5-mini and Ministral 3 3B crossed the
  floor on that setting alone.

### Evidence

- 175 certified-evidence tests re-derive every published verdict from its committed reports, pinning both
  ratios, rather than trusting the recorded verdict.
- `benchmark-results/certified-20260930` holds the candidate report, the same-host Ollama comparator and
  the verdict for each model qualified in this campaign.
- Known and unfixed: `phi-3-mini-4k` misses the decode floor by 0.007, `sqlcoder-7b-2` by 0.0005, and
  `phi-4-mini` clears decode at 0.853 but fails end-to-end latency at 6.57 against a 1.50 ceiling, which
  is prefill and not decode. The SQL workload needs a query-correctness policy rather than citation
  grounding: text-to-SQL models answer with a `SELECT`, which the grounded-RAG screen rightly rejects.

## [0.3.50] - 2026-09-30

### Corrected

- **The 0.3.48 and 0.3.49 qualification claims overstate model quality.** Both releases state that
  fourteen models scored 1.000 on every quality metric. `correctAnswerRate` scores the **pipeline**:
  under the grounding policy these runs used, an answer that fails citation screening is replaced with
  text extracted from the retrieved document, and the replacement is what is scored. Across all 14
  models and 378 attempts, **69% were answered by `EXTRACTIVE_FALLBACK`**, 20% by the model, 11% by
  retrieval abstention.

  Applying `RagProductionQualificationPolicy` -- this repository's own gate, at a 1/3 model-answer
  floor and 90% correctness among those answers -- **five of the fourteen qualify**: `lfm2`,
  `qwen3-30b-a3b-instruct-2507` and `qwen3-coder-30b-a3b` (`qwen3moe`), `kat-coder-v2.5` (`qwen35moe`),
  and `gemma-4-E4B`. `qwen3next`, `deepseek2`, `gemma3n`, `gpt-oss` and `mistral3` have **no qualifying
  model**.

  Nothing in the released artifacts is affected, and no catalogue record was ever contributed from
  these runs. The full correction, including the per-model table and the raw model output, is in
  `release-evidence/CORRECTION-2026-09-29.md`.

- **The summary now publishes what makes that visible.** `RagBenchmarkSummary` gains
  `rawCorrectAnswerRate`, `modelAnswerRate`, `modelAnswerCorrectRate` and `extractiveFallbackRate`, and
  the CLI prints the last three beside `correct=`. They existed only inside `runs[]` before, which is
  why a summary could report a perfect score for a model that contributed nothing and no reader had
  anything to contradict it. `RagStatisticsTest` pins that exact case.

### Fixed

- **gemma3n never applied its final logit softcap.** The reference's graph ends in SCALE, TANH, SCALE
  around the output projection -- `30 * tanh(logit / 30)` -- and gemma3n's published header declares no
  softcapping key, so the reference's hparams default of 30 applies. Our decoder applied nothing, while
  gemma4 has applied its own since it shipped. The formula now lives in `TensorOps.softcap` with gemma4
  delegating to it, so there is one implementation.

  Confirmed numerically against a dump of the reference graph: raw `-15.6992` leaves as `-14.4074`, and
  `30 * tanh(-15.6992 / 30)` is `-14.41`.

  **This is not why gemma3n produces corrupted text.** The transform is monotonic, so it cannot change
  which token a greedy decode picks, and the generated text is byte-identical before and after -- which
  is also why nothing noticed its absence. It matters for any consumer reading a probability, a
  temperature or a logprob from these logits.

- **GELU could read past the end of the tanh table.** `ArrayIndexOutOfBoundsException: Index 65537 out
  of bounds for length 65537`, from `TensorOps.tableTanh` inside `gelu`, which killed a gemma3n
  qualification run 456 seconds in. The table holds `TANH_TABLE_SIZE + 1` entries so the last
  interpolation has a neighbour to read, but a value one float ulp below the table's limit still scales
  onto that last slot -- adding `10.0f` rounds it to `20.0f` and `20.0f * scale` is exactly the size --
  so the read went one past the end.

  Shared code: any architecture whose feed-forward uses GELU could reach it. No existing measurement
  changes, because the only inputs affected previously threw. The test reproduces the exact exception,
  and hits the boundary directly -- a sweep through plausible activations was written first and passed
  against the crashing version, because the boundary is one ulp wide.

- **A reasoning trace was scored as if it were the answer; grounding policy is now v21.** Screening a
  `<think>` block fails on the block's own terms -- it reasons aloud, so it states things the retrieved
  documents do not support, the whole output is rejected, and the answer that followed is never
  examined. Several models answered correctly after a trace and were reported as contributing nothing.
  A closed `<think>`, `<thinking>` or `<reasoning>` block is now removed before screening, with
  `rawText` still carrying the full generation. `POLICY_ID` becomes v21 because this changes which
  decision a completion receives, and records written under v20 keep their meaning rather than being
  reinterpreted.

  An explicit refusal for *unterminated* traces was written and then removed: probing the policy showed
  the decision is `EXTRACTIVE_FALLBACK` with or without it on every input tried, because ordinary
  screening already rejects such text. Code whose effect cannot be demonstrated is a claim, not a
  safeguard.

- **The output token cap defaults to 256, not 64.** The campaign never chose 64 -- it inherited the CLI
  default, and at 64 most attempts were truncated. A grounded answer here is one short sentence plus a
  bracketed source id, and a model that reasons first needs room for both, so the old default could not
  express a passing answer for a whole class of models. 256 is a floor that lets them finish, not a
  tuned optimum. Every report records the cap it ran with, so older records stay interpretable.

- **DeepSeek-V2 models were prompted with the DeepSeek-V1 format.** The harness rendered
  `### Instruction:` / `### Response:`, while DeepSeek-Coder-V2-Lite-Instruct's own
  `tokenizer.chat_template` in the published GGUF uses `User: ` / `Assistant: `. Shown the `###`
  markers, the model continued the pattern and emitted `###` for entire completions -- which read as a
  broken decoder until the template was checked. A new `deepseek-v2` template fixes it; `deepseek` is
  left exactly as it was, because the V1 coder models are already qualified against those markers with
  their greedy oracles pinned on them.

  **The template was not the cause of its garbage output, and this entry originally implied it was.**
  Re-run on the corrected template with a 256-token cap, the model emits pure newline tokens for the
  whole completion: `modelAnswerRate` 0.000, `truncatedAnswerRate` 1.000. `###` under one prompt and
  `\n` under another are the same degeneracy. The `deepseek2` decoder is defective on real weights; the
  template fix is right and independent.

### Notes

- **`deepseek2`, `gemma3n` and `qwen3next` emit incoherent output that prompting does not explain.**
  `deepseek2` emits only newlines once correctly prompted, which is the strongest evidence of the three.
  `gemma3n` produces corrupted text at 0.0 raw correct; `qwen3next` degenerates into repetition at
  11.1%. The `gemma` template used matches gemma3n's own turn markers read from the published GGUF, and
  `chatml` matches Qwen's, so a decoder defect is the leading explanation -- stated as a suspicion, not
  a diagnosis. Evidence in `release-evidence/CORRECTION-2026-09-29.md`.

### Notes

- **`gpt-oss` from a GGUF is qualified on published weights**, measured after 0.3.49 shipped and so not
  claimed by it. `unsloth/gpt-oss-20b-GGUF` Q4_K_M (11.6 GB), on `models@0.3.49+rerun11-fbe951608665`:
  **1.000 on all six quality metrics over 27/27 attempts with zero failures**, 63.7 s ttft p50 and
  361.6 ms per token, 11.6 GB peak RSS. It ran on the `gpt-4o` o200k pre-tokenizer split added in
  0.3.48, which until this run had no catalogue model exercising it.

  That leaves `mistral3` as the only one of the eight new architectures with no published-weights run
  behind it.

  **The latency is the honest headline.** 361.6 ms per token is the parallel MXFP4 kernel from 0.3.49
  at work -- the same model on 0.3.48 sat at 8% CPU and had not finished a run after 100 minutes,
  where this completed in 55 -- but it is still several times slower per token than a K-quant model of
  comparable size, because the second half of the MXFP4 gap is untouched. The K-quant kernels quantize
  the activation to Q8 and reduce in integer arithmetic; MXFP4 still multiplies in scalar floats. That
  kernel is the next piece of work, and it has to be proven identical to the scalar one before it can
  be adopted.

## [0.3.49] - 2026-09-29

### Fixed

- **MXFP4 projections use every core instead of one.** Every other quantization hands its whole matrix
  to vectors-core's `gguf*BatchDotProduct`, which parallelises above a one-mebibyte threshold. MXFP4
  alone looped rows on the calling thread, so a model whose weights are MXFP4 decoded on a single core
  while the rest of the catalogue used all of them. Found on a 16-vCPU qualification worker running
  gpt-oss from a GGUF, sitting at a flat **8% CPU -- about one core** -- where K-quant models pegged the
  box.

  **Measured 5.15x on 12 cores** on the shape gpt-oss actually uses (one expert, 2880x2880, 4.2 MiB of
  weights): 11.60 ms to 2.25 ms per projection. Not 12x, because the kernel dequantizes as it reads and
  is bandwidth-bound rather than compute-bound.

  Two models in the catalogue touch MXFP4: gpt-oss from a GGUF, where every expert is MXFP4 and the
  effect is the whole model, and Qwen3-Next, where only the shared-expert gate and up are, so the
  effect is a slice of each layer. **No published number is retracted.** `Qwen3-Coder-Next`'s 241 ms
  per token was measured on exactly the code that shipped in 0.3.48; it will be faster on this
  release, and re-measuring it is a new measurement epoch rather than a correction.

  Rows are split, never reductions. Each output element is its own dot product over its own row, so
  thread count cannot move a bit -- asserted bit-identical to the serial path rather than close, which
  in a backend that pins float reduction order on purpose is the only assertion worth making.

  The first version of this crashed instead of being slow, which the tests caught: a `MemorySegment`
  from a confined arena is readable only by the thread that allocated it, so handing its rows to a pool
  thread throws `WrongThreadException` from inside the dot product. Parallelism is now gated on the
  segment actually being reachable from another thread -- the same property the execution planner
  already gates thread sharing on -- and a confined-arena projection stays on the calling thread at any
  size.

  The scalar float activation is unchanged and still deliberate: the K-quant kernels quantize the
  activation to Q8 and reduce in integer arithmetic, and an MXFP4 kernel that does the same has to be
  proven identical to this one first. This release fixes the thread factor only.

## [0.3.48] - 2026-09-29

### Changed

- **Fused grouped-query attention is now available to every grouped-query model, off by default.**
  The fused kernels read each cached K and V row once per KV head instead of once per query head,
  which on a decode step bound by cache bytes is one pass instead of `groupSize`. They were always
  parameterised by group size, head stride and scale and were never Granite-specific.

  **It is off by default because it is not token-preserving, which we measured rather than assumed.**
  The fused path agrees with the head-by-head loop to 1.4e-6 relative on the attention output, flat in
  context length (3.8e-7 at 64 cached rows, 1.4e-6 at 1024 and 4096) — but greedy decoding is a
  discrete argmax, so a perturbation that small still flips a token whenever the top two candidates
  sit inside it. Swapping only the attention kernel under Granite on the RAG workload changed **2 of 9
  generated answers from byte-identical prompts** (a comma became a semicolon; one clause was
  reworded) at unchanged `correctAnswerRate`, `retrievalRecall` and `abstentionAccuracy`. The Rust
  native grouped-attention kernel diverges less — 7.3e-7 relative, bit-identical at a single cached
  position — and still flipped those same two answers.

  **And the gain does not justify that cost.** Measured on a group-8 model (qwen2.5-coder-3b,
  1838-token context, four counterbalanced arms): **2.89 vs 2.74 tok/s decode, a 5.5% gain**. The two
  `true` arms agreed to 0.3% and each path's checksum was bit-reproducible, so the measurement is tight
  — it is the *prediction* that was wrong. A bytes-per-token model said 1.45x, assuming the head-by-head
  path's `groupSize` re-reads of each K and V row all come from DRAM. They do not: one group's KV
  working set is under a megabyte per layer at this context, so it is L2/L3 resident and fusion saves
  cache traffic rather than memory traffic. The Rust native grouped-attention kernel is the better
  candidate if an attention change is ever adopted — 15% decode measured on Granite, and half the
  divergence — but it flips the same answers.

  A qualification record is a claim about the bytes a model produced, and a published one cannot be
  retracted. So each architecture keeps the route its records were measured on: Granite the native
  kernel with the Java fused loop as its fallback, everything else head-by-head. Adopting a faster
  route is a **new measurement epoch** — every pinned greedy oracle re-run and the tier band
  re-derived on it — not a default flip. `models.purejava.fusedGroupedAttention=true` asks for it by
  name, and the choice is recorded as the `fused-grouped-attention` optimization decision so a record
  always says which route produced it.

- **New performance tier `PERFORMANCE_REDUCED`, split out of `OFFLINE`.** `OFFLINE` was conflating
  "too slow for this SLO" with "cannot be used at all", and the difference turned out to be most of the
  catalogue. Measured on the small/medium qualification campaign: of 28 models tiered `OFFLINE`, **every
  one** passed retrieval recall, citation recall, abstention accuracy and correct-answer rate — none
  were broken, they were slower than the USABLE latency bound. Five were rejected on the tail alone,
  with a ttft median under 2000ms at 95% confidence and only 3–7 of 27 requests over it;
  `gemma_3_4b_it` missed by **90ms (4.5%)** while holding better than 2x margin on retrieval, tpot and
  end-to-end, and landed in the same tier as a model 3x over.

  A `PERFORMANCE_REDUCED` model is shippable with a slower latency expectation, which for a
  small/medium-first catalogue is a product category rather than a failure. Quality failures still
  outrank latency, so a model that is both slow and ungrounded reports `FAILED_QUALITY` — returning
  "works, just slower" for a model producing wrong answers would be worse than the old tier was.

  `OFFLINE` is retained and no longer produced: 316 certified records carry it and a published
  qualification cannot be retracted. Those records are unaffected — `performanceTier` is a stored field,
  not a recomputation — and they stay re-readable, since an `OFFLINE` record whose quality gates passed
  is a `PERFORMANCE_REDUCED` record under the current taxonomy, derivable from the stored summary
  without re-running anything.

- The `fused-grouped-attention-not-wired` performance cliff is now
  **`fused-grouped-attention-disabled`**. It used to mean the fused kernel served Granite only; it now
  means the faster route was available and not taken. The id changed rather than being kept stable
  because records carrying the old one were written when it meant something else —
  `benchmark-results/2026-09-16-loader-cliffs/README.md` is one of them.

### Fixed

- **Four defects that only a real published model could expose, each found on a fleet worker after the
  weights had already been downloaded.** All four were invisible to the unit suite for the same
  reason: the fixtures were uniform on the axis that broke.

  - The execution planner crashed with a `NullPointerException` on the first mixture-of-experts model
    to reach the fleet. `ModelTopology` decided thread-shareability by dereferencing the dense
    feed-forward's first matrix, which is null on a routed layer. It now walks every segment a layer
    actually owns. The regression test needs an auto arena, because with a confined one the
    shareability check short-circuits false before it ever reaches the null.
  - Gemma 4 E4B would not load: its shared-expert hidden dimension **varies by layer** and the loader
    read one key for all of them. Scratch buffers are now sized from the maximum and indexed per
    layer — kept deliberately separate, since a buffer sized from one layer's width is an
    out-of-bounds write rather than an exception when another layer is wider.
  - Gemma 4 E4B, again, was rejected with `Tensor not found: blk.24.attn_v.weight`. It declares
    `shared_kv_layers=18` over 42 layers, so layers 24-41 attend to an earlier layer's cache and carry
    no `attn_k`, `attn_k_norm` or `attn_v` of their own. The forward pass already skipped those
    projections for such a layer; the loader was demanding tensors nothing would have read. Every
    fixture had given all three to every layer *because* the loader demanded them, so the shape a real
    file has could not be expressed in a test.
  - `ggufMatmul` handled F16 only in its batched form, which a decoder running one token at a time
    cannot reach. Gemma 4 E4B publishes `per_layer_model_proj` as F16 where E2B publishes BF16, and
    that projection runs per token.

### Fixed

- The same model produced **different output text on different machines**. Every vectorised float
  reduction in the model path sized itself from the host — `SPECIES_PREFERRED` capped by
  `vectors.maxBits` — and a float reduction's last bits are decided by how many partial sums it keeps
  and in what order it folds them. In a retrieval score that is invisible. In a transformer it
  decides which token is selected, so it changes the generated text. `PinnedReduction` pins the shape
  at eight lanes and now backs `rmsNorm`, the F32 row score, the batched F32 path and the attention
  reduction. It is **bit-identical to what it replaces at the 256-bit default**, so x86 hosts running
  the default see no change; ARM and narrower or wider configurations do.

- CUDA K-quant and attention kernels are now bit-exact against the CPU control, and G1 token parity
  passes on device (640 tokens identical, both stages routed). Three defects, all the same mistake of
  validating a device kernel against a plausible reference instead of the path the gate compares it
  to: Q6_K folded the way the scalar path folds rather than the way the Panama control does; `expf`
  approximated the exponential instead of transcribing the CPU's own polynomial, argument reduction
  and rounding; and the attention reduction folded in a different order.

- Completed deadlines were never removed from the routing timer queue, so a long-lived
  `RoutingExecution` accumulated them.

- Spring AI did not surface budget overruns as terminal accounting failures.

- LangChain4j applied SDK parameters around provider public APIs rather than through them.

### Added

- **Eight decoder architectures the pure-Java backend could not load before: `lfm2`, `qwen3moe`,
  `mistral3`, `qwen35moe`, `qwen3next`, `gemma3n`, `deepseek2`, and `gpt-oss` from a GGUF.**

  Six of them are qualified on real published weights, measured here on a 16-vCPU m6a.4xlarge. Every
  model below scored `correctAnswerRate`, `retrievalRecall`, `citationRecall`, `citationPrecision`,
  `factCoverage` and `abstentionAccuracy` of **1.000 over 27/27 attempts with zero failures**:

  | model | arch | size | ttft p50 | tpot p50 |
  |---|---|---|---|---|
  | `LFM2-1.2B-Instruct` Q4_K_M | `lfm2` | 0.7 GB | 11.1 s | 65.6 ms |
  | `Qwen3-30B-A3B` Q4_K_M (3 variants) | `qwen3moe` | 18.6 GB | 3.9 s | ~106 ms |
  | `Ornith-1.0-35B` Q4_K_M | `qwen35moe` | 21.2 GB | 13.0 s | 87.2 ms |
  | `KAT-Coder-V2.5-Dev` Q4_K_M | `qwen35moe` | 21.4 GB | 20.1 s | 130.8 ms |
  | `Qwen3.5-35B-A3B` Q4_K_M | `qwen35moe` | 22.0 GB | 15.4 s | 101.0 ms |
  | `Qwen3-Coder-Next` Q4_K_M | `qwen3next` | 48.5 GB | 38.6 s | 241.0 ms |
  | `DeepSeek-Coder-V2-Lite-Instruct` Q4_K_M | `deepseek2` | 10.4 GB | 13.6 s | 190.7 ms |
  | `gemma-3n-E2B-it` Q8_0 | `gemma3n` | 4.8 GB | 25.8 s | 150.8 ms |
  | `gemma-4-E2B-it` Q4_K_M | `gemma4` (already supported, see Fixed) | 3.4 GB | 3.0 s | 58.0 ms |

  `Qwen3-Coder-Next` is an 80B-class model answering correctly on all 27 attempts inside a 64 GB box at
  39.2 GB peak RSS — the largest artifact this backend has qualified.

  `mistral3` and `gpt-oss`-from-GGUF are **implemented and verified against unit-level scalar
  references only; no published-weights qualification yet**, so nothing in the catalogue claims them.

  `deepseek2`'s run exercises multi-head latent attention, 64-expert unnormalised routing and the YaRN
  variant that moves the mscale into the softmax; it is also the first real model to use the
  `deepseek-llm` pre-tokenizer split added here. `gemma3n`'s exercises AltUp's four parallel residual
  streams, LAuReL, shared key-value layers, and a softmax scale of 1.0 rather than 1/sqrt(head_dim).

  What each needed, since "supports the architecture" hides the work: `lfm2` interleaves attention
  with gated short convolutions over a shift register; `qwen3moe` and `qwen35moe` add routed experts
  read as strides over one stacked tensor; `qwen3next` adds a gated delta network whose beta and alpha
  arrive interleaved in a single `ssm_ba` tensor, grouped per key head; `gemma3n` carries four parallel
  residual streams with AltUp predict/correct plus LAuReL low-rank residuals; `deepseek2` uses
  multi-head latent attention with a YaRN variant that moves the mscale into the softmax; `gpt-oss`
  reads MXFP4 experts as one interleaved blob where its safetensors form splits blocks from scales.

  Expert routing is shared between architectures and comes in two forms that are not interchangeable:
  renormalised (softmax over the selected experts, weights sum to one) for `qwen3moe` and `qwen35moe`,
  unnormalised (softmax over all experts, weights used as they are) for `deepseek2`, which publishes
  no `expert_weights_norm` at all. Routed models run the expert branch one token at a time, since
  expert selection differs per token and a batched matmul cannot serve rows that need different
  weights.

- **Pre-tokenizer splits for tekken (Mistral 3), the o200k family, single-digit GPT-2, deepseek-coder,
  deepseek-llm and hunyuan.** A GGUF carries a pre-tokenizer *name*, not its regex, so an unrecognised
  name silently falls back to a split that is wrong for the model: it loads, generates fluent text, and
  scores worse for no visible reason. Several are sequences of expressions applied in order rather than
  one alternation, because the reference applies them that way and joining them changes the split —
  measured, not assumed: joined against sequential over 32 strings differed on 4 for deepseek-coder,
  every one CJK, Hangul or leading whitespace. Every pattern is transcribed from the model's own
  `tokenizer.json` or the reference's corresponding case, with the source named in the javadoc.
  o200k matters beyond gpt-oss: `phi3` declares `gpt-4o` on a byte-level BPE vocabulary, so it would
  have been scheduled and tokenized with no word-boundary split at all.

- Sharded HuggingFace models can be qualified. The CLI required a single `model.safetensors`, which was
  the only thing standing between a sharded bundle and a run — `gpt-oss-20b` ships three shards and an
  index. The artifact digest hashes **the shards**, in index order, rather than the index: an index holds
  a tensor-name-to-shard map and no weight content, so hashing it would let two different models with
  the same layout write the same provenance digest.

- `greedyOracleSweepSmall` and `greedyOracleSweepLarge` run the pinned llama.cpp greedy oracles as
  Gradle tasks, split because one 7B-class fixture can run past 45 minutes and a single task reports
  nothing for most of an hour. The `fusedGroupedAttention` property is forwarded explicitly: its
  default is off, so without forwarding the sweep would exercise the very baseline the oracles were
  recorded on and pass while proving nothing.

- Routing execution controls: per-request and shared spending budgets, deadlines, token bounds and
  cancellation, via `RoutingExecution`, `RoutingExecutionOptions`, `RoutingBudget`,
  `RoutingTokenBounds`, `RoutingUsage`, `RoutingCancellationToken` and
  `RoutingBudgetExceededException`, surfaced on the Spring AI and LangChain4j routed adapters.
  `RoutingBudget` is a thread-safe account in one application-selected currency, reusable across a
  session, tenant or process; candidate prices and the account must agree on currency, and **usage
  the provider does not report is charged at the reserved bound**. It is an in-process ledger and not
  a payment API. Existing constructors keep their unbudgeted behaviour.

- `TaskClassifier.local()` declares whether classification, including every embedding call, stays in
  this process. It defaults to `false`, so **unknown is treated as remote**. Wrapping a
  `PretrainedTaskClassifier` with `TaskClassifier.local` is only correct when the supplied embedder
  is also local: the index establishes nothing about the embedding client's data boundary.

- A task index records the embedding prefixes its exemplars were built with, and
  `PretrainedTaskClassifier` applies the query side itself, so callers pass bare queries. Supplying
  one side without the other is refused rather than half-applied. `--document-prefix` and
  `--query-prefix` select them on `task-index build`, and `task-index evaluate` gains `--per-item`
  for paired comparisons between two indexes.

- `ToolSpecRetriever` applies a document prefix when indexing tool descriptions and a query prefix
  when selecting. It embeds both sides, so it is the easiest place here to get an instruction-tuned
  embedder wrong, and getting it wrong is silent: selection still returns tools, just less accurately
  than the model allows. One prefix without the other is refused.

- Bench gates for the GPU campaign and router evaluation: `CudaParityRun`, `CudaDecodeRun`,
  `GreedyDecode`, `CudaRoutingRecorder` and `RouterSelectionEvaluationCli`.

### Changed

- The bundled router task index is rebuilt and now embeds both exemplars and queries with
  EmbeddingGemma's classification prefix, `task: classification | query: `, **worth +4.2 points of
  held-out accuracy**: 0.9459 (455/481) against 0.9044 (435/481) unprefixed, McNemar exact
  p = 0.0012 on 36 discordant pairs. Gains concentrate where intent rather than surface form
  separates the classes — extraction +0.185, reasoning +0.119, summarization to 58/58 — while code,
  math, translation and near-ceiling sql move by at most one prompt.

  The arm that lost is the more useful result. Embedding exemplars as titled documents and queries as
  search queries, which is the obvious pairing to reach for, measured **0.8399 — 6.4 points below
  using no prefix at all** — and collapsed chat from 41/50 to 17/50. The two sides land in regions
  the model keeps apart. Two plausible prefixes, one worth +4.2 and one worth −6.4, and the GGUF
  carries no template metadata to arbitrate: `BundledTaskIndexTest` now pins both prefixes, including
  the trailing space that `java.util.Properties` would otherwise eat. Pre-registration, decision rule
  and per-task results in `docs/findings/embeddinggemma-task-prefix-ab.md`.

  Not separated: which half of the prefix earns the gain, since the arm moved `task: classification`
  and the `query: ` scaffold together. Not measured: whether any of this transfers to Nomic or E5, or
  the per-query cost of the seven extra tokens.

- Consume Vectors 0.1.24. Its manifest grew from 164 to 200 bytes to carry an embedding recipe
  reference, and the version is an exact match rather than a floor, so **0.1.24 cannot open an index
  written by 0.1.23**. The bundled index is migrated accordingly. `models-router/CORPUS.md` gains the
  archive packaging step, which was previously undocumented — the documented rebuild writes a
  collection directory, but what ships is a zip of its contents with the generation directories at the
  archive root.

- Align `jackson-datatype-jdk8` to 2.21.7, the last Jackson module still on 2.21.4.

- Corrected a `backend-cuda` contract table that asserted the score dot product matches the CPU. It
  was never tested and it does not: the Java path uses a lane-striped `FloatVector` fold.

### Changed
- Accelerator capacity gate: `AcceleratorEligibility.select` now takes a `DeviceMemoryRequest` and adds up weights under the plan shape the kernel actually builds (`PlanShapeStrategy`), per-plan device scratch, and any device-resident KV cache, reporting the result as an itemised `DeviceBudget` with an eager-readiness estimate from the measured 16.5 plans/s A40-4Q rate. It also refuses a tensor at or above the 2 GiB TornadoVM `ByteArray` limit, refuses a plan set whose readiness would exceed 120 s, and refuses a file-size-only budget above 8 GiB of weights instead of gating on a number that omits KV, plan scratch and tensor size. Ineligibility messages now name what was needed, what was available, and which unimplemented plan shape would have fit. The budget for the qualified Qwen3 0.6B Q4_0 profiles is unchanged at 1,074.2 MiB. A 27B-class Q4_K_M model does not fit any device under the shipped plan shape; the arithmetic is in `benchmark-results/2026-09-18-gpu-large-model/LARGE-MODEL-MEMORY.md`.

## [0.3.47] - 2026-09-25

### Fixed

- Preserve standard cancellation/interruption signals through SDK cause chains. Stop Spring AI
  and LangChain4j streaming fallback on these signals without penalizing model health; keep the
  original streaming error and restore interruption only for blocking callers.

- Reject non-finite/negative routing price and latency ceilings, and quality floors outside
  `[0, 1]`, at policy construction. `NaN` previously bypassed hard eligibility comparisons.
- Stop blocking fleet execution on cancellation or interruption without invoking fallback clients
  or recording a model-health failure. Preserve the interrupt flag and propagate interruption
  as `CancellationException` with the original cause.

### Added

- Per-request capability and data-boundary factories on the Spring AI and LangChain4j routed
  adapters. Factories receive the complete original request; requirements constrain both selection
  and fallback, including streams. Existing constructors retain their unconstrained defaults.


- `GgufHugePages` loads weights into an anonymous `MADV_HUGEPAGE` mapping instead of mapping the
  GGUF, so a 2.6 GiB model costs roughly 1,300 page-table entries rather than 650,000. **Off by
  default**, via `models.purejava.hugePages`, because that is what the measurement says. On a
  dedicated CCX33 it is worth +3.7% on a bare 18-token forward pass (0.4999 s to 0.4813 s, seven of
  eight alternating rounds won) and nothing at all on the workload the decision path actually runs:
  ten rounds of a fifteen-decision video-shape cohort give 1.3837 s against 1.3689 s per decision,
  +1.1% on five rounds won out of ten, with per-round deltas that alternate sign. `AnonHugePages`
  was sampled at 2,674,688 kB during those runs, so that is no effect rather than no data. Kept,
  off, because it is bit-exact and cheap to switch on for a workload that prefills narrowly instead
  of in wide batches. Mapping the region directly also removed a 2.7 GB zeroing memset that
  `Arena.allocate` was doing: `GgufParser.parse` went from 1.858 s to 0.653 s when the path is on.

### Changed

- Consume Vectors 0.1.23, including the Q6_K scalar bit-equality correction, and update Jackson
  dependencies to 2.21.7. The latter removes the three OSV advisory matches on the adapter's
  previously declared Databind 2.21.4 dependency.


- Q4_K output-row tiling was implemented, measured and **reverted**. It is worth +9.1% on an
  isolated matmul and +0.4% on a real forward pass, because the isolated arm re-times one ~13 MB
  tensor until it is L3 resident and a forward pass never sees a weight twice. Two earlier
  conclusions are retracted in the benchmark notes as a result: the Q4_K inner loop is **not** at its
  algorithmic ceiling -- the same kernel reaches 25.6 MAC/cycle/core with weights resident against
  17.1 cold, and neither arm uses more than a fifth of the host's measured 38.0 GB/s -- and the
  "43% of a forward pass is not matmul" figure was an artifact of timing resident tensors, where
  cold it is 21%.

## [0.3.46] - 2026-09-24

### Added

- An answer space can say what its labels mean. `AnswerSpace.criteria()` carries an optional
  per-label rubric, `Noul`, `Choice` and `Score` accept one, and `LetterLogitScorer.renderCriteria`
  renders it. The published score for a decision model had been measured on a prompt this API could
  not build: JevBench hands every system a per-label rubric out of `question.criteria`, and
  `AnswerSpace` had only `question()` and `labels()`. Measured over 120 JevBench items on a
  dedicated CCX33, same model and kernel, the only variable being whether a rubric reaches the
  prompt: accuracy 0.7500 and Intelligence 72.2 without, 0.9000 and **88.9** with. Ordinal questions
  went from 0.2500 to 0.9167, which is what `A: 3` means to a reader never told what 3 is. For scale,
  swapping the recurrence kernel across all 24 layers moves one item in that cohort.
- Where the rubric goes was measured rather than chosen, and it is also where the latency is. Rubric
  and letters both after the criterion scored 86.1, both before it 79.6, the rubric before with the
  letters after 88.9. The last is both the most accurate and the cheapest, because everything before
  the criterion is shared across every question about one piece of evidence: a 53-token rubric costs
  0.486 s per question against 0.490 s for no rubric at all. Placed after the criterion it would
  have cost 0.98 s per question.
- `GroupedDecisionBackend.groupedDecisionsMatchSingleDecisions()` and
  `groupedDecisionBreakEven()`, so a backend states whether grouping changes its answers and at what
  size it starts to pay, instead of the caller assuming both.

### Fixed

- Grouping could change an answer. A lone question reads its answer out of a batch of one row and a
  group reads its out of a batch of many, and the native kernel keeps a separate single-row path.
  Measured: three of four grouped answers differed from the same questions asked alone, by up to
  0.28 of a logit; the pure Java decoder is bit-identical. Grouping is now refused unless the
  backend states it preserves answers, however profitable it would be.
- A grouped decision re-read its whole evidence on every call and discarded the resumption point, so
  the next one-at-a-time decision paid for it again. Twenty questions went from 10.79 s to 8.22 s.
- The Gated DeltaNet kernel stays on the calling thread for one token of one sequence, which is right
  for decode; a group called it once per branch and ran every branch on one core. It now takes a
  whole group in one launch, at native kernel ABI 6. Twenty questions: 12.39 s to 10.79 s.
- A decision ended by prefilling all but its last token and then stepping that token alone, reading
  all 2.55 GiB of weights for one token at 67 ms. The answer is now read off the final position of
  one prefill, where it is one more row of an already compute-bound batch. 0.520 s to 0.485 s per
  question, with no answer changed: 0 of 120 winners moved.
- Artifacts written before the rubric existed stay readable. Version 3 appends a per-label rubric;
  version 2 files are read as having none rather than rejected.

### Changed

- Documentation that claimed a decision is bandwidth bound, and that answering N questions one at a
  time pays for the weights N times, said the opposite of what this hardware does. Batched prefill
  measures 18.5 ms per token, linear with no fixed cost, halving from one thread to two and again to
  four before saturating on four physical cores. It is compute bound and already at the ceiling, so
  N questions cost N questions' arithmetic however they are arranged. The claims are corrected in
  place and the measurements are in `benchmark-results/2026-09-24-decision-latency`.

## [0.3.45] - 2026-09-24

### Fixed

- A session was sized for the model's own maximum context. For Qwen3.5 that is 262,144 tokens,
  whose key and value cache alone is about 17 GB, so opening a decision runtime on a default heap
  died before the first answer. `models.purejava.maxContextLength` is now a plan-configuration
  setting like every other, so a ModelJar that knows its prompts are short can recommend a bound.
  A deployment setting still wins, and absent both the session is sized for the model's maximum.
  Measured with Harriet on an 8-vCPU EPYC-Milan box: `OutOfMemoryError` before, `open 2.79 s` on a
  7.7 GiB default heap after.

## [0.3.44] - 2026-09-23

### Added

- `ResumableInferenceBackend`: a backend can capture a position it has read and return to it, so
  repeated decisions over one piece of evidence stop paying for that evidence every time. Measured
  with Harriet on an 8-vCPU EPYC-Milan box over a 112-word contract, per-decision cost fell from
  3.74 s to 0.69 s. Resumed answers are bit-identical to a cold prefill of the same prompt.

  It is deliberately narrower than `SharedPrefixInferenceBackend`: a shared prefix hands out
  branches that live at the same time, a resumption is strictly sequential. Sequential reuse is the
  only shape a recurrent state can offer cheaply, because a Gated DeltaNet state is a running
  summary that can be copied back but not sliced.

### Fixed

- Qwen3.5 `reset()` and `rewind()` reallocated the whole session state on every call. They now
  clear the recurrent and convolution state in place; a key or value at or beyond the new position
  is never read.

## [0.3.43] - 2026-09-23

### Added

- `models-decisions`, a System One decision tier: state in, typed probabilistic decisions out, in
  one pass, with no decode loop anywhere. Three primitives, `Noul` for binary, `Choice` for 2 to
  255 unordered options and `Score` for 2 to 10 ordered levels, with the answer space declared
  before the decision is made so it is a contract rather than something parsed out of prose.
  Candidates are scored against a state read once, forking from a frozen KV prefix, so many
  questions against one document pay for that document once. `DecisionArtifact` is the release
  unit and carries the base weight digest: loading it against weights whose SHA-256 disagrees
  throws rather than scores.

- `backend-cuda`, Models-owned Rust kernels compiled to PTX and driven through Panama FFM: fused
  dequantise-and-multiply projections for Q4_K and Q6_K, and grouped-query attention for the decode
  step. The arithmetic compiles unchanged for the host and for `nvptx64`, so it is tested against a
  CPU reference on any machine with no GPU and no CUDA toolkit. `CudaRoutingCounters` records what
  executed on the device and why anything did not, so a run that accelerates nothing distinguishes
  an unsupported format from an ineligible shape from an absent device. **No kernel here has been
  shown to beat the CPU path**; measured warm on an A40 against 8-core CPU SIMD it is slower. This
  is the substrate the measurements run on, not a performance claim.

- `RuntimeReport`, which prints the kernel, device and settings a run actually used and can fail
  closed on a demanded kernel. An unreported fallback has invalidated measurements here before,
  once landing within 1% of the previous number while hiding a large difference.

### Changed

- The hidden-state prefill now reaches the batched path. `prefill` has consulted the batched
  execution plan since it was written and `prefillHiddenState` never did, so every hidden-state
  consumer ran the whole prompt one token at a time: embeddings through `GgufEmbeddingBackend`, and
  any consumer reading a state off a prompt. Measured on Granite 4.1 3B Q4_K_M on an 8-vCPU
  EPYC-Milan host, over 128 tokens, the hidden-state prefill went from 66,538 ms (1.9 tok/s) to
  4,283 ms (29.9 tok/s), a 15.5x improvement. It now runs slightly faster than the logits prefill
  at that length and reaches parity by 512 tokens, which is the expected shape: it skips the
  vocabulary projection on every row but the last.

  The `vectors.gguf.pollMillis` budget was the leading hypothesis and was ablated in both
  directions, 1.86 tok/s at zero against 1.87 at the default; it explains none of the gap. The
  cause is memory bandwidth, since a single-token forward streams the whole weight set to produce
  one row.

  Results are unchanged within the repository's existing SIMD reduction tolerance: the hidden
  state, the key/value cache contents, and the next generated token all match running the prompt
  one token at a time.

### Added
- `backend-tornado` K-quant projection kernels: Java TornadoVM kernels for GGUF Q4_K and Q6_K by Q8_K, alongside the existing Q4_0 by Q8_0 kernels. This is what a `Q4_K_M` catalog model is made of, so the accelerator previously admitted none of its projections. Admitted grouped shapes are `Q4_K/Q4_K`, `Q4_K/Q4_K/Q4_K` and `Q4_K/Q4_K/Q6_K` — the last being the query/key/value group `Q4_K_M` presents, since llama.cpp promotes the value projection to Q6_K. Q4_0 (Q8_0 activations) and the K-quants (Q8_K activations) are never combined in one grouped dispatch, and K-quant projections additionally require a column count that is a multiple of 256. Q5_K, Q2_K, Q3_K and every unquantized format still fall back to the Vector API per projection.
- `TornadoBackendRuntime.routedProjectionsByFormat()` and `projectionPlanCount()`: how many projections actually reached the device, per GGUF weight format, counted once per matrix in a grouped dispatch. A mixed-format model can otherwise look accelerated while one of its formats silently falls back.
- `models-bench accelerator-profile --model <model.gguf>`: runs prefill and greedy decode on the Tornado backend and writes device, fallback reason, eager-readiness time, prefill/decode tokens per second and the per-format routing counts as JSON. `--require true` makes an unavailable accelerator a hard failure instead of a silent Vector API fallback.
- Numeric contract for the K-quant kernels, asserted off-device against the production vectors-core CPU kernels: bit-for-bit equality on super-blocks whose scales are powers of two and whose reductions stay exactly representable, and agreement to within two float roundings per super-block otherwise (the CPU kernels fuse the per-super-block scale application with `Math.fma`; the device kernels use a plain multiply and add). Worst measured differences on pseudo-random super-blocks, 2026-09-18, Apple M-series, 256-bit species: Q4_K 7.6e-6 / 6.1e-5 / 1.2e-4 and Q6_K 0.0 / 9.2e-5 / 1.8e-4 at 256 / 1024 / 4096 columns, against reference magnitudes of 3.3e2 / 5.3e2 / 1.4e3. Device-side parity is a hardware gate and has not been run.
- NEON kernels for AArch64 (Apple Silicon, AWS Graviton 2 and later, Ampere). The Q4_0, Q5_0, Q8_0, Q4_K and Q6_K matrix kernels now use `sdot` when the CPU has the dot-product extension; before this, these CPUs ran the scalar fallback. Only the exact integer arithmetic is vectorized and every floating-point step keeps the scalar order, so results are bit-identical to the scalar kernels, which new tests check for single rows and batched row ranges. Gemma 3 1B Q4_K_M on an Apple M5 Pro with `models.native.quantizedDecode=true`: decode 17.8 → 48.5 tokens/s and prefill 35 → 165 tokens/s, with identical output. `JMODELS_KERNELS_DISABLE_NEON=1` selects the scalar kernels for comparisons.

### Fixed
- `backend-tornado` no longer admits a weight tensor too large for TornadoVM's 32-bit array index (about 2 GiB on the device). Such a projection now stays on the Vector API instead of reaching `ByteArray.fromSegment` with an unrepresentable size.

## [0.3.42] - 2026-09-17

### Added
- GGUF chat-template end-of-turn resolution: `GgufTokenizer` reads `tokenizer.chat_template` and adds the token that closes an assistant turn to the end-of-generation set. That token is the last CONTROL token or `eos_token` reference before the generation prompt, and it must also close message content somewhere in the template. Otherwise the result is reported unresolved and the set is unchanged. Of the 55 GGUF vocabularies on the development host, 26 templates resolve, 5 are unresolved (no generation prompt), and no stop set changes, because every resolved marker was already present.
- End-of-generation provenance: `GgufTokenizer.endOfGenerationSources()` lists the rules behind each terminator (metadata key, `vocabulary-text`, `chat-template-end-of-turn`, ...). `chatTemplateEndOfTurnResolution()` returns `resolved:<id>`, `unresolved:<reason>` or `absent`. `PureJavaBackend` and `RustFfmBackend` diagnostics carry `end-of-generation-token-ids`, `end-of-generation.<id>` and `end-of-generation.chat-template`.
- `ChatTemplate.endOfTurnMarker()`, `endOfTurnTokenId(Tokenizer)` and `endOfTurnStopsGeneration(Tokenizer)`: each native template's assistant terminator, pinned by test to what the renderer writes. The one exception is GPT-OSS, where the marker is `<|return|>`. A fixture test checks that eight pinned GGUF and template pairings stop on it. Runtime injection of a native template's marker into the stop set is not wired.
- Performance cliffs `gguf-parallel-disabled` (`-Dvectors.gguf.parallel=false` with more than one processor) and `native-grouped-attention-span-limit` (Granite native grouped attention over a KV cache view with more than two spans falls back to Java).

### Fixed
- Stop sets no longer include ordinary `</s>` vocabulary entries. A vocabulary-text match now requires a token that the GGUF does not type NORMAL, and `</s>` must be typed CONTROL. Metadata-declared ids are unaffected. On `tokenizer.json` vocabularies with added tokens, only added tokens can match by text. This removes id 128247 from every Qwen2-vocabulary GGUF (NORMAL, reachable only through the BPE merge `</s` + `>`) and id 212 from Gemma 3 (the HTML strikethrough close tag). Neither is in the upstream `generation_config.json`. Both ids are now decoded as text. Pinned integration oracles are unchanged.
- `GgufParser` rejects tensor data offsets that are not a multiple of `general.alignment` (default 32) with `MalformedGgufException`. Vocabulary-only GGUFs with no tensors, such as llama.cpp's `models/ggml-vocab-*.gguf`, now parse even when their metadata ends off the alignment boundary. Previously all 38 such files on the development host were rejected. All 74 GGUF files there now parse. Evidence: `benchmark-results/2026-09-16-wave2-followups/README.md`.
- LangChain4j: cancelling through `StreamingHandle` now stops the activated-tool streaming branch. No fragment, completion or error follows a cancel, and the shared turn is still closed. LangChain4j 1.0.0 streams as before.
- Flaky `LlamaForwardPassTest` injected-attention test: vectors-core's F32 matrix-vector kernel sums with `reduceLanes(ADD)`, whose float order changes once C2 compiles it, so identical prefills could differ in the last bit within one JVM. `TensorOps.ggufMatmul` now scores F32 rows with the order-defined `VectorUtil.dotProduct`. The speed of that path was not measured, and among local models only the MS MARCO rerankers use it. Analysis: `benchmark-results/2026-09-16-flaky-injected-attention/README.md`.

## [0.3.41] - 2026-09-17

### Added
- Min-p sampling: `SamplingOptions.minP` (default 0 = disabled, validated to [0, 1]) keeps tokens with p >= minP * p_max on the temperature-scaled distribution, applied before top-p (it commutes with top-k). Skipped entirely at 0, so default sampling is byte-identical. Exposed as `integrallis.models.sampling.min-p` and carried from defaults by the LangChain4j and Spring AI adapters.
- Typed stop reasons: `StopReason` (`EOS`, `STOP_SEQUENCE`, `CONSTRAINT_COMPLETE`, `REPETITION_LOOP`, `CANCELLED`, `MAX_TOKENS`) is delivered through the new `TokenStream.onComplete(GenerationUsage, StopReason)` (its default forwards to `onComplete(GenerationUsage)`) and recorded in `GenerationMetrics.stopReason()` on the sequential, speculative and continuous-batching paths. Model-chosen ends win over truncation on the same token.
- Cancellation: `TokenStream.isCancelled()` (default false) is polled after every emitted token. The LangChain4j streaming model hands handlers a `StreamingHandle` backed by it, and disposing a Spring AI streaming subscription cancels generation.
- Finish reasons in adapters: LangChain4j maps EOS/stop sequence/constraint to `STOP`, the token limit to `LENGTH`, and repetition loops and cancellation to `OTHER` (tool calls keep `TOOL_EXECUTION`); Spring AI generation metadata carries `STOP` / `LENGTH` / `REPETITION_LOOP` / `CANCELLED` plus the exact reason under `stopReason`. Engines that report no reason still produce no finish reason.
- Opt-in repetition-loop detector: `SamplingOptions.repetitionLoopDetection(new RepetitionLoopDetection(maxSpan, minRepeats, minLoopTokens))` stops generation with `REPETITION_LOOP` once the generated tokens end in an exactly periodic run (period <= maxSpan, >= minRepeats copies, >= minLoopTokens tokens). At most maxSpan comparisons per token, independent of generation length. Stops are counted in `GenerationLoop` / `RuntimeTextGenerationModel.repetitionLoopStops()` and `ContinuousBatchingMetrics.repetitionLoopStops()`. Off by default; Spring Boot `integrallis.models.sampling.repetition-loop.*`.
- `Tokenizer.endOfGenerationTokenIds()` exposes the resolved end-of-generation set for diagnostics.

### Fixed
- Hugging Face checkpoints now stop on every `eos_token_id` declared in `config.json` and `generation_config.json` (integer or list), not only the tokenizer's single EOS plus vocabulary heuristics; a list-valued `eos_token_id` in a Qwen 2 or GPT-OSS `config.json` no longer fails to parse.
- Named performance cliffs: `PerformanceCliff` names the reasons a fast path was not taken, and each is reported from the branch that takes the slower path, at most once per process, as a `com.integrallis.models.PerformanceCliff` JFR event (category `Models`, with stack trace) and as `performance-cliffs` / `performance-cliff.<id>` entries in `PureJavaBackend`, `SopranoBackend` and `RustFfmBackend` diagnostics. Reasons: `vector-api-unavailable`, `vector-width-capped`, `persistent-executor-not-used`, `q4-pairwise-kernel-unsupported`, `batched-prefill-unsupported-tensor-type`, `row-by-row-projection`, `fused-grouped-attention-not-wired`, `native-grouped-attention-unavailable`, `native-gated-delta-net-unavailable`, `native-poll-budget-unsupported`. Diagnostics are unchanged when no cliff has been reported. Provocation and observed event counts per reason: `benchmark-results/2026-09-16-loader-cliffs/README.md`.
- Structural test that fails when a Vector API `VectorSpecies` is a method, constructor or lambda parameter, or a field that is not `static final`. backend-java has no violations; the pinned vectors-core 0.1.22 has one (`PanamaConstants#preferredSpecies`, called only from a static initializer), recorded in an explicit allow-list as a vectors follow-up.

### Fixed
- GGUF and Safetensors loaders assert every tensor's size: the byte length implied by the type's block layout (or dtype width) and the shape must fit between the tensor's start and the next tensor in offset order, or the end of the file. Short, overlapping and overrunning regions now fail with the tensor name, the expected byte count and the bytes available. Previously a GGUF tensor whose range overlapped the next tensor but stayed inside the file was accepted and read its neighbour's bytes. All 36 GGUF and 20 Safetensors files on the development host still parse.

## [0.3.40] - 2026-09-16

### Changed
- Native worker pool: workers poll for the next dispatch for a time budget before they park (`models.native.kernels.pollMillis`, default 5 ms; reported as `native-kernel-poll-millis`). Parking after 4,000 spin rounds cost a third of decode on a shared 16-vCPU host (15.6-16.6 to 24.0-26.0 tok/s, 4.3x fewer context switches) and about 2% on dedicated cores (c7a.4xlarge, 25.5 to 26.1); 5 ms keeps the whole gain and a fifth of the idle tail of 25 ms. The chunk-stealing experiment was measured on dedicated cores (-10% decode, -25% prefill) and removed.
- Native backend: the vectors persistent executor, which the Java side still drives for its parallel ops, is parked when the native kernel pool opens (vectors 0.1.22, `VectorUtil.setGgufPollMillis(0)`; reported as `java-executor-poll-millis`). With both pools polling, prefill on the native backend fell from 126 to 40 tok/s and context switches rose from 0.2 M to 24 M per run; parked, it matches the previous release exactly.
- vectors 0.1.22: the pure-Java backend's executor polls at every stage barrier before parking, measured +45% decode on dedicated cores (6.4 to 9.4 tok/s) and up to +80% on shared vCPUs.

## [0.3.39] - 2026-09-16

### Added
- Qwen3 8B Q4_K_M qualification through the owned Rust/FFM kernel: an independent pinned llama.cpp greedy-token oracle through the FFM kernel, a repeatable named native fixture task, and tool-conformance CLI support for the `rust-ffm` backend; 14/14 tool suite plus the conversational tool-result follow-up pass on the pinned artifact, with the matched controlled-host benchmark recording p95 TTFT 13.98 s to 1.83 s. No external inference runtime is introduced. (#177)
- Java-native support for Apache-2.0/MIT-licensed local embedding artifacts: Nomic Embed Text v1.5 F16 and BGE Small EN v1.5 F16, qualified against pinned llama.cpp a582222 oracles across eight probes (minimum cosine 0.9999999 and 0.9999988); the Nomic Q4_K_M sibling stays excluded at 0.9957 against the 0.999 admission gate. (#178)

## [0.3.38] - 2026-09-16

### Fixed
- Native worker pool: a worker counted out of one generation that had not yet reached the idle wait when the active worker count grew again treated the finished generation as new, ran it against the grown count, and decremented the completion counter of the generation published after it, so the caller could return before every partition of the next job was written (rows of a projection left unwritten). Reproduced on two pinned CPUs at about 6% of runs with the pool's own toggling test; the published job word now carries the partition count the job was published with, and workers judge their membership against that count. 0/400 failures after the fix on the same pinned loop.
- Activated LoRA on Llama-family GGUF graphs: llama.cpp's converter stores the query and key projection rows in the interleaved (adjacent-pair) rotary layout, but the adapter loader added the `q_proj` / `k_proj` low-rank updates in Hugging Face row order, so on Granite (and any other non-NeoX graph) those two updates landed on the wrong rows within each head while the value, output and FFN updates were right. `ActivatedLoraAdapter.Architecture` now carries the head counts and an `interleavedRotaryRows` flag, and the loader permutes the query and key `lora_B` rows into the GGUF layout at load time. Found with IBM's PEFT reference on the dequantised Q4_K_M weights: on a SQuAD case whose base answer is "kick back", the runtime produced that span instead of the label; it now produces the reference's `"answerable"` and its hidden states track the reference to within the activation-quantisation regime. Qwen adapters (NeoX layout) were never affected.
- Fused grouped-query attention is Granite-only; every other architecture keeps the head-by-head attention loop its pinned greedy oracles were recorded on (the fused kernel's lane reductions and vector exponential flipped a near-tie Qwen3 0.6B token on the Rust arm).

### Added
- `granite` RAG prompt template in `models-rag-bench` so Granite 4.x artifacts can run the controlled RAG qualification harness with the byte-exact Transformers envelope.
- `granite-documents` RAG prompt template: evidence in the Granite 4.x `<documents>` system block, bare question as the user turn, byte-exact with the Transformers chat template; `GraniteDocumentsPrompt` moved to `models-runtime` (public, Jackson-free, Jackson-parity tested) so both bench modules share one renderer.

- Added the Granite decoder graph (embedding, attention, residual, and logit scalars) and the
  activated-adapter runtime: a fail-closed Safetensors activated-LoRA loader, exact activation
  boundaries at the adapter's invocation tokens, physically shared immutable KV prefixes between
  the base and activated branches, `ActivatedToolCallingModel` with shared and recomputed prefix
  strategies, Rust/FFM activated loaders, and Spring AI and LangChain4j tool loops over one base
  cache lineage. The runtime is a capability; it qualifies no adapter by itself.
- Routed single-session prompt prefill through the ragged session-batch path, so shared-prefix
  preparation and every `TextGenerationSession` prompt batch their matrix products. Identity was
  proven on a nano model, on the pinned Granite 4.1 3B GGUF against llama.cpp b9960, and by the
  full backend-java suite; the activated path's per-case time fell by roughly 7x on the Rust arm.
- Added the answerability qualification runners for an upstream RAG specialist: the frozen
  two-dataset window runner with a Transformers prompt-byte oracle, the 4,096-token long-context
  retention gate, a Granite documents template for the prefix-sharing crossover, the fail-closed
  upstream adapter packager, and the ModelJars component report assembler.

### Changed
- Attention in the Llama-family forward pass is partitioned over the GGUF worker pool: single-token decode over query heads, batched and independent-session prefill over batch rows. Same arithmetic and order; Granite 4.1 3B (40 heads of 64) had been bounded by the serial loops. Granite also uses the vector swiGlu and a vector FMA for its residual multiplier.
- Fused grouped-query attention: `GroupedQueryAttentionKernel` scores and accumulates every query head of a KV group in one pass over the cached keys and values, bit-identical to the head-by-head vectors-core kernels; the forward pass attends per KV-head group with one thread-local score buffer per head.
- `models.native.kernels.decodeThreads` limits the native workers that take rows on single-token projections while batched prefill keeps the whole pool (new additive kernel export `jmodels_kernels_context_set_active_threads`, capability bit 19, ABI unchanged).
- Native grouped-query attention for single-token decode on Granite: the Rust kernel computes one query row over up to two cached key/value spans through a zero-copy critical downcall (`jmodels_grouped_attention_f32_with_context`, capability bit 20), partitioned over KV heads on the native pool; `models.native.groupedAttention=false` disables it. Idle native workers now sleep on a separate condition so a smaller decode partition wakes only the workers that take rows. Granite's rmsNorm scale loop and swiGlu are vectorised with tier-stable arithmetic.

### Fixed

- Mapped the `dbrx` GGUF pre-tokenizer to the Llama-3 split pattern with ordinary merge ranking;
  an unmapped name previously skipped pre-tokenization entirely for Granite 4.x. Every BPE
  pre-tokenizer pattern now treats U+00A0 as whitespace, as the published Rust regexes and
  llama.cpp do. All 620 rendered Granite 4.1 documents prompts became byte- and token-identical
  to Transformers 4.57.1.
- Rendered Granite's `<documents>` and `</documents>` template markers as control tokens; they
  are special tokens in Granite 4.1 and had been placed inside a text segment.

### Experiment

- Opened the Granite 4.1 3B answerability hybrid candidate: the catalog base plus IBM's upstream
  Apache-2.0 Granite RAG Library activated adapter, sharing the base prefix by physical array
  identity. Gates 1 and 2 passed on real weights; the identity precondition and the 310-case
  window are running on a bounded host. No hybrid is qualified by this release.

### Corrected

- Withdrew the projected Qwen router's hybrid qualification. Its measured latency and correctness
  remain useful semantic-routing evidence, but it shares neither KV tensors nor model state and
  therefore does not satisfy the cache-sharing composition objective. The retained report was
  also absent from the Models revision cited by the downstream evidence URL. No hybrid recipe is
  currently qualified.

## [0.3.37] - 2026-09-11

### Added

- Added per-member virtual-conversation context projection, including full-history, current-turn,
  and tool-result-to-user policies. Physical members still retain independent exact prompt/KV
  state; the projection controls only the semantic messages rendered for that member.

### Experiment

- Measured Qwen3 0.6B Q4_0 chat plus Qwen3 1.7B Q8_0 tool selection as a projected virtual model.
  All 36 turns passed across six counterbalanced fresh JVMs on a dedicated eight-vCPU host. Median
  end-to-end time improved from 53.166 seconds to 35.151 seconds (33.88%), while median peak RSS
  increased from 2,404,032 KiB to 3,270,444 KiB because both models remain resident. This result
  was subsequently withdrawn as a hybrid qualification because it did not transfer cache state.

## [0.3.36] - 2026-09-08

### Changed

- Flattened compatible prompt positions from independent Llama-family sessions into physical
  projection batches while preserving each session's causal attention boundary and KV cache.
  Pinned MiniCPM5 and Qwen3 profiles improved median aggregate prompt throughput by 5.81% and
  14.12%, respectively, with matching output hashes and no increase in median peak RSS.

## [0.3.35] - 2026-09-08

### Added

- Added the Hammer 2.1 tool protocol and a safe parser for its mixed JSON, Python-literal, and
  tagged tool-call output. Qualification evidence is retained, but no Hammer model is promoted.
- Added a reproducible virtual-model qualification harness that verifies conversation continuity,
  tool selection, opaque tool-result handling, exact recall, latency, and peak memory across fresh
  JVM processes.

### Fixed

- Applied GGUF YaRN scaling from the checkpoint metadata, restoring exact long-context inference
  for architectures that declare a scaled original context length.
- Made the Pages artifact name unique per workflow attempt so a failed documentation deployment can
  be retried without creating an ambiguous duplicate artifact.

### Qualification

- Rejected the Qwen3 0.6B chat + Qwen3 1.7B tool composite after it passed all 36 correctness turns
  but was 20.55% slower at median end-to-end latency than the single-model control on an isolated
  8-vCPU host. The runtime APIs remain available; no preconfigured hybrid artifact is published.

## [0.3.34] - 2026-09-07

### Added

- Added opt-in ragged prompt prefill across independent generation sessions. Supported backends
  share physical transformer passes while retaining each session's position, KV cache, final
  logits, and continuation state.
- Added an explicit backend capability signal and fail-fast scheduler validation, preventing an
  unsupported backend from silently turning the requested optimization into sequential work.

### Fixed

- Preserved the complete independent-session batching contract through the Rust/FFM backend
  wrapper selected by qualified ModelJars runtimes.

### Documentation

- Documented the model- and machine-specific qualification boundary, including exact-continuation
  MiniCPM and Qwen counterexamples and the measured latency-versus-memory tradeoff.

## [0.3.33] - 2026-09-07

### Added

- Added opt-in continuous batching for high-level generation sessions. Concurrent requests share
  one physical model step while retaining independent prompt-prefix and KV state, token constraints,
  streaming callbacks, and per-request generation metrics.
- Added bounded admission, a configurable idle batch-formation window, and scheduler-level batch
  utilization metrics.
- Preserved the backend prefill contract in bounded scheduling chunks and required an explicit
  batch size, since controlled MiniCPM and Qwen profiles prove that capacity alone does not predict
  a throughput gain.

### Documentation

- Documented how virtual conversations can use one continuous scheduler per physical member and
  why batches never cross model identities.

## [0.3.32] - 2026-09-07

### Added

- Added `VirtualChatModel`, which presents capability-specific local models as one role-aware
  conversation while retaining a separate generation session, chat template, and exact prompt/KV
  prefix for each physical member.
- Added prefill-only generation-session preparation and optional background catch-up for inactive
  virtual-model members, with cache and phase measurements.
- Added `VirtualChatRouter`, connecting virtual conversations to the adaptive router's task
  classifier, policies, session affinity, cache evidence, and runtime feedback.
- Added canonical initial history when opening a virtual session, allowing system instructions and
  prior messages to be installed without generating an artificial turn.

### Documentation

- Documented virtual-model construction, routing, tool turns, switch telemetry, background-prefill
  resource tradeoffs, and the boundary between shared semantic context and model-specific KV.

## [0.3.31] - 2026-09-06

### Added

- Added complete pure-Java DeBERTa-v2 cross-encoder inference from multi-file Safetensors
  checkpoints, including the Hugging Face Unigram tokenizer, precompiled normalization,
  disentangled relative attention, ContextPooler, and classification head.
- Added real-checkpoint plain Java, LangChain4j, and Spring AI reranking gates for the pinned
  `mixedbread-ai/mxbai-rerank-xsmall-v1` artifact.

### Changed

- Parallelized independent DeBERTa token rows while retaining deterministic scores and a
  deployment override through `models.deberta.threads`.
- Expanded immutable F16 weights once into the existing F32 execution kernels after direct mapped
  F16 experiments showed a material throughput regression.

### Documentation

- Documented Safetensors reranking, artifact preparation, framework usage, the six-pair
  Transformers oracle, and controlled cold-load and throughput evidence.

## [0.3.30] - 2026-09-06

### Added

- Added explicit high-level text-generation sessions over batch-capable backends. Each session
  keeps an independent context, exact prompt-prefix history, and generation metrics while sharing
  one loaded model.
- Added standard GGUF BERT rank pooling and `cls.*` / `cls.output.*` sequence-classifier tensor
  aliases while preserving compatibility with previously corrected reranker artifacts.
- Added checksum-bound plain Java, LangChain4j, and Spring AI gates for a corrected TinyBERT L2
  Q8_0 artifact plus a local-artifact performance experiment.

### Documentation

- Documented conversation-scoped generation sessions and corrected the composition research plan:
  KV state is isolated by model and adapter identity unless equality of the produced K/V
  activations is demonstrated.
- Recorded the rejected incomplete TinyBERT community conversions, corrected conversion hashes,
  Transformers equivalence, and the measured low-latency pure-Java reranking tier.

## [0.3.29] - 2026-09-05

### Added

- Added a framework-neutral text-to-speech API with immutable PCM audio, incremental audio
  callbacks, speech controls, and PCM16 WAVE encoding.
- Added complete in-process execution of standalone Soprano 1.1 GGUF artifacts: byte-level
  tokenization, autoregressive acoustic generation, vocoder, inverse STFT, and 32 kHz mono output.
- Added true streaming synthesis whose emitted chunks reproduce the blocking waveform exactly.

### Changed

- Prepared Hugging Face-named BF16 language-model projections as owned F32 execution matrices and
  reused the Vectors prepared-F32 abstraction for the Soprano vocoder.
- Added a narrowly scoped Models-owned Rust/FFM Q8 projection kernel for qualified CPU profiles;
  model parsing, graph execution, state, sampling, vocoder, streaming, and audio remain Java-owned.
- Batched 12 stable acoustic frames per streaming vocoder call and bounded Soprano's native worker
  recommendation at six, while preserving explicit deployment overrides.

### Fixed

- Applied repetition penalties once per unique prior token, matching the reference sampler and
  preventing duplicated history from multiplying the penalty.
- Preserved per-block accumulation order in the native Q8 kernel so it matches the Java projection
  and deterministic Soprano waveform.
- Removed repeated overlapping one-token vocoder work from incremental synthesis; the final Q8 and
  pure-Java BF16 profiles now pass the production streaming-latency policy.

### Documentation

- Added text-to-speech API guidance, immutable artifact and oracle evidence, controlled streaming
  latency gates, and the measured packed-dot-product request for JVM implementors.

## [0.3.28] - 2026-09-04

### Fixed

- Detect C1-only and interpreted-only JVM launches before pure-Java model loading, avoiding an
  apparent inference hang under Spring Boot `bootRun` and IntelliJ's default Spring Boot launch
  optimization.
- Added an exact Spring context regression for the `ChatClient` builder-customizer, conversation
  memory, typed tool, and Qwen tool-result continuation path.

### Documentation

- Documented the Gradle, Maven, and IntelliJ settings that retain the optimizing C2 compiler for
  in-process inference during development.

## [0.3.27] - 2026-09-03

### Added

- Added adaptive model routing across mixed local and hosted fleets, with hard capability filters,
  composable scorers, live availability and queue signals, EWMA outcome feedback, failure cooldowns,
  and bounded session affinity.
- Added a provider-neutral `ModelFleet` execution layer. Applications supply their own local or
  hosted clients, so the router does not introduce a provider SDK or external inference runtime.
- Added Spring AI and LangChain4j routed chat adapters for blocking and streaming requests. Both
  preserve the framework-native request, and streaming fallback is limited to failures before the
  first response is emitted.

### Fixed

- Made the Qwen 3.5 rewind/reset regression test portable across equivalent SIMD reduction orders.

### Documentation

- Added a routing guide covering fleet construction, live feedback, session affinity, failover,
  framework adapters, and why KV or prefix state is never shared across different models.

## [0.3.26] - 2026-09-03

### Added

- Added family-neutral tool-calling templates and parsing for Qwen/Hermes, SmolLM3, MiniCPM,
  Llama, and Needle protocols, with schema-aware argument validation and control-token isolation.
- Added a retained 14-scenario qualification harness covering tool selection, typed arguments,
  crowded tool sets, refusal, parallel calls where supported, and tool-result continuation.
- Added real-weight Spring AI and LangChain4j round-trip gates for Qwen3 1.7B, including typed Java
  tool execution followed by a grounded conversational answer without a custom renderer.

### Documentation

- Published checksum-pinned evidence for six small tool models. Qwen3 1.7B and Needle 2 passed;
  Qwen3 0.6B, MiniCPM5 1B, SmolLM3 3B, and Llama 3.2 3B remain unqualified.

## [0.3.25] - 2026-09-02

### Added

- Added pure-Java execution for Meta MobileMoE-S QAT Safetensors checkpoints, including the
  official tokenizer and chat template, top-k routed and shared experts, packed signed-INT4 G32
  weights, batched prefill, and grouped projections.
- Added a prepared Q8 runtime layout that keeps the source checkpoint mapped while reusing the
  existing Java Vector API Q8 kernels. The direct packed-INT4 layout remains available with
  `-Dmodels.mobilemoe.runtimeLayout=packed-int4` for lower-memory environments.
- Added official-checkpoint tokenizer, full-logit, KV-state, layout, public-backend, and
  default-configuration integration gates.

### Documentation

- Recorded the complete MobileMoE optimization history, including the rejected BF16 expansion,
  retained packed-INT4 and prepared-Q8 JMH measurements, immutable model identity, 27-request
  production qualification, and the resulting scaled signed-INT4 JVM request.

## [0.3.24] - 2026-09-02

### Added

- Added typed, fluent Spring AI tool-result renderers for Needle 2. Spring's serialized callback
  result is converted back to the registered Java type inside the adapter before application code
  renders the assistant response; raw serialized results now require an explicit opt-in.

### Fixed

- Prevented Needle 2's private reasoning, empty tool array, and end-of-turn markers from leaking
  into `ChatClient.content()` when no declared tool applies.

### Documentation

- Updated the Spring AI tool example to return a human-facing weather answer from a typed Java
  result and documented explicit raw-result and no-applicable-tool behavior.

## [0.3.23] - 2026-09-01

### Added

- Added a framework-neutral reranking API and pure-Java BERT cross-encoder execution with
  WordPiece sentence pairs, token-type embeddings, exact-GELU feed-forward layers, and corrected
  dense-tanh classification heads.
- Added LangChain4j `ScoringModel` and Spring AI `DocumentPostProcessor` adapters with pinned
  real-model integration tests.
- Added a checksum-bound MS MARCO MiniLM L6 v2 Q4_K imatrix equivalence gate against ONNX and the
  same artifact executed by an independent oracle.
- Added a three-process cold-load and warm pair/batch latency experiment for the six-document
  second-stage reranking envelope.

### Documentation

- Documented reranking usage, framework integration, the rejected uncorrected conversion, retained
  numerical evidence, and the missing standard scalar/vector `erf` as a measurable JVM request.

## [0.3.22] - 2026-08-31

### Added

- Added pure-Java T5/SentencePiece unigram tokenization for GGUF artifacts.
- Qualified Granite Embedding 107M Multilingual Q4_K_M on the existing bidirectional BERT encoder,
  with pinned English, accented Latin, and Japanese tokenization plus a 0.999746 minimum
  llama.cpp embedding cosine.

### Documentation

- Documented Granite multilingual embeddings, unigram tokenization, pooling, and equivalence
  evidence.

## [0.3.21] - 2026-08-31

### Fixed

- Prevented Needle 2 protocol markers and JSON closing delimiters from being consumed inside
  generated string arguments.
- Made Needle 2 Spring AI action selection deterministic and verified the reported hyphenated
  weather tool end to end with the exact `88252` argument and serialized Java result.

### Changed

- Added the Spring AI zipcode case as a mandatory CACT qualification regression and versioned the
  policy so earlier evidence cannot qualify the corrected runtime.

### Documentation

- Documented deterministic Needle action selection and the exact real-model Spring AI release
  gate.

## [0.3.20] - 2026-08-30

### Added

- Added Java Vector API kernels for SwiGLU, Qwen3.5 gate transforms, and fused causal depthwise
  convolution with SiLU.
- Added a Models-owned ABI 5 Gated DeltaNet recurrence kernel behind the exact-profile
  `models.native.gatedDeltaNet` switch; model graph and session state ownership remain in Java.
- Added JMH coverage for the fused Java kernels and the Java/native recurrence paths.

### Changed

- Qualified Qwen3.5 0.8B Q4_K_M and Qwen2.5 3B Instruct Q4_K_M against Ollama under the unchanged
  production RAG policy, retaining all request-level evidence and performance profiles.
- Updated to Vectors 0.1.18 for the fused Java/Panama inference kernels.

### Documentation

- Documented the native recurrence boundary, deployment switches, qualified Qwen results, and
  exact retained evidence.

## [0.3.19] - 2026-08-30

### Added

- Added pure-Java BERT-family embedding execution with WordPiece tokenization, learned position and
  token-type embeddings, bidirectional attention, GELU feed-forward layers, and configurable
  pooling.
- Added pinned All-MiniLM-L6-v2 Q4_K_M qualification against llama.cpp, including exact-token and
  eight-probe vector equivalence gates.
- Added real-model Spring AI and LangChain4j embedding adapter integration coverage for MiniLM.

### Documentation

- Documented the BERT embedding architecture, supported metadata contract, and qualified MiniLM
  runtime path.

## [0.3.18] - 2026-08-30

### Added

- Added Java-native loading and execution for official GPT-OSS Hugging Face checkpoints, including
  MXFP4 routed experts, attention sinks, YaRN rotary factors, and the GPT-OSS tokenizer path.
- Added first-class GPT-OSS Harmony tool calling with the current recipient/channel wire format and
  verified Spring AI and LangChain4j adapter coverage.
- Added pinned official-checkpoint generation, full-logit oracle, and isolated prefill qualification
  gates for GPT-OSS 20B.

### Changed

- Updated to Vectors 0.1.17 for the measured MXFP4 projection hot-loop improvement.
- Documented GPT-OSS as a compatibility implementation rather than a qualified catalog model until
  its measured Java-native throughput meets the publication gate.

## [0.3.17] - 2026-08-30

### Changed

- Added execution-planned, batched prefill for dense Qwen3.5 GGUF models while preserving exact
  session, rewind, continuation, and pinned llama.cpp token results.
- Reworked Gated DeltaNet recurrence over contiguous Vector API row operations and kept all
  recurrence workspaces session-owned across prefill and decode.
- Planned Qwen3.5 from its loaded tensor topology, including auxiliary Gated DeltaNet projections,
  rather than assuming a Llama-shaped mapped graph.
- Updated to Vectors 0.1.15 for the exact Q5_K two-query tail optimization.

## [0.3.16] - 2026-08-29

### Added

- Added pure-Java execution for dense, text-only Qwen3.5 GGUF models, including their hybrid
  full-attention/Gated DeltaNet graph and grouped value-head layout.
- Added pinned 0.8B and 4B Q4_K_M compatibility gates against llama.cpp token oracles and
  FreeToken recurrence fixtures.

### Changed

- Reused Qwen3.5 decode state and Gated DeltaNet workspaces across tokens, reducing sampled
  transient `float[]` allocations without changing deterministic output.
- Documented the Qwen3.5 support boundary and the measured FreeToken compatibility audit.

## [0.3.15] - 2026-08-29

### Added

- Added the optional `backend-tornado` module. It compiles Models-owned Java Q4_0 projection
  kernels for capacity-qualified NVIDIA GPUs, prepares reusable prefill and decode plans during
  readiness, and falls back to the Vector API when acceleration is unavailable.
- Added standard `ServiceLoader` discovery through `PureJavaBackend.loadAutomatic(...)`, allowing
  ModelJars and direct Models applications to select an optional accelerator without coupling the
  core Java backend to its implementation.

### Changed

- Removed redundant Needle 2 vocabulary projections during prefill while preserving exact logits.
- Completed the Spring AI Needle 2 tool-result follow-up path for blocking and streaming
  `ChatClient` calls, including typed `@Tool` results registered through `defaultTools(...)`.

## [0.3.14] - 2026-08-28

### Fixed

- Preserved Spring AI tool declarations by advertising `ToolCallingChatOptions`, and executed the
  callback/follow-up loop on both blocking and streaming `ChatClient` paths across Spring AI 1.1
  and 2.0.
- Added artifact-capability validation so ModelJars callers receive a clear error when attempting
  tool calling with a model that was not qualified for it.

### Documentation

- Documented Spring AI tool execution, downloadable-model memory and device behavior, and the
  current Apple Foundation Models tool-calling limitation.

## [0.3.13] - 2026-08-28

### Added

- Exposed runtime-owned generation measurements through `InferencePipeline` and
  `RuntimeTextGenerationModel`, including tokenization, prompt preparation, prefill, time to first
  token, decode, total duration, token usage, prompt-cache reuse, and decode throughput.

## [0.3.12] - 2026-08-28

### Fixed

- Made mapped model and Gemma 4 expert-cache memory compatible with GraalVM Native Image while
  retaining deterministic shared-arena cleanup on the JVM. Native executables use automatically
  managed, cross-thread arenas so Vector API support remains available during in-process inference.

## [0.3.11] - 2026-08-27

### Added

- Added the first-class `needle2` chat template and tool syntax. It renders the
  official raw-schema prompt contract, system facts, array-wrapped parallel
  calls, and plain user turns for tool results, and recovers generated calls
  through the shared runtime scanner.
- Added schema-derived constrained decoding for Needle 2 tool calls, including
  parallel calls, declared argument types, and the model's refusal form.
- Exposed optional in-model contrastive and confidence heads through the backend,
  runtime-model, and `InferencePipeline` APIs.
- Added bounded, cached tool retrieval using Needle 2's own contrastive head.
  The LangChain4j and Spring AI chat adapters automatically reduce declarations
  larger than five tools before rendering both blocking and streaming requests.
- Added a controlled Needle 2 tool-conformance qualification workload based on
  the upstream playground cases and immutable artifact/source evidence. Reports
  include the JVM maximum heap alongside processor and physical-memory evidence.

### Fixed

- Kept the `com.integrallis:models` facade dependency-free beyond Models API/runtime
  by replacing the new tool-schema Jackson dependency with a bounded in-process
  Java parser.
- Prevented finite single-call constraints from being applied to Needle 2's
  reasoning-prefixed call arrays.
- Corrected the CACT attention sink and 8-bit KV-cache interpretation, loaded the
  serialized contrastive and confidence heads, and reused compatible prepared
  compact-matrix activations without changing model output.
- Preserved compact JSON tool schemas in the qualification prompt; pretty-printing
  previously changed the prompt token sequence and invalidated the reference.

### Changed

- Production inference remains in process and owned by the Java model graph.
  External engines are benchmark-only correctness/performance oracles; planned
  ONNX support will parse and execute supported operations in Java rather than
  embedding ONNX Runtime.
- Raised the Vectors baseline to 0.1.13 for reusable prepared rotated-codebook
  activations in the Java CACT path.

## [0.3.10] - 2026-08-25

### Added

- Added strict mapped CACT ingestion and a dedicated Needle 2 decoder, including
  the embedded tokenizer, mixed CQ2/CQ4 tensors, official first-token math, and
  structured tool-call compatibility.
- Added strict single-file and sharded Safetensors bundle ingestion, format-neutral
  mapped tensor sources, Hugging Face Qwen 2/Qwen2.5 configuration and tokenizer
  loading, and direct BF16 execution through Vectors 0.1.12.
- Added RAG qualification for supported Hugging Face checkpoint directories and a
  pinned Transformers comparator for formats outside llama.cpp and Ollama.

### Fixed

- RAG benchmarks now preserve segmented model prompts through plain Java, Spring AI,
  LangChain4j, and in-process generation instead of flattening trusted template
  controls into ordinary text.

### Changed

- Raised the Vectors baseline to 0.1.12.

## [0.3.9] - 2026-08-22

### Fixed

- Ordered the Spring Boot starter after Boot's metrics and observation
  auto-configuration on both supported Boot generations. Actuator-created
  meter registries now receive the Spring AI chat and embedding handlers, so
  exact local prompt and completion counts reach
  `gen_ai.client.token.usage` without application wiring.

## [0.3.8] - 2026-08-22

### Fixed

- `models-spring-boot-starter` now registers Spring AI's standard chat and
  embedding meter handlers when the application enables metrics. Exact local
  `Usage` values are therefore exported through the
  `gen_ai.client.token.usage` input/output counters without retaining an
  unrelated hosted-provider starter or pinning the application's Spring AI
  version.

## [0.3.7] - 2026-08-21

### Added

- Added exact prompt and completion token counts to the Models generation
  terminal signal while preserving existing `TokenStream` consumers.

### Fixed

- Spring AI blocking and streaming responses now publish local runtime counts
  through `Usage`, and LangChain4j blocking and streaming responses publish the
  same counts through `TokenUsage`.

## [0.3.6] - 2026-08-21

### Added

- `ModelsSpringAiChatModel` now accepts an explicit logical model name for
  Spring AI response metadata, default options, and observations. ModelJars
  applications can report the selected qualified catalog alias even when a
  GGUF file embeds a generic name such as `Gguf Output`; existing constructors
  continue to use the runtime's model name.

## [0.3.5] - 2026-08-21

### Fixed

- The Spring AI and LangChain4j embedding adapters now serialize access to the
  non-thread-safe local backend. Concurrent corpus ingestion and live queries
  can no longer corrupt shared encoder scratch state or fail in rotary-table
  batching.

## [0.3.4] - 2026-08-21

### Fixed

- `ModelsSpringAiChatModel` now emits Spring AI's standard
  `gen_ai.client.operation` observations for blocking and streaming inference,
  with the local runtime identity attached to request and response metadata.
  The Spring Boot starter passes the application's `ObservationRegistry` into
  its auto-configured adapter, so local chat calls no longer disappear from
  Spring AI metrics.
- Corrected the Spring Boot starter and ModelJars versions shown in the module
  README and generated documentation.

## [0.3.3] - 2026-08-20

### Added

- Added schema-constrained tool-call decoding to the Spring AI and LangChain4j
  adapters. Supported finite JSON Schema argument spaces are compiled into token
  constraints, preventing invalid enumerable calls during sampling; unsupported
  or partially constrained schemas continue through the existing tool-call path.
- Added runtime token constraints, generation-confidence signals, prompt
  visibility planning, and embedding-backed tool selection as framework-neutral
  building blocks.
- Added an embedding equivalence gate to `models-bench`, run with
  `embedding-equivalence --model <artifact.gguf>`. It tests that Models produces
  the same vectors as llama.cpp, for eight pinned probes over the same model
  bytes, exiting non-zero when they diverge. The reference vectors are
  committed, so it runs in seconds and needs no local llama.cpp build.

  Agreement is gated at 0.999 cosine, where a correct run measures 0.99950 and
  mean pooling in place of last-token measures 0.66156. Vector length is gated
  separately at 1e-3: cosine is scale-invariant, so a runtime that skips L2
  normalization agrees with a normalized reference at exactly 1.0.

### Changed

- Raised the Vectors baseline to 0.1.9, including Spring observation wiring and
  semantic-cache response metadata.

### Fixed

- `ModelsSpringAiEmbeddingModel` now emits Spring AI's standard
  `gen_ai.client.operation` observations for direct, document, and batch calls.
  The adapter attaches its pinned model identity and backend dimension, so local
  embedding work remains visible when an application replaces a hosted model.

## [0.3.2] - 2026-08-08

### Added

- `models-router` is now published. It was absent from the release allowlist, so
  every version until now built it and shipped it nowhere: the pretrained task
  classifier, the packaged index, `ModelRouter.discoverLocal()` and the catalog
  discovery added in 0.3.1 were all unreachable from a dependency. The catalog
  SPI itself was never affected, since it lives in the published `models-api`.

## [0.3.1] - 2026-08-08

### Added

- Added the `gemma-embedding` encoder architecture, which makes EmbeddingGemma-300M
  runnable on the pure-Java backend. Bidirectional attention inverts the loop
  nesting rather than changing a mask: every position needs every other
  position's key at the same layer, so the sequence is the unit of work and
  there is no KV cache. Verified against llama.cpp at 0.99956 minimum cosine,
  where forcing causal masking measures 0.57266.

- Added a pretrained task classifier for `models-router`, shipped as a
  quantized index inside the jar. 1929 prompts over ten tasks, 0.9019 accuracy
  on a held-out split, 0.65 MB. Training prompts live in
  integrallis/model-router-corpus; what ships here is the derived index.

- Added `ModelCatalogProvider`, a ServiceLoader SPI in `models-api` that lets
  installed models describe themselves so callers need not hand-write price,
  latency and per-task quality. `ModelRouter.discoverLocal()` consumes it.
  Models without a performance profile for the current hardware are estimated
  from measured peers rather than dropped, because local generation is
  memory-bandwidth bound and so `tokensPerSecond * sizeBytes` is roughly fixed
  on one machine.

- Added `AppleFoundationModelsCatalog`, reporting Apple's on-device model when
  the machine has one. Opt-in via `discoverLocal(true)`: it is present because
  of the hardware, so discovering it by default would make identical code route
  differently on a Mac than in production.

- Added `matryoshkaDimensions` to `GgufEmbeddingBackend`, for models trained
  with Matryoshka Representation Learning. Named for the technique rather than
  called `dimensions` so that truncating a model never trained that way is not
  something a caller reaches for by accident.

### Changed

- Encoder positions within a layer now run concurrently, taking a full router
  index build from 1522 s to 300 s. Bit-exact: the parallel build produces a
  `quantized.bin` with the same SHA-256 as the sequential one.

- Raised the vectors dependency to 0.1.7 for quantized-only collections, which
  store the classifier index as 4-bit codes with no full-precision copy.

## [0.3.0] - 2026-08-05

### Added

- Added tool calling. `ToolSpec` and `ToolCall` describe declarations and
  invocations without introducing a JSON dependency, because argument text is
  carried verbatim rather than parsed. `ToolSyntax` records how each model family
  expresses calls, taken from its published chat template, and drives both
  rendering and recovery so no per-family parser is required. `ChatTemplate`
  gained `render(messages, tools)`, `toolSyntax()`, `supportsTools()`, and
  `canParseToolCalls()`.
- Added tool-call recovery through `ToolCallScanner`, which strips markdown code
  fences, accepts either the `arguments` or `parameters` spelling, and degrades
  to plain text rather than failing a turn on malformed output.
- Surfaced tool calls natively in both framework adapters: Spring AI through
  `AssistantMessage.getToolCalls()`, and LangChain4j through
  `AiMessage.toolExecutionRequests()` with `FinishReason.TOOL_EXECUTION`.
- Added embedding support. `EmbeddingBackend` and `Pooling` define the contract,
  `GgufEmbeddingBackend` implements it over the pure-Java forward pass, and both
  the Llama-family and Gemma 4 decoders can now return the final normalized
  hidden state instead of vocabulary logits. Producing an embedding skips the
  vocabulary projection, so it costs less per token than generating one.
- Added `ModelsSpringAiEmbeddingModel` and `ModelsEmbeddingModel`, letting a
  Spring AI or LangChain4j application keep embeddings inside the JVM.
- Added `Tokenizer.tokenId(String)` for resolving a token id from its exact
  vocabulary text, needed because families disagree on the ids behind identical
  tool-call delimiters.

### Changed

- **Breaking:** moved `EmbeddingBackend` from `com.integrallis.models.embedding`
  to `com.integrallis.models.api`. It is a contract, and leaving it in
  `models-embedding` would have forced every backend implementing it to depend on
  `vectors-db`. No published artifact implemented it.
- `ChatMessage` now carries `toolCalls`. Blank text remains invalid except on an
  assistant turn consisting solely of a tool call. The two-argument constructor
  and the factory methods are unchanged.
- Replaced the sampler's full-vocabulary sort with a bounded-heap top-k
  selection, measured at 19.251 ms to 0.848 ms per sampled token at a
  151,936-token vocabulary. Tie-breaking still prefers the lower token id, so
  seeded output is unchanged.

## [0.2.6] - 2026-08-04

### Added

- Added an owning `InferencePipeline` for coordinated access to structured
  tokenization, model metadata, active context capacity and position, prefill,
  forward-pass logits, reset, checkpoint, rewind, and high-level generation.
- Exposed the runtime-allocated context capacity separately from the maximum
  context length declared by model metadata.

## [0.2.5] - 2026-08-03

### Changed

- Made the release qualification gate exercise the public default Gemma 4
  runtime before any benchmark-only tuning and retain nested benchmark failures.

### Fixed

- Fixed singleton Gemma 4 routed-expert prefill projections by copying
  capacity-sized batched buffers through exact-shape reusable scratch arrays.

## [0.2.4] - 2026-08-02

### Fixed

- Fixed Gemma 4 native batched prefill when MoE routing assigns a single token
  to a Q4_K expert projection by falling back to the Java projection kernel.

## [0.2.3] - 2026-08-02

### Added

- Added `GroundedRagPrompt`, a canonical framework-neutral RAG prompt that
  screens retrieved evidence and withholds rejected context from generation.

## [0.2.2] - 2026-08-02

### Changed

- Qualified Gemma 4 26B-A4B Q4_K_M at the usable tier by parallelizing safe
  prefill regions, vectorizing accumulation, reusing projection scratch space,
  precomputing RoPE values, bounding GELU lookup, and eliminating hot native
  allocations.

## [0.2.1] - 2026-08-02

### Added

- Added Gemma 4 decoder support for hybrid attention, shared and routed MoE,
  mapped experts, the role-aware chat template, and pinned 26B-A4B integration
  fixtures across plain Java, LangChain4j, and Spring AI.
- Added native ABI 4 independent projection dispatch and retained 32-token
  Gemma 4 prefill batching.

### Changed

- Recorded Gemma 4 26B-A4B as integration-tested but not production-qualified;
  all quality gates passed, while p95 TTFT exceeded the usable latency ceiling.

## [0.2.0] - 2026-07-29

### Added

- Added role-aware chat messages and qualified templates for ChatML, Zephyr,
  Llama 3, Gemma, Phi-3, DeepSeek, H2O, and MiniCPM model families.
- Bundled the Apple Foundation Models bridge in `backend-apple` for supported
  Apple Silicon systems, with integrity-checked extraction and caching.

### Changed

- Made `AppleFoundationModelsClient` implement the shared
  `TextGenerationModel` contract for plain Java, LangChain4j, and Spring AI
  applications.
- Updated the reusable Vector API kernel dependency to Vectors 0.1.4.
- Updated onboarding to load qualified artifacts through marker-owned
  ModelJars references while retaining direct GGUF loading as an advanced API.

### Fixed

- Added release verification for the packaged Apple bridge and its native
  artifact metadata.
- Disabled Gradle build caching on the Windows ARM native-kernel job where the
  runner does not provide a stable cache environment.

## [0.1.0] - 2026-07-29

### Added

- Maven Central staging and JReleaser release automation based on the proven
  `integrallis/mfcqi-java` pipeline.

### Changed

- Defined an explicit Maven Central publication allowlist for implemented
  runtime, backend, RAG, embedding, and framework modules.
- Replaced the sibling Vectors composite build with the released Vectors
  dependency so the repository builds and publishes independently.
- Split detailed architecture, module, integration, testing, and support
  material out of the project README.

### Fixed

- Reset the mutable KV cache between independent generations and serialize
  calls sharing one backend.
- Replaced collision-prone BPE merge keys based on `String.hashCode()` with
  full merge-pair keys and added byte-level/ranked-merge regressions.
- Removed unused runtime dependencies and made strict Javadocs, dependency
  locks, staged publications, SBOMs, SpotBugs, and 80% published-module
  coverage part of the release gate.
