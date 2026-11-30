# KV-aware routing qualification, local phase (protocol `kv-routing-local-v1`)

Status: **protocol frozen, no data collected.** This file, the trace manifest
(`workloads.json`), the runner (`models-bench kv-routing-qualification`), the decision command
(`models-bench kv-routing-compare`) and `run-local-phase.sh` are committed before any candidate
measurement. Nothing in this directory is a result yet. Part of
[#398](https://github.com/integrallis/models/issues/398); the fleet phase (replica placement over
the event-driven cache index of [#397](https://github.com/integrallis/models/issues/397)) gets its
own frozen addendum after #397 merges and is not measured by this protocol.

The run happens on a dedicated host. Nothing here may be timed on the shared development Mac: the
laptop smoke run proves the pipeline executes end to end and its timings are not evidence.

## Question and hypothesis

Does choosing the virtual-model member by its **verified reusable prefix of the current prompt,
converted to time** (`VirtualChatRouter.CacheEvidence.OBSERVED_CURRENT_PROMPT` with
`AdaptiveRoutingOptions.prefillTimeWeight > 0`, both shipped opt-in by #394/#396/#502) cut time to
first token on real multi-turn traffic, relative to the shipped default (`PRIOR_PROMPT_LENGTH`
hints, `prefillTimeWeight = 0`), without regressing first-turn (no-overlap) latency, tail latency,
decode, errors or output identity?

H1: on at least one of the two primary traces, kv-aware p90 TTFT over reusable turns (turn index
≥ 1) is at least 10% lower than static, with ABBA noise at most 5%, and every guard below holds on
every trace.

H0 is the expected default until measured: the shipped default already lands most turns on the
member holding the conversation, so the observation cost may buy nothing.

## Why replicas of one model

Both arms route over the **same eligible set**: two members, `replica-a` and `replica-b`, each a
separate `PureJavaBackend` load of the same pinned Qwen3-0.6B Q4_0 file, both eligible for `chat`
and `tool-use`, with no declared quality (the router's neutral prior, identical for both). Choosing
a different member can therefore change only where the KV state lives, never which model answers,
so a latency difference cannot be a quality trade in disguise (#398: "do not conflate choosing a
different-quality model with a faster implementation"). Greedy decoding on identical weights also
makes output identity a state-correctness check.

## Request traces (externally authored, pinned)

Both sources are Apache-2.0 and pinned by commit and SHA-256 in `workloads.json`; the runner refuses
any file whose digest differs (`KvRoutingWorkload.PINNED`). Nobody here wrote a request.

| Trace | Source | Used | What it exercises |
| --- | --- | --- | --- |
| `mt-bench` | FastChat `fastchat/llm_judge/data/mt_bench/question.jsonl` at `b494d0c6` | all 80 conversations, 2 turns each | multi-turn chat; short prompts; the follow-up turn edits or extends the model's own answer |
| `bfcl-multi-turn-base` | gorilla BFCL v3 `BFCL_v3_multi_turn_base.json` at `c15b2a15` | first 40 in file order (2 to 6 turns) | multi-turn tool use; every prompt carries the tool documents of the entry's `involved_classes` (long shared prefixes) |
| `bfcl-multi-turn-miss-func` | same revision, `BFCL_v3_multi_turn_miss_func.json` | first 40 in file order | a real mid-conversation tool-set change: `missed_function` tools are withheld until their turn, whose message is BFCL's own `DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC`; tools render at the top of the prompt, so this is the early-prefix edit the trace contains |

The gorilla revision is the one the repository already pins for BFCL
(`2026-09-12-alora-tool-hybrid`). The class-to-document map is BFCL's own
(`bfcl_eval/constants/category_mapping.py:130`). BFCL is replayed as a **request trace, not scored**:
one generation per user turn, tools declared through the template's tool channel, no tool executed
(BFCL's executable environment is Python and outside this runtime). Assistant turns in the history
are the model's own outputs, exactly as a deployed virtual model accumulates them.

## Arms and configuration

Every arm is a fresh JVM. Fixed for all arms:

| Setting | Value |
| --- | --- |
| Model | Qwen3-0.6B Q4_0, registry id `qwen3_0_6b_q4_0`, SHA-256 `da2572f1…6417d4`, fetched by `./gradlew :backend-java:downloadQwen306BQ40Model` |
| Members | `replica-a`, `replica-b`: two loads of that file, capabilities `chat`, `tool-use` |
| Route | native kernels (`--native true`, distribution built with `-PmodelsBenchNative=true`), the route the product takes |
| Threads | 4 per replica (8 total) |
| Concurrency | 2 conversations in flight, so both replicas can be busy and warmth competes with load |
| Template | `chatml-no-think` |
| Sampling | greedy, `max-tokens 64` |
| Context | 16,384 tokens; any turn that exceeds it is an error, counted and reported (`contextLimitErrors`) |
| Cache budget | one KV state per member per conversation, released when the conversation ends (`VirtualChatModel` session lifetime); resident bytes are recorded |

Arms (`--policy` plus three independent control switches):

| Position | Arm | Policy | Cache credit | Prefix reuse | Inactive warming |
| --- | --- | --- | --- | --- | --- |
| r1, r4 | `static` (shipped default) | `PRIOR_PROMPT_LENGTH`, `prefillTimeWeight 0` | on | on | off |
| r2, r3 | `kv-aware` | `OBSERVED_CURRENT_PROMPT`, `prefillTimeWeight 1.0` | on | on | off |
| c1 | `kv-aware+no-cache-credit` | kv-aware options, `CacheEvidence.NONE` | **off** | on | off |
| c2 | `kv-aware+no-prefix-reuse` | kv-aware | on | **off** | off |
| c3 | `kv-aware+inactive-warming` | kv-aware | on | on | **on** |

Each control is checked against what the run did, and a run whose check fails exits non-zero and
stops the protocol (a toggle that silently did nothing would masquerade as "no effect"):

- cache credit off: no routing decision scored a `cache-affinity` or `prefill-time` term and no
  member was observed. (`CacheEvidence.NONE` also withholds cache reads from turn feedback: the
  first version of this control leaked credit because `ModelRouter` turns reported cache reads into
  a session hint, and this check is what caught it on the nano fixture before any data);
- prefix reuse off (every member session reset before each turn is routed): zero tokens restored;
- inactive warming on: inactive members performed prefill work; off: they performed none;
- kv-aware: members were observed before selection; static: a `cache-affinity` term was scored.

Order: `BLOCKS = 5` independent repetitions; in each, per trace: r1, r2, r3, r4 (ABBA, so linear
drift lands on both arms), then c1, c2, c3.

## Metrics (per turn and per run, all in `report.json`)

Per turn: member, routing reason, TTFT, prefill, decode, inter-token latency (decode time over
completion tokens minus one), completion latency (wall time of the turn including routing and
observation), prompt tokens, predicted reusable tokens and status, realized reused and computed
tokens, reuse outcome (`MATCHED`, `DIVERGED`, `STALE`, …), members observed, observation, routing
and rendering time, output SHA-256, error.

Per run: p50/p90/p99 of TTFT (all turns, first turns, later turns), inter-token and completion
latency and routing overhead; completed turns and completion tokens per second; errors and
context-limit errors; routed computed and reused tokens, inactive-member computed tokens, total
prefill work including inactive members; predicted versus realized reuse; resident state bytes
(maximum over conversations of the members' allocated state); control-check results. `report.meta.json`
(`RunProvenance`) records the source revision (a dirty tree is refused), the command, JDK and JVM
arguments, host CPU, cores, flags, memory, load average and the model digest.

## Decision rule (frozen; implemented in `KvRoutingComparisonCli`)

All metrics are compared with the repository's ABBA rule (`AbbaRule`): per position, the median
across the five blocks; baseline `b = (r1 + r4)/2`, candidate `c = (r2 + r3)/2`, noise
`max(|r1−r4|/b, |r2−r3|/c)`, change `c/b − 1`.

1. **Validity.** Every arm of every block present and passing its control checks. Otherwise the
   verdict is `INVALID` and nothing is concluded.
2. **Benefit** (primary traces `mt-bench`, `bfcl-multi-turn-base`): p90 TTFT on turns ≥ 1 changes by
   ≤ −10% with noise ≤ 5%.
3. **Guards** (every trace, including `bfcl-multi-turn-miss-func`): ABBA verdict `PASS`
   (regression ≤ max(2%, 2 × noise), noise ≤ 5%) on p50 TTFT, p99 TTFT, p90 TTFT of first turns
   (the no-overlap stratum, where no member holds anything), p50 completion latency and p50
   inter-token latency; kv-aware errors ≤ static errors; output identity between arms not below
   the arms' own A/A identity (r1 vs r4, r2 vs r3) minus 0.01; zero `DIVERGED` reuse predictions.
   An `INCONCLUSIVE` guard fails qualification; it is not evidence of harm.
4. **Verdict.** `QUALIFIED` iff valid, benefit on at least one primary trace, and every guard holds
   on every trace. Otherwise `NOT_QUALIFIED`, with every failed guard listed.

Thresholds are constants in `KvRoutingComparisonCli` and are not changed after data exists. The
newsletter's attributed 170x p90 figure is not a threshold here.

## Kill criterion and what each verdict changes

- `NOT_QUALIFIED` or `INVALID` is published as the result, with the raw reports. `prefillTimeWeight`
  and `OBSERVED_CURRENT_PROMPT` stay opt-in and the default route is unchanged. Because a failed
  experiment must not leave an unused slower production path, a `NOT_QUALIFIED` verdict on which
  kv-aware also fails a guard opens the decision to remove those options rather than keep them as
  dead alternatives.
- `QUALIFIED` makes the option a default candidate only. Changing the default still requires
  confirming the actual production route (`VirtualChatRouter` as reached by `VirtualChatModel` in
  a released Models build) and, later, the published ModelJars consumer (ModelJars #281), under
  the release order in #392.
- No verdict here unqualifies a catalog model or weakens an existing gate.

## What this phase does not test (no data, not "no effect")

Written down before running so a flat line is not misread:

- **Replica placement across processes, lifecycle events, delayed or missing events, round-robin,
  load-only and conversation-affinity placement.** Fleet phase, after #397.
- **Memory pressure and a working set larger than one worker's cache.** A virtual session's members
  hold one state each for the life of the conversation; there is no shared prefix cache to evict
  under this API. Not done yet; needs a bounded shared cache in the measured route.
- **Cancellation mid-turn.** Not done yet; the runner replays whole turns.
- **Early edits other than tool-set changes.** `VirtualChatModel` history is append-only, so the
  only early-prefix change a trace can express is the tool change `miss_func` provides.
- **Skew and churn of shared prefixes across conversations.** KV state is per conversation here;
  cross-conversation sharing is a fleet-index question.
- **Heterogeneous members.** Choosing between models of different quality is out of scope by
  design (see "Why replicas of one model").

## Reproduce (dedicated host, verbatim)

Linux, bash ≥ 4, JDK 25, jq, Rust toolchain for the native kernels; nothing else running. From a
clean checkout of the commit that froze this protocol:

```shell
git clone https://github.com/integrallis/models.git && cd models
git checkout <commit-of-this-protocol>
./gradlew :backend-java:downloadQwen306BQ40Model
./gradlew -PmodelsBenchNative=true :models-bench:installDist
benchmark-results/2026-11-30-kv-routing-qualification/run-local-phase.sh \
  "$HOME/kv-routing-workloads" \
  "$HOME/kv-routing-local-v1-$(date -u +%Y%m%dT%H%M%SZ)"
```

`run-local-phase.sh` fetches and verifies the traces, refuses to start without the native
distribution, the pinned model or a fresh output directory, runs the five ABBA blocks with their
controls, stops at the first invalid or failed arm or after `MAX_HOURS` (default 14), and ends with
`models-bench kv-routing-compare`, which writes `verdict.json`. Copy the whole output directory —
reports, `*.meta.json`, logs, `RUN.txt`, `STOPPED` if present, `verdict.json` — into this directory
under `runs/<host>-<date>/`, failures included. A rerun after a fix gets a new commit and a new
output directory; earlier runs stay.

Single arm, for debugging only:

```shell
models-bench/build/install/models-bench/bin/models-bench kv-routing-qualification \
  --workload bfcl-multi-turn-base --workload-dir "$HOME/kv-routing-workloads" \
  --policy kv-aware --prefill-time-weight 1.0 \
  --members "replica-a=$HOME/.jvllm/models/Qwen3-0.6B-Q4_0.gguf,replica-b=$HOME/.jvllm/models/Qwen3-0.6B-Q4_0.gguf" \
  --conversations 2 --max-tokens 16 --run-id debug --output build/reports/kv-routing/debug
```
