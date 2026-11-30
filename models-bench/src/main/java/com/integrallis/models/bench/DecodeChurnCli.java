/*
 * Copyright 2025-2026 Integrallis Software, LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.integrallis.models.bench;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.integrallis.models.api.BatchInferenceBackend;
import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.TokenStream;
import com.integrallis.models.api.Tokenizer;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.runtime.ContinuousBatchingMetrics;
import com.integrallis.models.runtime.ContinuousBatchingOptions;
import com.integrallis.models.runtime.GenerationMetrics;
import com.integrallis.models.runtime.InferencePipeline;
import com.integrallis.models.runtime.TextGenerationSession;
import com.integrallis.models.runtime.TokenConstraint;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.LockSupport;
import java.util.function.Supplier;

/**
 * Decode gaps under concurrent prefill (#478, step 1): N sessions decode while M long prompts
 * arrive, through the continuous-batching scheduler, once per {@code maximumPrefillChunkTokens}
 * setting.
 *
 * <p>Every decoding session's token arrival times are kept raw in the report, so any statistic can
 * be re-derived from it. The summary gives the inter-token gap percentiles of the decoding sessions
 * (all gaps, gaps that overlap an arrival's prefill window, and gaps that do not), each arrival's
 * time to first token, the aggregate token rate, and, per arrival, how many tokens every decoder
 * emitted while that arrival was being prefilled: the scheduler interleaves one prefill chunk with
 * each decode step, so that count is the observable trace of the chunk setting.
 *
 * <p>Arrivals are queued while the scheduler is held at a decoder's {@code arrival-after-tokens}th
 * token, and decoders stop {@code decode-tail-tokens} after the last arrival completes ({@code
 * decode-tokens} is only a cap), so overlap between arrivals and decode follows from the
 * scheduler's step order rather than from how the caller threads happened to be scheduled.
 *
 * <p>All prompts are synthetic filler sized in the model's tokens. This is the instrument; it makes
 * no claim about any scheduler or host.
 */
final class DecodeChurnCli {

  static final int SCHEMA_VERSION = 1;

  private static final Set<String> OPTIONS =
      Set.of(
          "model",
          "context",
          "native",
          "threads",
          "decoders",
          "decoder-prompt-tokens",
          "decode-tokens",
          "decode-tail-tokens",
          "arrival-lengths",
          "arrival-max-tokens",
          "arrival-after-tokens",
          "arrival-interval-ms",
          "chunk-tokens",
          "max-batch",
          "batch-prefill-across-sessions",
          "batch-delay-ms",
          "decoder-eos",
          "warmups",
          "seed",
          "output");

  private DecodeChurnCli() {}

  static void run(String[] args) throws Exception {
    RunProvenance.Run provenance = RunProvenance.begin("decode-churn", args);
    Configuration configuration = parse(provenance.arguments());
    String previousContext = System.getProperty(PureJavaBackend.MAX_CONTEXT_LENGTH_PROPERTY);
    if (configuration.contextLength() > 0) {
      System.setProperty(
          PureJavaBackend.MAX_CONTEXT_LENGTH_PROPERTY,
          Integer.toString(configuration.contextLength()));
    }
    try {
      PureJavaModelSource model = configuration.model();
      Result result =
          profile(
              () ->
                  configuration.nativeKernel()
                      ? model.loadNative(configuration.threads())
                      : model.load(),
              configuration);
      write(configuration.output(), result);
      provenance.record(configuration.output(), List.of(model.artifact()));
      printSummary(result, configuration.output());
    } finally {
      if (previousContext == null) {
        System.clearProperty(PureJavaBackend.MAX_CONTEXT_LENGTH_PROPERTY);
      } else {
        System.setProperty(PureJavaBackend.MAX_CONTEXT_LENGTH_PROPERTY, previousContext);
      }
    }
  }

  static Configuration parse(String[] args) {
    Map<String, String> values = BenchmarkCliArguments.parse(args, OPTIONS);
    String eos = values.getOrDefault("decoder-eos", "suppress").trim().toLowerCase(Locale.ROOT);
    if (!eos.equals("suppress") && !eos.equals("allow")) {
      throw new IllegalArgumentException("--decoder-eos must be suppress or allow: " + eos);
    }
    return new Configuration(
        PureJavaModelSource.resolve(values.get("model")),
        BenchmarkCliArguments.integer(values, "context", 0),
        SessionReplayCli.booleanValue(values, "native", false),
        BenchmarkCliArguments.integer(values, "threads", 8),
        BenchmarkCliArguments.integer(values, "decoders", 4),
        BenchmarkCliArguments.integer(values, "decoder-prompt-tokens", 64),
        BenchmarkCliArguments.integer(values, "decode-tokens", 4_096),
        BenchmarkCliArguments.integer(values, "decode-tail-tokens", 16),
        integers(values.getOrDefault("arrival-lengths", "2048,8192,32768"), "arrival-lengths"),
        BenchmarkCliArguments.integer(values, "arrival-max-tokens", 16),
        BenchmarkCliArguments.integer(values, "arrival-after-tokens", 16),
        BenchmarkCliArguments.integer(values, "arrival-interval-ms", 0),
        integers(values.getOrDefault("chunk-tokens", "128,512,2048"), "chunk-tokens"),
        BenchmarkCliArguments.integer(values, "max-batch", 0),
        SessionReplayCli.booleanValue(values, "batch-prefill-across-sessions", false),
        Duration.ofMillis(BenchmarkCliArguments.integer(values, "batch-delay-ms", 1)),
        eos.equals("suppress"),
        BenchmarkCliArguments.integer(values, "warmups", 1),
        Long.parseLong(values.getOrDefault("seed", "42")),
        SyntheticWorkload.DEFAULT_VOCABULARY,
        Path.of(values.getOrDefault("output", "build/reports/inference/decode-churn.json")));
  }

  private static List<Integer> integers(String value, String name) {
    try {
      return Arrays.stream(value.split(",")).map(String::trim).map(Integer::parseInt).toList();
    } catch (NumberFormatException failure) {
      throw new IllegalArgumentException(
          "--" + name + " must be a comma list of integers", failure);
    }
  }

  /**
   * Runs every chunk setting on a freshly loaded backend from {@code loader}.
   *
   * <p>Closing a pipeline closes its model, so each setting loads its own; a setting therefore
   * never inherits another's warmed state except through the JVM itself, which the warm-up rounds
   * cover.
   */
  static Result profile(
      Supplier<? extends BatchInferenceBackend> loader, Configuration configuration)
      throws Exception {
    Objects.requireNonNull(loader, "loader");
    Objects.requireNonNull(configuration, "configuration");
    List<SettingResult> settings = new ArrayList<>(configuration.chunkTokens().size());
    String backendName = null;
    int contextCapacity = 0;
    for (int chunk : configuration.chunkTokens()) {
      BatchInferenceBackend backend = loader.get();
      backendName = backend.name();
      contextCapacity = backend.contextCapacity();
      settings.add(measure(backend, configuration, chunk));
    }
    return new Result(
        SCHEMA_VERSION,
        "decode-churn",
        Instant.now().toString(),
        SourceRevision.capture(),
        true,
        backendName,
        configuration.model().identity(),
        Hashing.sha256(configuration.model().artifact()),
        Files.size(configuration.model().artifact()),
        contextCapacity,
        ConfigurationRecord.of(configuration),
        List.copyOf(settings),
        BenchmarkEnvironment.capture());
  }

  /** One chunk setting: warm-up rounds, then one measured round. Closes {@code backend}. */
  static SettingResult measure(
      BatchInferenceBackend backend, Configuration configuration, int chunk) throws Exception {
    Workload workload = workload(backend, configuration);
    int maximumBatchSize =
        configuration.maximumBatchSize() > 0
            ? configuration.maximumBatchSize()
            : configuration.decoders() + configuration.arrivalLengths().size();
    try (InferencePipeline pipeline =
        new InferencePipeline(
            backend,
            ContinuousBatchingOptions.builder()
                .maximumBatchSize(maximumBatchSize)
                .maximumPrefillChunkTokens(chunk)
                .batchPrefillAcrossSessions(configuration.batchPrefillAcrossSessions())
                .batchFormationDelay(configuration.batchFormationDelay())
                .build())) {
      for (int warmup = 0; warmup < configuration.warmups(); warmup++) {
        round(pipeline, configuration, workload);
      }
      ContinuousBatchingMetrics before = pipeline.continuousBatchingMetrics().orElseThrow();
      Round round = round(pipeline, configuration, workload);
      ContinuousBatchingMetrics after = pipeline.continuousBatchingMetrics().orElseThrow();
      return analyse(chunk, maximumBatchSize, workload, round, before, after);
    }
  }

  /**
   * The prompts, built once per setting from the backend's tokenizer and checked against its
   * context.
   */
  private record Workload(List<ModelPrompt> decoderPrompts, List<ModelPrompt> arrivalPrompts) {}

  private static Workload workload(BatchInferenceBackend backend, Configuration configuration) {
    Tokenizer tokenizer = backend.tokenizer();
    int capacity = backend.contextCapacity();
    List<ModelPrompt> decoders = new ArrayList<>(configuration.decoders());
    for (int decoder = 0; decoder < configuration.decoders(); decoder++) {
      ModelPrompt prompt =
          SyntheticWorkload.promptOfTokens(
              tokenizer,
              configuration.decoderPromptTokens(),
              configuration.vocabulary(),
              configuration.seed() + decoder);
      requireFits(tokenizer, prompt, configuration.decodeTokens(), capacity, "decoder " + decoder);
      decoders.add(prompt);
    }
    List<ModelPrompt> arrivals = new ArrayList<>(configuration.arrivalLengths().size());
    for (int arrival = 0; arrival < configuration.arrivalLengths().size(); arrival++) {
      ModelPrompt prompt =
          SyntheticWorkload.promptOfTokens(
              tokenizer,
              configuration.arrivalLengths().get(arrival),
              configuration.vocabulary(),
              configuration.seed() + 1_000_003L + arrival);
      requireFits(
          tokenizer, prompt, configuration.arrivalMaxTokens(), capacity, "arrival " + arrival);
      arrivals.add(prompt);
    }
    if (configuration.decoders() + configuration.arrivalLengths().size() > backend.maxBatchSize()
        && configuration.maximumBatchSize() == 0) {
      throw new IllegalArgumentException(
          "decoders plus arrivals exceed the backend's batch capacity "
              + backend.maxBatchSize()
              + "; pass --max-batch to queue the excess");
    }
    return new Workload(List.copyOf(decoders), List.copyOf(arrivals));
  }

  private static void requireFits(
      Tokenizer tokenizer, ModelPrompt prompt, int budget, int capacity, String what) {
    int tokens = tokenizer.encode(prompt).length;
    if (tokens + budget > capacity) {
      throw new IllegalArgumentException(
          what
              + " needs "
              + tokens
              + " prompt + "
              + budget
              + " generated tokens but the context holds "
              + capacity
              + "; raise --context");
    }
  }

  /** Raw timings of one round, all in System.nanoTime(). */
  private record Round(
      List<RequestTrace> decoders,
      List<RequestTrace> arrivals,
      long pauseStart,
      long pauseEnd,
      long admissionStart,
      long admissionEnd) {

    /** Whether a gap spans one of the instrument's own holds rather than a scheduler step. */
    boolean spansHold(long from, long to) {
      return (pauseEnd > 0 && from < pauseEnd && to > pauseStart)
          || (admissionEnd > 0 && from < admissionEnd && to > admissionStart);
    }
  }

  /**
   * What the requests of one round share.
   *
   * <p>Every callback below runs on the scheduler's single worker thread, so the order of events
   * between decoders and arrivals is the scheduler's step order, not a race between caller threads:
   *
   * <ul>
   *   <li>The last decoder to reach {@code gateAfterTokens} holds the worker inside its token
   *       callback, releases the arrival threads, and returns only once the arrivals that start
   *       immediately are in the scheduler's queue. No decode step can happen in between, so the
   *       arrivals are admitted at the next step however slowly their threads were scheduled. A
   *       decoder's gap that spans this hold (at most one per decoder, none for a decoder that had
   *       not yet emitted a token) is reported as gated and kept out of the gap statistics.
   *   <li>Decoders stop by cancellation, {@code tailTokens} tokens after the last arrival
   *       completed, so they are decoding for the whole of every arrival's prefill by construction;
   *       {@code decode-tokens} is only a hard cap, and a decoder that hits it is reported.
   * </ul>
   */
  private static final class RoundState {
    final InferencePipeline pipeline;
    final CountDownLatch arrivalsReleased = new CountDownLatch(1);
    final AtomicInteger arrivalsOutstanding;
    final int immediateArrivals;
    final int gateAfterTokens;
    final int tailTokens;
    final long holdTimeoutNanos;
    final int decoders;
    int decodersAtGate;
    boolean gateTaken;
    long pauseStart;
    long pauseEnd;
    boolean decodersAdmitted;
    long admissionStart;
    long admissionEnd;

    RoundState(
        InferencePipeline pipeline,
        int arrivals,
        int immediateArrivals,
        int gateAfterTokens,
        int tailTokens,
        long holdTimeoutNanos,
        int decoders) {
      this.pipeline = pipeline;
      this.decoders = decoders;
      this.arrivalsOutstanding = new AtomicInteger(arrivals);
      this.immediateArrivals = immediateArrivals;
      this.gateAfterTokens = gateAfterTokens;
      this.tailTokens = tailTokens;
      this.holdTimeoutNanos = holdTimeoutNanos;
    }

    /** Holds the worker until the immediate arrivals are queued. Worker thread only. */
    void holdForArrivals() {
      pauseStart = System.nanoTime();
      arrivalsReleased.countDown();
      long deadline = pauseStart + holdTimeoutNanos;
      while (pipeline.continuousBatchingMetrics().orElseThrow().queuedRequests()
          < immediateArrivals) {
        if (System.nanoTime() > deadline) {
          throw new IllegalStateException(
              "arrivals were not queued within " + holdTimeoutNanos / 1_000_000 + " ms");
        }
        LockSupport.parkNanos(20_000);
      }
      pauseEnd = System.nanoTime();
    }

    /**
     * Holds the worker, at the first decoder's first token, until every decoder has been submitted,
     * so a decoder that a slow host admitted late is decoding before any arrival. Worker thread
     * only. Returns at once in the ordinary case where all decoders were admitted together.
     */
    void holdForDecoders() {
      decodersAdmitted = true;
      var metrics = pipeline.continuousBatchingMetrics().orElseThrow();
      if (metrics.activeRequests() + metrics.queuedRequests() >= decoders) {
        return;
      }
      admissionStart = System.nanoTime();
      long deadline = admissionStart + holdTimeoutNanos;
      while (true) {
        metrics = pipeline.continuousBatchingMetrics().orElseThrow();
        if (metrics.activeRequests() + metrics.queuedRequests() >= decoders) {
          break;
        }
        if (System.nanoTime() > deadline) {
          throw new IllegalStateException(
              "decoders were not submitted within " + holdTimeoutNanos / 1_000_000 + " ms");
        }
        LockSupport.parkNanos(20_000);
      }
      admissionEnd = System.nanoTime();
    }

    /** Releases the arrival threads if no decoder ever reached the gate (it failed first). */
    void releaseArrivals() {
      arrivalsReleased.countDown();
    }
  }

  /** One request's raw record. */
  private static final class RequestTrace implements TokenStream {
    final List<Long> tokenTimes = new ArrayList<>();
    long submitted;
    long completed;
    Throwable failure;
    GenerationMetrics metrics;
    private final RoundState round;
    private final boolean decoder;
    private int tokensAfterArrivals;
    private boolean finished;

    RequestTrace(RoundState round, boolean decoder) {
      this.round = round;
      this.decoder = decoder;
    }

    @Override
    public void onToken(String token) {
      tokenTimes.add(System.nanoTime());
      if (!decoder) {
        return;
      }
      if (round.arrivalsOutstanding.get() == 0) {
        tokensAfterArrivals++;
      }
      if (!round.decodersAdmitted) {
        round.holdForDecoders();
      }
      // The gate opens when the LAST decoder reaches its gate token, so every decoder is in the
      // batch when the arrivals are admitted. Opening on the first let a decoder that a slow host
      // admitted late miss the arrival's prefill, which broke the overlap by timing (#500's CI).
      if (!round.gateTaken && tokenTimes.size() == round.gateAfterTokens) {
        round.decodersAtGate++;
        if (round.decodersAtGate == round.decoders) {
          round.gateTaken = true;
          round.holdForArrivals();
        }
      }
    }

    @Override
    public boolean isCancelled() {
      return decoder
          && round.arrivalsOutstanding.get() == 0
          && tokensAfterArrivals >= round.tailTokens;
    }

    @Override
    public void onComplete() {
      finish();
    }

    @Override
    public void onError(Throwable error) {
      if (failure == null) {
        failure = error;
      }
      finish();
    }

    private void finish() {
      if (!decoder && !finished) {
        finished = true;
        round.arrivalsOutstanding.decrementAndGet();
      }
    }
  }

  private static Round round(
      InferencePipeline pipeline, Configuration configuration, Workload workload)
      throws InterruptedException, ExecutionException {
    int decoders = configuration.decoders();
    int arrivals = configuration.arrivalLengths().size();
    RoundState state =
        new RoundState(
            pipeline,
            arrivals,
            configuration.arrivalIntervalMillis() == 0 ? arrivals : 1,
            configuration.arrivalAfterTokens(),
            configuration.decodeTailTokens(),
            TimeUnit.SECONDS.toNanos(60),
            decoders);
    CountDownLatch ready = new CountDownLatch(decoders + arrivals);
    CountDownLatch start = new CountDownLatch(1);
    List<Future<RequestTrace>> decoderFutures = new ArrayList<>(decoders);
    List<Future<RequestTrace>> arrivalFutures = new ArrayList<>(arrivals);
    try (var callers = Executors.newFixedThreadPool(decoders + arrivals)) {
      for (int decoder = 0; decoder < decoders; decoder++) {
        ModelPrompt prompt = workload.decoderPrompts().get(decoder);
        decoderFutures.add(
            callers.submit(
                () -> {
                  RequestTrace stream = new RequestTrace(state, true);
                  try (TextGenerationSession session = pipeline.openGenerationSession()) {
                    ready.countDown();
                    start.await();
                    TokenConstraint constraint =
                        configuration.suppressDecoderEndOfGeneration()
                            ? endOfGenerationSuppressed(session.tokenizer())
                            : TokenConstraint.unrestricted();
                    if (prompt == workload.decoderPrompts().get(1))
                      stream.submitted = System.nanoTime();
                    try {
                      session.generate(
                          prompt,
                          SamplingOptions.builder()
                              .temperature(0)
                              .maxTokens(configuration.decodeTokens())
                              .build(),
                          stream,
                          constraint);
                    } catch (RuntimeException failure) {
                      stream.onError(failure);
                    }
                    stream.completed = System.nanoTime();
                    stream.metrics = session.lastGenerationMetrics();
                  } finally {
                    state.releaseArrivals();
                  }
                  return stream;
                }));
      }
      for (int arrival = 0; arrival < arrivals; arrival++) {
        ModelPrompt prompt = workload.arrivalPrompts().get(arrival);
        long delayNanos =
            TimeUnit.MILLISECONDS.toNanos((long) arrival * configuration.arrivalIntervalMillis());
        arrivalFutures.add(
            callers.submit(
                () -> {
                  RequestTrace stream = new RequestTrace(state, false);
                  try (TextGenerationSession session = pipeline.openGenerationSession()) {
                    ready.countDown();
                    start.await();
                    state.arrivalsReleased.await();
                    if (delayNanos > 0) {
                      TimeUnit.NANOSECONDS.sleep(delayNanos);
                    }
                    stream.submitted = System.nanoTime();
                    try {
                      session.generate(
                          prompt,
                          SamplingOptions.builder()
                              .temperature(0)
                              .maxTokens(configuration.arrivalMaxTokens())
                              .build(),
                          stream);
                    } catch (RuntimeException failure) {
                      stream.onError(failure);
                    }
                    stream.completed = System.nanoTime();
                    stream.metrics = session.lastGenerationMetrics();
                  }
                  return stream;
                }));
      }
      ready.await();
      start.countDown();
      List<RequestTrace> decoderStreams = new ArrayList<>(decoders);
      for (Future<RequestTrace> future : decoderFutures) {
        decoderStreams.add(future.get());
      }
      List<RequestTrace> arrivalStreams = new ArrayList<>(arrivals);
      for (Future<RequestTrace> future : arrivalFutures) {
        arrivalStreams.add(future.get());
      }
      return new Round(
          List.copyOf(decoderStreams),
          List.copyOf(arrivalStreams),
          state.pauseStart,
          state.pauseEnd,
          state.admissionStart,
          state.admissionEnd);
    }
  }

  /** Keeps end-of-generation from stopping a decoder before the arrivals are done. */
  private static TokenConstraint endOfGenerationSuppressed(Tokenizer tokenizer) {
    return new TokenConstraint() {
      @Override
      public boolean allows(int token) {
        return !tokenizer.isEndOfGeneration(token);
      }

      @Override
      public void accept(int token) {}
    };
  }

  private static SettingResult analyse(
      int chunk,
      int maximumBatchSize,
      Workload workload,
      Round round,
      ContinuousBatchingMetrics before,
      ContinuousBatchingMetrics after) {
    long origin =
        java.util.stream.Stream.concat(round.decoders().stream(), round.arrivals().stream())
            .mapToLong(stream -> stream.submitted)
            .min()
            .orElseThrow();
    long end =
        java.util.stream.Stream.concat(round.decoders().stream(), round.arrivals().stream())
            .mapToLong(stream -> stream.completed)
            .max()
            .orElseThrow();

    // an arrival's prefill window: submitted until its first token (or until it ended without one)
    long[][] windows = new long[round.arrivals().size()][2];
    for (int arrival = 0; arrival < windows.length; arrival++) {
      RequestTrace stream = round.arrivals().get(arrival);
      windows[arrival][0] = stream.submitted;
      windows[arrival][1] =
          stream.tokenTimes.isEmpty() ? stream.completed : stream.tokenTimes.getFirst();
    }

    List<Double> all = new ArrayList<>();
    List<Double> contended = new ArrayList<>();
    List<Double> uncontended = new ArrayList<>();
    List<DecoderMeasurement> decoders = new ArrayList<>(round.decoders().size());
    for (int decoder = 0; decoder < round.decoders().size(); decoder++) {
      RequestTrace stream = round.decoders().get(decoder);
      List<Long> times = stream.tokenTimes;
      int contendedGaps = 0;
      int gatedGaps = 0;
      for (int index = 1; index < times.size(); index++) {
        long from = times.get(index - 1);
        long to = times.get(index);
        double gap = (to - from) / 1_000_000.0;
        if (round.spansHold(from, to)) {
          // spans the instrument's own hold while the arrivals were queued: not a scheduler gap
          gatedGaps++;
          continue;
        }
        all.add(gap);
        if (overlapsAny(from, to, windows)) {
          contended.add(gap);
          contendedGaps++;
        } else {
          uncontended.add(gap);
        }
      }
      decoders.add(
          new DecoderMeasurement(
              decoder,
              promptTokens(stream),
              times.size(),
              Math.max(0, times.size() - 1),
              contendedGaps,
              gatedGaps,
              stream.metrics == null
                  ? null
                  : stream.metrics.stopReason().map(Enum::name).orElse(null),
              stream.failure == null ? null : String.valueOf(stream.failure),
              micros(stream.submitted - origin),
              times.isEmpty() ? null : (times.getFirst() - stream.submitted) / 1_000_000.0,
              times.stream().map(time -> micros(time - origin)).toList()));
    }

    List<ArrivalMeasurement> arrivals = new ArrayList<>(round.arrivals().size());
    for (int arrival = 0; arrival < round.arrivals().size(); arrival++) {
      RequestTrace stream = round.arrivals().get(arrival);
      long windowStart = windows[arrival][0];
      long windowEnd = windows[arrival][1];
      List<Integer> decoderTokensInWindow = new ArrayList<>(round.decoders().size());
      for (RequestTrace decoder : round.decoders()) {
        decoderTokensInWindow.add(
            (int)
                decoder.tokenTimes.stream()
                    .filter(time -> time > windowStart && time <= windowEnd)
                    .count());
      }
      int prompt = promptTokens(stream);
      int reused = stream.metrics == null ? 0 : stream.metrics.promptCache().cacheReadInputTokens();
      arrivals.add(
          new ArrivalMeasurement(
              arrival,
              prompt,
              reused,
              (prompt - reused + chunk - 1) / chunk,
              stream.tokenTimes.size(),
              stream.failure == null ? null : String.valueOf(stream.failure),
              micros(stream.submitted - origin),
              stream.tokenTimes.isEmpty() ? null : micros(stream.tokenTimes.getFirst() - origin),
              stream.tokenTimes.isEmpty()
                  ? null
                  : (stream.tokenTimes.getFirst() - stream.submitted) / 1_000_000.0,
              decoderTokensInWindow,
              decoderTokensInWindow.stream().anyMatch(count -> count > 0)));
    }

    long lastArrivalFirstToken =
        Arrays.stream(windows).mapToLong(window -> window[1]).max().orElse(Long.MIN_VALUE);
    boolean outlived =
        round.decoders().stream()
            .allMatch(
                decoder ->
                    !decoder.tokenTimes.isEmpty()
                        && decoder.tokenTimes.getLast() >= lastArrivalFirstToken);
    long tokens =
        java.util.stream.Stream.concat(round.decoders().stream(), round.arrivals().stream())
            .mapToLong(stream -> stream.tokenTimes.size())
            .sum();
    double wallMillis = (end - origin) / 1_000_000.0;
    return new SettingResult(
        chunk,
        maximumBatchSize,
        workload.decoderPrompts().size(),
        workload.arrivalPrompts().size(),
        GapStatistics.of(all),
        GapStatistics.of(contended),
        GapStatistics.of(uncontended),
        tokens,
        wallMillis,
        tokens * 1_000.0 / Math.max(wallMillis, 1e-9),
        outlived,
        RuntimeBatchProfileCli.schedulerDelta(before, after),
        List.copyOf(decoders),
        List.copyOf(arrivals));
  }

  private static int promptTokens(RequestTrace stream) {
    return stream.metrics == null ? 0 : stream.metrics.usage().promptTokens();
  }

  private static boolean overlapsAny(long from, long to, long[][] windows) {
    for (long[] window : windows) {
      if (from < window[1] && to > window[0]) {
        return true;
      }
    }
    return false;
  }

  private static long micros(long nanos) {
    return nanos / 1_000;
  }

  static void write(Path output, Result result) throws IOException {
    Path parent = output.toAbsolutePath().getParent();
    if (parent != null) {
      Files.createDirectories(parent);
    }
    new ObjectMapper()
        .enable(SerializationFeature.INDENT_OUTPUT)
        .writeValue(output.toFile(), result);
  }

  private static void printSummary(Result result, Path output) {
    System.out.println("decode churn (SYNTHETIC prompts):");
    for (SettingResult setting : result.settings()) {
      System.out.printf(
          Locale.ROOT,
          "  chunk=%d gaps p50/p95/p99=%.2f/%.2f/%.2f ms contended p99=%.2f ms (n=%d) "
              + "uncontended p50=%.2f ms aggregate=%.2f tok/s%n",
          setting.chunkTokens(),
          setting.allGaps().p50Millis(),
          setting.allGaps().p95Millis(),
          setting.allGaps().p99Millis(),
          setting.contendedGaps().p99Millis(),
          setting.contendedGaps().count(),
          setting.uncontendedGaps().p50Millis(),
          setting.aggregateTokensPerSecond());
      for (ArrivalMeasurement arrival : setting.arrivals()) {
        System.out.printf(
            Locale.ROOT,
            "    arrival %d: prompt=%d ttft=%s ms decoder-tokens-during-prefill=%s%n",
            arrival.index(),
            arrival.promptTokens(),
            arrival.ttftMillis(),
            arrival.decoderTokensDuringPrefill());
      }
    }
    System.out.printf("report: %s%n", output.toAbsolutePath());
  }

  record Configuration(
      PureJavaModelSource model,
      int contextLength,
      boolean nativeKernel,
      int threads,
      int decoders,
      int decoderPromptTokens,
      int decodeTokens,
      int decodeTailTokens,
      List<Integer> arrivalLengths,
      int arrivalMaxTokens,
      int arrivalAfterTokens,
      int arrivalIntervalMillis,
      List<Integer> chunkTokens,
      int maximumBatchSize,
      boolean batchPrefillAcrossSessions,
      Duration batchFormationDelay,
      boolean suppressDecoderEndOfGeneration,
      int warmups,
      long seed,
      SyntheticWorkload.Vocabulary vocabulary,
      Path output) {

    Configuration {
      Objects.requireNonNull(model, "model");
      arrivalLengths = List.copyOf(arrivalLengths);
      chunkTokens = List.copyOf(chunkTokens);
      Objects.requireNonNull(vocabulary, "vocabulary");
      Objects.requireNonNull(batchFormationDelay, "batchFormationDelay");
      Objects.requireNonNull(output, "output");
      if (contextLength < 0
          || threads <= 0
          || decoders <= 0
          || decoderPromptTokens <= 0
          || decodeTokens <= 1
          || decodeTailTokens <= 0
          || arrivalLengths.isEmpty()
          || arrivalLengths.stream().anyMatch(length -> length <= 0)
          || arrivalMaxTokens <= 0
          || arrivalAfterTokens <= 0
          || arrivalAfterTokens >= decodeTokens
          || arrivalIntervalMillis < 0
          || chunkTokens.isEmpty()
          || chunkTokens.stream().anyMatch(chunk -> chunk <= 0)
          || maximumBatchSize < 0
          || batchFormationDelay.isNegative()
          || warmups < 0) {
        throw new IllegalArgumentException("decode churn options are out of range");
      }
    }
  }

  record ConfigurationRecord(
      int contextLengthOverride,
      boolean nativeKernel,
      int threads,
      int decoders,
      int decoderPromptTokens,
      int decodeTokensCap,
      int decodeTailTokens,
      List<Integer> arrivalLengths,
      int arrivalMaxTokens,
      int arrivalAfterTokens,
      int arrivalIntervalMillis,
      List<Integer> chunkTokens,
      int maximumBatchSizeOverride,
      boolean batchPrefillAcrossSessions,
      long batchFormationDelayMillis,
      String decoderEndOfGeneration,
      int warmups,
      long seed,
      String vocabulary) {

    static ConfigurationRecord of(Configuration configuration) {
      return new ConfigurationRecord(
          configuration.contextLength(),
          configuration.nativeKernel(),
          configuration.threads(),
          configuration.decoders(),
          configuration.decoderPromptTokens(),
          configuration.decodeTokens(),
          configuration.decodeTailTokens(),
          configuration.arrivalLengths(),
          configuration.arrivalMaxTokens(),
          configuration.arrivalAfterTokens(),
          configuration.arrivalIntervalMillis(),
          configuration.chunkTokens(),
          configuration.maximumBatchSize(),
          configuration.batchPrefillAcrossSessions(),
          configuration.batchFormationDelay().toMillis(),
          configuration.suppressDecoderEndOfGeneration() ? "suppress" : "allow",
          configuration.warmups(),
          configuration.seed(),
          configuration.vocabulary().name());
    }
  }

  /** Nearest-rank percentiles of a set of inter-token gaps; zeros when the set is empty. */
  record GapStatistics(
      int count, double p50Millis, double p95Millis, double p99Millis, double maxMillis) {
    static GapStatistics of(List<Double> gaps) {
      if (gaps.isEmpty()) {
        return new GapStatistics(0, 0, 0, 0, 0);
      }
      return new GapStatistics(
          gaps.size(),
          BenchmarkStatistics.percentile(gaps, 0.50),
          BenchmarkStatistics.percentile(gaps, 0.95),
          BenchmarkStatistics.percentile(gaps, 0.99),
          BenchmarkStatistics.percentile(gaps, 1.0));
    }
  }

  /**
   * One decoding session.
   *
   * @param gatedGaps gaps that span the instrument's hold while arrivals were queued; excluded from
   *     every gap statistic (one per decoder when the hold happened)
   * @param stopReason {@code CANCELLED} when it stopped after the arrivals, {@code MAX_TOKENS} when
   *     it hit the hard cap first
   * @param tokenTimesMicros every token's arrival, in microseconds from the round's first submit
   */
  record DecoderMeasurement(
      int index,
      int promptTokens,
      int completionTokens,
      int gaps,
      int contendedGaps,
      int gatedGaps,
      String stopReason,
      String error,
      long submittedMicros,
      Double ttftMillis,
      List<Long> tokenTimesMicros) {}

  /**
   * One arriving long prompt.
   *
   * @param expectedPrefillChunks prompt tokens evaluated, over the chunk size, rounded up
   * @param decoderTokensDuringPrefill per decoder, tokens emitted after this arrival was submitted
   *     and no later than its first token
   * @param concurrentWithDecode whether any decoder emitted a token in that window
   */
  record ArrivalMeasurement(
      int index,
      int promptTokens,
      int tokensReused,
      int expectedPrefillChunks,
      int completionTokens,
      String error,
      long submittedMicros,
      Long firstTokenMicros,
      Double ttftMillis,
      List<Integer> decoderTokensDuringPrefill,
      boolean concurrentWithDecode) {}

  record SettingResult(
      int chunkTokens,
      int maximumBatchSize,
      int decoderCount,
      int arrivalCount,
      GapStatistics allGaps,
      GapStatistics contendedGaps,
      GapStatistics uncontendedGaps,
      long totalTokens,
      double roundWallMillis,
      double aggregateTokensPerSecond,
      boolean decodersOutlivedArrivals,
      RuntimeBatchProfileCli.SchedulerMeasurement scheduler,
      List<DecoderMeasurement> decoders,
      List<ArrivalMeasurement> arrivals) {}

  record Result(
      int schemaVersion,
      String kind,
      String timestamp,
      SourceRevision sourceRevision,
      boolean synthetic,
      String backend,
      String model,
      String artifactSha256,
      long artifactSizeBytes,
      int contextCapacity,
      ConfigurationRecord configuration,
      List<SettingResult> settings,
      BenchmarkEnvironment environment) {}
}
