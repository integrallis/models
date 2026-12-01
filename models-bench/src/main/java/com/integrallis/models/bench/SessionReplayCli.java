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
import com.integrallis.models.api.BackendDiagnostics;
import com.integrallis.models.api.BatchInferenceBackend;
import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.TokenStream;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.runtime.ContinuousBatchingMetrics;
import com.integrallis.models.runtime.ContinuousBatchingOptions;
import com.integrallis.models.runtime.GenerationMetrics;
import com.integrallis.models.runtime.InferencePipeline;
import com.integrallis.models.runtime.PromptPrefixCacheMetrics;
import com.integrallis.models.runtime.PromptPrefixCacheOptions;
import com.integrallis.models.runtime.TextGenerationSession;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Plays agent sessions turn by turn and reports replay beside cold prefill (#475).
 *
 * <p>The {@code replay} arm keeps one session per conversation, so each turn reuses whatever KV
 * prefix the runtime can keep from the turn before: the session's own rewind ({@code --reuse
 * session}) or the pipeline's prompt-prefix cache ({@code --reuse prefix-cache}, #474). The {@code
 * cold} arm plays the same prompts with the context cleared before every turn. Both arms run in the
 * same process on the same loaded model and, by default, alternate which goes first turn by turn,
 * so the report always carries them side by side, with each turn's output hash compared.
 *
 * <p>{@code --concurrency N} plays N conversations at once through the continuous-batching
 * scheduler; arms then run as whole passes, alternating order across repetitions.
 *
 * <p>This is an instrument. It makes no performance claim; a timing taken with it means what the
 * host it ran on means, and the report carries the source revision, environment and model digest so
 * a reader can tell which.
 */
final class SessionReplayCli {

  static final int SCHEMA_VERSION = 1;

  private static final Set<String> OPTIONS =
      Set.of(
          "model",
          "session",
          "context",
          "native",
          "threads",
          "arms",
          "reuse",
          "prefix-cache-bytes",
          "concurrency",
          "continuous-batching",
          "chunk-tokens",
          "batch-prefill-across-sessions",
          "batch-delay-ms",
          "repetitions",
          "order",
          "warmup-turns",
          "max-tokens",
          "output");

  private SessionReplayCli() {}

  enum Arm {
    REPLAY,
    COLD;

    String externalName() {
      return name().toLowerCase(Locale.ROOT);
    }

    static Arm parse(String value) {
      return switch (value.trim().toLowerCase(Locale.ROOT)) {
        case "replay" -> REPLAY;
        case "cold" -> COLD;
        default -> throw new IllegalArgumentException("--arms takes replay and/or cold: " + value);
      };
    }
  }

  enum Reuse {
    SESSION,
    PREFIX_CACHE;

    String externalName() {
      return name().toLowerCase(Locale.ROOT).replace('_', '-');
    }

    static Reuse parse(String value) {
      return switch (value.trim().toLowerCase(Locale.ROOT)) {
        case "session" -> SESSION;
        case "prefix-cache" -> PREFIX_CACHE;
        default ->
            throw new IllegalArgumentException("--reuse must be session or prefix-cache: " + value);
      };
    }
  }

  enum Order {
    ALTERNATE,
    REPLAY_FIRST,
    COLD_FIRST;

    String externalName() {
      return name().toLowerCase(Locale.ROOT).replace('_', '-');
    }

    static Order parse(String value) {
      return switch (value.trim().toLowerCase(Locale.ROOT)) {
        case "alternate" -> ALTERNATE;
        case "replay-first" -> REPLAY_FIRST;
        case "cold-first" -> COLD_FIRST;
        default ->
            throw new IllegalArgumentException(
                "--order must be alternate, replay-first or cold-first: " + value);
      };
    }

    /** The arms in the order they run for this slot (a turn, or a repetition when concurrent). */
    List<Arm> arms(List<Arm> enabled, int slot) {
      boolean replayFirst =
          switch (this) {
            case REPLAY_FIRST -> true;
            case COLD_FIRST -> false;
            case ALTERNATE -> slot % 2 == 0;
          };
      List<Arm> ordered =
          replayFirst ? List.of(Arm.REPLAY, Arm.COLD) : List.of(Arm.COLD, Arm.REPLAY);
      return ordered.stream().filter(enabled::contains).toList();
    }
  }

  static void run(String[] args) throws Exception {
    RunProvenance.Run provenance = RunProvenance.begin("replay-session", args);
    Configuration configuration = parse(provenance.arguments());
    String previousContext = System.getProperty(PureJavaBackend.MAX_CONTEXT_LENGTH_PROPERTY);
    if (configuration.contextLength() > 0) {
      System.setProperty(
          PureJavaBackend.MAX_CONTEXT_LENGTH_PROPERTY,
          Integer.toString(configuration.contextLength()));
    }
    try {
      List<LoadedSession> sessions = load(configuration.sessions());
      PureJavaBackend backend =
          configuration.nativeKernel()
              ? configuration.model().loadNative(configuration.threads())
              : configuration.model().load();
      Result result = profile(backend, configuration, sessions);
      write(configuration.output(), result);
      provenance.record(configuration.output(), List.of(configuration.model().artifact()));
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
    String sessionList = values.get("session");
    if (sessionList == null || sessionList.isBlank()) {
      throw new IllegalArgumentException("--session is required (one file or a comma list)");
    }
    List<Path> sessions =
        Arrays.stream(sessionList.split(",")).map(String::trim).map(Path::of).toList();
    List<Arm> arms =
        Arrays.stream(values.getOrDefault("arms", "replay,cold").split(","))
            .map(Arm::parse)
            .distinct()
            .toList();
    int concurrency = BenchmarkCliArguments.integer(values, "concurrency", 1);
    return new Configuration(
        PureJavaModelSource.resolve(values.get("model")),
        sessions,
        BenchmarkCliArguments.integer(values, "context", 0),
        booleanValue(values, "native", false),
        BenchmarkCliArguments.integer(values, "threads", 8),
        arms,
        Reuse.parse(values.getOrDefault("reuse", "session")),
        Long.parseLong(values.getOrDefault("prefix-cache-bytes", Long.toString(1L << 32))),
        concurrency,
        booleanValue(values, "continuous-batching", concurrency > 1),
        BenchmarkCliArguments.integer(values, "chunk-tokens", 128),
        booleanValue(values, "batch-prefill-across-sessions", false),
        Duration.ofMillis(BenchmarkCliArguments.integer(values, "batch-delay-ms", 1)),
        BenchmarkCliArguments.integer(values, "repetitions", 1),
        Order.parse(values.getOrDefault("order", "alternate")),
        BenchmarkCliArguments.integer(values, "warmup-turns", 1),
        BenchmarkCliArguments.integer(values, "max-tokens", 0),
        Path.of(values.getOrDefault("output", "build/reports/inference/session-replay.json")));
  }

  static List<LoadedSession> load(List<Path> paths) throws IOException {
    List<LoadedSession> sessions = new ArrayList<>(paths.size());
    for (Path path : paths) {
      sessions.add(new LoadedSession(path, Hashing.sha256(path), SessionRecording.read(path)));
    }
    return List.copyOf(sessions);
  }

  /**
   * Plays every session through a pipeline that owns {@code backend}, closing it when done.
   *
   * @param backend a loaded backend with independent sessions; closed by this call
   */
  static Result profile(
      BatchInferenceBackend backend, Configuration configuration, List<LoadedSession> sessions)
      throws Exception {
    Objects.requireNonNull(backend, "backend");
    Objects.requireNonNull(configuration, "configuration");
    if (sessions.isEmpty()) {
      throw new IllegalArgumentException("at least one session is required");
    }
    for (LoadedSession session : sessions) {
      for (int turn = 0; turn < session.recording().turns().size(); turn++) {
        session.recording().turns().get(turn).completionBudget(configuration.maxTokens(), turn);
      }
    }
    try (InferencePipeline pipeline = pipeline(backend, configuration)) {
      int contextCapacity = backend.contextCapacity();
      warmUp(pipeline, configuration, sessions);
      ContinuousBatchingMetrics schedulerBefore = pipeline.continuousBatchingMetrics().orElse(null);
      List<TurnMeasurement> turns =
          configuration.concurrency() == 1 && !configuration.continuousBatching()
              ? playSequentially(pipeline, configuration, sessions)
              : playConcurrently(pipeline, configuration, sessions);
      ContinuousBatchingMetrics schedulerAfter = pipeline.continuousBatchingMetrics().orElse(null);
      List<TurnComparison> comparison = compare(turns);
      Boolean identical =
          configuration.arms().size() < 2
              ? null
              : comparison.stream().allMatch(TurnComparison::outputsIdentical);
      BackendDiagnostics diagnostics = pipeline.diagnostics();
      return new Result(
          SCHEMA_VERSION,
          "session-replay",
          Instant.now().toString(),
          SourceRevision.capture(),
          sessions.stream().anyMatch(session -> session.recording().synthetic()),
          sessions.stream().map(SessionSource::of).toList(),
          backend.name(),
          configuration.model().identity(),
          Hashing.sha256(configuration.model().artifact()),
          Files.size(configuration.model().artifact()),
          contextCapacity,
          ConfigurationRecord.of(configuration),
          turns,
          totals(turns),
          comparison,
          identical,
          pipeline.promptPrefixCacheMetrics().orElse(null),
          schedulerAfter == null
              ? null
              : RuntimeBatchProfileCli.schedulerDelta(schedulerBefore, schedulerAfter),
          BenchmarkEnvironment.capture(),
          diagnostics);
    }
  }

  private static InferencePipeline pipeline(
      BatchInferenceBackend backend, Configuration configuration) {
    if (configuration.continuousBatching()) {
      return new InferencePipeline(
          backend,
          ContinuousBatchingOptions.builder()
              .maximumBatchSize(configuration.concurrency())
              .maximumPrefillChunkTokens(configuration.chunkTokens())
              .batchPrefillAcrossSessions(configuration.batchPrefillAcrossSessions())
              .batchFormationDelay(configuration.batchFormationDelay())
              .build());
    }
    if (configuration.reuse() == Reuse.PREFIX_CACHE) {
      return new InferencePipeline(
          backend, PromptPrefixCacheOptions.withMaximumBytes(configuration.prefixCacheBytes()));
    }
    return new InferencePipeline(backend);
  }

  /**
   * Plays the first {@code warmup-turns} turns of every session cold, at the measured concurrency,
   * and discards them. Warm-up never goes through the prefix cache: it would leave entries the
   * measured turns then hit.
   */
  private static void warmUp(
      InferencePipeline pipeline, Configuration configuration, List<LoadedSession> sessions)
      throws InterruptedException, ExecutionException {
    if (configuration.warmupTurns() == 0) {
      return;
    }
    if (configuration.concurrency() == 1 && !configuration.continuousBatching()) {
      for (LoadedSession session : sessions) {
        try (TextGenerationSession cold = pipeline.openGenerationSession()) {
          Player player = new SessionPlayer(cold, true);
          for (int turn = 0; turn < warmupTurns(configuration, session); turn++) {
            play(player, configuration, session, -1, 0, turn, Arm.COLD);
          }
        }
      }
      return;
    }
    runConcurrently(
        configuration.concurrency(),
        thread -> {
          LoadedSession session = sessions.get(thread % sessions.size());
          List<TurnMeasurement> discarded = new ArrayList<>();
          try (TextGenerationSession cold = pipeline.openGenerationSession()) {
            Player player = new SessionPlayer(cold, true);
            for (int turn = 0; turn < warmupTurns(configuration, session); turn++) {
              discarded.add(play(player, configuration, session, -1, thread, turn, Arm.COLD));
            }
          }
          return discarded;
        });
  }

  private static int warmupTurns(Configuration configuration, LoadedSession session) {
    return Math.min(configuration.warmupTurns(), session.recording().turns().size());
  }

  private static List<TurnMeasurement> playSequentially(
      InferencePipeline pipeline, Configuration configuration, List<LoadedSession> sessions) {
    List<TurnMeasurement> measurements = new ArrayList<>();
    for (int repetition = 0; repetition < configuration.repetitions(); repetition++) {
      for (int index = 0; index < sessions.size(); index++) {
        LoadedSession session = sessions.get(index);
        // the prefix-cache arm generates on the pipeline's own forks, so it holds no session
        boolean replayOnSession = configuration.reuse() == Reuse.SESSION;
        try (TextGenerationSession replaySession =
                replayOnSession ? pipeline.openGenerationSession() : null;
            TextGenerationSession coldSession = pipeline.openGenerationSession()) {
          Player replay =
              replayOnSession
                  ? new SessionPlayer(replaySession, false)
                  : new PrefixCachePlayer(pipeline);
          Player cold = new SessionPlayer(coldSession, true);
          for (int turn = 0; turn < session.recording().turns().size(); turn++) {
            for (Arm arm : configuration.order().arms(configuration.arms(), turn + repetition)) {
              measurements.add(
                  play(
                      arm == Arm.REPLAY ? replay : cold,
                      configuration,
                      session,
                      repetition,
                      index,
                      turn,
                      arm));
            }
          }
        }
      }
    }
    return List.copyOf(measurements);
  }

  private static List<TurnMeasurement> playConcurrently(
      InferencePipeline pipeline, Configuration configuration, List<LoadedSession> sessions)
      throws InterruptedException, ExecutionException {
    List<TurnMeasurement> measurements = new ArrayList<>();
    for (int repetition = 0; repetition < configuration.repetitions(); repetition++) {
      for (Arm arm : configuration.order().arms(configuration.arms(), repetition)) {
        int pass = repetition;
        measurements.addAll(
            runConcurrently(
                configuration.concurrency(),
                thread -> {
                  LoadedSession session = sessions.get(thread % sessions.size());
                  List<TurnMeasurement> played = new ArrayList<>();
                  try (TextGenerationSession conversation = pipeline.openGenerationSession()) {
                    Player player = new SessionPlayer(conversation, arm == Arm.COLD);
                    for (int turn = 0; turn < session.recording().turns().size(); turn++) {
                      played.add(play(player, configuration, session, pass, thread, turn, arm));
                    }
                  }
                  return played;
                }));
      }
    }
    return List.copyOf(measurements);
  }

  @FunctionalInterface
  private interface ConversationTask {
    List<TurnMeasurement> run(int thread) throws Exception;
  }

  private static List<TurnMeasurement> runConcurrently(int threads, ConversationTask task)
      throws InterruptedException, ExecutionException {
    CountDownLatch ready = new CountDownLatch(threads);
    CountDownLatch start = new CountDownLatch(1);
    List<Future<List<TurnMeasurement>>> futures = new ArrayList<>(threads);
    try (var callers = Executors.newFixedThreadPool(threads)) {
      for (int thread = 0; thread < threads; thread++) {
        int index = thread;
        futures.add(
            callers.submit(
                () -> {
                  ready.countDown();
                  start.await();
                  return task.run(index);
                }));
      }
      ready.await();
      start.countDown();
      List<TurnMeasurement> measurements = new ArrayList<>();
      for (Future<List<TurnMeasurement>> future : futures) {
        measurements.addAll(future.get());
      }
      return measurements;
    }
  }

  /** One way of putting a turn to the model and reading back what it reused. */
  private interface Player {
    /** Clears whatever this player must clear before a turn; not timed. */
    void beforeTurn();

    void generate(ModelPrompt prompt, SamplingOptions options, TokenStream stream);

    GenerationMetrics metrics();

    /** Prompt tokens served from retained KV state for the turn just played. */
    int tokensReused(GenerationMetrics metrics);
  }

  /** A session's own rewind reuse, or none when it is cleared before every turn. */
  private static final class SessionPlayer implements Player {
    private final TextGenerationSession session;
    private final boolean cold;

    private SessionPlayer(TextGenerationSession session, boolean cold) {
      this.session = session;
      this.cold = cold;
    }

    @Override
    public void beforeTurn() {
      if (cold) {
        session.resetContext();
      }
    }

    @Override
    public void generate(ModelPrompt prompt, SamplingOptions options, TokenStream stream) {
      session.generate(prompt, options, stream);
    }

    @Override
    public GenerationMetrics metrics() {
      return session.lastGenerationMetrics();
    }

    @Override
    public int tokensReused(GenerationMetrics metrics) {
      return metrics.promptCache().cacheReadInputTokens();
    }
  }

  /**
   * The pipeline's prompt-prefix cache. The fork it generates on reports its whole prepared prefix
   * as read, so what the cache actually served is read from the cache's own counters instead.
   */
  private static final class PrefixCachePlayer implements Player {
    private final InferencePipeline pipeline;
    private PromptPrefixCacheMetrics before;

    private PrefixCachePlayer(InferencePipeline pipeline) {
      this.pipeline = pipeline;
    }

    @Override
    public void beforeTurn() {
      before = pipeline.promptPrefixCacheMetrics().orElseThrow();
    }

    @Override
    public void generate(ModelPrompt prompt, SamplingOptions options, TokenStream stream) {
      pipeline.generate(prompt, options, stream);
    }

    @Override
    public GenerationMetrics metrics() {
      return pipeline.lastGenerationMetrics();
    }

    @Override
    public int tokensReused(GenerationMetrics metrics) {
      PromptPrefixCacheMetrics after = pipeline.promptPrefixCacheMetrics().orElseThrow();
      return Math.toIntExact(after.reusedTokens() - before.reusedTokens());
    }
  }

  private static TurnMeasurement play(
      Player player,
      Configuration configuration,
      LoadedSession session,
      int repetition,
      int sessionIndex,
      int turnIndex,
      Arm arm) {
    SessionRecording.Turn turn = session.recording().turns().get(turnIndex);
    int budget = turn.completionBudget(configuration.maxTokens(), turnIndex);
    SamplingOptions options = SamplingOptions.builder().temperature(0).maxTokens(budget).build();
    ModelPrompt prompt = turn.modelPrompt();
    TokenTimes stream = new TokenTimes();
    player.beforeTurn();
    long started = System.nanoTime();
    RuntimeException thrown = null;
    try {
      player.generate(prompt, options, stream);
    } catch (RuntimeException failure) {
      thrown = failure;
    }
    long completed = System.nanoTime();
    GenerationMetrics metrics = player.metrics();
    Throwable failure = thrown != null ? thrown : stream.failure;
    boolean successful = failure == null && metrics.successful();
    int promptTokens = metrics.usage().promptTokens();
    int reused = successful ? player.tokensReused(metrics) : 0;
    String output = stream.output.toString();
    return new TurnMeasurement(
        arm.externalName(),
        repetition,
        sessionIndex,
        turnIndex,
        successful,
        failure == null ? null : String.valueOf(failure),
        promptTokens,
        turn.recordedPromptTokens(),
        reused,
        promptTokens - reused,
        stream.tokens,
        budget,
        stream.tokens == 0 ? 0 : millis(stream.firstToken - started),
        stream.tokens < 2 ? 0 : millis(stream.lastToken - stream.firstToken),
        stream.tokens < 2
            ? 0
            : (stream.tokens - 1)
                * 1_000_000_000.0
                / Math.max(1, stream.lastToken - stream.firstToken),
        millis(completed - started),
        metrics.prefill().toNanos() / 1_000_000.0,
        metrics.decode().toNanos() / 1_000_000.0,
        metrics.stopReason().map(Enum::name).orElse(null),
        Hashing.sha256(output));
  }

  /** Token arrival times as the caller sees them: one callback per generated token. */
  static final class TokenTimes implements TokenStream {
    final StringBuilder output = new StringBuilder();
    int tokens;
    long firstToken;
    long lastToken;
    Throwable failure;

    @Override
    public void onToken(String token) {
      long now = System.nanoTime();
      if (tokens == 0) {
        firstToken = now;
      }
      lastToken = now;
      tokens++;
      output.append(token);
    }

    @Override
    public void onComplete() {}

    @Override
    public void onError(Throwable error) {
      if (failure == null) {
        failure = error;
      }
    }
  }

  private static double millis(long nanos) {
    return nanos / 1_000_000.0;
  }

  static List<TurnComparison> compare(List<TurnMeasurement> turns) {
    Map<String, TurnMeasurement> cold = new HashMap<>();
    for (TurnMeasurement turn : turns) {
      if (turn.arm().equals(Arm.COLD.externalName())) {
        cold.put(turn.repetition() + ":" + turn.session() + ":" + turn.turn(), turn);
      }
    }
    List<TurnComparison> comparison = new ArrayList<>();
    for (TurnMeasurement replay : turns) {
      if (!replay.arm().equals(Arm.REPLAY.externalName())) {
        continue;
      }
      TurnMeasurement reference =
          cold.get(replay.repetition() + ":" + replay.session() + ":" + replay.turn());
      if (reference == null) {
        continue;
      }
      comparison.add(
          new TurnComparison(
              replay.repetition(),
              replay.session(),
              replay.turn(),
              replay.promptTokens(),
              replay.tokensReused(),
              replay.successful()
                  && reference.successful()
                  && replay.outputSha256().equals(reference.outputSha256()),
              replay.ttftMillis(),
              reference.ttftMillis()));
    }
    return List.copyOf(comparison);
  }

  static List<SessionTotals> totals(List<TurnMeasurement> turns) {
    Map<String, List<TurnMeasurement>> grouped = new java.util.LinkedHashMap<>();
    for (TurnMeasurement turn : turns) {
      grouped
          .computeIfAbsent(
              turn.arm() + ":" + turn.repetition() + ":" + turn.session(), key -> new ArrayList<>())
          .add(turn);
    }
    List<SessionTotals> totals = new ArrayList<>(grouped.size());
    for (List<TurnMeasurement> group : grouped.values()) {
      TurnMeasurement first = group.getFirst();
      totals.add(
          new SessionTotals(
              first.arm(),
              first.repetition(),
              first.session(),
              group.size(),
              (int) group.stream().filter(TurnMeasurement::successful).count(),
              group.stream().mapToLong(TurnMeasurement::promptTokens).sum(),
              group.stream().mapToLong(TurnMeasurement::tokensReused).sum(),
              group.stream().mapToLong(TurnMeasurement::tokensPrefilled).sum(),
              group.stream().mapToLong(TurnMeasurement::completionTokens).sum(),
              group.stream().mapToDouble(TurnMeasurement::ttftMillis).sum(),
              group.stream().mapToDouble(TurnMeasurement::decodeMillis).sum(),
              group.stream().mapToDouble(TurnMeasurement::wallMillis).sum(),
              group.stream().mapToDouble(TurnMeasurement::runtimePrefillMillis).sum()));
    }
    return List.copyOf(totals);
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
    System.out.printf(
        Locale.ROOT,
        "session replay%s: reuse=%s concurrency=%d turns=%d outputs-identical-to-cold=%s%n",
        result.synthetic() ? " (SYNTHETIC workload)" : "",
        result.configuration().reuse(),
        result.configuration().concurrency(),
        result.turns().size(),
        result.outputsIdenticalToCold());
    for (SessionTotals total : result.totals()) {
      System.out.printf(
          Locale.ROOT,
          "  %-6s rep=%d session=%d prompt=%d reused=%d prefilled=%d ttft-total=%.1f ms "
              + "decode-total=%.1f ms wall=%.1f ms%n",
          total.arm(),
          total.repetition(),
          total.session(),
          total.promptTokens(),
          total.tokensReused(),
          total.tokensPrefilled(),
          total.ttftMillis(),
          total.decodeMillis(),
          total.wallMillis());
    }
    System.out.printf("report: %s%n", output.toAbsolutePath());
  }

  static boolean booleanValue(Map<String, String> values, String name, boolean defaultValue) {
    String value = values.get(name);
    if (value == null) {
      return defaultValue;
    }
    if ("true".equalsIgnoreCase(value)) {
      return true;
    }
    if ("false".equalsIgnoreCase(value)) {
      return false;
    }
    throw new IllegalArgumentException("--" + name + " must be true or false: " + value);
  }

  /** A session file as loaded: where it came from and its bytes' digest. */
  record LoadedSession(Path path, String sha256, SessionRecording recording) {}

  record Configuration(
      PureJavaModelSource model,
      List<Path> sessions,
      int contextLength,
      boolean nativeKernel,
      int threads,
      List<Arm> arms,
      Reuse reuse,
      long prefixCacheBytes,
      int concurrency,
      boolean continuousBatching,
      int chunkTokens,
      boolean batchPrefillAcrossSessions,
      Duration batchFormationDelay,
      int repetitions,
      Order order,
      int warmupTurns,
      int maxTokens,
      Path output) {

    Configuration {
      Objects.requireNonNull(model, "model");
      sessions = List.copyOf(sessions);
      arms = List.copyOf(arms);
      Objects.requireNonNull(reuse, "reuse");
      Objects.requireNonNull(order, "order");
      Objects.requireNonNull(batchFormationDelay, "batchFormationDelay");
      Objects.requireNonNull(output, "output");
      if (sessions.isEmpty() || arms.isEmpty()) {
        throw new IllegalArgumentException("--session and --arms must not be empty");
      }
      if (contextLength < 0
          || threads <= 0
          || prefixCacheBytes <= 0
          || concurrency <= 0
          || chunkTokens <= 0
          || batchFormationDelay.isNegative()
          || repetitions <= 0
          || warmupTurns < 0
          || maxTokens < 0) {
        throw new IllegalArgumentException("session replay options are out of range");
      }
      if (concurrency > 1 && !continuousBatching) {
        throw new IllegalArgumentException(
            "--concurrency above 1 plays through the continuous-batching scheduler; "
                + "--continuous-batching false cannot be combined with it");
      }
      if (reuse == Reuse.PREFIX_CACHE && continuousBatching) {
        throw new IllegalArgumentException(
            "--reuse prefix-cache is not combined with continuous batching by the runtime");
      }
      if (reuse == Reuse.PREFIX_CACHE && repetitions > 1) {
        throw new IllegalArgumentException(
            "--reuse prefix-cache plays one repetition per process: the cache outlives the "
                + "conversation, so a second repetition would start warm");
      }
      if (batchPrefillAcrossSessions && !continuousBatching) {
        throw new IllegalArgumentException(
            "--batch-prefill-across-sessions requires continuous batching");
      }
    }
  }

  /** The configuration as written into the report. */
  record ConfigurationRecord(
      List<String> sessions,
      int contextLengthOverride,
      boolean nativeKernel,
      int threads,
      List<String> arms,
      String reuse,
      Long prefixCacheBytes,
      int concurrency,
      boolean continuousBatching,
      Integer maximumPrefillChunkTokens,
      Boolean batchPrefillAcrossSessions,
      Long batchFormationDelayMillis,
      int repetitions,
      String order,
      int warmupTurns,
      int maxTokensOverride) {

    static ConfigurationRecord of(Configuration configuration) {
      boolean batching = configuration.continuousBatching();
      return new ConfigurationRecord(
          configuration.sessions().stream().map(Path::toString).toList(),
          configuration.contextLength(),
          configuration.nativeKernel(),
          configuration.threads(),
          configuration.arms().stream().map(Arm::externalName).toList(),
          configuration.reuse().externalName(),
          configuration.reuse() == Reuse.PREFIX_CACHE ? configuration.prefixCacheBytes() : null,
          configuration.concurrency(),
          batching,
          batching ? configuration.chunkTokens() : null,
          batching ? configuration.batchPrefillAcrossSessions() : null,
          batching ? configuration.batchFormationDelay().toMillis() : null,
          configuration.repetitions(),
          configuration.order().externalName(),
          configuration.warmupTurns(),
          configuration.maxTokens());
    }
  }

  /** Identity and provenance of one session file. */
  record SessionSource(
      String path,
      String sha256,
      String kind,
      String client,
      String clientVersion,
      String task,
      String model,
      Map<String, Object> generator,
      int turns) {

    static SessionSource of(LoadedSession session) {
      SessionRecording.Provenance provenance = session.recording().provenance();
      return new SessionSource(
          session.path().toString(),
          session.sha256(),
          provenance.kind(),
          provenance.client(),
          provenance.clientVersion(),
          provenance.task(),
          provenance.model(),
          provenance.generator(),
          session.recording().turns().size());
    }
  }

  /**
   * One played turn.
   *
   * @param arm replay or cold
   * @param repetition repetition index; -1 never appears in a report (warm-up is discarded)
   * @param session session index (the file index, or the conversation thread when concurrent)
   * @param turn turn index within the session
   * @param successful whether generation completed without failure
   * @param error the failure, when there was one
   * @param promptTokens prompt tokens as this model tokenized the turn
   * @param recordedPromptTokens prompt tokens the session file recorded, when it did
   * @param tokensReused prompt tokens served from retained KV state
   * @param tokensPrefilled prompt tokens evaluated for this turn
   * @param completionTokens tokens generated
   * @param maxTokens the completion budget the turn was played with
   * @param ttftMillis call to first token, as the caller saw it
   * @param decodeMillis first token to last token, as the caller saw it
   * @param decodeTokensPerSecond (completion tokens - 1) over decodeMillis
   * @param wallMillis call to return
   * @param runtimePrefillMillis the runtime's own prefill phase metric (excludes prefix-cache
   *     preparation, which happens before the fork it reports on)
   * @param runtimeDecodeMillis the runtime's own decode phase metric
   * @param stopReason why generation stopped
   * @param outputSha256 SHA-256 of the generated text
   */
  record TurnMeasurement(
      String arm,
      int repetition,
      int session,
      int turn,
      boolean successful,
      String error,
      int promptTokens,
      Integer recordedPromptTokens,
      int tokensReused,
      int tokensPrefilled,
      int completionTokens,
      int maxTokens,
      double ttftMillis,
      double decodeMillis,
      double decodeTokensPerSecond,
      double wallMillis,
      double runtimePrefillMillis,
      double runtimeDecodeMillis,
      String stopReason,
      String outputSha256) {}

  /** Per arm, repetition and session: the session's totals. */
  record SessionTotals(
      String arm,
      int repetition,
      int session,
      int turns,
      int successfulTurns,
      long promptTokens,
      long tokensReused,
      long tokensPrefilled,
      long completionTokens,
      double ttftMillis,
      double decodeMillis,
      double wallMillis,
      double runtimePrefillMillis) {}

  /** A replay turn beside the cold turn with the same prompt. */
  record TurnComparison(
      int repetition,
      int session,
      int turn,
      int promptTokens,
      int replayTokensReused,
      boolean outputsIdentical,
      double replayTtftMillis,
      double coldTtftMillis) {}

  record Result(
      int schemaVersion,
      String kind,
      String timestamp,
      SourceRevision sourceRevision,
      boolean synthetic,
      List<SessionSource> sessions,
      String backend,
      String model,
      String artifactSha256,
      long artifactSizeBytes,
      int contextCapacity,
      ConfigurationRecord configuration,
      List<TurnMeasurement> turns,
      List<SessionTotals> totals,
      List<TurnComparison> comparison,
      Boolean outputsIdenticalToCold,
      PromptPrefixCacheMetrics prefixCache,
      RuntimeBatchProfileCli.SchedulerMeasurement scheduler,
      BenchmarkEnvironment environment,
      BackendDiagnostics diagnostics) {}
}
