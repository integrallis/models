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
import com.fasterxml.jackson.datatype.jdk8.Jdk8Module;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.router.AdaptiveRoutingOptions;
import com.integrallis.models.router.ModelCandidate;
import com.integrallis.models.router.ModelRouter;
import com.integrallis.models.router.VirtualChatRouter;
import com.integrallis.models.runtime.GenerationMetrics;
import com.integrallis.models.runtime.InferencePipeline;
import com.integrallis.models.runtime.TextGenerationSession;
import com.integrallis.models.runtime.chat.ChatTemplate;
import com.integrallis.models.runtime.chat.VirtualChatModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * One fresh-process arm of the local KV-aware routing qualification (#398).
 *
 * <p>Replays an externally authored multi-turn trace ({@link KvRoutingWorkload}) through a {@link
 * VirtualChatModel} whose members are loaded model replicas, selected by the shipped {@link
 * VirtualChatRouter} over a {@link ModelRouter}. The arm is a routing policy plus three independent
 * control switches, and each switch is checked against what the run actually did:
 *
 * <ul>
 *   <li>{@code --policy static}: previous-prompt-length cache hints and no estimated-time ranking,
 *       the shipped default; {@code --policy kv-aware}: current-prompt observation and {@code
 *       prefillTimeWeight}.
 *   <li>{@code --cache-credit off}: the router receives no cache evidence. Checked: no decision
 *       scored a cache-affinity or prefill-time term and no member was observed.
 *   <li>{@code --prefix-reuse off}: every member session is reset before each turn is routed.
 *       Checked: no turn restored a token.
 *   <li>{@code --inactive-warming on}: unselected members prefill each turn in the background.
 *       Checked: inactive prefill work is non-zero when on and zero when off.
 * </ul>
 *
 * <p>A run whose checks fail exits 1 with its report written: a control that did not take effect
 * measured something other than what its name says. Per turn the report records time to first
 * token, inter-token and completion latency, the predicted and realized reuse, the routing and
 * observation overhead and the output digest; the summary adds percentiles, total prefill work
 * including inactive members, resident state bytes and errors. Provenance goes to {@code
 * report.meta.json}. It is an instrument and makes no performance claim; the protocol that reads it
 * is {@code benchmark-results/2026-11-30-kv-routing-qualification/README.md}.
 */
final class KvRoutingQualificationCli {
  static final int SCHEMA_VERSION = 1;
  static final String PROTOCOL = "kv-routing-local-v1";

  private static final ObjectMapper JSON =
      new ObjectMapper()
          .registerModule(new Jdk8Module())
          .enable(SerializationFeature.INDENT_OUTPUT);
  private static final Set<String> OPTIONS =
      Set.of(
          "workload",
          "workload-dir",
          "policy",
          "prefill-time-weight",
          "cache-credit",
          "prefix-reuse",
          "inactive-warming",
          "members",
          "template",
          "conversations",
          "max-tokens",
          "concurrency",
          "context",
          "native",
          "threads",
          "run-id",
          "output");

  private KvRoutingQualificationCli() {}

  /** The routing policy under test. */
  enum Policy {
    STATIC,
    KV_AWARE;

    static Policy parse(String value) {
      return switch (value == null ? "" : value.trim().toLowerCase(Locale.ROOT)) {
        case "static" -> STATIC;
        case "kv-aware" -> KV_AWARE;
        default -> throw new IllegalArgumentException("--policy must be static or kv-aware");
      };
    }
  }

  /** One replica: an id, its model file and the tasks it is eligible for. */
  record Member(String id, Path artifact, Set<String> capabilities) {
    Member {
      capabilities = Set.copyOf(capabilities);
    }
  }

  record Configuration(
      KvRoutingWorkload.Source workload,
      Path workloadDirectory,
      Policy policy,
      double prefillTimeWeight,
      boolean cacheCredit,
      boolean prefixReuse,
      boolean inactiveWarming,
      List<Member> members,
      ChatTemplate template,
      int conversations,
      int maxTokens,
      int concurrency,
      int contextLength,
      boolean nativeKernel,
      int threads,
      String runId,
      Path output) {
    Configuration {
      members = List.copyOf(members);
    }

    /** A stable name for the arm, from the policy and the switches. */
    String arm() {
      StringBuilder arm = new StringBuilder(policy == Policy.STATIC ? "static" : "kv-aware");
      if (!cacheCredit) {
        arm.append("+no-cache-credit");
      }
      if (!prefixReuse) {
        arm.append("+no-prefix-reuse");
      }
      if (inactiveWarming) {
        arm.append("+inactive-warming");
      }
      return arm.toString();
    }

    VirtualChatRouter.CacheEvidence evidence() {
      if (!cacheCredit) {
        return VirtualChatRouter.CacheEvidence.NONE;
      }
      return policy == Policy.STATIC
          ? VirtualChatRouter.CacheEvidence.PRIOR_PROMPT_LENGTH
          : VirtualChatRouter.CacheEvidence.OBSERVED_CURRENT_PROMPT;
    }

    AdaptiveRoutingOptions routingOptions() {
      return policy == Policy.STATIC
          ? AdaptiveRoutingOptions.defaults()
          : AdaptiveRoutingOptions.builder().prefillTimeWeight(prefillTimeWeight).build();
    }
  }

  /** One generated turn; timing fields are milliseconds, absent ones null. */
  record TurnRecord(
      String conversation,
      int turn,
      String taskType,
      int declaredTools,
      boolean toolsChanged,
      String member,
      String boundary,
      boolean cacheAffinityTerm,
      boolean prefillTimeTerm,
      String routeReason,
      Integer promptTokens,
      String predictedStatus,
      Integer predictedReusableTokens,
      String reuseOutcome,
      Integer reusedTokens,
      Integer computedTokens,
      int observedMembers,
      double observationMillis,
      double routingMillis,
      double renderingMillis,
      Double prefillMillis,
      Double timeToFirstTokenMillis,
      Double decodeMillis,
      Integer completionTokens,
      Double interTokenMillis,
      double completionMillis,
      boolean toolCallsEmitted,
      String outputSha256,
      String error) {}

  /** Per-conversation state captured before its sessions close. */
  record ConversationRecord(
      String id,
      int turns,
      int completedTurns,
      long residentStateBytes,
      long inactivePrefillRequests,
      long inactiveComputedTokens,
      long inactiveReusedTokens,
      double inactivePrefillMillis,
      long inactivePrefillFailures,
      String error) {}

  record Percentiles(int count, Double p50, Double p90, Double p99) {
    static Percentiles of(List<Double> values) {
      List<Double> sorted = values.stream().sorted().toList();
      if (sorted.isEmpty()) {
        return new Percentiles(0, null, null, null);
      }
      return new Percentiles(
          sorted.size(),
          nearestRank(sorted, 0.50),
          nearestRank(sorted, 0.90),
          nearestRank(sorted, 0.99));
    }

    private static double nearestRank(List<Double> sorted, double quantile) {
      int rank = (int) Math.ceil(quantile * sorted.size());
      return sorted.get(Math.max(0, Math.min(sorted.size() - 1, rank - 1)));
    }
  }

  record Summary(
      int conversations,
      int turns,
      int completedTurns,
      int errors,
      int contextLimitErrors,
      double wallMillis,
      double completedTurnsPerSecond,
      double completionTokensPerSecond,
      Percentiles timeToFirstToken,
      Percentiles timeToFirstTokenFirstTurns,
      Percentiles timeToFirstTokenLaterTurns,
      Percentiles interToken,
      Percentiles completion,
      Percentiles routing,
      double observationMillisTotal,
      long routedComputedTokens,
      long routedReusedTokens,
      long inactiveComputedTokens,
      long inactiveReusedTokens,
      long inactivePrefillRequests,
      long totalComputedTokens,
      long predictedReusableTokens,
      long realizedReusedTokensWherePredicted,
      Map<String, Integer> reuseOutcomes,
      int turnsWithCacheAffinityTerm,
      int turnsWithPrefillTimeTerm,
      int turnsWithReuse,
      long observedMembers,
      long maxResidentStateBytes,
      Map<String, Integer> turnsByMember) {}

  record ControlCheck(String name, String expected, String observed, boolean passed) {}

  record MemberEvidence(
      String id, String artifact, String sha256, long sizeBytes, Set<String> capabilities) {}

  record Report(
      int schemaVersion,
      String protocol,
      String createdAt,
      String runId,
      String arm,
      String policy,
      double prefillTimeWeight,
      boolean cacheCredit,
      boolean prefixReuse,
      boolean inactiveWarming,
      String workload,
      Map<String, String> workloadFiles,
      String template,
      int maxTokens,
      int concurrency,
      int contextLength,
      boolean nativeKernel,
      int threads,
      List<MemberEvidence> members,
      long loadMillis,
      Summary summary,
      List<ControlCheck> controlChecks,
      boolean valid,
      List<ConversationRecord> conversations,
      List<TurnRecord> turns) {}

  static int run(String[] args) throws Exception {
    RunProvenance.Arguments arguments = RunProvenance.arguments(args);
    Configuration configuration = parse(arguments.array());
    RunProvenance.Source source = RunProvenance.requireMeasurable(arguments.allowDirty());
    KvRoutingWorkload.Trace trace =
        KvRoutingWorkload.load(
            configuration.workload(),
            configuration.workloadDirectory(),
            configuration.conversations());
    Map<Path, RunProvenance.ModelDigest> digests = new LinkedHashMap<>();
    for (Member member : configuration.members()) {
      Path artifact = member.artifact().toAbsolutePath().normalize();
      if (!digests.containsKey(artifact)) {
        digests.put(artifact, RunProvenance.digest(artifact));
      }
    }
    List<MemberEvidence> evidence = new ArrayList<>();
    for (Member member : configuration.members()) {
      RunProvenance.ModelDigest digest =
          digests.get(member.artifact().toAbsolutePath().normalize());
      evidence.add(
          new MemberEvidence(
              member.id(),
              digest.path(),
              digest.sha256(),
              digest.sizeBytes(),
              member.capabilities()));
    }

    String previousContext = System.getProperty(PureJavaBackend.MAX_CONTEXT_LENGTH_PROPERTY);
    if (configuration.contextLength() > 0) {
      System.setProperty(
          PureJavaBackend.MAX_CONTEXT_LENGTH_PROPERTY,
          Integer.toString(configuration.contextLength()));
    }
    Report report;
    List<AutoCloseable> resources = new ArrayList<>();
    try {
      long loadStarted = System.nanoTime();
      Map<String, InferencePipeline> pipelines = new LinkedHashMap<>();
      for (Member member : configuration.members()) {
        // One backend per member, even for the same file: replicas own their state and compute.
        PureJavaModelSource model =
            new PureJavaModelSource(member.artifact().toString(), member.artifact());
        PureJavaBackend backend =
            configuration.nativeKernel() ? model.loadNative(configuration.threads()) : model.load();
        resources.add(backend);
        InferencePipeline pipeline = new InferencePipeline(backend);
        resources.add(pipeline);
        pipelines.put(member.id(), pipeline);
      }
      long loadMillis = (System.nanoTime() - loadStarted) / 1_000_000L;
      report = execute(configuration, trace, pipelines, evidence, loadMillis);
    } finally {
      Collections.reverse(resources);
      for (AutoCloseable resource : resources) {
        resource.close();
      }
      if (previousContext == null) {
        System.clearProperty(PureJavaBackend.MAX_CONTEXT_LENGTH_PROPERTY);
      } else {
        System.setProperty(PureJavaBackend.MAX_CONTEXT_LENGTH_PROPERTY, previousContext);
      }
    }
    Path reportPath = write(configuration.output(), report);
    Path meta =
        RunProvenance.write(
            reportPath,
            RunProvenance.meta(
                "kv-routing-qualification",
                Arrays.asList(args),
                arguments.allowDirty(),
                source,
                List.copyOf(digests.values())));
    printSummary(report, reportPath);
    System.out.println("meta: " + meta.toAbsolutePath());
    return report.valid() ? 0 : 1;
  }

  static Configuration parse(String[] args) {
    Map<String, String> values = BenchmarkCliArguments.parse(args, OPTIONS);
    KvRoutingWorkload.Source workload = KvRoutingWorkload.Source.parse(values.get("workload"));
    Path workloadDirectory = Path.of(required(values, "workload-dir"));
    Policy policy = Policy.parse(values.get("policy"));
    double weight = 0.0;
    if (policy == Policy.KV_AWARE) {
      weight = Double.parseDouble(values.getOrDefault("prefill-time-weight", "1.0"));
      if (!Double.isFinite(weight) || weight <= 0) {
        throw new IllegalArgumentException("--prefill-time-weight must be positive for kv-aware");
      }
    } else if (values.containsKey("prefill-time-weight")) {
      throw new IllegalArgumentException("--prefill-time-weight applies only to --policy kv-aware");
    }
    List<Member> members = members(required(values, "members"));
    String runId = required(values, "run-id");
    int conversations = BenchmarkCliArguments.integer(values, "conversations", Integer.MAX_VALUE);
    int maxTokens = BenchmarkCliArguments.integer(values, "max-tokens", 64);
    int concurrency = BenchmarkCliArguments.integer(values, "concurrency", 1);
    int context = BenchmarkCliArguments.integer(values, "context", 0);
    int threads = BenchmarkCliArguments.integer(values, "threads", 8);
    if (conversations < 1 || maxTokens < 1 || concurrency < 1 || context < 0 || threads < 1) {
      throw new IllegalArgumentException(
          "--conversations, --max-tokens, --concurrency and --threads must be positive");
    }
    return new Configuration(
        workload,
        workloadDirectory,
        policy,
        weight,
        onOff(values, "cache-credit", true),
        onOff(values, "prefix-reuse", true),
        onOff(values, "inactive-warming", false),
        members,
        ChatTemplate.parse(values.getOrDefault("template", ChatTemplate.CHATML_NO_THINK.id())),
        conversations,
        maxTokens,
        concurrency,
        context,
        Boolean.parseBoolean(values.getOrDefault("native", "false")),
        threads,
        runId,
        Path.of(values.getOrDefault("output", "build/reports/kv-routing/" + runId)));
  }

  /** Parses {@code id=path[@capability+capability],...}; capabilities default to chat and tools. */
  static List<Member> members(String value) {
    List<Member> members = new ArrayList<>();
    Set<String> ids = new LinkedHashSet<>();
    for (String entry : value.split(",")) {
      String trimmed = entry.trim();
      int equals = trimmed.indexOf('=');
      if (equals <= 0) {
        throw new IllegalArgumentException("--members entries are id=path[@caps]: " + trimmed);
      }
      String id = trimmed.substring(0, equals);
      String rest = trimmed.substring(equals + 1);
      Set<String> capabilities = Set.of("chat", "tool-use");
      int at = rest.lastIndexOf('@');
      if (at >= 0) {
        capabilities = new LinkedHashSet<>(Arrays.asList(rest.substring(at + 1).split("\\+")));
        rest = rest.substring(0, at);
      }
      if (!ids.add(id)) {
        throw new IllegalArgumentException("duplicate member id " + id);
      }
      Path artifact = Path.of(rest);
      if (!Files.isRegularFile(artifact)) {
        throw new IllegalArgumentException("member " + id + " model is not a file: " + artifact);
      }
      members.add(new Member(id, artifact, capabilities));
    }
    return members;
  }

  /** Runs the trace against already-loaded member pipelines and builds the report. */
  static Report execute(
      Configuration configuration,
      KvRoutingWorkload.Trace trace,
      Map<String, InferencePipeline> pipelines,
      List<MemberEvidence> members,
      long loadMillis)
      throws Exception {
    List<ModelCandidate> candidates = new ArrayList<>();
    for (Member member : configuration.members()) {
      // No quality is declared: replicas share one model, and inventing a score would be a claim.
      candidates.add(
          ModelCandidate.builder(member.id()).local(true).tags(member.capabilities()).build());
    }
    ModelRouter router =
        ModelRouter.builder()
            .candidates(candidates)
            .adaptiveOptions(configuration.routingOptions())
            .build();
    VirtualChatRouter routed = new VirtualChatRouter(router, configuration.evidence());
    Map<String, Map<String, TextGenerationSession>> sessions = new ConcurrentHashMap<>();
    VirtualChatModel.Selector selector =
        configuration.prefixReuse() ? routed : new ResettingSelector(routed, sessions);

    Object openLock = new Object();
    Map<String, TextGenerationSession> opening = new LinkedHashMap<>();
    VirtualChatModel.Builder builder = VirtualChatModel.builder().selector(selector);
    for (Member member : configuration.members()) {
      InferencePipeline pipeline = pipelines.get(member.id());
      builder.member(
          member.id(),
          member.capabilities(),
          configuration.template(),
          () -> {
            TextGenerationSession session = pipeline.openGenerationSession();
            opening.put(member.id(), session);
            return session;
          });
    }
    ExecutorService warming =
        configuration.inactiveWarming() ? Executors.newSingleThreadExecutor() : null;
    if (warming != null) {
      builder.backgroundPrefill(warming);
    }
    VirtualChatModel model = builder.build();
    SamplingOptions sampling =
        SamplingOptions.builder().temperature(0.0f).maxTokens(configuration.maxTokens()).build();

    List<TurnRecord> turns = Collections.synchronizedList(new ArrayList<>());
    List<ConversationRecord> conversations = Collections.synchronizedList(new ArrayList<>());
    AtomicInteger next = new AtomicInteger();
    List<KvRoutingWorkload.Conversation> queue = trace.conversations();
    long started = System.nanoTime();
    ExecutorService callers = Executors.newFixedThreadPool(configuration.concurrency());
    try {
      List<Future<?>> futures = new ArrayList<>();
      for (int thread = 0; thread < configuration.concurrency(); thread++) {
        futures.add(
            callers.submit(
                () -> {
                  for (int index = next.getAndIncrement();
                      index < queue.size();
                      index = next.getAndIncrement()) {
                    KvRoutingWorkload.Conversation conversation = queue.get(index);
                    conversations.add(
                        replay(model, conversation, sampling, openLock, opening, sessions, turns));
                  }
                  return null;
                }));
      }
      for (Future<?> future : futures) {
        future.get();
      }
    } finally {
      callers.shutdownNow();
      if (warming != null) {
        warming.shutdownNow();
      }
    }
    double wallMillis = (System.nanoTime() - started) / 1.0e6;

    List<TurnRecord> orderedTurns =
        turns.stream()
            .sorted(
                Comparator.comparing(TurnRecord::conversation).thenComparingInt(TurnRecord::turn))
            .toList();
    List<ConversationRecord> orderedConversations =
        conversations.stream().sorted(Comparator.comparing(ConversationRecord::id)).toList();
    Summary summary = summarize(orderedTurns, orderedConversations, wallMillis);
    List<ControlCheck> checks = checks(configuration, summary, orderedTurns);
    return new Report(
        SCHEMA_VERSION,
        PROTOCOL,
        Instant.now().toString(),
        configuration.runId(),
        configuration.arm(),
        configuration.policy().name().toLowerCase(Locale.ROOT).replace('_', '-'),
        configuration.prefillTimeWeight(),
        configuration.cacheCredit(),
        configuration.prefixReuse(),
        configuration.inactiveWarming(),
        trace.source().id(),
        new TreeMap<>(trace.files()),
        configuration.template().id(),
        configuration.maxTokens(),
        configuration.concurrency(),
        configuration.contextLength(),
        configuration.nativeKernel(),
        configuration.threads(),
        members,
        loadMillis,
        summary,
        checks,
        checks.stream().allMatch(ControlCheck::passed),
        orderedConversations,
        orderedTurns);
  }

  private static ConversationRecord replay(
      VirtualChatModel model,
      KvRoutingWorkload.Conversation conversation,
      SamplingOptions sampling,
      Object openLock,
      Map<String, TextGenerationSession> opening,
      Map<String, Map<String, TextGenerationSession>> sessions,
      List<TurnRecord> turns) {
    VirtualChatModel.Session session;
    Map<String, TextGenerationSession> owned;
    synchronized (openLock) {
      opening.clear();
      session = model.openSession(conversation.id());
      owned = Map.copyOf(opening);
      opening.clear();
    }
    sessions.put(conversation.id(), owned);
    int completed = 0;
    String failure = null;
    Map<String, VirtualChatModel.MemberState> states = Map.of();
    long resident = 0;
    try (session) {
      for (int index = 0; index < conversation.requests().size(); index++) {
        KvRoutingWorkload.Request request = conversation.requests().get(index);
        long turnStarted = System.nanoTime();
        try {
          VirtualChatModel.Response response =
              session.generate(request.taskType(), request.input(), request.tools(), sampling);
          double completionMillis = (System.nanoTime() - turnStarted) / 1.0e6;
          turns.add(record(conversation.id(), index, request, response, completionMillis));
          completed++;
        } catch (RuntimeException error) {
          double completionMillis = (System.nanoTime() - turnStarted) / 1.0e6;
          String message = error.getClass().getSimpleName() + ": " + error.getMessage();
          turns.add(failed(conversation.id(), index, request, completionMillis, message));
          // A failed turn leaves its input in history; the protocol stops the conversation there.
          failure = message;
          break;
        }
      }
      states = session.memberStates();
      for (TextGenerationSession member : owned.values()) {
        resident += member.allocatedInferenceStateBytes().orElse(0L);
      }
    } finally {
      sessions.remove(conversation.id());
    }
    long requests = 0;
    long computed = 0;
    long reused = 0;
    long failures = 0;
    Duration prefill = Duration.ZERO;
    for (VirtualChatModel.MemberState state : states.values()) {
      VirtualChatModel.PrefillWork work = state.inactivePrefillWork();
      requests += work.requests();
      computed += work.computedTokens();
      reused += work.reusedTokens();
      failures += work.failures();
      prefill = prefill.plus(work.prefill());
    }
    return new ConversationRecord(
        conversation.id(),
        conversation.requests().size(),
        completed,
        resident,
        requests,
        computed,
        reused,
        prefill.toNanos() / 1.0e6,
        failures,
        failure);
  }

  private static TurnRecord record(
      String conversation,
      int index,
      KvRoutingWorkload.Request request,
      VirtualChatModel.Response response,
      double completionMillis) {
    GenerationMetrics metrics = response.metrics();
    VirtualChatModel.RouteTelemetry telemetry = response.telemetry();
    boolean measured = metrics.available();
    Integer completionTokens = measured ? metrics.usage().completionTokens() : null;
    Double decodeMillis = measured ? millis(metrics.decode()) : null;
    Double interToken =
        measured && completionTokens > 1 ? decodeMillis / (completionTokens - 1) : null;
    String reason = response.routeReason();
    return new TurnRecord(
        conversation,
        index,
        request.taskType(),
        request.tools().size(),
        request.toolsChanged(),
        response.memberId(),
        response.boundary().name(),
        reason.contains("cache-affinity"),
        reason.contains("prefill-time"),
        reason,
        measured ? metrics.usage().promptTokens() : null,
        telemetry.predicted().status().name(),
        telemetry.predicted().reusableTokens().isPresent()
            ? telemetry.predicted().reusableTokens().getAsInt()
            : null,
        telemetry.outcome().name(),
        telemetry.reusedTokens().isPresent() ? telemetry.reusedTokens().getAsInt() : null,
        telemetry.computedTokens().isPresent() ? telemetry.computedTokens().getAsInt() : null,
        telemetry.observedMembers(),
        millis(telemetry.observation()),
        millis(telemetry.routing()),
        millis(telemetry.rendering()),
        measured ? millis(metrics.prefill()) : null,
        metrics.timeToFirstToken().map(KvRoutingQualificationCli::millis).orElse(null),
        decodeMillis,
        completionTokens,
        interToken,
        completionMillis,
        response.hasToolCalls(),
        Hashing.sha256(response.output()),
        null);
  }

  private static TurnRecord failed(
      String conversation,
      int index,
      KvRoutingWorkload.Request request,
      double completionMillis,
      String error) {
    return new TurnRecord(
        conversation,
        index,
        request.taskType(),
        request.tools().size(),
        request.toolsChanged(),
        null,
        null,
        false,
        false,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        0,
        0,
        0,
        0,
        null,
        null,
        null,
        null,
        null,
        completionMillis,
        false,
        null,
        error);
  }

  static Summary summarize(
      List<TurnRecord> turns, List<ConversationRecord> conversations, double wallMillis) {
    List<TurnRecord> completed = turns.stream().filter(turn -> turn.error() == null).toList();
    List<Double> ttft = values(completed, TurnRecord::timeToFirstTokenMillis);
    List<Double> first =
        values(
            completed.stream().filter(turn -> turn.turn() == 0).toList(),
            TurnRecord::timeToFirstTokenMillis);
    List<Double> later =
        values(
            completed.stream().filter(turn -> turn.turn() > 0).toList(),
            TurnRecord::timeToFirstTokenMillis);
    Map<String, Integer> outcomes = new TreeMap<>();
    Map<String, Integer> byMember = new TreeMap<>();
    long routedComputed = 0;
    long routedReused = 0;
    long predicted = 0;
    long realized = 0;
    long tokens = 0;
    long observed = 0;
    double observation = 0;
    int cacheTerm = 0;
    int prefillTerm = 0;
    int withReuse = 0;
    for (TurnRecord turn : completed) {
      outcomes.merge(turn.reuseOutcome(), 1, Integer::sum);
      byMember.merge(turn.member(), 1, Integer::sum);
      routedComputed += turn.computedTokens() == null ? 0 : turn.computedTokens();
      routedReused += turn.reusedTokens() == null ? 0 : turn.reusedTokens();
      if (turn.predictedReusableTokens() != null && turn.reusedTokens() != null) {
        predicted += turn.predictedReusableTokens();
        realized += turn.reusedTokens();
      }
      tokens += turn.completionTokens() == null ? 0 : turn.completionTokens();
      observed += turn.observedMembers();
      observation += turn.observationMillis();
      cacheTerm += turn.cacheAffinityTerm() ? 1 : 0;
      prefillTerm += turn.prefillTimeTerm() ? 1 : 0;
      withReuse += turn.reusedTokens() != null && turn.reusedTokens() > 0 ? 1 : 0;
    }
    long inactiveComputed = 0;
    long inactiveReused = 0;
    long inactiveRequests = 0;
    long resident = 0;
    for (ConversationRecord conversation : conversations) {
      inactiveComputed += conversation.inactiveComputedTokens();
      inactiveReused += conversation.inactiveReusedTokens();
      inactiveRequests += conversation.inactivePrefillRequests();
      resident = Math.max(resident, conversation.residentStateBytes());
    }
    int errors = turns.size() - completed.size();
    int contextErrors =
        (int)
            turns.stream()
                .filter(turn -> turn.error() != null)
                .filter(turn -> turn.error().toLowerCase(Locale.ROOT).contains("context"))
                .count();
    double seconds = wallMillis / 1000.0;
    return new Summary(
        conversations.size(),
        turns.size(),
        completed.size(),
        errors,
        contextErrors,
        wallMillis,
        seconds > 0 ? completed.size() / seconds : 0,
        seconds > 0 ? tokens / seconds : 0,
        Percentiles.of(ttft),
        Percentiles.of(first),
        Percentiles.of(later),
        Percentiles.of(values(completed, TurnRecord::interTokenMillis)),
        Percentiles.of(completed.stream().map(TurnRecord::completionMillis).toList()),
        Percentiles.of(completed.stream().map(TurnRecord::routingMillis).toList()),
        observation,
        routedComputed,
        routedReused,
        inactiveComputed,
        inactiveReused,
        inactiveRequests,
        routedComputed + inactiveComputed,
        predicted,
        realized,
        outcomes,
        cacheTerm,
        prefillTerm,
        withReuse,
        observed,
        resident,
        byMember);
  }

  /** The observable effect each switch must have had for the run to mean what its arm says. */
  static List<ControlCheck> checks(
      Configuration configuration, Summary summary, List<TurnRecord> turns) {
    List<ControlCheck> checks = new ArrayList<>();
    boolean multiTurn = turns.stream().anyMatch(turn -> turn.turn() > 0 && turn.error() == null);
    boolean multiMember = configuration.members().size() > 1;
    checks.add(
        new ControlCheck(
            "turns-completed",
            "at least one completed turn",
            summary.completedTurns() + " of " + summary.turns(),
            summary.completedTurns() > 0));
    if (!configuration.cacheCredit()) {
      boolean none =
          summary.turnsWithCacheAffinityTerm() == 0
              && summary.turnsWithPrefillTimeTerm() == 0
              && summary.observedMembers() == 0;
      checks.add(
          new ControlCheck(
              "cache-credit-off",
              "no cache-affinity or prefill-time term and no observation",
              terms(summary),
              none));
    } else if (configuration.policy() == Policy.KV_AWARE) {
      checks.add(
          new ControlCheck(
              "current-prompt-observed",
              "members observed before selection",
              "observedMembers=" + summary.observedMembers(),
              summary.observedMembers() > 0));
    } else if (multiTurn) {
      checks.add(
          new ControlCheck(
              "prior-length-credit",
              "cache-affinity term scored on some turn",
              terms(summary),
              summary.turnsWithCacheAffinityTerm() > 0));
    }
    if (!configuration.prefixReuse()) {
      checks.add(
          new ControlCheck(
              "prefix-reuse-off",
              "no turn restored a token",
              "routedReusedTokens=" + summary.routedReusedTokens(),
              summary.routedReusedTokens() == 0));
    } else if (multiTurn) {
      checks.add(
          new ControlCheck(
              "prefix-reuse-on",
              "some turn restored tokens",
              "routedReusedTokens=" + summary.routedReusedTokens(),
              summary.routedReusedTokens() > 0));
    }
    if (configuration.inactiveWarming() && multiMember) {
      checks.add(
          new ControlCheck(
              "inactive-warming-on",
              "inactive members prefilled",
              "inactivePrefillRequests=" + summary.inactivePrefillRequests(),
              summary.inactivePrefillRequests() > 0));
    } else if (!configuration.inactiveWarming()) {
      checks.add(
          new ControlCheck(
              "inactive-warming-off",
              "no inactive prefill",
              "inactivePrefillRequests=" + summary.inactivePrefillRequests(),
              summary.inactivePrefillRequests() == 0));
    }
    return checks;
  }

  private static String terms(Summary summary) {
    return "cacheAffinityTurns="
        + summary.turnsWithCacheAffinityTerm()
        + " prefillTimeTurns="
        + summary.turnsWithPrefillTimeTerm()
        + " observedMembers="
        + summary.observedMembers();
  }

  static Path write(Path output, Report report) throws IOException {
    Path directory = output.toAbsolutePath().normalize();
    Files.createDirectories(directory);
    Path path = directory.resolve("report.json");
    JSON.writeValue(path.toFile(), report);
    return path;
  }

  static Report read(Path report) throws IOException {
    return JSON.readValue(report.toFile(), Report.class);
  }

  private static void printSummary(Report report, Path path) {
    Summary summary = report.summary();
    System.out.printf(
        Locale.ROOT,
        "%s %s on %s: %d/%d turns, %d errors (%d context), TTFT p50/p90/p99 = %s/%s/%s ms,"
            + " reused %d, computed %d (inactive %d)%n",
        report.arm(),
        report.valid() ? "VALID" : "INVALID",
        report.workload(),
        summary.completedTurns(),
        summary.turns(),
        summary.errors(),
        summary.contextLimitErrors(),
        summary.timeToFirstToken().p50(),
        summary.timeToFirstToken().p90(),
        summary.timeToFirstToken().p99(),
        summary.routedReusedTokens(),
        summary.totalComputedTokens(),
        summary.inactiveComputedTokens());
    report.controlChecks().stream()
        .filter(check -> !check.passed())
        .forEach(
            check ->
                System.out.println(
                    "  control FAILED "
                        + check.name()
                        + ": expected "
                        + check.expected()
                        + ", got "
                        + check.observed()));
    System.out.println("report: " + path);
  }

  private static List<Double> values(
      List<TurnRecord> turns, java.util.function.Function<TurnRecord, Double> field) {
    return turns.stream().map(field).filter(java.util.Objects::nonNull).toList();
  }

  private static double millis(Duration duration) {
    return duration.toNanos() / 1.0e6;
  }

  private static boolean onOff(Map<String, String> values, String name, boolean defaultValue) {
    String value = values.get(name);
    if (value == null) {
      return defaultValue;
    }
    return switch (value.trim().toLowerCase(Locale.ROOT)) {
      case "on" -> true;
      case "off" -> false;
      default -> throw new IllegalArgumentException("--" + name + " must be on or off: " + value);
    };
  }

  private static String required(Map<String, String> values, String name) {
    String value = values.get(name);
    if (value == null || value.isBlank()) {
      throw new IllegalArgumentException("--" + name + " is required");
    }
    return value;
  }

  /** The prefix-reuse control: resets every member of the conversation before routing a turn. */
  private record ResettingSelector(
      VirtualChatModel.Selector delegate, Map<String, Map<String, TextGenerationSession>> sessions)
      implements VirtualChatModel.Selector {
    @Override
    public VirtualChatModel.Selection select(VirtualChatModel.Turn turn) {
      sessions
          .getOrDefault(turn.sessionId(), Map.of())
          .values()
          .forEach(TextGenerationSession::resetContext);
      return delegate.select(turn);
    }

    @Override
    public void recordSuccess(VirtualChatModel.Turn turn, VirtualChatModel.Response response) {
      delegate.recordSuccess(turn, response);
    }

    @Override
    public void recordFailure(
        VirtualChatModel.Turn turn, VirtualChatModel.Selection selection, Throwable failure) {
      delegate.recordFailure(turn, selection, failure);
    }

    @Override
    public void closeSession(String sessionId) {
      delegate.closeSession(sessionId);
    }
  }
}
