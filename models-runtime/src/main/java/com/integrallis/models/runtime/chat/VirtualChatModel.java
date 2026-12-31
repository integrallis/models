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
package com.integrallis.models.runtime.chat;

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.ToolCall;
import com.integrallis.models.api.ToolSpec;
import com.integrallis.models.runtime.GenerationMetrics;
import com.integrallis.models.runtime.PreparedPrompt;
import com.integrallis.models.runtime.PromptCacheMetrics;
import com.integrallis.models.runtime.PromptReuseObservation;
import com.integrallis.models.runtime.PromptStateLifecycle;
import com.integrallis.models.runtime.TextGenerationSession;
import com.integrallis.models.runtime.TokenConstraint;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.OptionalLong;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.function.Supplier;

/**
 * Presents several independently stateful generation models as one semantic chat model.
 *
 * <p>A virtual session owns one canonical role-aware conversation and one physical generation
 * session per member. Conversation messages are shared, then rendered through the selected member's
 * own chat template. KV state is never copied between members: each member reuses only the exact
 * prompt prefix retained by its own {@link TextGenerationSession}.
 */
public final class VirtualChatModel {
  private final Map<String, Member> members;
  private final Selector selector;
  private final Executor backgroundPrefillExecutor;
  private final boolean lifecycleTelemetry;

  private VirtualChatModel(Builder builder) {
    if (builder.members.isEmpty()) {
      throw new IllegalStateException("at least one virtual model member is required");
    }
    this.members = Collections.unmodifiableMap(new LinkedHashMap<>(builder.members));
    this.selector = Objects.requireNonNull(builder.selector, "selector");
    this.backgroundPrefillExecutor = builder.backgroundPrefillExecutor;
    this.lifecycleTelemetry = builder.lifecycleTelemetry;
  }

  public static Builder builder() {
    return new Builder();
  }

  /** Opens independent KV state for every member behind one semantic conversation. */
  public Session openSession() {
    return openSession(UUID.randomUUID().toString(), List.of());
  }

  /** Opens a session with model-independent history, such as an initial system instruction. */
  public Session openSession(List<ChatMessage> initialHistory) {
    return openSession(UUID.randomUUID().toString(), initialHistory);
  }

  /** Opens a named session so router telemetry can retain a stable conversation identity. */
  public Session openSession(String sessionId) {
    return openSession(sessionId, List.of());
  }

  /** Opens a named session with canonical history that has not yet triggered generation. */
  public Session openSession(String sessionId, List<ChatMessage> initialHistory) {
    String id = requireText(sessionId, "sessionId");
    List<ChatMessage> startingHistory =
        List.copyOf(Objects.requireNonNull(initialHistory, "initialHistory"));
    Map<String, ActiveMember> active = new LinkedHashMap<>();
    try {
      for (Member member : members.values()) {
        TextGenerationSession session =
            Objects.requireNonNull(member.sessionFactory().get(), "generation session");
        active.put(member.id(), new ActiveMember(member, session));
      }
      return new Session(
          id, startingHistory, active, selector, backgroundPrefillExecutor, lifecycleTelemetry);
    } catch (RuntimeException | Error failure) {
      try {
        closeMembers(active.values());
      } catch (RuntimeException closeFailure) {
        failure.addSuppressed(closeFailure);
      }
      throw failure;
    }
  }

  /** Selects one physical member for a semantic turn. */
  @FunctionalInterface
  public interface Selector {
    Selection select(Turn turn);

    /** Records a completed routed turn; selectors without adaptive state may ignore it. */
    default void recordSuccess(Turn turn, Response response) {}

    /** Records a failed routed turn; selectors without adaptive state may ignore it. */
    default void recordFailure(Turn turn, Selection selection, Throwable failure) {}

    /** Releases any selector-owned affinity when a virtual conversation closes. */
    default void closeSession(String sessionId) {}

    /** Selects the prior capable member, or the first member declaring the requested task. */
    static Selector byCapability() {
      return turn -> {
        MemberState previous = turn.members().get(turn.previousMemberId());
        if (previous != null && previous.capabilities().contains(turn.taskType())) {
          return new Selection(previous.id(), "retained capable member", turn.taskType());
        }
        return turn.members().values().stream()
            .filter(member -> member.capabilities().contains(turn.taskType()))
            .findFirst()
            .map(
                member ->
                    new Selection(member.id(), "capability=" + turn.taskType(), turn.taskType()))
            .orElseThrow(
                () ->
                    new IllegalArgumentException(
                        "no virtual model member declares capability " + turn.taskType()));
      };
    }
  }

  /** Creates a fresh member-specific decoding constraint for one selected turn. */
  @FunctionalInterface
  public interface ConstraintFactory {
    Optional<TokenConstraint> create(TextGenerationSession session, Turn turn);

    static ConstraintFactory none() {
      return (session, turn) -> Optional.empty();
    }
  }

  /** Selects the canonical messages visible to one member for the current turn. */
  @FunctionalInterface
  public interface ContextProjection {
    List<ChatMessage> project(Turn turn);

    /** Makes the complete canonical conversation visible, preserving the default behavior. */
    static ContextProjection fullHistory() {
      return Turn::history;
    }

    /** Makes only the current input visible to a stateless specialist. */
    static ContextProjection currentTurn() {
      return turn -> List.of(turn.input());
    }

    /**
     * Preserves prose history while exposing tool results as ordinary user text.
     *
     * <p>This is useful for a chat member that can narrate structured results but was not trained
     * on the selected tool member's call protocol.
     */
    static ContextProjection toolResultsAsUser() {
      return turn -> {
        List<ChatMessage> projected = new ArrayList<>();
        for (ChatMessage message : turn.history()) {
          if (message.role() == ChatRole.TOOL) {
            projected.add(
                ChatMessage.user("Tool " + message.name() + " returned: " + message.text()));
          } else if (message.role() == ChatRole.ASSISTANT && !message.toolCalls().isEmpty()) {
            if (!message.text().isBlank()) {
              projected.add(ChatMessage.assistant(message.text()));
            }
          } else {
            projected.add(message);
          }
        }
        return List.copyOf(projected);
      };
    }
  }

  /** Selected member and a human-readable reason retained in response telemetry. */
  public record Selection(String memberId, String reason, String taskType) {
    public Selection {
      memberId = requireText(memberId, "memberId");
      reason = requireText(reason, "reason");
      taskType = taskType == null ? "" : taskType;
    }

    public Selection(String memberId, String reason) {
      this(memberId, reason, "");
    }
  }

  /**
   * Observes, read-only, how much of the current turn's prompt one member could reuse.
   *
   * <p>A virtual session supplies a probe to each {@link Turn}. Observing a member renders the turn
   * through that member's projection and template, tokenizes it with that member's tokenizer, and
   * compares the tokens with the prompt lineage the member's session retains. It never prefills,
   * rewinds or generates. Results are memoized for the turn, and the selected member executes the
   * prompt its observation prepared instead of rendering and tokenizing it again.
   */
  @FunctionalInterface
  public interface ReuseProbe {
    /**
     * Returns the observation for one member.
     *
     * @throws IllegalArgumentException for a member this virtual model does not declare
     * @throws IllegalStateException after the selector has returned its selection
     */
    PromptReuseObservation observe(String memberId);

    /** Returns a probe for turns that offer no observation, such as hand-built routing inputs. */
    static ReuseProbe unavailable() {
      return memberId -> PromptReuseObservation.unavailable();
    }
  }

  /**
   * Immutable routing input, including model-specific cache evidence.
   *
   * @param reuseProbe read-only observation of each member's reusable prefix for this exact turn,
   *     valid only while the selector chooses; call it only for members the selector would accept
   */
  public record Turn(
      String sessionId,
      String taskType,
      ChatMessage input,
      List<ChatMessage> history,
      List<ToolSpec> tools,
      String previousMemberId,
      Map<String, MemberState> members,
      ReuseProbe reuseProbe) {
    public Turn {
      sessionId = requireText(sessionId, "sessionId");
      taskType = taskType == null ? "" : taskType;
      input = Objects.requireNonNull(input, "input");
      history = List.copyOf(Objects.requireNonNull(history, "history"));
      tools = List.copyOf(Objects.requireNonNull(tools, "tools"));
      previousMemberId = previousMemberId == null ? "" : previousMemberId;
      members =
          Collections.unmodifiableMap(
              new LinkedHashMap<>(Objects.requireNonNull(members, "members")));
      reuseProbe = Objects.requireNonNull(reuseProbe, "reuseProbe");
    }

    /** Creates a turn without reuse observations, preserving the original signature. */
    public Turn(
        String sessionId,
        String taskType,
        ChatMessage input,
        List<ChatMessage> history,
        List<ToolSpec> tools,
        String previousMemberId,
        Map<String, MemberState> members) {
      this(
          sessionId,
          taskType,
          input,
          history,
          tools,
          previousMemberId,
          members,
          ReuseProbe.unavailable());
    }

    /** Observes one member's reusable prefix for this turn; see {@link ReuseProbe}. */
    public PromptReuseObservation observeReuse(String memberId) {
      return Objects.requireNonNull(reuseProbe.observe(memberId), "reuse observation");
    }
  }

  /**
   * Cumulative prefill work one member performed, kept separately for routed and warming work.
   *
   * @param requests prompt preparations that reached the member's execution path
   * @param reusedTokens prompt tokens restored from retained state
   * @param computedTokens prompt tokens evaluated
   * @param prefill measured prefill time
   * @param failures attempts that failed after reaching the execution path
   */
  public record PrefillWork(
      long requests, long reusedTokens, long computedTokens, Duration prefill, long failures) {
    public PrefillWork {
      if (requests < 0 || reusedTokens < 0 || computedTokens < 0 || failures < 0) {
        throw new IllegalArgumentException("prefill work counters must not be negative");
      }
      prefill = Objects.requireNonNull(prefill, "prefill");
      if (prefill.isNegative()) {
        throw new IllegalArgumentException("prefill must not be negative");
      }
    }

    /** Returns empty counters. */
    public static PrefillWork none() {
      return new PrefillWork(0, 0, 0, Duration.ZERO, 0);
    }

    PrefillWork plus(PromptCacheMetrics cache, Duration elapsed, boolean failed) {
      return new PrefillWork(
          requests + 1,
          reusedTokens + cache.cacheReadInputTokens(),
          computedTokens + (cache.inputTokens() - cache.cacheReadInputTokens()),
          prefill.plus(elapsed),
          failures + (failed ? 1 : 0));
    }

    PrefillWork plusFailure() {
      return new PrefillWork(requests, reusedTokens, computedTokens, prefill, failures + 1);
    }
  }

  /** How the reuse predicted before selection compared with the reuse execution performed. */
  public enum ReuseOutcome {
    /** Execution restored exactly the predicted number of tokens. */
    MATCHED,
    /** The session's lineage was unchanged, yet execution restored a different number of tokens. */
    DIVERGED,
    /** The session's lineage changed between observation and execution; the prediction expired. */
    STALE,
    /** The selected member had background work in flight when it was observed. */
    IN_FLIGHT,
    /** The selector did not observe the selected member before choosing it. */
    NOT_OBSERVED,
    /** The prompt did not retain the member's immutable prepared prefix. */
    INCOMPATIBLE,
    /** Execution produced no measurement to compare. */
    UNMEASURED
  }

  /**
   * Prediction, realized reuse and routing cost for one generated turn.
   *
   * <p>Counts are present only when measured; an unmeasured value is empty rather than zero. No
   * prompt content is retained.
   *
   * @param predicted the selected member's observation taken before selection, or {@link
   *     PromptReuseObservation.Status#UNAVAILABLE} when the selector did not observe it
   * @param outcome how the prediction compared with execution
   * @param reusedTokens prompt tokens execution restored
   * @param computedTokens prompt tokens execution evaluated
   * @param observedMembers members observed while selecting, including unselected ones
   * @param observation time spent rendering, tokenizing and observing every observed member
   * @param routing selector wall time, which includes {@code observation}
   * @param rendering time spent rendering the prompt that executed
   * @param lifecycle resets and discards of any member's retained prompt state since the session's
   *     previous response, including those during failed turns and during this one; empty when the
   *     model was built without {@link Builder#lifecycleTelemetry(boolean)}, and an empty list when
   *     it was and nothing was discarded
   */
  public record RouteTelemetry(
      PromptReuseObservation predicted,
      ReuseOutcome outcome,
      OptionalInt reusedTokens,
      OptionalInt computedTokens,
      int observedMembers,
      Duration observation,
      Duration routing,
      Duration rendering,
      Optional<List<LifecycleEvent>> lifecycle) {
    public RouteTelemetry {
      Objects.requireNonNull(predicted, "predicted");
      Objects.requireNonNull(outcome, "outcome");
      Objects.requireNonNull(reusedTokens, "reusedTokens");
      Objects.requireNonNull(computedTokens, "computedTokens");
      if (observedMembers < 0) {
        throw new IllegalArgumentException("observedMembers must not be negative");
      }
      observation = requireDuration(observation, "observation");
      routing = requireDuration(routing, "routing");
      rendering = requireDuration(rendering, "rendering");
      lifecycle = Objects.requireNonNull(lifecycle, "lifecycle").map(List::copyOf);
    }

    /** Creates telemetry without lifecycle observations, preserving the original signature. */
    public RouteTelemetry(
        PromptReuseObservation predicted,
        ReuseOutcome outcome,
        OptionalInt reusedTokens,
        OptionalInt computedTokens,
        int observedMembers,
        Duration observation,
        Duration routing,
        Duration rendering) {
      this(
          predicted,
          outcome,
          reusedTokens,
          computedTokens,
          observedMembers,
          observation,
          routing,
          rendering,
          Optional.empty());
    }

    /** Returns telemetry for a response built outside a virtual session. */
    public static RouteTelemetry unavailable() {
      return new RouteTelemetry(
          PromptReuseObservation.unavailable(),
          ReuseOutcome.UNMEASURED,
          OptionalInt.empty(),
          OptionalInt.empty(),
          0,
          Duration.ZERO,
          Duration.ZERO,
          Duration.ZERO);
    }

    static RouteTelemetry measured(
        PromptReuseObservation predicted,
        boolean lineageChanged,
        GenerationMetrics metrics,
        int observedMembers,
        Duration observation,
        Duration routing,
        Duration rendering,
        Optional<List<LifecycleEvent>> lifecycle) {
      OptionalInt reused = OptionalInt.empty();
      OptionalInt computed = OptionalInt.empty();
      if (metrics.available()) {
        PromptCacheMetrics cache = metrics.promptCache();
        reused = OptionalInt.of(cache.cacheReadInputTokens());
        computed = OptionalInt.of(cache.inputTokens() - cache.cacheReadInputTokens());
      }
      return new RouteTelemetry(
          predicted,
          outcome(predicted, lineageChanged, reused),
          reused,
          computed,
          observedMembers,
          observation,
          routing,
          rendering,
          lifecycle);
    }

    private static ReuseOutcome outcome(
        PromptReuseObservation predicted, boolean lineageChanged, OptionalInt reused) {
      return switch (predicted.status()) {
        case UNAVAILABLE -> ReuseOutcome.NOT_OBSERVED;
        case IN_FLIGHT -> ReuseOutcome.IN_FLIGHT;
        case INCOMPATIBLE -> ReuseOutcome.INCOMPATIBLE;
        case VERIFIED, UNSUPPORTED -> {
          if (reused.isEmpty()) {
            yield ReuseOutcome.UNMEASURED;
          }
          if (lineageChanged) {
            yield ReuseOutcome.STALE;
          }
          yield reused.getAsInt() == predicted.reusableTokens().getAsInt()
              ? ReuseOutcome.MATCHED
              : ReuseOutcome.DIVERGED;
        }
      };
    }
  }

  /**
   * A reset or discard of one member's retained prompt state, observed between two responses.
   *
   * <p>It is why a member that held a reusable prefix may restore fewer tokens than it did: its
   * state was reset by its owner, or a failed or cancelled call on it dropped the lineage.
   *
   * @param memberId the member whose session lost retained state
   * @param kind what discarded it
   * @param count how many such events happened in the interval
   * @param tokens retained prompt tokens they discarded
   */
  public record LifecycleEvent(String memberId, LifecycleKind kind, long count, long tokens) {
    public LifecycleEvent {
      memberId = requireText(memberId, "memberId");
      Objects.requireNonNull(kind, "kind");
      if (count <= 0 || tokens < 0) {
        throw new IllegalArgumentException("a lifecycle event needs a positive count");
      }
    }
  }

  /** What discarded a member's retained prompt state. */
  public enum LifecycleKind {
    /** {@link TextGenerationSession#resetContext()} was called on the member's session. */
    RESET,
    /** A failed or cancelled generation, prefill or scoring call dropped the retained lineage. */
    DISCARD
  }

  /**
   * Physical state one member's session holds.
   *
   * @param allocatedBytes the session's allocated backend state, including any immutable shared
   *     prefix it was forked from; empty when the backend cannot measure it
   * @param sharedPrefixBytes the part of {@code allocatedBytes} that is an immutable prefix other
   *     sessions may reference too; zero for a session not forked from one
   */
  public record MemberResidentBytes(OptionalLong allocatedBytes, long sharedPrefixBytes) {
    public MemberResidentBytes {
      Objects.requireNonNull(allocatedBytes, "allocatedBytes");
      if (sharedPrefixBytes < 0) {
        throw new IllegalArgumentException("sharedPrefixBytes must not be negative");
      }
    }
  }

  /**
   * Physical state a virtual session's members hold.
   *
   * @param members each member's own accounting, in member order
   * @param total bytes held across all members with each shared immutable prefix counted once
   *     ({@link TextGenerationSession#residentStateBytes(java.util.Collection)}); empty when any
   *     member cannot measure its state, never a partial sum
   */
  public record ResidentBytes(Map<String, MemberResidentBytes> members, OptionalLong total) {
    public ResidentBytes {
      members = Collections.unmodifiableMap(new LinkedHashMap<>(members));
      Objects.requireNonNull(total, "total");
    }
  }

  /**
   * The latest cache evidence for one physical member.
   *
   * @param cachedPromptTokens token count of the member's latest executed or prefilled prompt. It
   *     says nothing about how much of the next prompt matches: an early edit, a tool or template
   *     change, or a different projection can leave none of it reusable. Use {@link
   *     Turn#observeReuse(String)} for a verified count against the current prompt.
   * @param servedWork prefill work performed while serving turns routed to this member
   * @param inactivePrefillWork prefill work performed warming this member while another served
   */
  public record MemberState(
      String id,
      Set<String> capabilities,
      boolean invoked,
      boolean prefilled,
      int cachedPromptTokens,
      PromptCacheMetrics lastPromptCache,
      String prefillFailure,
      PrefillWork servedWork,
      PrefillWork inactivePrefillWork) {
    public MemberState {
      id = requireText(id, "id");
      capabilities = Set.copyOf(Objects.requireNonNull(capabilities, "capabilities"));
      if (cachedPromptTokens < 0) {
        throw new IllegalArgumentException("cachedPromptTokens must not be negative");
      }
      lastPromptCache = Objects.requireNonNull(lastPromptCache, "lastPromptCache");
      prefillFailure = prefillFailure == null ? "" : prefillFailure;
      servedWork = Objects.requireNonNull(servedWork, "servedWork");
      inactivePrefillWork = Objects.requireNonNull(inactivePrefillWork, "inactivePrefillWork");
    }

    /** Creates a state without work counters, preserving the original signature. */
    public MemberState(
        String id,
        Set<String> capabilities,
        boolean invoked,
        boolean prefilled,
        int cachedPromptTokens,
        PromptCacheMetrics lastPromptCache,
        String prefillFailure) {
      this(
          id,
          capabilities,
          invoked,
          prefilled,
          cachedPromptTokens,
          lastPromptCache,
          prefillFailure,
          PrefillWork.none(),
          PrefillWork.none());
    }
  }

  /** Where the selected member sits relative to the prior successful turn. */
  public enum Boundary {
    COLD,
    SAME_MODEL,
    FIRST_SWITCH,
    SWITCH_BACK
  }

  /** One generated turn plus the physical route and cache measurements that produced it. */
  public record Response(
      String memberId,
      String routeReason,
      String taskType,
      Boundary boundary,
      String output,
      String content,
      List<ToolCall> toolCalls,
      GenerationMetrics metrics,
      RouteTelemetry telemetry) {
    public Response {
      memberId = requireText(memberId, "memberId");
      routeReason = requireText(routeReason, "routeReason");
      taskType = taskType == null ? "" : taskType;
      boundary = Objects.requireNonNull(boundary, "boundary");
      output = Objects.requireNonNull(output, "output");
      content = Objects.requireNonNull(content, "content");
      toolCalls = List.copyOf(Objects.requireNonNull(toolCalls, "toolCalls"));
      metrics = Objects.requireNonNull(metrics, "metrics");
      telemetry = Objects.requireNonNull(telemetry, "telemetry");
    }

    /** Creates a response without route telemetry, preserving the previous canonical signature. */
    public Response(
        String memberId,
        String routeReason,
        String taskType,
        Boundary boundary,
        String output,
        String content,
        List<ToolCall> toolCalls,
        GenerationMetrics metrics) {
      this(
          memberId,
          routeReason,
          taskType,
          boundary,
          output,
          content,
          toolCalls,
          metrics,
          RouteTelemetry.unavailable());
    }

    public Response(
        String memberId,
        String routeReason,
        Boundary boundary,
        String output,
        String content,
        List<ToolCall> toolCalls,
        GenerationMetrics metrics) {
      this(memberId, routeReason, "", boundary, output, content, toolCalls, metrics);
    }

    public boolean hasToolCalls() {
      return !toolCalls.isEmpty();
    }
  }

  /** One conversation and its isolated physical model sessions. */
  public static final class Session implements AutoCloseable {
    private final Map<String, ActiveMember> members;
    private final Selector selector;
    private final String sessionId;
    private final Executor backgroundPrefillExecutor;
    private final Map<String, CompletableFuture<Void>> pendingPrefills = new LinkedHashMap<>();
    private final List<ChatMessage> history = new ArrayList<>();
    private final Set<String> seenMembers = new LinkedHashSet<>();
    private final Map<String, PromptStateLifecycle> lifecycleBaseline;
    private String previousMemberId = "";
    private boolean closed;

    private Session(
        String sessionId,
        List<ChatMessage> initialHistory,
        Map<String, ActiveMember> members,
        Selector selector,
        Executor backgroundPrefillExecutor,
        boolean lifecycleTelemetry) {
      this.sessionId = sessionId;
      this.history.addAll(initialHistory);
      this.members = members;
      this.selector = selector;
      this.backgroundPrefillExecutor = backgroundPrefillExecutor;
      if (lifecycleTelemetry) {
        lifecycleBaseline = new LinkedHashMap<>();
        members.forEach((id, active) -> lifecycleBaseline.put(id, lifecycle(active)));
      } else {
        lifecycleBaseline = null;
      }
    }

    /**
     * Adds one semantic input and generates the next assistant turn with the selected member.
     *
     * <p>The input remains in the canonical history if generation fails, so a caller may retry or
     * inspect the failed conversation without silently losing user or tool data.
     */
    public synchronized Response generate(
        String taskType, ChatMessage input, List<ToolSpec> tools, SamplingOptions options) {
      requireOpen();
      Objects.requireNonNull(input, "input");
      List<ToolSpec> declaredTools = tools == null ? List.of() : List.copyOf(tools);
      Objects.requireNonNull(options, "options");
      history.add(input);
      TurnProbe probe = new TurnProbe(declaredTools);
      Turn turn =
          new Turn(
              sessionId,
              taskType,
              input,
              List.copyOf(history),
              declaredTools,
              previousMemberId,
              memberStates(),
              probe);
      probe.turn = turn;
      long routingStarted = System.nanoTime();
      Selection selection;
      try {
        selection = Objects.requireNonNull(selector.select(turn), "selection");
      } finally {
        probe.close();
      }
      Duration routing = since(routingStarted);
      ActiveMember selected = members.get(selection.memberId());

      Response response;
      try {
        // Inside the failure path, so a selector that charged work for this selection releases it.
        if (selected == null) {
          throw new IllegalArgumentException(
              "selector chose unknown member " + selection.memberId());
        }
        awaitPrefill(selection.memberId());
        scheduleInactivePrefills(selection.memberId(), turn, declaredTools);

        Observed observed = probe.observed(selection.memberId());
        PromptReuseObservation predicted =
            observed == null ? PromptReuseObservation.unavailable() : observed.observation();
        PreparedPrompt prepared;
        Duration rendering;
        if (observed != null && observed.prepared() != null) {
          prepared = observed.prepared();
          rendering = observed.rendering();
        } else {
          long renderingStarted = System.nanoTime();
          ModelPrompt prompt = render(selected.member, turn, declaredTools);
          rendering = since(renderingStarted);
          prepared = selected.session.preparePrompt(prompt);
        }
        boolean lineageChanged = predicted.known() && !prepared.isCurrent();
        Optional<TokenConstraint> constraint =
            Objects.requireNonNull(
                selected.member.constraintFactory().create(selected.session, turn),
                "token constraint");
        GenerationMetrics before = selected.session.lastGenerationMetrics();
        String output;
        try {
          output =
              constraint.isPresent()
                  ? selected.session.generate(prepared, options, constraint.orElseThrow())
                  : selected.session.generate(prepared, options);
        } finally {
          selected.recordServed(before, selected.session);
        }
        // The user-visible part only: a reasoning family's private messages never enter history.
        ToolCallScanner.Result scan =
            ToolCallScanner.scan(
                selected.member.template().visibleText(output),
                selected.member.template().toolSyntax(),
                declaredTools);
        if (scan.content().isBlank() && scan.toolCalls().isEmpty()) {
          throw new IllegalStateException(
              "member " + selected.member.id() + " produced no response");
        }
        if (scan.toolCalls().isEmpty()) {
          history.add(ChatMessage.assistant(scan.content()));
        } else {
          history.add(ChatMessage.assistantToolCalls(scan.content(), scan.toolCalls()));
        }

        Boundary boundary = boundary(selection.memberId());
        seenMembers.add(selection.memberId());
        previousMemberId = selection.memberId();
        GenerationMetrics metrics = selected.session.lastGenerationMetrics();
        selected.lastMetrics = metrics;
        selected.lastPromptCache = metrics.promptCache();
        selected.prefilled = false;
        response =
            new Response(
                selection.memberId(),
                selection.reason(),
                selection.taskType().isBlank() ? turn.taskType() : selection.taskType(),
                boundary,
                output,
                scan.content(),
                scan.toolCalls(),
                metrics,
                RouteTelemetry.measured(
                    predicted,
                    lineageChanged,
                    metrics,
                    probe.observedMembers(),
                    probe.observationTime(),
                    routing,
                    rendering,
                    lifecycleSinceLastResponse()));
      } catch (RuntimeException | Error failure) {
        try {
          selector.recordFailure(turn, selection, failure);
        } catch (RuntimeException | Error feedbackFailure) {
          failure.addSuppressed(feedbackFailure);
        }
        throw failure;
      }
      selector.recordSuccess(turn, response);
      return response;
    }

    /** Generates a turn whose task is classified by the configured selector. */
    public synchronized Response generate(
        ChatMessage input, List<ToolSpec> tools, SamplingOptions options) {
      return generate("", input, tools, options);
    }

    /** Returns the canonical, model-independent conversation accumulated so far. */
    public synchronized List<ChatMessage> history() {
      requireOpen();
      return List.copyOf(history);
    }

    /**
     * Returns the physical state each member's session holds, and the total with shared prefixes
     * counted once.
     *
     * <p>Measured on request only, never on the routing path: measuring a member waits for that
     * member's operation in progress, such as a background prefill.
     */
    public synchronized ResidentBytes residentBytes() {
      requireOpen();
      Map<String, MemberResidentBytes> perMember = new LinkedHashMap<>();
      List<TextGenerationSession> sessions = new ArrayList<>();
      members.forEach(
          (id, active) -> {
            perMember.put(
                id,
                new MemberResidentBytes(
                    active.session.allocatedInferenceStateBytes(),
                    active.session.sharedPrefixStorageBytes()));
            sessions.add(active.session);
          });
      return new ResidentBytes(perMember, TextGenerationSession.residentStateBytes(sessions));
    }

    /** The resets and discards since the previous response, advancing the baseline. */
    private Optional<List<LifecycleEvent>> lifecycleSinceLastResponse() {
      if (lifecycleBaseline == null) {
        return Optional.empty();
      }
      List<LifecycleEvent> events = new ArrayList<>();
      members.forEach(
          (id, active) -> {
            PromptStateLifecycle now = lifecycle(active);
            PromptStateLifecycle delta = now.since(lifecycleBaseline.get(id));
            if (delta.resets() > 0) {
              events.add(
                  new LifecycleEvent(id, LifecycleKind.RESET, delta.resets(), delta.resetTokens()));
            }
            if (delta.discards() > 0) {
              events.add(
                  new LifecycleEvent(
                      id, LifecycleKind.DISCARD, delta.discards(), delta.discardedTokens()));
            }
            lifecycleBaseline.put(id, now);
          });
      return Optional.of(events);
    }

    private static PromptStateLifecycle lifecycle(ActiveMember active) {
      return active.session.promptStateLifecycle();
    }

    /** Returns current per-member cache evidence for routing and diagnostics. */
    public synchronized Map<String, MemberState> memberStates() {
      requireOpen();
      Map<String, MemberState> states = new LinkedHashMap<>();
      members.forEach(
          (id, active) -> {
            GenerationMetrics metrics = active.lastMetrics;
            PromptCacheMetrics cache = active.lastPromptCache;
            states.put(
                id,
                new MemberState(
                    id,
                    active.member.capabilities(),
                    metrics.available(),
                    active.prefilled,
                    cache.inputTokens(),
                    cache,
                    active.prefillFailure,
                    active.servedWork(),
                    active.inactivePrefillWork()));
          });
      return Collections.unmodifiableMap(states);
    }

    @Override
    public synchronized void close() {
      if (!closed) {
        closed = true;
        RuntimeException failure = null;
        pendingPrefills.values().forEach(future -> future.handle((ignored, error) -> null).join());
        try {
          closeMembers(members.values());
        } catch (RuntimeException closeFailure) {
          failure = closeFailure;
        }
        try {
          selector.closeSession(sessionId);
        } catch (RuntimeException selectorFailure) {
          if (failure == null) {
            failure = selectorFailure;
          } else {
            failure.addSuppressed(selectorFailure);
          }
        }
        if (failure != null) {
          throw failure;
        }
      }
    }

    private void awaitPrefill(String memberId) {
      CompletableFuture<Void> pending = pendingPrefills.get(memberId);
      if (pending != null) {
        pending.handle((ignored, failure) -> null).join();
      }
    }

    private void scheduleInactivePrefills(
        String selectedMemberId, Turn turn, List<ToolSpec> tools) {
      if (backgroundPrefillExecutor == null) {
        return;
      }
      members.forEach(
          (id, active) -> {
            if (id.equals(selectedMemberId)) {
              return;
            }
            CompletableFuture<Void> previous =
                pendingPrefills.getOrDefault(id, CompletableFuture.completedFuture(null));
            CompletableFuture<Void> next =
                previous
                    .handle((ignored, failure) -> null)
                    .thenRunAsync(
                        () -> {
                          try {
                            var prefill =
                                active.session.prefillPrompt(render(active.member, turn, tools));
                            active.recordInactivePrefill(prefill.promptCache(), prefill.prefill());
                            active.lastPromptCache = prefill.promptCache();
                            active.prefilled = true;
                            active.prefillFailure = "";
                          } catch (RuntimeException failure) {
                            active.recordInactivePrefillFailure();
                            active.prefillFailure =
                                failure.getClass().getSimpleName() + ": " + failure.getMessage();
                            active.prefilled = false;
                          }
                        },
                        backgroundPrefillExecutor);
            pendingPrefills.put(id, next);
          });
    }

    private static ModelPrompt render(Member member, Turn turn, List<ToolSpec> tools) {
      List<ChatMessage> visibleHistory = project(member, turn);
      return tools.isEmpty()
          ? member.template().render(visibleHistory)
          : member.template().render(visibleHistory, tools);
    }

    /** The probe one turn offers its selector, memoizing each member's prepared prompt. */
    private final class TurnProbe implements ReuseProbe {
      private final List<ToolSpec> tools;
      private final Map<String, Observed> observed = new LinkedHashMap<>();
      private Turn turn;
      private boolean open = true;
      private long observationNanos;

      private TurnProbe(List<ToolSpec> tools) {
        this.tools = tools;
      }

      @Override
      public synchronized PromptReuseObservation observe(String memberId) {
        if (!open) {
          throw new IllegalStateException(
              "reuse observations are available only while the selector chooses");
        }
        ActiveMember active = members.get(requireText(memberId, "memberId"));
        if (active == null) {
          throw new IllegalArgumentException("unknown virtual model member " + memberId);
        }
        Observed existing = observed.get(memberId);
        if (existing == null) {
          existing = observeMember(active);
          observed.put(memberId, existing);
        }
        return existing.observation();
      }

      private Observed observeMember(ActiveMember active) {
        CompletableFuture<Void> pending = pendingPrefills.get(active.member.id());
        if (pending != null && !pending.isDone()) {
          return new Observed(PromptReuseObservation.inFlight(), null, Duration.ZERO);
        }
        long started = System.nanoTime();
        try {
          ModelPrompt prompt = render(active.member, turn, tools);
          Duration rendering = since(started);
          PreparedPrompt prepared = active.session.preparePrompt(prompt);
          return new Observed(
              prepared.observation().withAdditionalCost(rendering), prepared, rendering);
        } catch (RuntimeException failure) {
          // Execution reproduces the failure if this member is chosen; a probe never decides it.
          return new Observed(PromptReuseObservation.unavailable(), null, Duration.ZERO);
        } finally {
          observationNanos += Math.max(0, System.nanoTime() - started);
        }
      }

      private synchronized void close() {
        open = false;
      }

      private synchronized Observed observed(String memberId) {
        return observed.get(memberId);
      }

      private synchronized int observedMembers() {
        return observed.size();
      }

      private synchronized Duration observationTime() {
        return Duration.ofNanos(observationNanos);
      }
    }

    private record Observed(
        PromptReuseObservation observation, PreparedPrompt prepared, Duration rendering) {}

    private static List<ChatMessage> project(Member member, Turn turn) {
      List<ChatMessage> visible =
          List.copyOf(
              Objects.requireNonNull(
                  member.contextProjection().project(turn), "projected context"));
      if (visible.isEmpty()) {
        throw new IllegalStateException(
            "context projection for member " + member.id() + " produced no messages");
      }
      return visible;
    }

    private Boundary boundary(String selected) {
      if (previousMemberId.isEmpty()) {
        return Boundary.COLD;
      }
      if (previousMemberId.equals(selected)) {
        return Boundary.SAME_MODEL;
      }
      return seenMembers.contains(selected) ? Boundary.SWITCH_BACK : Boundary.FIRST_SWITCH;
    }

    private void requireOpen() {
      if (closed) {
        throw new IllegalStateException("virtual chat session is closed");
      }
    }
  }

  public static final class Builder {
    private final Map<String, Member> members = new LinkedHashMap<>();
    private Selector selector = Selector.byCapability();
    private Executor backgroundPrefillExecutor;
    private boolean lifecycleTelemetry;

    private Builder() {}

    public Builder member(
        String id,
        Set<String> capabilities,
        ChatTemplate template,
        Supplier<TextGenerationSession> sessionFactory) {
      return member(
          id,
          capabilities,
          template,
          sessionFactory,
          ConstraintFactory.none(),
          ContextProjection.fullHistory());
    }

    public Builder member(
        String id,
        Set<String> capabilities,
        ChatTemplate template,
        Supplier<TextGenerationSession> sessionFactory,
        ContextProjection contextProjection) {
      return member(
          id, capabilities, template, sessionFactory, ConstraintFactory.none(), contextProjection);
    }

    public Builder member(
        String id,
        Set<String> capabilities,
        ChatTemplate template,
        Supplier<TextGenerationSession> sessionFactory,
        ConstraintFactory constraintFactory) {
      return member(
          id,
          capabilities,
          template,
          sessionFactory,
          constraintFactory,
          ContextProjection.fullHistory());
    }

    public Builder member(
        String id,
        Set<String> capabilities,
        ChatTemplate template,
        Supplier<TextGenerationSession> sessionFactory,
        ConstraintFactory constraintFactory,
        ContextProjection contextProjection) {
      String memberId = requireText(id, "id");
      Member member =
          new Member(
              memberId,
              Set.copyOf(Objects.requireNonNull(capabilities, "capabilities")),
              Objects.requireNonNull(template, "template"),
              Objects.requireNonNull(sessionFactory, "sessionFactory"),
              Objects.requireNonNull(constraintFactory, "constraintFactory"),
              Objects.requireNonNull(contextProjection, "contextProjection"));
      if (members.putIfAbsent(memberId, member) != null) {
        throw new IllegalArgumentException("duplicate virtual model member " + memberId);
      }
      return this;
    }

    public Builder selector(Selector value) {
      this.selector = Objects.requireNonNull(value, "selector");
      return this;
    }

    /**
     * Prefills inactive members while the selected member generates.
     *
     * <p>The caller owns the executor and chooses the resource policy. Without this option, members
     * catch up only when selected.
     */
    public Builder backgroundPrefill(Executor executor) {
      this.backgroundPrefillExecutor = Objects.requireNonNull(executor, "executor");
      return this;
    }

    /**
     * Reports, in each response's {@link RouteTelemetry#lifecycle()}, the resets and discards of
     * every member's retained prompt state since the previous response. Off by default; routing is
     * the same either way.
     */
    public Builder lifecycleTelemetry(boolean enabled) {
      this.lifecycleTelemetry = enabled;
      return this;
    }

    public VirtualChatModel build() {
      return new VirtualChatModel(this);
    }
  }

  private record Member(
      String id,
      Set<String> capabilities,
      ChatTemplate template,
      Supplier<TextGenerationSession> sessionFactory,
      ConstraintFactory constraintFactory,
      ContextProjection contextProjection) {}

  private static final class ActiveMember {
    private final Member member;
    private final TextGenerationSession session;
    private GenerationMetrics lastMetrics = GenerationMetrics.unavailable();
    private volatile PromptCacheMetrics lastPromptCache = new PromptCacheMetrics(true, 0, 0, 0);
    private volatile boolean prefilled;
    private volatile String prefillFailure = "";
    private PrefillWork servedWork = PrefillWork.none();
    private PrefillWork inactivePrefillWork = PrefillWork.none();

    private ActiveMember(Member member, TextGenerationSession session) {
      this.member = member;
      this.session = session;
    }

    /** Charges a routed attempt's measured prefill, including a failed one, to served work. */
    private void recordServed(GenerationMetrics before, TextGenerationSession source) {
      GenerationMetrics after;
      try {
        after = source.lastGenerationMetrics();
      } catch (IllegalStateException closed) {
        return;
      }
      if (after == before || !after.available()) {
        return;
      }
      synchronized (this) {
        servedWork = servedWork.plus(after.promptCache(), after.prefill(), !after.successful());
      }
    }

    private synchronized void recordInactivePrefill(PromptCacheMetrics cache, Duration prefill) {
      inactivePrefillWork = inactivePrefillWork.plus(cache, prefill, false);
    }

    private synchronized void recordInactivePrefillFailure() {
      inactivePrefillWork = inactivePrefillWork.plusFailure();
    }

    private synchronized PrefillWork servedWork() {
      return servedWork;
    }

    private synchronized PrefillWork inactivePrefillWork() {
      return inactivePrefillWork;
    }
  }

  private static void closeMembers(Iterable<ActiveMember> members) {
    RuntimeException failure = null;
    for (ActiveMember member : members) {
      try {
        member.session.close();
      } catch (RuntimeException closeFailure) {
        if (failure == null) {
          failure = closeFailure;
        } else {
          failure.addSuppressed(closeFailure);
        }
      }
    }
    if (failure != null) {
      throw failure;
    }
  }

  private static Duration since(long startedNanos) {
    return Duration.ofNanos(Math.max(0, System.nanoTime() - startedNanos));
  }

  private static Duration requireDuration(Duration value, String name) {
    Objects.requireNonNull(value, name);
    if (value.isNegative()) {
      throw new IllegalArgumentException(name + " must not be negative");
    }
    return value;
  }

  private static String requireText(String value, String name) {
    if (value == null || value.isBlank()) {
      throw new IllegalArgumentException(name + " must not be blank");
    }
    return value;
  }
}
