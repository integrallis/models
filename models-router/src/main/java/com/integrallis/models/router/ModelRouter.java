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
package com.integrallis.models.router;

import java.time.Clock;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Chooses which model should answer a request, across in-process and hosted models.
 *
 * <p>Hard constraints filter candidates before independently named scorers rank them. Immutable
 * qualification evidence provides the cold-start prior; live availability, load, residency, and
 * explicit call feedback refine it at runtime.
 *
 * <p>Conversation continuity is bounded and evidence-based. The router can retain a warm model or
 * hard-lock an active tool/provider-state turn, but never treats KV tensors as portable between
 * different models.
 *
 * <p>The router selects; it never loads a provider SDK. Use {@link ModelFleet} to associate each
 * candidate with any application-supplied client and execute ordered fallback.
 */
public final class ModelRouter {

  /**
   * The quality a candidate scores on a task nobody has measured it on.
   *
   * <p>Neutral on purpose: half way, so absence neither punishes a catalog that refuses to guess
   * nor rewards one that declares nothing. It is the same convention this router already applies to
   * an unknown residency. A caller that wants absence to be disqualifying says so with {@link
   * RoutingPolicy#withMinimumQuality(double)}, which no unmeasured candidate clears.
   */
  public static final double UNMEASURED_QUALITY_PRIOR = 0.5;

  private final List<ModelCandidate> candidates;
  private final Map<String, ModelCandidate> candidatesById;
  private final TaskClassifier classifier;
  private final RoutingPolicy policy;
  private final AdaptiveRoutingOptions adaptiveOptions;
  private final Clock clock;
  private final List<CandidateFilter> filters;
  private final List<NamedScorer> scorers;
  private final Map<String, MutableModelStatistics> statistics = new ConcurrentHashMap<>();
  private final Map<String, ModelRuntimeState> runtimeStates = new ConcurrentHashMap<>();
  private final Object sessionLock = new Object();
  private final LinkedHashMap<String, SessionState> sessions = new LinkedHashMap<>(16, 0.75f, true);
  private final Object placementLock = new Object();
  private final Map<String, List<WorkReservation>> reservations = new LinkedHashMap<>();

  private ModelRouter(Builder builder) {
    this.candidates = List.copyOf(builder.candidates);
    this.candidatesById = new LinkedHashMap<>();
    for (ModelCandidate candidate : candidates) {
      candidatesById.put(candidate.id(), candidate);
      statistics.put(candidate.id(), new MutableModelStatistics(candidate));
    }
    this.classifier = builder.classifier;
    this.policy = builder.policy;
    this.adaptiveOptions = builder.adaptiveOptions;
    this.clock = builder.clock;
    this.filters = List.copyOf(builder.filters);
    this.scorers = List.copyOf(builder.scorers);
  }

  /** Routes a plain query under the configured policy. */
  public RoutingDecision route(String query) {
    return route(
        RoutingRequest.builder(query).build(),
        policy,
        RoutingContinuity.none(),
        RoutingRequirements.none());
  }

  /** Routes a request under the configured policy. */
  public RoutingDecision route(RoutingRequest request) {
    return route(request, policy, RoutingContinuity.none(), RoutingRequirements.none());
  }

  /** Routes a request with explicit capabilities and a data boundary. */
  public RoutingDecision route(RoutingRequest request, RoutingRequirements requirements) {
    return route(request, policy, RoutingContinuity.none(), requirements);
  }

  /** Routes a request under a one-off policy. */
  public RoutingDecision route(RoutingRequest request, RoutingPolicy override) {
    return route(request, override, RoutingContinuity.none(), RoutingRequirements.none());
  }

  /** Routes a request under the configured policy with explicit continuity evidence. */
  public RoutingDecision route(RoutingRequest request, RoutingContinuity continuity) {
    return route(request, policy, continuity, RoutingRequirements.none());
  }

  /** Routes with continuity plus per-request capabilities and a data boundary. */
  public RoutingDecision route(
      RoutingRequest request, RoutingContinuity continuity, RoutingRequirements requirements) {
    return route(request, policy, continuity, requirements);
  }

  /**
   * Routes with explicit conversation-continuity evidence.
   *
   * <p>An active tool loop or non-portable provider state retains the current model while it is
   * healthy and eligible. Cached-prefix token counts are model-specific affinity evidence only;
   * they are never transferred to another model.
   */
  public RoutingDecision route(
      RoutingRequest request, RoutingPolicy override, RoutingContinuity continuity) {
    return route(request, override, continuity, RoutingRequirements.none());
  }

  /**
   * Routes with policy, continuity, and per-request capability/data-boundary requirements.
   *
   * <p>A decision from this method never charges work to its destination, so it never needs
   * releasing. A caller that executes the decision itself and wants concurrent decisions to see
   * that work uses {@link #routeAndReserve(RoutingRequest, RoutingContinuity,
   * RoutingRequirements)}.
   */
  public RoutingDecision route(
      RoutingRequest request,
      RoutingPolicy override,
      RoutingContinuity continuity,
      RoutingRequirements requirements) {
    return route(request, override, continuity, requirements, false);
  }

  /**
   * Routes and, when estimated-time ranking is enabled, charges the selected destination with the
   * work at once, so concurrent decisions see it.
   *
   * <p>The caller owns {@link RoutingDecision#workReservation()} and must release it in a {@code
   * finally} block once the call completes, fails or is cancelled; an unreleased reservation keeps
   * counting until {@link AdaptiveRoutingOptions#reservationTimeout()}. Without estimated-time
   * ranking no reservation is created.
   */
  public RoutingDecision routeAndReserve(
      RoutingRequest request, RoutingContinuity continuity, RoutingRequirements requirements) {
    return route(request, policy, continuity, requirements, true);
  }

  private RoutingDecision route(
      RoutingRequest request,
      RoutingPolicy override,
      RoutingContinuity continuity,
      RoutingRequirements requirements,
      boolean reserve) {
    Objects.requireNonNull(request, "request");
    Objects.requireNonNull(override, "policy");
    Objects.requireNonNull(continuity, "continuity");
    Objects.requireNonNull(requirements, "requirements");

    if (request.taskType().isEmpty()
        && (override.isLocalOnly() || requirements.dataBoundary().localOnly())
        && !classifier.local()) {
      throw new NoEligibleModelException(
          "local-only data cannot be sent to a remote or undeclared classifier; declare a local classifier or supply the task type");
    }
    String taskType = request.taskType().orElseGet(() -> classifier.classify(request.query()));
    SessionState session = activeSession(request);
    String previousModel = session == null ? null : session.modelId;
    RoutingContinuity effectiveContinuity = mergeContinuity(continuity, session);
    boolean stateLocked =
        (continuity.activeToolLoop() && adaptiveOptions.toolLoopHardLock())
            || (!continuity.contextPortable() && adaptiveOptions.nonPortableContextHardLock());
    String owner = continuity.ownerModelId() != null ? continuity.ownerModelId() : previousModel;
    if (stateLocked && owner == null) {
      throw new NoEligibleModelException(
          "non-portable/tool state requires an owner model or a live session");
    }
    if (stateLocked && previousModel != null && !previousModel.equals(owner)) {
      throw new NoEligibleModelException("declared state owner conflicts with the session model");
    }
    List<ModelCandidate> eligible =
        eligible(request, override, taskType, previousModel, effectiveContinuity, requirements);
    if (stateLocked) {
      String requiredOwner = owner;
      eligible =
          eligible.stream().filter(candidate -> candidate.id().equals(requiredOwner)).toList();
      if (eligible.isEmpty())
        throw new NoEligibleModelException(
            "state owner " + owner + " is unavailable or violates request requirements");
    }
    Map<String, PrefixReuseEvidence> observed = observe(eligible, continuity);
    if (continuity.observesPrefixReuse()) {
      // Verified observations replace every hint: an eligible candidate that could not be observed
      // earns no cache credit rather than credit for a previous prompt's length.
      Map<String, Integer> verified = new LinkedHashMap<>();
      observed.forEach((id, evidence) -> verified.put(id, evidence.reusableTokens()));
      effectiveContinuity =
          new RoutingContinuity(
              continuity.activeToolLoop(),
              continuity.contextPortable(),
              verified,
              continuity.ownerModelId(),
              continuity.prefixObserver());
    }
    if (adaptiveOptions.prefillTimeWeight() <= 0) {
      return rank(
          request,
          override,
          taskType,
          eligible,
          previousModel,
          effectiveContinuity,
          requirements,
          session,
          stateLocked,
          observed,
          null,
          false);
    }
    // Estimate, select and charge atomically so concurrent arrivals see each other's work.
    synchronized (placementLock) {
      return rank(
          request,
          override,
          taskType,
          eligible,
          previousModel,
          effectiveContinuity,
          requirements,
          session,
          stateLocked,
          observed,
          destinationCosts(eligible, observed, clock.instant()),
          reserve);
    }
  }

  private RoutingDecision rank(
      RoutingRequest request,
      RoutingPolicy override,
      String taskType,
      List<ModelCandidate> eligible,
      String previousModel,
      RoutingContinuity effectiveContinuity,
      RoutingRequirements requirements,
      SessionState session,
      boolean stateLocked,
      Map<String, PrefixReuseEvidence> observed,
      Map<String, DestinationCost> costs,
      boolean reserve) {
    Scoring scoring =
        new Scoring(
            request,
            override,
            taskType,
            eligible,
            previousModel,
            effectiveContinuity,
            requirements,
            observed,
            costs);
    List<ScoredCandidate> ranked = new ArrayList<>(eligible.size());
    for (ModelCandidate candidate : eligible) {
      ranked.add(scoring.score(candidate));
    }
    // List.sort is stable, so an exact tie preserves the application's declared fleet order.
    ranked.sort(Comparator.comparingDouble(ScoredCandidate::score).reversed());

    ScoredCandidate selected = ranked.getFirst();
    boolean hardLocked = stateLocked;
    boolean retainedBySwitchMargin = false;
    ScoredCandidate current = find(ranked, previousModel);
    if (current != null && mustPreserveContinuity(effectiveContinuity, session)) {
      selected = current;
      hardLocked = true;
    } else if (current != null
        && selected != current
        && !switchAdvantageIsMaterial(selected, current, session)) {
      selected = current;
      retainedBySwitchMargin = true;
    }

    rememberSelection(request, selected.candidate());
    List<ModelCandidate> fallbacks = new ArrayList<>();
    for (ScoredCandidate scored : ranked) {
      if (scored != selected) {
        fallbacks.add(scored.candidate());
      }
    }
    Map<String, Double> breakdown = new LinkedHashMap<>(selected.breakdown());
    if (hardLocked) {
      breakdown.put("continuity-lock", 1.0);
    } else if (retainedBySwitchMargin) {
      breakdown.put("switch-margin", adaptiveOptions.switchMargin());
    }
    if (costs == null) {
      return new RoutingDecision(
          selected.candidate(), fallbacks, taskType, selected.score(), breakdown);
    }
    WorkReservation reservation = reserve ? reserve(selected.candidate().id(), costs) : null;
    return new RoutingDecision(
        selected.candidate(),
        fallbacks,
        taskType,
        selected.score(),
        breakdown,
        List.copyOf(costs.values()),
        reservation);
  }

  private Map<String, PrefixReuseEvidence> observe(
      List<ModelCandidate> eligible, RoutingContinuity continuity) {
    if (!continuity.observesPrefixReuse()) {
      return Map.of();
    }
    Map<String, PrefixReuseEvidence> observed = new LinkedHashMap<>();
    for (ModelCandidate candidate : eligible) {
      Objects.requireNonNull(
              continuity.prefixObserver().observe(candidate.id()), "prefix observation")
          .ifPresent(evidence -> observed.put(candidate.id(), evidence));
    }
    return observed;
  }

  /** Builds each eligible destination's estimate; the caller holds {@code placementLock}. */
  private Map<String, DestinationCost> destinationCosts(
      List<ModelCandidate> eligible, Map<String, PrefixReuseEvidence> observed, Instant now) {
    Map<String, DestinationCost> costs = new LinkedHashMap<>();
    for (ModelCandidate candidate : eligible) {
      String id = candidate.id();
      List<WorkReservation> live = liveReservations(id, now);
      double pending = 0;
      boolean pendingKnown = true;
      for (WorkReservation reservation : live) {
        if (reservation.estimatedMillis().isEmpty()) {
          pendingKnown = false;
        } else {
          pending += reservation.estimatedMillis().getAsDouble();
        }
      }
      OptionalDouble rate =
          statistics.get(id).prefillMillisPerToken(now, adaptiveOptions.calibrationMaxAge());
      PrefixReuseEvidence evidence = observed.get(id);
      String unknown = "";
      if (evidence == null) {
        unknown = "no verified reuse observation";
      } else if (rate.isEmpty()) {
        unknown = "no fresh prefill measurement";
      } else if (!pendingKnown) {
        unknown = "pending work without an estimate";
      }
      OptionalDouble uncachedMillis =
          evidence != null && rate.isPresent()
              ? OptionalDouble.of(evidence.uncachedTokens() * rate.getAsDouble())
              : OptionalDouble.empty();
      costs.put(
          id,
          new DestinationCost(
              id,
              evidence == null ? OptionalInt.empty() : OptionalInt.of(evidence.reusableTokens()),
              evidence == null ? OptionalInt.empty() : OptionalInt.of(evidence.uncachedTokens()),
              rate,
              uncachedMillis,
              pendingKnown ? OptionalDouble.of(pending) : OptionalDouble.empty(),
              live.size(),
              unknown.isEmpty()
                  ? OptionalDouble.of(pending + uncachedMillis.getAsDouble())
                  : OptionalDouble.empty(),
              evidence == null ? java.time.Duration.ZERO : evidence.observationCost(),
              unknown));
    }
    return costs;
  }

  /** Charges the selected destination; the caller holds {@code placementLock}. */
  private WorkReservation reserve(String modelId, Map<String, DestinationCost> costs) {
    DestinationCost cost = costs.get(modelId);
    OptionalDouble decode =
        statistics.get(modelId).decodeMillis(clock.instant(), adaptiveOptions.calibrationMaxAge());
    OptionalDouble estimate =
        cost != null && cost.uncachedPrefillMillis().isPresent() && decode.isPresent()
            ? OptionalDouble.of(cost.uncachedPrefillMillis().getAsDouble() + decode.getAsDouble())
            : OptionalDouble.empty();
    List<WorkReservation> live =
        reservations.computeIfAbsent(modelId, ignored -> new ArrayList<>());
    WorkReservation[] holder = new WorkReservation[1];
    holder[0] =
        new WorkReservation(
            modelId,
            estimate,
            clock.instant(),
            () -> {
              synchronized (placementLock) {
                live.remove(holder[0]);
              }
            });
    live.add(holder[0]);
    return holder[0];
  }

  /**
   * Charges the destination actually being executed for a reserving decision, such as a fallback.
   * The caller has already released the previous attempt's charge. The estimate reuses the
   * decision's observation of that destination; without one it is unknown.
   */
  WorkReservation chargeFallback(RoutingDecision decision, String modelId) {
    requireCandidate(modelId);
    Map<String, DestinationCost> costs = new LinkedHashMap<>();
    decision.destinationCosts().forEach(cost -> costs.put(cost.modelId(), cost));
    synchronized (placementLock) {
      return reserve(modelId, costs);
    }
  }

  private List<WorkReservation> liveReservations(String modelId, Instant now) {
    List<WorkReservation> live = reservations.get(modelId);
    if (live == null) {
      return List.of();
    }
    live.removeIf(
        reservation ->
            !reservation.created().plus(adaptiveOptions.reservationTimeout()).isAfter(now));
    return List.copyOf(live);
  }

  /** Returns how many routed calls still hold a work reservation on a destination. */
  public int pendingReservations(String modelId) {
    requireCandidate(modelId);
    synchronized (placementLock) {
      return liveReservations(modelId, clock.instant()).size();
    }
  }

  /** Returns the immutable candidate descriptors configured on this router. */
  public List<ModelCandidate> candidates() {
    return candidates;
  }

  /** Replaces the latest operational state for one candidate. */
  public void updateRuntimeState(String modelId, ModelRuntimeState state) {
    requireCandidate(modelId);
    runtimeStates.put(modelId, Objects.requireNonNull(state, "state"));
  }

  /** Removes operational state so the candidate uses qualification priors again. */
  public void clearRuntimeState(String modelId) {
    requireCandidate(modelId);
    runtimeStates.remove(modelId);
  }

  /** Records an explicit call outcome and any genuine TTFT/throughput/cache measurements. */
  public void record(RoutingFeedback feedback) {
    Objects.requireNonNull(feedback, "feedback");
    MutableModelStatistics model = statistics.get(feedback.modelId());
    if (model == null) {
      throw new IllegalArgumentException("unknown candidate id: " + feedback.modelId());
    }
    model.record(feedback, adaptiveOptions, clock.instant());
    feedback.sessionId().ifPresent(sessionId -> recordSessionFeedback(sessionId, feedback));
  }

  /** Returns the effective model status used for routing. */
  public Optional<RoutingModelStatus> status(String modelId) {
    MutableModelStatistics model = statistics.get(modelId);
    if (model == null) {
      return Optional.empty();
    }
    return Optional.of(model.snapshot(modelId, runtimeState(modelId), clock.instant()));
  }

  /** Explicitly ends a conversation and releases its affinity/cache accounting state. */
  public boolean closeSession(String sessionId) {
    Objects.requireNonNull(sessionId, "sessionId");
    synchronized (sessionLock) {
      return sessions.remove(sessionId) != null;
    }
  }

  /** Clears all conversation routing state. */
  public void clearSessions() {
    synchronized (sessionLock) {
      sessions.clear();
    }
  }

  /** Returns the number of live bounded session entries. */
  public int activeSessionCount() {
    synchronized (sessionLock) {
      evictExpiredSessions(clock.instant());
      return sessions.size();
    }
  }

  private List<ModelCandidate> eligible(
      RoutingRequest request,
      RoutingPolicy override,
      String taskType,
      String previousModel,
      RoutingContinuity continuity,
      RoutingRequirements requirements) {
    List<ModelCandidate> eligible = new ArrayList<>();
    LinkedHashSet<String> rejections = new LinkedHashSet<>();
    Instant now = clock.instant();
    for (ModelCandidate candidate : candidates) {
      ModelRuntimeState runtime = runtimeState(candidate.id());
      RoutingModelStatus status =
          statistics.get(candidate.id()).snapshot(candidate.id(), runtime, now);
      if (!runtime.available()) {
        rejections.add(candidate.id() + " is unavailable");
        continue;
      }
      if (status.coolingDown()) {
        rejections.add(candidate.id() + " is cooling down after repeated failures");
        continue;
      }
      if ((override.isLocalOnly() || requirements.dataBoundary().localOnly())
          && !candidate.local()) {
        rejections.add("policy is local-only");
        continue;
      }
      if (!candidate.capabilities().containsAll(requirements.requiredCapabilities())) {
        rejections.add(
            "no model declares required capabilities " + requirements.requiredCapabilities());
        continue;
      }
      if (!candidate.features().containsAll(requirements.requiredFeatures())) {
        rejections.add("no model declares required features " + requirements.requiredFeatures());
        continue;
      }
      if (candidate.features().stream().anyMatch(requirements.excludedFeatures()::contains)) {
        rejections.add("every model declares an excluded feature");
        continue;
      }
      if (candidate.contextWindow() < request.estimatedTokens()) {
        rejections.add("no model has a context window of " + request.estimatedTokens() + " tokens");
        continue;
      }
      // The floor the caller declared, which is a different question from whether this one prompt
      // fits. Traffic that grows inside one model -- a tool-call loop appending each result, a
      // session accumulating a transcript -- passes the check above on its first turn and fails
      // later, and the request that fails is not the request that chose the model.
      if (candidate.contextWindow() < requirements.minimumContextWindow()) {
        rejections.add(
            "no model has a context window of at least the required "
                + requirements.minimumContextWindow()
                + " tokens");
        continue;
      }
      if (taskType != null && !candidate.tags().isEmpty() && !candidate.tags().contains(taskType)) {
        rejections.add("no model declares the " + taskType + " tag");
        continue;
      }
      if (override.minimumQuality().isPresent()) {
        // A floor fails closed on an unmeasured candidate, and says which it is. Treating absence
        // as zero gave the right verdict for the wrong reason, and the reason is what an operator
        // acts on: "nobody measured this model on this task" is fixed by measuring, and "it scored
        // below the floor" is fixed by routing elsewhere.
        OptionalDouble measured = candidate.measuredQualityFor(taskType);
        if (measured.isEmpty()) {
          rejections.add(
              "no model has a measured quality for "
                  + (taskType == null ? "any task" : taskType)
                  + " to compare against the floor of "
                  + override.minimumQuality().getAsDouble());
          continue;
        }
        if (measured.getAsDouble() < override.minimumQuality().getAsDouble()) {
          rejections.add(
              "no model reaches the quality floor of " + override.minimumQuality().getAsDouble());
          continue;
        }
      }
      if (override.maximumCostPerMillionTokens().isPresent()
          && candidate.blendedCostPerMillionTokens()
              > override.maximumCostPerMillionTokens().getAsDouble()) {
        rejections.add(
            "no model costs at most " + override.maximumCostPerMillionTokens().getAsDouble());
        continue;
      }
      if (override.maximumTimeToFirstTokenMillis().isPresent()
          && status.timeToFirstTokenMillis()
              > override.maximumTimeToFirstTokenMillis().getAsDouble()) {
        rejections.add(
            "no model answers within "
                + override.maximumTimeToFirstTokenMillis().getAsDouble()
                + "ms");
        continue;
      }
      RoutingEvaluation evaluation =
          new RoutingEvaluation(
              request,
              override,
              taskType,
              candidate,
              candidates,
              status,
              previousModel,
              continuity,
              requirements);
      Optional<String> customRejection = customRejection(evaluation);
      if (customRejection.isPresent()) {
        rejections.add(customRejection.orElseThrow());
        continue;
      }
      eligible.add(candidate);
    }
    if (eligible.isEmpty()) {
      throw new NoEligibleModelException(
          rejections.isEmpty() ? "no candidates were registered" : String.join("; ", rejections));
    }
    return eligible;
  }

  private Optional<String> customRejection(RoutingEvaluation evaluation) {
    for (CandidateFilter filter : filters) {
      Optional<String> rejection =
          Objects.requireNonNull(filter.rejection(evaluation), "filter result");
      if (rejection.isPresent()) {
        return rejection;
      }
    }
    return Optional.empty();
  }

  private boolean mustPreserveContinuity(RoutingContinuity continuity, SessionState session) {
    if (session == null) {
      return false;
    }
    if (continuity.activeToolLoop() && adaptiveOptions.toolLoopHardLock()) {
      return true;
    }
    if (!continuity.contextPortable() && adaptiveOptions.nonPortableContextHardLock()) {
      return true;
    }
    return session.turns < adaptiveOptions.minimumTurnsBeforeSwitch();
  }

  private boolean switchAdvantageIsMaterial(
      ScoredCandidate challenger, ScoredCandidate current, SessionState session) {
    if (session == null) {
      return true;
    }
    return challenger.score() - current.score() > adaptiveOptions.switchMargin();
  }

  private SessionState activeSession(RoutingRequest request) {
    if (request.session().isEmpty()) {
      return null;
    }
    String sessionId = request.session().orElseThrow();
    Instant now = clock.instant();
    synchronized (sessionLock) {
      evictExpiredSessions(now);
      SessionState state = sessions.get(sessionId);
      return state == null ? null : state.snapshot();
    }
  }

  private void rememberSelection(RoutingRequest request, ModelCandidate selected) {
    request
        .session()
        .ifPresent(
            sessionId -> {
              Instant now = clock.instant();
              synchronized (sessionLock) {
                SessionState state = sessions.get(sessionId);
                if (state == null) {
                  state = new SessionState(selected.id(), now);
                  sessions.put(sessionId, state);
                } else {
                  if (!state.modelId.equals(selected.id())) {
                    state.modelId = selected.id();
                    state.cachedInputTokens = 0;
                  }
                  state.lastSeen = now;
                }
                state.turns++;
                enforceSessionBound();
              }
            });
  }

  private void recordSessionFeedback(String sessionId, RoutingFeedback feedback) {
    Instant now = clock.instant();
    synchronized (sessionLock) {
      evictExpiredSessions(now);
      SessionState state = sessions.get(sessionId);
      if (state == null) {
        state = new SessionState(feedback.modelId(), now);
        sessions.put(sessionId, state);
      }
      if (feedback.successful() && !state.modelId.equals(feedback.modelId())) {
        state.modelId = feedback.modelId();
      }
      if (feedback.promptTokens().isPresent()) {
        state.cachedInputTokens = feedback.cachedInputTokens().orElse(0);
      }
      state.lastSeen = now;
      enforceSessionBound();
    }
  }

  private RoutingContinuity mergeContinuity(RoutingContinuity supplied, SessionState session) {
    if (supplied.observesPrefixReuse() || session == null || session.cachedInputTokens <= 0) {
      return supplied;
    }
    Map<String, Integer> cache = new LinkedHashMap<>(supplied.cachedPrefixTokens());
    cache.putIfAbsent(session.modelId, session.cachedInputTokens);
    return new RoutingContinuity(
        supplied.activeToolLoop(),
        supplied.contextPortable(),
        cache,
        supplied.ownerModelId(),
        supplied.prefixObserver());
  }

  private void evictExpiredSessions(Instant now) {
    if (adaptiveOptions.sessionIdleTimeout().isZero()) {
      sessions.clear();
      return;
    }
    sessions
        .entrySet()
        .removeIf(
            entry ->
                !entry.getValue().lastSeen.plus(adaptiveOptions.sessionIdleTimeout()).isAfter(now));
  }

  private void enforceSessionBound() {
    while (sessions.size() > adaptiveOptions.maximumSessions()) {
      String eldest = sessions.keySet().iterator().next();
      sessions.remove(eldest);
    }
  }

  private ModelRuntimeState runtimeState(String modelId) {
    return runtimeStates.getOrDefault(modelId, ModelRuntimeState.unknown());
  }

  private void requireCandidate(String modelId) {
    Objects.requireNonNull(modelId, "modelId");
    if (!candidatesById.containsKey(modelId)) {
      throw new IllegalArgumentException("unknown candidate id: " + modelId);
    }
  }

  private static ScoredCandidate find(List<ScoredCandidate> ranked, String modelId) {
    if (modelId == null) {
      return null;
    }
    for (ScoredCandidate candidate : ranked) {
      if (candidate.candidate().id().equals(modelId)) {
        return candidate;
      }
    }
    return null;
  }

  /** Starts a router over every model the installed catalogs report. */
  public static Builder discoverLocal() {
    return discoverLocal(false);
  }

  /** Starts a router over installed catalogs, optionally including on-device intelligence. */
  public static Builder discoverLocal(boolean includeOnDeviceIntelligence) {
    return builder().candidates(CatalogDiscovery.discover(includeOnDeviceIntelligence));
  }

  /** Starts building a router with no candidates registered. */
  boolean classifierIsLocal() {
    return classifier.local();
  }

  public static Builder builder() {
    return new Builder();
  }

  private final class Scoring {
    private final RoutingRequest request;
    private final RoutingPolicy policy;
    private final String taskType;
    private final List<ModelCandidate> eligible;
    private final String previousModel;
    private final RoutingContinuity continuity;
    private final RoutingRequirements requirements;
    private final double minCost;
    private final double maxCost;
    private final long minTtft;
    private final long maxTtft;
    private final int minQueue;
    private final int maxQueue;
    private final boolean hasQueueEvidence;
    private final boolean hasResidencyEvidence;
    private final boolean hasCacheEvidence;
    private final Map<String, PrefixReuseEvidence> observed;
    private final Map<String, DestinationCost> costs;
    private final boolean timeRanking;
    private final double minimumEstimatedMillis;
    private final boolean anyPending;

    private Scoring(
        RoutingRequest request,
        RoutingPolicy policy,
        String taskType,
        List<ModelCandidate> eligible,
        String previousModel,
        RoutingContinuity continuity,
        RoutingRequirements requirements,
        Map<String, PrefixReuseEvidence> observed,
        Map<String, DestinationCost> costs) {
      this.observed = observed;
      this.costs = costs;
      this.anyPending =
          costs != null && costs.values().stream().anyMatch(cost -> cost.pendingRequests() > 0);
      this.timeRanking = costs != null && costs.values().stream().allMatch(DestinationCost::known);
      this.minimumEstimatedMillis =
          timeRanking
              ? costs.values().stream()
                  .mapToDouble(cost -> cost.estimatedMillis().getAsDouble())
                  .min()
                  .orElse(0)
              : 0;
      this.request = request;
      this.policy = policy;
      this.taskType = taskType;
      this.eligible = eligible;
      this.previousModel = previousModel;
      this.continuity = continuity;
      this.requirements = requirements;
      double lowCost = Double.MAX_VALUE;
      double highCost = 0;
      long lowTtft = Long.MAX_VALUE;
      long highTtft = 0;
      int lowQueue = Integer.MAX_VALUE;
      int highQueue = 0;
      boolean queueEvidence = false;
      boolean residencyEvidence = false;
      for (ModelCandidate candidate : eligible) {
        RoutingModelStatus status = status(candidate.id()).orElseThrow();
        lowCost = Math.min(lowCost, candidate.blendedCostPerMillionTokens());
        highCost = Math.max(highCost, candidate.blendedCostPerMillionTokens());
        lowTtft = Math.min(lowTtft, status.timeToFirstTokenMillis());
        highTtft = Math.max(highTtft, status.timeToFirstTokenMillis());
        ModelRuntimeState runtime = status.runtimeState();
        residencyEvidence |= runtime.resident().isPresent();
        OptionalInt depth = queueDepth(candidate.id(), runtime);
        if (depth.isPresent()) {
          queueEvidence = true;
          lowQueue = Math.min(lowQueue, depth.getAsInt());
          highQueue = Math.max(highQueue, depth.getAsInt());
        }
      }
      this.minCost = lowCost;
      this.maxCost = highCost;
      this.minTtft = lowTtft;
      this.maxTtft = highTtft;
      this.minQueue = queueEvidence ? lowQueue : 0;
      this.maxQueue = queueEvidence ? highQueue : 0;
      this.hasQueueEvidence = queueEvidence;
      this.hasResidencyEvidence = residencyEvidence;
      this.hasCacheEvidence =
          continuity.cachedPrefixTokens().values().stream().anyMatch(value -> value > 0);
    }

    /**
     * Returns reported queue depth plus, when estimated-time ranking is enabled, assignments that
     * still hold a reservation, so rapid arrivals see each other even without a measured rate.
     */
    private OptionalInt queueDepth(String modelId, ModelRuntimeState runtime) {
      if (!anyPending) {
        return runtime.queueDepth();
      }
      // The router's own in-flight count is known for every destination, including zero.
      return OptionalInt.of(runtime.queueDepth().orElse(0) + costs.get(modelId).pendingRequests());
    }

    private ScoredCandidate score(ModelCandidate candidate) {
      RoutingModelStatus status = status(candidate.id()).orElseThrow();
      OptionalDouble measuredQuality = candidate.measuredQualityFor(taskType);
      double totalWeight =
          policy.costWeight()
              + policy.qualityWeight()
              + policy.latencyWeight()
              + policy.localityWeight();
      if (hasCacheEvidence && !timeRanking) {
        totalWeight += adaptiveOptions.cacheAffinityWeight();
      }
      if (hasResidencyEvidence) {
        totalWeight += adaptiveOptions.residencyWeight();
      }
      if (hasQueueEvidence && !timeRanking) {
        totalWeight += adaptiveOptions.loadWeight();
      }
      if (timeRanking) {
        totalWeight += adaptiveOptions.prefillTimeWeight();
      }
      for (NamedScorer scorer : scorers) {
        totalWeight += scorer.weight();
      }
      if (totalWeight <= 0) {
        totalWeight = 1.0;
      }

      Map<String, Double> parts = new LinkedHashMap<>();
      parts.put("cost", policy.costWeight() / totalWeight * cheapness(candidate));
      // An unmeasured task scores the neutral prior, under its own key, and never the zero it used
      // to score. Three behaviours were tried against the tests beside this: zero punishes an
      // honest catalog, which is what taught one operator to invent quality numbers that turned
      // out to be 16 to 35 points optimistic when they were measured on 2026-10-20; dropping the
      // term renormalises the others upward, which rewards absence instead; a neutral prior does
      // neither, and is what this router already does for an unknown residency a few lines below.
      //
      // The prior is not a claim about the model, and the separate key says so: a reader of
      // scoreBreakdown() can see that the number came from nobody measuring rather than from a
      // measurement. Demanding evidence is a different lever -- RoutingPolicy.withMinimumQuality
      // refuses an unmeasured candidate outright.
      // One key, the one that already existed. An earlier attempt emitted a second key named
      // quality-unmeasured, which meant reserving a name that had been legal for every prior
      // release -- so a fleet with a scorer by that name stopped booting on a patch upgrade. The
      // distinction is available without inventing a key: ModelCandidate.measuredQualityFor is
      // typed and says whether a measurement exists.
      parts.put(
          "quality",
          policy.qualityWeight()
              / totalWeight
              * measuredQuality.orElse(
                  policy.unmeasuredQuality() == RoutingPolicy.UnmeasuredQuality.ZERO
                      ? 0.0
                      : UNMEASURED_QUALITY_PRIOR));
      parts.put("latency", policy.latencyWeight() / totalWeight * quickness(status));
      parts.put(
          "locality", policy.localityWeight() / totalWeight * (candidate.local() ? 1.0 : 0.0));
      if (hasCacheEvidence && !timeRanking) {
        parts.put(
            "cache-affinity",
            adaptiveOptions.cacheAffinityWeight() / totalWeight * cacheAffinity(candidate));
      }
      if (timeRanking) {
        // Time already folds in both warmth (uncached tokens) and load (pending work), so it
        // replaces the token-count and queue-depth terms instead of being added to them.
        double estimated = costs.get(candidate.id()).estimatedMillis().getAsDouble();
        parts.put(
            "prefill-time",
            adaptiveOptions.prefillTimeWeight()
                / totalWeight
                * ((minimumEstimatedMillis + 1.0) / (estimated + 1.0)));
      }
      if (hasResidencyEvidence) {
        double resident =
            status.runtimeState().resident().map(value -> value ? 1.0 : 0.0).orElse(0.5);
        parts.put("residency", adaptiveOptions.residencyWeight() / totalWeight * resident);
      }
      if (hasQueueEvidence && !timeRanking) {
        parts.put(
            "load",
            adaptiveOptions.loadWeight()
                / totalWeight
                * queueAvailability(queueDepth(candidate.id(), status.runtimeState())));
      }
      RoutingEvaluation evaluation =
          new RoutingEvaluation(
              request,
              policy,
              taskType,
              candidate,
              eligible,
              status,
              previousModel,
              continuity,
              requirements);
      for (NamedScorer scorer : scorers) {
        double value = scorer.scorer().score(evaluation);
        if (!Double.isFinite(value) || value < 0 || value > 1) {
          throw new IllegalArgumentException(
              "scorer " + scorer.name() + " returned " + value + "; expected [0, 1]");
        }
        parts.put(scorer.name(), scorer.weight() / totalWeight * value);
      }
      double reliability = reliability(status);
      parts.put("availability", reliability);
      double merit =
          parts.entrySet().stream()
              .filter(entry -> !entry.getKey().equals("availability"))
              .mapToDouble(Map.Entry::getValue)
              .sum();
      return new ScoredCandidate(candidate, clamp(merit * reliability), parts);
    }

    private double reliability(RoutingModelStatus status) {
      double sharpness = policy.availabilityWeight() * 10.0;
      return sharpness <= 0 ? 1.0 : Math.pow(status.successRate(), sharpness);
    }

    private double cheapness(ModelCandidate candidate) {
      if (maxCost - minCost < 1.0e-9) {
        return 1.0;
      }
      return 1.0 - (candidate.blendedCostPerMillionTokens() - minCost) / (maxCost - minCost);
    }

    private double quickness(RoutingModelStatus status) {
      if (maxTtft == minTtft) {
        return 1.0;
      }
      return 1.0
          - (double) (status.timeToFirstTokenMillis() - minTtft) / (double) (maxTtft - minTtft);
    }

    private double queueAvailability(OptionalInt depth) {
      if (depth.isEmpty()) {
        return 0.5;
      }
      if (maxQueue == minQueue) {
        return 1.0;
      }
      return 1.0 - (double) (depth.getAsInt() - minQueue) / (double) (maxQueue - minQueue);
    }

    private double cacheAffinity(ModelCandidate candidate) {
      int cached = continuity.cachedPrefixTokens().getOrDefault(candidate.id(), 0);
      if (cached == 0) {
        return 0;
      }
      PrefixReuseEvidence evidence = observed.get(candidate.id());
      if (evidence != null && evidence.promptTokens() > 0) {
        // The fraction of this candidate's own prompt it can restore, in its own tokens.
        return clamp((double) evidence.reusableTokens() / evidence.promptTokens());
      }
      int promptTokens = request.estimatedTokens();
      if (promptTokens > 0) {
        return clamp((double) cached / promptTokens);
      }
      int maximum =
          continuity.cachedPrefixTokens().values().stream()
              .mapToInt(Integer::intValue)
              .max()
              .orElse(1);
      return (double) cached / maximum;
    }
  }

  private static double clamp(double value) {
    return Math.max(0.0, Math.min(1.0, value));
  }

  private record NamedScorer(String name, double weight, CandidateScorer scorer) {}

  private record ScoredCandidate(
      ModelCandidate candidate, double score, Map<String, Double> breakdown) {}

  private static final class SessionState {
    private String modelId;
    private Instant lastSeen;
    private int turns;
    private int cachedInputTokens;

    private SessionState(String modelId, Instant lastSeen) {
      this.modelId = modelId;
      this.lastSeen = lastSeen;
    }

    private SessionState snapshot() {
      SessionState copy = new SessionState(modelId, lastSeen);
      copy.turns = turns;
      copy.cachedInputTokens = cachedInputTokens;
      return copy;
    }
  }

  private static final class MutableModelStatistics {
    private double successRate;
    private double timeToFirstTokenMillis;
    private double tokensPerSecond;
    private int consecutiveFailures;
    private Instant cooldownUntil;
    private double prefillMillisPerToken = Double.NaN;
    private double decodeMillis = Double.NaN;
    private Instant calibratedAt;

    private MutableModelStatistics(ModelCandidate candidate) {
      this.successRate = candidate.successRate();
      this.timeToFirstTokenMillis = candidate.timeToFirstTokenMillis();
      this.tokensPerSecond = candidate.tokensPerSecond();
    }

    private synchronized void record(
        RoutingFeedback feedback, AdaptiveRoutingOptions options, Instant now) {
      double weight = options.feedbackWeight();
      successRate = (1.0 - weight) * successRate + weight * (feedback.successful() ? 1.0 : 0.0);
      if (feedback.successful()) {
        consecutiveFailures = 0;
        cooldownUntil = null;
      } else {
        consecutiveFailures++;
        if (consecutiveFailures >= options.consecutiveFailuresBeforeCooldown()) {
          cooldownUntil = now.plus(options.failureCooldown());
        }
      }
      if (feedback.timeToFirstTokenMillis().isPresent()) {
        timeToFirstTokenMillis =
            (1.0 - weight) * timeToFirstTokenMillis
                + weight * feedback.timeToFirstTokenMillis().getAsLong();
      }
      if (feedback.tokensPerSecond().isPresent()) {
        tokensPerSecond =
            (1.0 - weight) * tokensPerSecond + weight * feedback.tokensPerSecond().getAsDouble();
      }
      if (feedback.successful()
          && feedback.prefillMillis().isPresent()
          && feedback.computedPromptTokens().orElse(0) > 0
          && feedback.decodeMillis().isPresent()) {
        double rate =
            feedback.prefillMillis().getAsDouble() / feedback.computedPromptTokens().getAsInt();
        prefillMillisPerToken =
            Double.isNaN(prefillMillisPerToken)
                ? rate
                : (1.0 - weight) * prefillMillisPerToken + weight * rate;
        double decode = feedback.decodeMillis().getAsDouble();
        decodeMillis =
            Double.isNaN(decodeMillis) ? decode : (1.0 - weight) * decodeMillis + weight * decode;
        calibratedAt = now;
      }
    }

    private synchronized OptionalDouble prefillMillisPerToken(Instant now, java.time.Duration age) {
      return fresh(now, age) ? OptionalDouble.of(prefillMillisPerToken) : OptionalDouble.empty();
    }

    private synchronized OptionalDouble decodeMillis(Instant now, java.time.Duration age) {
      return fresh(now, age) ? OptionalDouble.of(decodeMillis) : OptionalDouble.empty();
    }

    private boolean fresh(Instant now, java.time.Duration age) {
      return calibratedAt != null && calibratedAt.plus(age).isAfter(now);
    }

    private synchronized RoutingModelStatus snapshot(
        String modelId, ModelRuntimeState runtimeState, Instant now) {
      return new RoutingModelStatus(
          modelId,
          clamp(successRate),
          Math.max(0, Math.round(timeToFirstTokenMillis)),
          Math.max(Double.MIN_NORMAL, tokensPerSecond),
          consecutiveFailures,
          cooldownUntil != null && cooldownUntil.isAfter(now),
          runtimeState);
    }
  }

  /** Fluent builder. */
  public static final class Builder {
    private List<ModelCandidate> candidates = List.of();
    private TaskClassifier classifier = TaskClassifier.none();
    private RoutingPolicy policy = RoutingPolicy.BALANCED;
    private AdaptiveRoutingOptions adaptiveOptions = AdaptiveRoutingOptions.defaults();
    private Clock clock = Clock.systemUTC();
    private final List<CandidateFilter> filters = new ArrayList<>();
    private final List<NamedScorer> scorers = new ArrayList<>();

    private Builder() {}

    public Builder candidates(List<ModelCandidate> value) {
      this.candidates = List.copyOf(Objects.requireNonNull(value, "candidates"));
      return this;
    }

    public Builder classifier(TaskClassifier value) {
      this.classifier = Objects.requireNonNull(value, "classifier");
      return this;
    }

    public Builder policy(RoutingPolicy value) {
      this.policy = Objects.requireNonNull(value, "policy");
      return this;
    }

    public Builder adaptiveOptions(AdaptiveRoutingOptions value) {
      this.adaptiveOptions = Objects.requireNonNull(value, "adaptiveOptions");
      return this;
    }

    public Builder filter(CandidateFilter value) {
      filters.add(Objects.requireNonNull(value, "filter"));
      return this;
    }

    public Builder scorer(String name, double weight, CandidateScorer scorer) {
      if (name == null || name.isBlank()) {
        throw new IllegalArgumentException("scorer name must not be blank");
      }
      if (!Double.isFinite(weight) || weight <= 0) {
        throw new IllegalArgumentException("scorer weight must be finite and positive");
      }
      scorers.add(new NamedScorer(name, weight, Objects.requireNonNull(scorer, "scorer")));
      return this;
    }

    /** Supplies a clock for deterministic simulations and session-lifecycle tests. */
    public Builder clock(Clock value) {
      this.clock = Objects.requireNonNull(value, "clock");
      return this;
    }

    public ModelRouter build() {
      if (candidates.isEmpty()) {
        throw new IllegalArgumentException("at least one candidate model is required");
      }
      LinkedHashSet<String> ids = new LinkedHashSet<>();
      for (ModelCandidate candidate : candidates) {
        if (!ids.add(candidate.id())) {
          throw new IllegalArgumentException("duplicate candidate id: " + candidate.id());
        }
      }
      LinkedHashSet<String> scorerNames = new LinkedHashSet<>();
      for (NamedScorer scorer : scorers) {
        if (!scorerNames.add(scorer.name())) {
          throw new IllegalArgumentException("duplicate scorer name: " + scorer.name());
        }
        if (ReservedNames.ALL.contains(scorer.name())) {
          throw new IllegalArgumentException("reserved scorer name: " + scorer.name());
        }
        // Reserved only when the opt-in ranking that emits it is enabled, so no existing fleet's
        // scorer name becomes illegal on upgrade.
        if (adaptiveOptions.prefillTimeWeight() > 0 && scorer.name().equals("prefill-time")) {
          throw new IllegalArgumentException(
              "scorer name prefill-time is reserved while estimated-time ranking is enabled");
        }
      }
      return new ModelRouter(this);
    }
  }

  private static final class ReservedNames {
    private static final Set<String> ALL =
        Set.of(
            "cost",
            "quality",
            "latency",
            "locality",
            "availability",
            "cache-affinity",
            "residency",
            "load",
            "continuity-lock",
            "switch-margin",
            "fallback");

    private ReservedNames() {}
  }
}
