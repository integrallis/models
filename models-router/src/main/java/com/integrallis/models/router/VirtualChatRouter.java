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

import com.integrallis.models.runtime.GenerationMetrics;
import com.integrallis.models.runtime.PromptReuseObservation;
import com.integrallis.models.runtime.chat.ChatMessage;
import com.integrallis.models.runtime.chat.ChatRole;
import com.integrallis.models.runtime.chat.VirtualChatModel;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Function;

/** Adapts the provider-neutral {@link ModelRouter} to an in-process virtual chat session. */
public final class VirtualChatRouter implements VirtualChatModel.Selector {
  private final ModelRouter router;
  private final Function<VirtualChatModel.Turn, RoutingRequest> requestFactory;
  private final Function<VirtualChatModel.Turn, RoutingContinuity> continuityFactory;
  private final Map<String, WorkReservation> reservations = new ConcurrentHashMap<>();
  private final boolean reportCacheReads;

  /** Which cache evidence the default continuity mapping gives the router. */
  public enum CacheEvidence {
    /**
     * Each member's previous prompt length, the original behavior and still the default. It is an
     * unverified hint: an early edit can leave none of it reusable.
     */
    PRIOR_PROMPT_LENGTH,
    /**
     * A read-only observation of each eligible member's reusable prefix for the current turn,
     * rendered and tokenized for that member. Opt-in until real multi-turn qualification compares
     * it with the default; it costs one render and tokenization per eligible member per turn, and
     * the selected member then executes the prompt it prepared.
     */
    OBSERVED_CURRENT_PROMPT,
    /**
     * No cache evidence at all: neither previous prompt lengths nor observations reach the router,
     * so no destination earns cache credit and no cache-affinity or prefill-time term is scored.
     * Turn feedback reports no cache reads either, because the router turns them into a session
     * cache hint for the next turn. It is the cache-credit control of a routing qualification, not
     * a production setting; the execution path still reuses whatever prefix the selected member
     * holds.
     */
    NONE
  }

  /** Routes by the turn's explicit task and the members' previous prompt lengths. */
  public VirtualChatRouter(ModelRouter router) {
    this(router, CacheEvidence.PRIOR_PROMPT_LENGTH);
  }

  /** Routes by the turn's explicit task and the chosen cache evidence. */
  public VirtualChatRouter(ModelRouter router, CacheEvidence evidence) {
    this(
        router,
        VirtualChatRouter::defaultRequest,
        continuity(evidence),
        evidence != CacheEvidence.NONE);
  }

  private static Function<VirtualChatModel.Turn, RoutingContinuity> continuity(
      CacheEvidence evidence) {
    return switch (Objects.requireNonNull(evidence, "evidence")) {
      case PRIOR_PROMPT_LENGTH -> VirtualChatRouter::defaultContinuity;
      case OBSERVED_CURRENT_PROMPT -> VirtualChatRouter::observedContinuity;
      case NONE -> VirtualChatRouter::evidenceFreeContinuity;
    };
  }

  /** Routes with application-supplied request and continuity mappings. */
  public VirtualChatRouter(
      ModelRouter router,
      Function<VirtualChatModel.Turn, RoutingRequest> requestFactory,
      Function<VirtualChatModel.Turn, RoutingContinuity> continuityFactory) {
    this(router, requestFactory, continuityFactory, true);
  }

  private VirtualChatRouter(
      ModelRouter router,
      Function<VirtualChatModel.Turn, RoutingRequest> requestFactory,
      Function<VirtualChatModel.Turn, RoutingContinuity> continuityFactory,
      boolean reportCacheReads) {
    this.router = Objects.requireNonNull(router, "router");
    this.requestFactory = Objects.requireNonNull(requestFactory, "requestFactory");
    this.continuityFactory = Objects.requireNonNull(continuityFactory, "continuityFactory");
    // The router turns reported cache reads into a session cache hint for the next turn, so the
    // cache-credit control must not report them or it would grant the credit it exists to remove.
    this.reportCacheReads = reportCacheReads;
  }

  @Override
  public VirtualChatModel.Selection select(VirtualChatModel.Turn turn) {
    Objects.requireNonNull(turn, "turn");
    RoutingRequest request = Objects.requireNonNull(requestFactory.apply(turn), "routing request");
    RoutingContinuity continuity =
        Objects.requireNonNull(continuityFactory.apply(turn), "routing continuity");
    releaseReservation(turn.sessionId());
    RoutingDecision decision =
        router.routeAndReserve(request, continuity, RoutingRequirements.none());
    decision
        .workReservation()
        .ifPresent(reservation -> reservations.put(turn.sessionId(), reservation));
    return new VirtualChatModel.Selection(
        decision.modelId(),
        decision.explain(),
        Objects.requireNonNullElse(decision.taskType(), ""));
  }

  @Override
  public void recordSuccess(VirtualChatModel.Turn turn, VirtualChatModel.Response response) {
    releaseReservation(turn.sessionId());
    RoutingFeedback.Builder feedback =
        RoutingFeedback.success(response.memberId())
            .sessionId(turn.sessionId())
            .tokenUsage(
                response.metrics().usage().promptTokens(),
                reportCacheReads ? response.metrics().promptCache().cacheReadInputTokens() : 0);
    if (!response.taskType().isBlank()) {
      feedback.taskType(response.taskType());
    }
    response
        .metrics()
        .timeToFirstToken()
        .ifPresent(duration -> feedback.timeToFirstTokenMillis(duration.toMillis()));
    double throughput = response.metrics().decodeTokensPerSecond();
    if (throughput > 0) {
      feedback.tokensPerSecond(throughput);
    }
    GenerationMetrics metrics = response.metrics();
    if (metrics.available() && metrics.successful()) {
      int computed =
          metrics.promptCache().inputTokens() - metrics.promptCache().cacheReadInputTokens();
      feedback.prefill(metrics.prefill().toNanos() / 1.0e6, computed);
      feedback.decodeMillis(metrics.decode().toNanos() / 1.0e6);
    }
    router.record(feedback.build());
  }

  @Override
  public void recordFailure(
      VirtualChatModel.Turn turn, VirtualChatModel.Selection selection, Throwable failure) {
    releaseReservation(turn.sessionId());
    if (!turn.members().isEmpty() && !turn.members().containsKey(selection.memberId())) {
      // The virtual model has no such member, so the model itself never ran and did not fail.
      return;
    }
    RoutingFeedback.Builder feedback =
        RoutingFeedback.failure(selection.memberId()).sessionId(turn.sessionId());
    String taskType = selection.taskType().isBlank() ? turn.taskType() : selection.taskType();
    if (!taskType.isBlank()) {
      feedback.taskType(taskType);
    }
    router.record(feedback.build());
  }

  @Override
  public void closeSession(String sessionId) {
    releaseReservation(sessionId);
    router.closeSession(sessionId);
  }

  private void releaseReservation(String sessionId) {
    WorkReservation reservation = reservations.remove(sessionId);
    if (reservation != null) {
      reservation.release();
    }
  }

  private static RoutingRequest defaultRequest(VirtualChatModel.Turn turn) {
    RoutingRequest.Builder request =
        RoutingRequest.builder(latestUserText(turn.history())).sessionId(turn.sessionId());
    if (!turn.taskType().isBlank()) {
      request.taskType(turn.taskType());
    }
    return request.build();
  }

  private static RoutingContinuity defaultContinuity(VirtualChatModel.Turn turn) {
    RoutingContinuity.Builder continuity =
        RoutingContinuity.builder()
            .contextPortable(true)
            .activeToolLoop(turn.input().role() == ChatRole.TOOL);
    turn.members()
        .forEach((id, state) -> continuity.cachedPrefixTokens(id, state.cachedPromptTokens()));
    return continuity.build();
  }

  private static RoutingContinuity evidenceFreeContinuity(VirtualChatModel.Turn turn) {
    return RoutingContinuity.builder()
        .contextPortable(true)
        .activeToolLoop(turn.input().role() == ChatRole.TOOL)
        .build();
  }

  private static RoutingContinuity observedContinuity(VirtualChatModel.Turn turn) {
    return RoutingContinuity.builder()
        .contextPortable(true)
        .activeToolLoop(turn.input().role() == ChatRole.TOOL)
        .prefixObserver(modelId -> evidence(turn, modelId))
        .build();
  }

  private static Optional<PrefixReuseEvidence> evidence(
      VirtualChatModel.Turn turn, String modelId) {
    if (!turn.members().containsKey(modelId)) {
      return Optional.empty();
    }
    PromptReuseObservation observation = turn.observeReuse(modelId);
    if (!observation.known()) {
      return Optional.empty();
    }
    return Optional.of(
        new PrefixReuseEvidence(
            observation.promptTokens().getAsInt(),
            observation.reusableTokens().getAsInt(),
            observation.elapsed()));
  }

  private static String latestUserText(List<ChatMessage> history) {
    for (int index = history.size() - 1; index >= 0; index--) {
      ChatMessage message = history.get(index);
      if (message.role() == ChatRole.USER) {
        return message.text();
      }
    }
    return history.getLast().text();
  }
}
