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

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.models.runtime.PromptCacheMetrics;
import com.integrallis.models.runtime.PromptReuseObservation;
import com.integrallis.models.runtime.chat.ChatMessage;
import com.integrallis.models.runtime.chat.VirtualChatModel;
import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.time.ZoneId;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;

/**
 * Current-prompt evidence and the opt-in estimated-time ranking. Synthetic scorer inputs: these
 * tests establish selection behavior only, never a latency benefit.
 */
class PrefillCostRoutingTest {
  private static final RoutingRequest REQUEST =
      RoutingRequest.builder("next turn").taskType("chat").build();

  @Test
  void anIdleWarmDestinationWinsUntilItsPendingWorkOutweighsTheSavedPrefill() {
    ModelRouter router = timeRouter(new MutableClock(), "warm", "cold");
    calibrate(router, "warm", 1.0, 4_000);
    calibrate(router, "cold", 1.0, 4_000);
    RoutingContinuity continuity =
        observing(Map.of("warm", evidence(1_000, 900), "cold", evidence(1_000, 0)));

    RoutingDecision idle = router.routeAndReserve(REQUEST, continuity, RoutingRequirements.none());
    RoutingDecision busy = router.routeAndReserve(REQUEST, continuity, RoutingRequirements.none());

    assertThat(idle.modelId()).isEqualTo("warm");
    assertThat(cost(idle, "warm").estimatedMillis()).hasValue(100.0);
    assertThat(cost(idle, "cold").estimatedMillis()).hasValue(1_000.0);
    // The first request charged warm 100 ms of prefill plus 4 s of measured decode.
    assertThat(cost(busy, "warm").pendingMillis()).hasValue(4_100.0);
    assertThat(cost(busy, "warm").pendingRequests()).isOne();
    assertThat(busy.modelId()).isEqualTo("cold");
    assertThat(busy.scoreBreakdown()).containsKey("prefill-time").doesNotContainKey("load");
    assertThat(busy.explain()).contains("warm est 4200.0ms").contains("cold est 1000.0ms");
  }

  @Test
  void tokenCountsFromDifferentTokenizersAndHardwareAreComparedAsTime() {
    // "slow" restores half of a 2,000-token rendering at 2 ms/token; "fast" renders the same turn
    // in 600 tokens of its own vocabulary and restores none of it, at 1 ms/token.
    Map<String, PrefixReuseEvidence> observed =
        Map.of("slow", evidence(2_000, 1_000), "fast", evidence(600, 0));
    ModelRouter tokenCounts = router(new MutableClock(), 0.0, "slow", "fast");
    ModelRouter time = timeRouter(new MutableClock(), "slow", "fast");
    for (ModelRouter router : List.of(tokenCounts, time)) {
      calibrate(router, "slow", 2.0, 100);
      calibrate(router, "fast", 1.0, 100);
    }

    assertThat(
            tokenCounts
                .routeAndReserve(REQUEST, observing(observed), RoutingRequirements.none())
                .modelId())
        .isEqualTo("slow");
    RoutingDecision decision =
        time.routeAndReserve(REQUEST, observing(observed), RoutingRequirements.none());
    assertThat(decision.modelId()).isEqualTo("fast");
    assertThat(cost(decision, "slow").estimatedMillis()).hasValue(2_000.0);
    assertThat(cost(decision, "fast").estimatedMillis()).hasValue(600.0);
  }

  @Test
  void absentOrStaleMeasurementsAreUnknownAndKeepTheConservativePolicy() {
    MutableClock clock = new MutableClock();
    ModelRouter router = timeRouter(clock, "measured", "unmeasured");
    calibrate(router, "measured", 1.0, 100);
    RoutingContinuity continuity =
        observing(Map.of("measured", evidence(1_000, 0), "unmeasured", evidence(1_000, 800)));

    RoutingDecision absent =
        router.routeAndReserve(REQUEST, continuity, RoutingRequirements.none());
    absent.workReservation().orElseThrow().release();

    assertThat(cost(absent, "unmeasured").known()).isFalse();
    assertThat(cost(absent, "unmeasured").unknownReason())
        .isEqualTo("no fresh prefill measurement");
    assertThat(cost(absent, "unmeasured").estimatedMillis()).isEmpty();
    assertThat(absent.scoreBreakdown())
        .doesNotContainKey("prefill-time")
        .containsKey("cache-affinity");
    assertThat(absent.modelId()).isEqualTo("unmeasured");
    assertThat(absent.explain()).contains("unmeasured unknown (no fresh prefill measurement)");

    calibrate(router, "unmeasured", 1.0, 100);
    clock.advance(Duration.ofMinutes(11));
    RoutingDecision stale = router.routeAndReserve(REQUEST, continuity, RoutingRequirements.none());
    assertThat(stale.destinationCosts()).noneMatch(DestinationCost::known);
    assertThat(stale.scoreBreakdown()).doesNotContainKey("prefill-time");
  }

  @Test
  void anUnobservedDestinationIsUnknownRatherThanCold() {
    ModelRouter router = timeRouter(new MutableClock(), "observed", "unobserved");
    calibrate(router, "observed", 1.0, 100);
    calibrate(router, "unobserved", 1.0, 100);

    RoutingDecision decision =
        router.routeAndReserve(
            REQUEST, observing(Map.of("observed", evidence(1_000, 0))), RoutingRequirements.none());

    assertThat(cost(decision, "unobserved").unknownReason())
        .isEqualTo("no verified reuse observation");
    assertThat(cost(decision, "unobserved").reusableTokens()).isEmpty();
    assertThat(decision.scoreBreakdown()).doesNotContainKey("prefill-time");
  }

  @Test
  void rapidConcurrentArrivalsSpreadInsteadOfHerding() throws Exception {
    for (boolean calibrated : List.of(false, true)) {
      ModelRouter router = timeRouter(new MutableClock(), "first", "second");
      if (calibrated) {
        calibrate(router, "first", 1.0, 100);
        calibrate(router, "second", 1.0, 100);
      }
      RoutingContinuity continuity =
          observing(Map.of("first", evidence(100, 0), "second", evidence(100, 0)));
      int arrivals = 8;
      CountDownLatch start = new CountDownLatch(1);
      ExecutorService pool = Executors.newFixedThreadPool(arrivals);
      try {
        List<Future<RoutingDecision>> futures = new ArrayList<>();
        for (int index = 0; index < arrivals; index++) {
          futures.add(
              pool.submit(
                  () -> {
                    start.await();
                    return router.routeAndReserve(REQUEST, continuity, RoutingRequirements.none());
                  }));
        }
        start.countDown();
        List<RoutingDecision> decisions = new ArrayList<>();
        for (Future<RoutingDecision> future : futures) {
          decisions.add(future.get(10, TimeUnit.SECONDS));
        }

        assertThat(decisions.stream().filter(d -> d.modelId().equals("first")).count())
            .as("calibrated=%s", calibrated)
            .isEqualTo(arrivals / 2);
        assertThat(router.pendingReservations("first") + router.pendingReservations("second"))
            .isEqualTo(arrivals);
        decisions.forEach(decision -> decision.workReservation().orElseThrow().release());
        assertThat(router.pendingReservations("first")).isZero();
        assertThat(router.pendingReservations("second")).isZero();
      } finally {
        pool.shutdownNow();
      }
    }
  }

  @Test
  void reservationsAreReleasedOnCompletionFailureCloseAndTimeout() {
    MutableClock clock = new MutableClock();
    ModelRouter router = timeRouter(clock, "chat", "tools");
    VirtualChatRouter selector =
        new VirtualChatRouter(router, VirtualChatRouter.CacheEvidence.OBSERVED_CURRENT_PROMPT);

    VirtualChatModel.Turn turn = turn("session", Map.of());
    VirtualChatModel.Selection selected = selector.select(turn);
    assertThat(router.pendingReservations(selected.memberId())).isOne();
    selector.recordSuccess(
        turn,
        new VirtualChatModel.Response(
            selected.memberId(),
            "fixture",
            VirtualChatModel.Boundary.COLD,
            "ok",
            "ok",
            List.of(),
            com.integrallis.models.runtime.GenerationMetrics.unavailable()));
    assertThat(router.pendingReservations(selected.memberId())).isZero();

    selected = selector.select(turn);
    selector.recordFailure(turn, selected, new IllegalStateException("cancelled"));
    assertThat(router.pendingReservations(selected.memberId())).isZero();

    selected = selector.select(turn);
    selector.closeSession("session");
    assertThat(router.pendingReservations(selected.memberId())).isZero();

    RoutingDecision abandoned =
        router.routeAndReserve(REQUEST, RoutingContinuity.none(), RoutingRequirements.none());
    assertThat(router.pendingReservations(abandoned.modelId())).isOne();
    clock.advance(Duration.ofMinutes(6));
    assertThat(router.pendingReservations(abandoned.modelId())).isZero();
  }

  @Test
  void qualityFloorsAndToolContinuityAlwaysBeatWarmth() {
    ModelRouter router =
        ModelRouter.builder()
            .candidates(List.of(candidate("strong", 0.9), candidate("weak-warm", 0.3)))
            .adaptiveOptions(AdaptiveRoutingOptions.builder().prefillTimeWeight(5.0).build())
            .clock(new MutableClock())
            .build();
    calibrate(router, "strong", 1.0, 100);
    calibrate(router, "weak-warm", 1.0, 100);
    List<String> observedIds = Collections.synchronizedList(new ArrayList<>());
    Map<String, PrefixReuseEvidence> evidence =
        Map.of("strong", evidence(10_000, 0), "weak-warm", evidence(10_000, 9_999));
    RoutingContinuity continuity =
        RoutingContinuity.builder()
            .prefixObserver(
                id -> {
                  observedIds.add(id);
                  return Optional.ofNullable(evidence.get(id));
                })
            .build();

    RoutingDecision floored =
        router.route(REQUEST, RoutingPolicy.BALANCED.withMinimumQuality(0.5), continuity);

    assertThat(floored.modelId()).isEqualTo("strong");
    assertThat(observedIds).containsExactly("strong");

    // An active tool loop stays with its owner even when another member is warm and idle.
    RoutingRequest session = RoutingRequest.builder("call").taskType("chat").sessionId("s").build();
    router.route(session, RoutingPolicy.BALANCED.withMinimumQuality(0.5), continuity);
    observedIds.clear();
    RoutingDecision toolTurn =
        router.route(
            session,
            RoutingContinuity.builder()
                .activeToolLoop(true)
                .prefixObserver(
                    id -> {
                      observedIds.add(id);
                      return Optional.ofNullable(evidence.get(id));
                    })
                .build());
    assertThat(toolTurn.modelId()).isEqualTo("strong");
    assertThat(toolTurn.scoreBreakdown()).containsKey("continuity-lock");
    assertThat(observedIds).containsExactly("strong");
  }

  @Test
  void observedCurrentPromptEvidenceReplacesPriorPromptLengthHints() {
    // "chat" served a long prompt last turn, but an early edit leaves 10 of 510 tokens reusable;
    // "tools" was warmed and can restore 400 of 450.
    Map<String, PromptReuseObservation> observations =
        Map.of("chat", observation(510, 10), "tools", observation(450, 400));
    List<String> probed = new ArrayList<>();
    VirtualChatModel.Turn turn =
        new VirtualChatModel.Turn(
            "edited",
            "chat",
            ChatMessage.user("edited"),
            List.of(ChatMessage.user("edited")),
            List.of(),
            "",
            Map.of("chat", state("chat", 500), "tools", state("tools", 0)),
            id -> {
              probed.add(id);
              return observations.get(id);
            });

    VirtualChatModel.Selection hinted =
        new VirtualChatRouter(router(new MutableClock(), 0.0, "chat", "tools")).select(turn);
    VirtualChatModel.Selection observed =
        new VirtualChatRouter(
                router(new MutableClock(), 0.0, "chat", "tools"),
                VirtualChatRouter.CacheEvidence.OBSERVED_CURRENT_PROMPT)
            .select(turn);

    assertThat(hinted.memberId()).isEqualTo("chat");
    assertThat(observed.memberId()).isEqualTo("tools");
    assertThat(probed).containsExactlyInAnyOrder("chat", "tools");
  }

  @Test
  void theCacheCreditControlNeverObservesAndScoresNoCacheTerm() {
    Map<String, PromptReuseObservation> observations =
        Map.of("chat", observation(510, 500), "tools", observation(450, 0));
    List<String> probed = new ArrayList<>();
    VirtualChatModel.Turn turn =
        new VirtualChatModel.Turn(
            "control",
            "chat",
            ChatMessage.user("again"),
            List.of(ChatMessage.user("again")),
            List.of(),
            "chat",
            Map.of("chat", state("chat", 500), "tools", state("tools", 0)),
            id -> {
              probed.add(id);
              return observations.get(id);
            });
    for (double weight : List.of(0.0, 1.0)) {
      ModelRouter router = router(new MutableClock(), weight, "chat", "tools");
      calibrate(router, "chat", 1.0, 100);
      calibrate(router, "tools", 1.0, 100);

      VirtualChatModel.Selection selection =
          new VirtualChatRouter(router, VirtualChatRouter.CacheEvidence.NONE).select(turn);

      assertThat(selection.reason())
          .as("weight=%s", weight)
          .doesNotContain("cache-affinity")
          .doesNotContain("prefill-time");
    }
    assertThat(probed).isEmpty();
    VirtualChatModel.Selection hinted =
        new VirtualChatRouter(router(new MutableClock(), 0.0, "chat", "tools")).select(turn);
    assertThat(hinted.reason()).contains("cache-affinity");
  }

  private static ModelRouter timeRouter(MutableClock clock, String... ids) {
    return router(clock, 1.0, ids);
  }

  private static ModelRouter router(MutableClock clock, double prefillTimeWeight, String... ids) {
    List<ModelCandidate> candidates = new ArrayList<>();
    for (String id : ids) {
      candidates.add(candidate(id, 0.8));
    }
    return ModelRouter.builder()
        .candidates(candidates)
        .adaptiveOptions(
            AdaptiveRoutingOptions.builder().prefillTimeWeight(prefillTimeWeight).build())
        .clock(clock)
        .build();
  }

  private static void calibrate(
      ModelRouter router, String id, double millisPerToken, double decodeMillis) {
    router.record(
        RoutingFeedback.success(id)
            .prefill(millisPerToken * 1_000, 1_000)
            .decodeMillis(decodeMillis)
            .build());
  }

  private static RoutingContinuity observing(Map<String, PrefixReuseEvidence> evidence) {
    Map<String, PrefixReuseEvidence> copy = new ConcurrentHashMap<>(evidence);
    return RoutingContinuity.builder()
        .prefixObserver(id -> Optional.ofNullable(copy.get(id)))
        .build();
  }

  private static PrefixReuseEvidence evidence(int promptTokens, int reusableTokens) {
    return new PrefixReuseEvidence(promptTokens, reusableTokens, Duration.ofMillis(1));
  }

  private static DestinationCost cost(RoutingDecision decision, String id) {
    return decision.destinationCosts().stream()
        .filter(cost -> cost.modelId().equals(id))
        .findFirst()
        .orElseThrow();
  }

  private static PromptReuseObservation observation(int prompt, int reusable) {
    return new PromptReuseObservation(
        PromptReuseObservation.Status.VERIFIED,
        OptionalInt.of(prompt),
        OptionalInt.of(reusable),
        1,
        Duration.ZERO,
        Duration.ZERO);
  }

  private static VirtualChatModel.MemberState state(String id, int priorPromptTokens) {
    return new VirtualChatModel.MemberState(
        id,
        Set.of("chat"),
        priorPromptTokens > 0,
        false,
        priorPromptTokens,
        new PromptCacheMetrics(true, priorPromptTokens, 0, priorPromptTokens),
        "");
  }

  private static VirtualChatModel.Turn turn(String sessionId, Map<String, Integer> ignored) {
    return new VirtualChatModel.Turn(
        sessionId,
        "chat",
        ChatMessage.user("hello"),
        List.of(ChatMessage.user("hello")),
        List.of(),
        "",
        Map.of("chat", state("chat", 0), "tools", state("tools", 0)));
  }

  private static ModelCandidate candidate(String id, double quality) {
    return ModelCandidate.builder(id)
        .local(true)
        .tags(Set.of("chat"))
        .timeToFirstTokenMillis(10)
        .tokensPerSecond(10)
        .quality(Map.of("chat", quality))
        .build();
  }

  private static final class MutableClock extends Clock {
    private Instant now = Instant.parse("2026-11-28T00:00:00Z");

    void advance(Duration duration) {
      now = now.plus(duration);
    }

    @Override
    public ZoneId getZone() {
      return ZoneOffset.UTC;
    }

    @Override
    public Clock withZone(ZoneId zone) {
      return this;
    }

    @Override
    public Instant instant() {
      return now;
    }
  }
}
