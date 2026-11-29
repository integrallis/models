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
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.api.InferenceSession;
import com.integrallis.models.api.LogitBatch;
import com.integrallis.models.api.ModelMetadata;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.Tokenizer;
import com.integrallis.models.runtime.InferencePipeline;
import com.integrallis.models.runtime.chat.ChatMessage;
import com.integrallis.models.runtime.chat.ChatTemplate;
import com.integrallis.models.runtime.chat.VirtualChatModel;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Consumer;
import org.junit.jupiter.api.Test;

/**
 * Work reservations exist only where a releasing execution path owns them, so no entry point can
 * leave work charged to a destination after the call is over.
 */
class ReservationLifecycleTest {
  private static final RoutingRequest REQUEST =
      RoutingRequest.builder("question").taskType("chat").build();

  @Test
  void decisionsThatAreNotExecutedHereChargeNothing() {
    ModelFleet<String> fleet = fleet();
    RoutingContinuity continuity = RoutingContinuity.none();
    RoutingRequirements requirements = RoutingRequirements.none();

    List<Consumer<ModelFleet<String>>> entryPoints =
        List.of(
            f -> f.route(REQUEST),
            f -> f.route(REQUEST, requirements),
            f -> f.route(REQUEST, RoutingPolicy.BALANCED, continuity),
            f -> f.decide(REQUEST),
            f -> f.decide(REQUEST, requirements),
            f -> f.decide(REQUEST, continuity),
            f -> f.decide(REQUEST, requirements, continuity),
            f -> {
              try (RoutingExecution execution =
                  new RoutingExecution(RoutingExecutionOptions.unlimited())) {
                f.decide(REQUEST, requirements, continuity, execution);
              }
            },
            f -> f.router().route(REQUEST),
            f -> f.router().route(REQUEST, continuity));
    for (Consumer<ModelFleet<String>> entryPoint : entryPoints) {
      entryPoint.accept(fleet);
      assertThat(pending(fleet)).isZero();
    }
  }

  @Test
  void anExecutedDecisionIsChargedWhileItRunsAndReleasedAfterwards() {
    ModelFleet<String> fleet = fleet();
    int[] seen = new int[1];

    fleet.execute(
        REQUEST,
        client -> {
          seen[0] = fleet.router().pendingReservations(client);
          return "ok";
        });

    assertThat(seen[0]).isOne();
    assertThat(pending(fleet)).isZero();
  }

  @Test
  void aFallbackMovesTheChargeToTheDestinationActuallyExecuted() {
    ModelFleet<String> fleet = fleet();
    String first = fleet.decide(REQUEST).modelId();
    String second = first.equals("a") ? "b" : "a";
    int[] duringFallback = new int[2];

    fleet.execute(
        REQUEST,
        client -> {
          if (client.equals(first)) {
            throw new IllegalStateException("first choice failed");
          }
          duringFallback[0] = fleet.router().pendingReservations(first);
          duringFallback[1] = fleet.router().pendingReservations(second);
          return "ok";
        });

    assertThat(duringFallback).containsExactly(0, 1);
    assertThat(pending(fleet)).isZero();
  }

  @Test
  void everyFailedAttemptReleasesItsCharge() {
    ModelFleet<String> fleet = fleet();

    assertThatThrownBy(
            () ->
                fleet.execute(
                    REQUEST,
                    client -> {
                      throw new IllegalStateException("down");
                    }))
        .isInstanceOf(RoutingExecutionException.class);

    assertThat(pending(fleet)).isZero();
  }

  @Test
  void cancellationRightAfterRoutingReleasesTheCharge() throws InterruptedException {
    ModelFleet<String> fleet = fleet();
    RoutingCancellationToken token = new RoutingCancellationToken();
    java.util.concurrent.atomic.AtomicReference<Thread> routing =
        new java.util.concurrent.atomic.AtomicReference<>();
    RoutingContinuity cancelling =
        RoutingContinuity.builder()
            .prefixObserver(
                id -> {
                  routing.compareAndSet(null, Thread.currentThread());
                  token.cancel();
                  return Optional.empty();
                })
            .build();

    assertThatThrownBy(
            () ->
                fleet.execute(
                    REQUEST,
                    RoutingRequirements.none(),
                    cancelling,
                    RoutingExecutionOptions.builder().cancellation(token).build(),
                    client -> "never",
                    ignored -> null))
        .isInstanceOf(java.util.concurrent.CancellationException.class);
    // The caller returns on cancellation while routing finishes on its own virtual thread.
    routing.get().join(5_000);

    assertThat(pending(fleet)).isZero();
  }

  @Test
  void aSelectionTheVirtualModelCannotExecuteReleasesItsCharge() {
    ModelRouter router =
        ModelRouter.builder()
            .candidates(List.of(candidate("not-a-member")))
            .adaptiveOptions(AdaptiveRoutingOptions.builder().prefillTimeWeight(1.0).build())
            .build();
    try (InferencePipeline pipeline = new InferencePipeline(new SilentBackend())) {
      VirtualChatModel model =
          VirtualChatModel.builder()
              .member("chat", Set.of("chat"), ChatTemplate.CHATML, pipeline::openGenerationSession)
              .selector(new VirtualChatRouter(router))
              .build();
      try (VirtualChatModel.Session session = model.openSession("unknown")) {
        assertThatThrownBy(
                () ->
                    session.generate(
                        "chat",
                        ChatMessage.user("hi"),
                        List.of(),
                        SamplingOptions.builder().maxTokens(1).build()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("unknown member");

        assertThat(router.pendingReservations("not-a-member")).isZero();
      }
    }
  }

  private static int pending(ModelFleet<String> fleet) {
    return fleet.router().pendingReservations("a") + fleet.router().pendingReservations("b");
  }

  private static ModelFleet<String> fleet() {
    return ModelFleet.<String>builder()
        .model(candidate("a"), "a")
        .model(candidate("b"), "b")
        .adaptiveOptions(AdaptiveRoutingOptions.builder().prefillTimeWeight(1.0).build())
        .build();
  }

  private static ModelCandidate candidate(String id) {
    return ModelCandidate.builder(id)
        .local(true)
        .tags(Set.of("chat"))
        .timeToFirstTokenMillis(10)
        .tokensPerSecond(10)
        .quality(Map.of("chat", 0.8))
        .build();
  }

  /** Opens sessions only; this test never reaches generation. */
  private static final class SilentBackend
      implements com.integrallis.models.api.BatchInferenceBackend {
    @Override
    public String name() {
      return "silent";
    }

    @Override
    public ModelMetadata metadata() {
      return new ModelMetadata("fixture", "silent", 64, 8, 8, 1, 1, 1);
    }

    @Override
    public Tokenizer tokenizer() {
      return new Tokenizer() {
        @Override
        public int[] encode(String text) {
          return text.chars().map(value -> 1 + Math.floorMod(value, 7)).toArray();
        }

        @Override
        public String decode(int[] tokens) {
          return "";
        }

        @Override
        public String decode(int token) {
          return "";
        }

        @Override
        public int vocabSize() {
          return 8;
        }

        @Override
        public int bosToken() {
          return 1;
        }

        @Override
        public int eosToken() {
          return 0;
        }
      };
    }

    @Override
    public float[] forward(int token, int position) {
      throw new AssertionError("not reached");
    }

    @Override
    public int maxBatchSize() {
      return 1;
    }

    @Override
    public InferenceSession openSession() {
      return new InferenceSession() {
        private boolean closed;

        @Override
        public int checkpoint() {
          return 0;
        }

        @Override
        public boolean isClosed() {
          return closed;
        }

        @Override
        public void close() {
          closed = true;
        }
      };
    }

    @Override
    public float[] forward(InferenceSession session, int token, int position) {
      throw new AssertionError("not reached");
    }

    @Override
    public LogitBatch forwardBatch(InferenceSession[] sessions, int[] tokens) {
      throw new AssertionError("not reached");
    }

    @Override
    public void rewind(InferenceSession session, int checkpoint) {}

    @Override
    public void reset(InferenceSession session) {}

    @Override
    public void close() {}
  }
}
