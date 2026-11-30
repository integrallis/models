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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.runtime.InferencePipeline;
import com.integrallis.models.runtime.LineageBackend;
import com.integrallis.models.runtime.SharedPromptPrefix;
import com.integrallis.models.runtime.TextGenerationSession;
import com.integrallis.models.runtime.TokenConstraint;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Test;

/**
 * Reset and discard lifecycle events and per-member resident bytes reported by a virtual chat
 * session (#395), against fixture backends whose answers depend on their exact KV history.
 */
class VirtualChatLifecycleTelemetryTest {
  private static final SamplingOptions OPTIONS =
      SamplingOptions.builder().temperature(0).maxTokens(4).build();
  private static final List<String> TURNS = List.of("chat", "tool-use", "chat", "chat");

  @Test
  void lifecycleTelemetryIsOptInAndLeavesRoutingAndAnswersUnchanged() {
    List<String> routes = new ArrayList<>();
    List<String> outputs = new ArrayList<>();
    for (boolean enabled : List.of(false, true)) {
      Fixture fixture = new Fixture();
      VirtualChatModel model =
          fixture.model(
              builder -> builder.lifecycleTelemetry(enabled),
              VirtualChatModel.Selector.byCapability());
      try (VirtualChatModel.Session session = model.openSession("opt-in")) {
        for (int turn = 0; turn < TURNS.size(); turn++) {
          VirtualChatModel.Response response =
              session.generate(
                  TURNS.get(turn), ChatMessage.user("turn " + turn), List.of(), OPTIONS);
          routes.add(enabled + ":" + response.memberId() + ":" + response.boundary());
          outputs.add(enabled + ":" + response.output());
          if (enabled) {
            assertThat(response.telemetry().lifecycle()).contains(List.of());
          } else {
            assertThat(response.telemetry().lifecycle()).isEmpty();
          }
        }
      }
    }
    int half = TURNS.size();
    assertThat(strip(routes.subList(half, 2 * half))).isEqualTo(strip(routes.subList(0, half)));
    assertThat(strip(outputs.subList(half, 2 * half))).isEqualTo(strip(outputs.subList(0, half)));
  }

  @Test
  void aResetBetweenObservationAndExecutionExplainsTheStaleMiss() {
    Fixture fixture = new Fixture();
    AtomicBoolean reset = new AtomicBoolean();
    VirtualChatModel model =
        fixture.model(
            builder -> builder.lifecycleTelemetry(true),
            turn -> {
              turn.observeReuse("chat");
              if (reset.get()) {
                fixture.chatSessions.getFirst().resetContext();
              }
              return new VirtualChatModel.Selection("chat", "fixture");
            });
    try (VirtualChatModel.Session session = model.openSession("reset")) {
      VirtualChatModel.Response first =
          session.generate("chat", ChatMessage.user("hello"), List.of(), OPTIONS);
      reset.set(true);
      int evaluatedBefore = fixture.chat.evaluatedPromptTokens();
      VirtualChatModel.Response second =
          session.generate("chat", ChatMessage.user("again"), List.of(), OPTIONS);
      int evaluatedBySecond = fixture.chat.evaluatedPromptTokens() - evaluatedBefore;
      reset.set(false);
      VirtualChatModel.Response third =
          session.generate("chat", ChatMessage.user("and more"), List.of(), OPTIONS);

      assertThat(second.telemetry().outcome()).isEqualTo(VirtualChatModel.ReuseOutcome.STALE);
      assertThat(second.telemetry().predicted().reusableTokens().getAsInt()).isPositive();
      assertThat(second.telemetry().lifecycle().orElseThrow())
          .containsExactly(
              new VirtualChatModel.LifecycleEvent(
                  "chat",
                  VirtualChatModel.LifecycleKind.RESET,
                  1,
                  first.metrics().promptCache().inputTokens()));
      // The event agrees with execution: nothing was reused, every prompt token was evaluated.
      assertThat(second.telemetry().reusedTokens()).hasValue(0);
      assertThat(evaluatedBySecond)
          .isEqualTo(second.telemetry().computedTokens().getAsInt())
          .isEqualTo(second.metrics().promptCache().inputTokens());
      // Each event is reported once, by the next response only.
      assertThat(third.telemetry().lifecycle()).contains(List.of());
      assertThat(third.telemetry().outcome()).isEqualTo(VirtualChatModel.ReuseOutcome.MATCHED);
    }
  }

  @Test
  void aFailedTurnsDiscardIsReportedByTheNextResponse() {
    LineageBackend backend = new LineageBackend();
    AtomicBoolean failing = new AtomicBoolean();
    IllegalStateException failure = new IllegalStateException("constraint failed");
    try (InferencePipeline pipeline = new InferencePipeline(backend)) {
      VirtualChatModel model =
          VirtualChatModel.builder()
              .member(
                  "chat",
                  Set.of("chat"),
                  ChatTemplate.CHATML_NO_THINK,
                  pipeline::openGenerationSession,
                  (session, turn) ->
                      failing.get() ? Optional.of(failingConstraint(failure)) : Optional.empty())
              .selector(turn -> new VirtualChatModel.Selection("chat", "fixture"))
              .lifecycleTelemetry(true)
              .build();
      try (VirtualChatModel.Session session = model.openSession("discard")) {
        VirtualChatModel.Response first =
            session.generate("chat", ChatMessage.user("hello"), List.of(), OPTIONS);
        failing.set(true);
        assertThatThrownBy(
                () -> session.generate("chat", ChatMessage.user("fails"), List.of(), OPTIONS))
            .isSameAs(failure);
        failing.set(false);
        VirtualChatModel.Response third =
            session.generate("chat", ChatMessage.user("recovered"), List.of(), OPTIONS);

        assertThat(third.telemetry().lifecycle().orElseThrow())
            .containsExactly(
                new VirtualChatModel.LifecycleEvent(
                    "chat",
                    VirtualChatModel.LifecycleKind.DISCARD,
                    1,
                    first.metrics().promptCache().inputTokens()));
        assertThat(third.telemetry().reusedTokens()).hasValue(0);
      }
    }
  }

  @Test
  void residentBytesArePerMemberAndASharedPrefixIsCountedOnce() {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = new InferencePipeline(backend)) {
      SharedPromptPrefix prefix =
          pipeline.prepareSharedPromptPrefix(ModelPrompt.text("<|im_start|>system\nshared"));
      VirtualChatModel model =
          VirtualChatModel.builder()
              .member(
                  "chat",
                  Set.of("chat"),
                  ChatTemplate.CHATML_NO_THINK,
                  () -> pipeline.openGenerationSession(prefix))
              .member(
                  "tools",
                  Set.of("tool-use"),
                  ChatTemplate.CHATML_NO_THINK,
                  () -> pipeline.openGenerationSession(prefix))
              .member(
                  "plain",
                  Set.of("plain"),
                  ChatTemplate.CHATML_NO_THINK,
                  pipeline::openGenerationSession)
              .build();
      try (VirtualChatModel.Session session = model.openSession("bytes")) {
        VirtualChatModel.ResidentBytes bytes = session.residentBytes();

        assertThat(bytes.members()).containsOnlyKeys("chat", "tools", "plain");
        long chat = bytes.members().get("chat").allocatedBytes().orElseThrow();
        long tools = bytes.members().get("tools").allocatedBytes().orElseThrow();
        long plain = bytes.members().get("plain").allocatedBytes().orElseThrow();
        assertThat(chat).isEqualTo(prefix.sharedBytes()).isPositive();
        assertThat(bytes.members().get("chat").sharedPrefixBytes()).isEqualTo(prefix.sharedBytes());
        assertThat(bytes.members().get("tools").sharedPrefixBytes())
            .isEqualTo(prefix.sharedBytes());
        assertThat(bytes.members().get("plain").sharedPrefixBytes()).isZero();
        // Two forks of one physical prefix hold its storage once, not once per fork.
        assertThat(bytes.total()).hasValue(chat + tools + plain - prefix.sharedBytes());
      }
    }
  }

  @Test
  void residentBytesAreUnknownRatherThanZeroWhenAMemberCannotMeasure() {
    try (InferencePipeline measured = new InferencePipeline(new LineageBackend());
        InferencePipeline unmeasured =
            new InferencePipeline(new LineageBackend().withoutStateMeasurement())) {
      VirtualChatModel model =
          VirtualChatModel.builder()
              .member(
                  "chat",
                  Set.of("chat"),
                  ChatTemplate.CHATML_NO_THINK,
                  measured::openGenerationSession)
              .member(
                  "tools",
                  Set.of("tool-use"),
                  ChatTemplate.CHATML_NO_THINK,
                  unmeasured::openGenerationSession)
              .build();
      try (VirtualChatModel.Session session = model.openSession("unknown")) {
        session.generate("chat", ChatMessage.user("hello"), List.of(), OPTIONS);

        VirtualChatModel.ResidentBytes bytes = session.residentBytes();

        assertThat(bytes.members().get("chat").allocatedBytes().orElseThrow()).isPositive();
        assertThat(bytes.members().get("tools").allocatedBytes()).isEmpty();
        assertThat(bytes.total()).isEmpty();
      }
    }
  }

  private static List<String> strip(List<String> values) {
    return values.stream().map(value -> value.substring(value.indexOf(':') + 1)).toList();
  }

  private static TokenConstraint failingConstraint(RuntimeException failure) {
    return new TokenConstraint() {
      @Override
      public boolean allows(int token) {
        throw failure;
      }

      @Override
      public void accept(int token) {
        throw failure;
      }
    };
  }

  /** Two independently loaded fixture models behind one virtual chat model. */
  private static final class Fixture {
    private final LineageBackend chat = new LineageBackend();
    private final LineageBackend tools = new LineageBackend();
    private final InferencePipeline chatPipeline = new InferencePipeline(chat);
    private final InferencePipeline toolsPipeline = new InferencePipeline(tools);
    private final List<TextGenerationSession> chatSessions = new ArrayList<>();

    private VirtualChatModel model(
        java.util.function.Consumer<VirtualChatModel.Builder> options,
        VirtualChatModel.Selector selector) {
      VirtualChatModel.Builder builder =
          VirtualChatModel.builder()
              .member(
                  "chat",
                  Set.of("chat"),
                  ChatTemplate.CHATML_NO_THINK,
                  () -> {
                    TextGenerationSession session = chatPipeline.openGenerationSession();
                    chatSessions.add(session);
                    return session;
                  })
              .member(
                  "tools",
                  Set.of("tool-use"),
                  ChatTemplate.CHATML_NO_THINK,
                  toolsPipeline::openGenerationSession)
              .selector(selector);
      options.accept(builder);
      return builder.build();
    }
  }
}
