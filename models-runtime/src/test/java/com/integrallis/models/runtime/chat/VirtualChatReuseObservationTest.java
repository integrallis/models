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

import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.ToolSpec;
import com.integrallis.models.runtime.InferencePipeline;
import com.integrallis.models.runtime.LineageBackend;
import com.integrallis.models.runtime.PromptReuseObservation;
import com.integrallis.models.runtime.TextGenerationSession;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;
import org.junit.jupiter.api.Test;

/** Current-prompt reuse observation through a virtual chat session's selector. */
class VirtualChatReuseObservationTest {
  private static final SamplingOptions OPTIONS =
      SamplingOptions.builder().temperature(0).maxTokens(4).build();
  private static final List<ToolSpec> WEATHER =
      List.of(new ToolSpec("weather", "Weather by zipcode", "{\"type\":\"object\"}"));
  private static final List<ToolSpec> CALENDAR =
      List.of(new ToolSpec("calendar", "Calendar lookup", "{\"type\":\"object\"}"));

  @Test
  void anObservedSelectionExecutesItsPreparedPromptAndMatchesExecution() {
    Fixture fixture = new Fixture();
    Map<String, PromptReuseObservation> seen = new LinkedHashMap<>();
    try (VirtualChatModel.Session session =
        fixture.model(observeAllThenPickByTask(seen)).openSession("observed")) {
      VirtualChatModel.Response first =
          session.generate("chat", ChatMessage.user("hello"), List.of(), OPTIONS);
      VirtualChatModel.Response second =
          session.generate("chat", ChatMessage.user("and again"), List.of(), OPTIONS);

      assertThat(first.telemetry().outcome()).isEqualTo(VirtualChatModel.ReuseOutcome.MATCHED);
      assertThat(first.telemetry().reusedTokens()).hasValue(0);
      assertThat(second.telemetry().outcome()).isEqualTo(VirtualChatModel.ReuseOutcome.MATCHED);
      assertThat(second.telemetry().predicted()).isEqualTo(seen.get("chat"));
      assertThat(second.telemetry().reusedTokens().getAsInt())
          .isPositive()
          .isEqualTo(second.metrics().promptCache().cacheReadInputTokens())
          .isEqualTo(seen.get("chat").reusableTokens().getAsInt());
      assertThat(second.telemetry().computedTokens())
          .hasValue(second.metrics().promptCache().cacheWriteInputTokens());
      assertThat(second.telemetry().observedMembers()).isEqualTo(2);
      assertThat(second.telemetry().routing())
          .isGreaterThanOrEqualTo(second.telemetry().observation());
      // The selected member's observation is the prompt that executed: one tokenization per turn.
      assertThat(fixture.chat.encodedPrompts()).isEqualTo(2);
      // The unselected member paid for its observation, and nothing else.
      assertThat(fixture.tools.encodedPrompts()).isEqualTo(2);
      assertThat(fixture.tools.evaluatedPromptTokens()).isZero();
    }
  }

  @Test
  void priorPromptLengthIsNeverAVerifiedMatchAfterAnEarlyToolChange() {
    Fixture fixture = new Fixture();
    Map<String, PromptReuseObservation> seen = new LinkedHashMap<>();
    AtomicReference<VirtualChatModel.MemberState> priorEvidence = new AtomicReference<>();
    try (VirtualChatModel.Session session =
        fixture
            .model(
                turn -> {
                  priorEvidence.set(turn.members().get("chat"));
                  return observeAllThenPickByTask(seen).select(turn);
                })
            .openSession("tool-change")) {
      session.generate("chat", ChatMessage.user("what is the weather"), WEATHER, OPTIONS);
      VirtualChatModel.Response changed =
          session.generate("chat", ChatMessage.user("and my calendar"), CALENDAR, OPTIONS);

      int priorLength = priorEvidence.get().cachedPromptTokens();
      int verified = seen.get("chat").reusableTokens().getAsInt();
      int executed = changed.metrics().promptCache().cacheReadInputTokens();
      // Tools render at the top of the prompt, so the previous prompt's length promises almost
      // everything while almost nothing is reusable. The observation agrees with execution.
      assertThat(priorLength).isGreaterThan(2 * verified);
      assertThat(executed).isEqualTo(verified);
      assertThat(changed.telemetry().outcome()).isEqualTo(VirtualChatModel.ReuseOutcome.MATCHED);
    }
  }

  @Test
  void eachMemberIsObservedThroughItsOwnTemplateAndProjection() {
    LineageBackend chatBackend = new LineageBackend();
    LineageBackend llamaBackend = new LineageBackend();
    LineageBackend windowBackend = new LineageBackend();
    Map<String, PromptReuseObservation> seen = new LinkedHashMap<>();
    try (InferencePipeline chat = new InferencePipeline(chatBackend);
        InferencePipeline llama = new InferencePipeline(llamaBackend);
        InferencePipeline window = new InferencePipeline(windowBackend)) {
      VirtualChatModel model =
          VirtualChatModel.builder()
              .member(
                  "chat", Set.of("chat"), ChatTemplate.CHATML_NO_THINK, chat::openGenerationSession)
              .member("llama", Set.of("chat"), ChatTemplate.LLAMA3, llama::openGenerationSession)
              .member(
                  "window",
                  Set.of("chat"),
                  ChatTemplate.CHATML_NO_THINK,
                  window::openGenerationSession,
                  // A truncating projection: only the latest message stays in context.
                  turn -> List.of(turn.input()))
              .selector(
                  turn -> {
                    turn.members().keySet().forEach(id -> seen.put(id, turn.observeReuse(id)));
                    return new VirtualChatModel.Selection(
                        turn.history().size() == 1 ? "window" : "window", "fixture");
                  })
              .build();
      try (VirtualChatModel.Session session = model.openSession("projection")) {
        session.generate("chat", ChatMessage.user("first question"), List.of(), OPTIONS);
        seen.clear();
        VirtualChatModel.Response second =
            session.generate("chat", ChatMessage.user("second question"), List.of(), OPTIONS);

        assertThat(seen.get("chat").promptTokens()).isNotEqualTo(seen.get("llama").promptTokens());
        // Never executed, so nothing is reusable for the other members.
        assertThat(seen.get("chat").reusableTokens()).hasValue(0);
        assertThat(seen.get("llama").reusableTokens()).hasValue(0);
        // The truncating member shares only the template's opening with its previous prompt.
        int windowReuse = seen.get("window").reusableTokens().getAsInt();
        assertThat(windowReuse).isPositive().isLessThan("<|im_start|>user\nf".length() + 1);
        assertThat(second.metrics().promptCache().cacheReadInputTokens()).isEqualTo(windowReuse);
        assertThat(second.telemetry().outcome()).isEqualTo(VirtualChatModel.ReuseOutcome.MATCHED);
      }
    }
  }

  @Test
  void invalidationAfterObservationIsReportedStaleAndCannotChangeTheAnswer() {
    List<String> outputs = new ArrayList<>();
    for (boolean invalidate : List.of(false, true)) {
      Fixture fixture = new Fixture();
      try (VirtualChatModel.Session session =
          fixture
              .model(
                  turn -> {
                    turn.observeReuse("chat");
                    if (invalidate && turn.history().size() > 1) {
                      fixture.chatSessions.getFirst().resetContext();
                    }
                    return new VirtualChatModel.Selection("chat", "fixture");
                  })
              .openSession("stale")) {
        session.generate("chat", ChatMessage.user("hello"), List.of(), OPTIONS);
        VirtualChatModel.Response second =
            session.generate("chat", ChatMessage.user("again"), List.of(), OPTIONS);

        outputs.add(second.output());
        if (invalidate) {
          assertThat(second.telemetry().outcome()).isEqualTo(VirtualChatModel.ReuseOutcome.STALE);
          assertThat(second.telemetry().predicted().reusableTokens().getAsInt()).isPositive();
          assertThat(second.telemetry().reusedTokens()).hasValue(0);
        } else {
          assertThat(second.telemetry().outcome()).isEqualTo(VirtualChatModel.ReuseOutcome.MATCHED);
        }
      }
    }
    assertThat(outputs.get(1)).isEqualTo(outputs.get(0));
  }

  @Test
  void inFlightWarmingIsUnknownAndCountedApartFromServedWork() {
    List<Runnable> queued = new ArrayList<>();
    Fixture fixture = new Fixture();
    AtomicReference<PromptReuseObservation> toolsObservation = new AtomicReference<>();
    VirtualChatModel model =
        fixture.model(
            builder -> builder.backgroundPrefill(queued::add),
            turn -> {
              if (turn.taskType().equals("tool-use")) {
                toolsObservation.set(turn.observeReuse("tools"));
                List.copyOf(queued).forEach(Runnable::run);
                queued.clear();
                return new VirtualChatModel.Selection("tools", "fixture");
              }
              return new VirtualChatModel.Selection("chat", "fixture");
            });
    try (VirtualChatModel.Session session = model.openSession("warming")) {
      session.generate("chat", ChatMessage.user("hello"), List.of(), OPTIONS);
      VirtualChatModel.Response tool =
          session.generate("tool-use", ChatMessage.user("look it up"), List.of(), OPTIONS);

      assertThat(toolsObservation.get().status())
          .isEqualTo(PromptReuseObservation.Status.IN_FLIGHT);
      assertThat(toolsObservation.get().reusableTokens()).isEmpty();
      assertThat(tool.telemetry().outcome()).isEqualTo(VirtualChatModel.ReuseOutcome.IN_FLIGHT);
      assertThat(tool.telemetry().reusedTokens().getAsInt()).isPositive();

      var tools = session.memberStates().get("tools");
      var chat = session.memberStates().get("chat");
      assertThat(tools.inactivePrefillWork().requests()).isEqualTo(1);
      assertThat(tools.inactivePrefillWork().computedTokens()).isPositive();
      assertThat(tools.servedWork().requests()).isEqualTo(1);
      assertThat(tools.servedWork().reusedTokens())
          .isEqualTo(tool.metrics().promptCache().cacheReadInputTokens());
      assertThat(chat.servedWork().requests()).isEqualTo(1);
      assertThat(chat.inactivePrefillWork().requests()).isZero();
      assertThat(fixture.tools.evaluatedPromptTokens())
          .isEqualTo(
              tools.inactivePrefillWork().computedTokens() + tools.servedWork().computedTokens());
      // Closing waits for warming work, so let the queued executor finish it.
      List.copyOf(queued).forEach(Runnable::run);
    }
  }

  @Test
  void probesExpireWithTheSelectionAndRejectUnknownMembers() {
    Fixture fixture = new Fixture();
    AtomicReference<VirtualChatModel.Turn> retained = new AtomicReference<>();
    try (VirtualChatModel.Session session =
        fixture
            .model(
                turn -> {
                  retained.set(turn);
                  assertThatThrownBy(() -> turn.observeReuse("missing"))
                      .isInstanceOf(IllegalArgumentException.class);
                  return new VirtualChatModel.Selection("chat", "fixture");
                })
            .openSession("expiry")) {
      session.generate("chat", ChatMessage.user("hello"), List.of(), OPTIONS);

      assertThatThrownBy(() -> retained.get().observeReuse("chat"))
          .isInstanceOf(IllegalStateException.class);
    }
  }

  @Test
  void aSelectorThatDoesNotObservePaysNothingAndIsReportedAsUnobserved() {
    Fixture fixture = new Fixture();
    try (VirtualChatModel.Session session =
        fixture.model(VirtualChatModel.Selector.byCapability()).openSession("default")) {
      session.generate("chat", ChatMessage.user("hello"), List.of(), OPTIONS);
      VirtualChatModel.Response second =
          session.generate("chat", ChatMessage.user("again"), List.of(), OPTIONS);

      assertThat(second.telemetry().outcome())
          .isEqualTo(VirtualChatModel.ReuseOutcome.NOT_OBSERVED);
      assertThat(second.telemetry().predicted().reusableTokens()).isEmpty();
      assertThat(second.telemetry().observedMembers()).isZero();
      assertThat(second.telemetry().reusedTokens().getAsInt()).isPositive();
      assertThat(fixture.tools.encodedPrompts()).isZero();
      assertThat(fixture.chat.encodedPrompts()).isEqualTo(2);
    }
  }

  @Test
  void aFailingConstraintReachesTheCallerAndTheSelectorUnwrapped() {
    LineageBackend backend = new LineageBackend();
    IllegalStateException failure = new IllegalStateException("constraint failed");
    AtomicReference<Throwable> recorded = new AtomicReference<>();
    try (InferencePipeline pipeline = new InferencePipeline(backend)) {
      VirtualChatModel model =
          VirtualChatModel.builder()
              .member(
                  "chat",
                  Set.of("chat"),
                  ChatTemplate.CHATML_NO_THINK,
                  pipeline::openGenerationSession,
                  (session, turn) ->
                      java.util.Optional.of(
                          new com.integrallis.models.runtime.TokenConstraint() {
                            @Override
                            public boolean allows(int token) {
                              throw failure;
                            }

                            @Override
                            public void accept(int token) {
                              throw failure;
                            }
                          }))
              .selector(
                  new VirtualChatModel.Selector() {
                    @Override
                    public VirtualChatModel.Selection select(VirtualChatModel.Turn turn) {
                      return new VirtualChatModel.Selection("chat", "fixture");
                    }

                    @Override
                    public void recordFailure(
                        VirtualChatModel.Turn turn,
                        VirtualChatModel.Selection selection,
                        Throwable error) {
                      recorded.set(error);
                    }
                  })
              .build();
      try (VirtualChatModel.Session session = model.openSession("constraint")) {
        assertThatThrownBy(
                () -> session.generate("chat", ChatMessage.user("hello"), List.of(), OPTIONS))
            .isSameAs(failure);
        assertThat(recorded.get()).isSameAs(failure);
      }
    }
  }

  private static VirtualChatModel.Selector observeAllThenPickByTask(
      Map<String, PromptReuseObservation> seen) {
    return turn -> {
      seen.clear();
      turn.members().keySet().forEach(id -> seen.put(id, turn.observeReuse(id)));
      return new VirtualChatModel.Selection(
          turn.taskType().equals("tool-use") ? "tools" : "chat", "fixture");
    };
  }

  /** Two independently loaded fixture models behind one virtual chat model. */
  private static final class Fixture {
    private final LineageBackend chat = new LineageBackend();
    private final LineageBackend tools = new LineageBackend();
    private final InferencePipeline chatPipeline = new InferencePipeline(chat);
    private final InferencePipeline toolsPipeline = new InferencePipeline(tools);
    private final List<TextGenerationSession> chatSessions = new ArrayList<>();

    private VirtualChatModel model(VirtualChatModel.Selector selector) {
      return model(builder -> {}, selector);
    }

    private VirtualChatModel model(
        Consumer<VirtualChatModel.Builder> options, VirtualChatModel.Selector selector) {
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
