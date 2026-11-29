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
package com.integrallis.models.runtime;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.TokenStream;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CancellationException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Read-only reuse observation against the execution path that actually prefills.
 *
 * <p>The fixture backend derives every output token from the exact token history its KV state
 * holds, so an execution that reused the wrong prefix would answer differently from a fresh
 * session. Every test that compares a prediction also compares it with the tokens the backend was
 * asked to evaluate.
 */
class PromptReuseObservationTest {
  private static final SamplingOptions OPTIONS =
      SamplingOptions.builder().temperature(0).maxTokens(4).build();
  private static final String BASE = "system: be brief\nuser: hi";
  private static final String EXTENDED = BASE + "\nassistant: ok\nuser: more";
  private static final String EARLY_EDIT = "system: be BRIEF\nuser: hi\nassistant: ok\nuser: more";

  @ParameterizedTest(name = "continuousBatching={0}")
  @ValueSource(booleans = {false, true})
  void observationIsReadOnly(boolean continuousBatching) {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = pipeline(backend, continuousBatching);
        TextGenerationSession session = pipeline.openGenerationSession()) {
      session.generate(BASE, OPTIONS);
      int mutations = backend.mutations;
      int evaluated = backend.evaluatedPromptTokens;
      var window = session.contextWindow();
      GenerationMetrics metrics = session.lastGenerationMetrics();

      PreparedPrompt prepared = session.preparePrompt(ModelPrompt.text(EXTENDED));

      assertThat(backend.mutations).isEqualTo(mutations);
      assertThat(backend.evaluatedPromptTokens).isEqualTo(evaluated);
      assertThat(session.contextWindow()).isEqualTo(window);
      assertThat(session.lastGenerationMetrics()).isSameAs(metrics);
      assertThat(prepared.observation().status()).isEqualTo(PromptReuseObservation.Status.VERIFIED);
      assertThat(prepared.observation().promptTokens()).hasValue(EXTENDED.length());
      assertThat(prepared.observation().reusableTokens()).hasValue(BASE.length());
      assertThat(prepared.isCurrent()).isTrue();
    }
  }

  @ParameterizedTest(name = "continuousBatching={0}")
  @ValueSource(booleans = {false, true})
  void predictionAgreesWithExecutedPrefillAcrossExtensionEarlyEditAndReplay(
      boolean continuousBatching) {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = pipeline(backend, continuousBatching);
        TextGenerationSession session = pipeline.openGenerationSession()) {
      List<Integer> predicted = new ArrayList<>();
      for (String prompt : List.of(BASE, EXTENDED, EARLY_EDIT, EARLY_EDIT)) {
        PreparedPrompt prepared = session.preparePrompt(ModelPrompt.text(prompt));
        int evaluatedBefore = backend.evaluatedPromptTokens;

        String output = session.generate(prepared, OPTIONS);

        PromptCacheMetrics executed = session.lastGenerationMetrics().promptCache();
        int reusable = prepared.observation().reusableTokens().getAsInt();
        predicted.add(reusable);
        assertThat(executed.cacheReadInputTokens()).isEqualTo(reusable);
        assertThat(backend.evaluatedPromptTokens - evaluatedBefore)
            .isEqualTo(prepared.observation().uncachedTokens().getAsInt())
            .isEqualTo(executed.cacheWriteInputTokens());
        assertThat(output).isEqualTo(freshAnswer(prompt));
      }
      // Cold, strict extension, an edit at character 10, then an identical replay that must still
      // evaluate its final token to produce fresh logits.
      assertThat(predicted)
          .containsExactly(0, BASE.length(), "system: be ".length(), EARLY_EDIT.length() - 1);
    }
  }

  @ParameterizedTest(name = "continuousBatching={0}")
  @ValueSource(booleans = {false, true})
  void resetTurnsEveryEarlierObservationIntoAMiss(boolean continuousBatching) {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = pipeline(backend, continuousBatching);
        TextGenerationSession session = pipeline.openGenerationSession()) {
      session.generate(BASE, OPTIONS);
      PreparedPrompt beforeReset = session.preparePrompt(ModelPrompt.text(EXTENDED));
      assertThat(beforeReset.observation().reusableTokens()).hasValue(BASE.length());

      session.resetContext();

      assertThat(beforeReset.isCurrent()).isFalse();
      assertThat(session.preparePrompt(ModelPrompt.text(EXTENDED)).observation().reusableTokens())
          .hasValue(0);
      String output = session.generate(beforeReset, OPTIONS);
      assertThat(session.lastGenerationMetrics().promptCache().cacheReadInputTokens()).isZero();
      assertThat(output).isEqualTo(freshAnswer(EXTENDED));
    }
  }

  @ParameterizedTest(name = "continuousBatching={0}")
  @ValueSource(booleans = {false, true})
  void concurrentInvalidationMakesThePredictionStaleWithoutChangingTheAnswer(
      boolean continuousBatching) throws InterruptedException {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = pipeline(backend, continuousBatching);
        TextGenerationSession session = pipeline.openGenerationSession()) {
      session.generate(BASE, OPTIONS);
      PreparedPrompt prepared = session.preparePrompt(ModelPrompt.text(EXTENDED));
      String unrelated = "user: something else entirely";
      Thread other = new Thread(() -> session.generate(unrelated, OPTIONS));
      other.start();
      other.join();

      assertThat(prepared.isCurrent()).isFalse();
      int evaluatedBefore = backend.evaluatedPromptTokens;
      String output = session.generate(prepared, OPTIONS);

      int actual = session.lastGenerationMetrics().promptCache().cacheReadInputTokens();
      assertThat(actual).isNotEqualTo(prepared.observation().reusableTokens().getAsInt());
      assertThat(actual).isEqualTo(commonPrefix(unrelated, EXTENDED));
      assertThat(backend.evaluatedPromptTokens - evaluatedBefore)
          .isEqualTo(EXTENDED.length() - actual);
      assertThat(output).isEqualTo(freshAnswer(EXTENDED));
    }
  }

  @ParameterizedTest(name = "continuousBatching={0}")
  @ValueSource(booleans = {false, true})
  void cancelledGenerationLeavesNoReusablePrefixAndExecutionAgrees(boolean continuousBatching) {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = pipeline(backend, continuousBatching);
        TextGenerationSession session = pipeline.openGenerationSession()) {
      session.generate(BASE, OPTIONS);
      PreparedPrompt beforeCancel = session.preparePrompt(ModelPrompt.text(EXTENDED));

      session.generate(
          session.preparePrompt(ModelPrompt.text(EXTENDED)),
          OPTIONS,
          new TokenStream() {
            @Override
            public void onToken(String token) {
              throw new CancellationException("caller stopped reading");
            }

            @Override
            public void onComplete() {}

            @Override
            public void onError(Throwable error) {}
          },
          TokenConstraint.unrestricted());

      assertThat(session.lastGenerationMetrics().successful()).isFalse();
      assertThat(beforeCancel.isCurrent()).isFalse();
      PreparedPrompt afterCancel = session.preparePrompt(ModelPrompt.text(EXTENDED + "!"));
      assertThat(afterCancel.observation().reusableTokens()).hasValue(0);
      session.generate(afterCancel, OPTIONS);
      assertThat(session.lastGenerationMetrics().promptCache().cacheReadInputTokens()).isZero();
    }
  }

  @ParameterizedTest(name = "continuousBatching={0}")
  @ValueSource(booleans = {false, true})
  void closedSessionsCannotBeObservedOrExecuted(boolean continuousBatching) {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = pipeline(backend, continuousBatching)) {
      TextGenerationSession session = pipeline.openGenerationSession();
      session.generate(BASE, OPTIONS);
      PreparedPrompt prepared = session.preparePrompt(ModelPrompt.text(EXTENDED));

      session.close();

      assertThat(prepared.isCurrent()).isFalse();
      assertThatThrownBy(() -> session.preparePrompt(ModelPrompt.text(EXTENDED)))
          .isInstanceOf(IllegalStateException.class);
      assertThatThrownBy(() -> session.generate(prepared, OPTIONS))
          .isInstanceOf(IllegalStateException.class);
    }
  }

  @ParameterizedTest(name = "continuousBatching={0}")
  @ValueSource(booleans = {false, true})
  void constrainedGenerationRethrowsTheConstraintsOwnFailure(boolean continuousBatching) {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = pipeline(backend, continuousBatching);
        TextGenerationSession session = pipeline.openGenerationSession()) {
      IllegalStateException failure = new IllegalStateException("constraint failed");

      assertThatThrownBy(
              () -> session.generate(ModelPrompt.text(BASE), OPTIONS, throwingConstraint(failure)))
          .isSameAs(failure);
      assertThatThrownBy(
              () ->
                  session.generate(
                      session.preparePrompt(ModelPrompt.text(BASE)),
                      OPTIONS,
                      throwingConstraint(failure)))
          .isSameAs(failure);
    }
  }

  static TokenConstraint throwingConstraint(RuntimeException failure) {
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

  @Test
  void aPreparedPromptExecutesOnlyOnTheSessionThatPreparedIt() {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = new InferencePipeline(backend);
        TextGenerationSession first = pipeline.openGenerationSession();
        TextGenerationSession second = pipeline.openGenerationSession()) {
      PreparedPrompt prepared = first.preparePrompt(ModelPrompt.text(BASE));

      assertThatThrownBy(() -> second.generate(prepared, OPTIONS))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("different generation session");
    }
  }

  @ParameterizedTest(name = "continuousBatching={0}")
  @ValueSource(booleans = {false, true})
  void sessionGenerationsMeasureQueueDelay(boolean continuousBatching) {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = pipeline(backend, continuousBatching);
        TextGenerationSession session = pipeline.openGenerationSession()) {
      session.generate(BASE, OPTIONS);

      assertThat(session.lastGenerationMetrics().queueDelay()).isPresent();
    }
  }

  @Test
  void unmeasuredQueueDelayIsEmptyRatherThanZero() {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = new InferencePipeline(backend)) {
      pipeline.generate(BASE, OPTIONS);

      assertThat(pipeline.lastGenerationMetrics().available()).isTrue();
      assertThat(pipeline.lastGenerationMetrics().queueDelay()).isEmpty();
    }
  }

  @Test
  void forksObserveTheirSharedPrefixRewindToItAndAreCountedOnce() {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = new InferencePipeline(backend)) {
      SharedPromptPrefix prefix = pipeline.prepareSharedPromptPrefix(ModelPrompt.text(BASE));
      try (TextGenerationSession first = pipeline.openGenerationSession(prefix);
          TextGenerationSession second = pipeline.openGenerationSession(prefix)) {
        // Each fork starts at the shared prefix; revisiting the first fork replays its prompt, so
        // all but the final token are reusable.
        List<TextGenerationSession> visits = List.of(first, second, first);
        List<Integer> expected = List.of(BASE.length(), BASE.length(), EXTENDED.length() - 1);
        for (int visit = 0; visit < visits.size(); visit++) {
          TextGenerationSession fork = visits.get(visit);
          PreparedPrompt prepared = fork.preparePrompt(ModelPrompt.text(EXTENDED));
          int evaluatedBefore = backend.evaluatedPromptTokens;

          String output = fork.generate(prepared, OPTIONS);

          assertThat(prepared.observation().reusableTokens()).hasValue(expected.get(visit));
          assertThat(fork.lastGenerationMetrics().promptCache().cacheReadInputTokens())
              .isEqualTo(expected.get(visit));
          assertThat(backend.evaluatedPromptTokens - evaluatedBefore)
              .isEqualTo(prepared.observation().uncachedTokens().getAsInt());
          assertThat(output).isEqualTo(freshAnswer(EXTENDED));
        }

        // Rewinding a fork returns it to the immutable prefix, which stays reusable.
        first.resetContext();
        PreparedPrompt rewound = first.preparePrompt(ModelPrompt.text(EXTENDED));
        assertThat(rewound.observation().reusableTokens()).hasValue(BASE.length());
        first.generate(rewound, OPTIONS);
        assertThat(first.lastGenerationMetrics().promptCache().cacheReadInputTokens())
            .isEqualTo(BASE.length());

        // A prompt that drops the immutable prefix can never execute on the fork.
        PreparedPrompt incompatible = first.preparePrompt(ModelPrompt.text("user: hi"));
        assertThat(incompatible.observation().status())
            .isEqualTo(PromptReuseObservation.Status.INCOMPATIBLE);
        assertThat(incompatible.observation().reusableTokens()).isEmpty();
        assertThatThrownBy(() -> first.generate(incompatible, OPTIONS))
            .isInstanceOf(RuntimeException.class);

        long naive =
            first.allocatedInferenceStateBytes().orElseThrow()
                + second.allocatedInferenceStateBytes().orElseThrow();
        assertThat(TextGenerationSession.residentStateBytes(List.of(first, second, second)))
            .hasValue(naive - prefix.sharedBytes());
        assertThat(prefix.sharedBytes()).isPositive();
      }
    }
  }

  @Test
  void residentBytesAreUnknownWhenAnySessionCannotMeasure() {
    LineageBackend measured = new LineageBackend();
    LineageBackend unmeasured = new LineageBackend();
    unmeasured.measuresState = false;
    try (InferencePipeline first = new InferencePipeline(measured);
        InferencePipeline second = new InferencePipeline(unmeasured);
        TextGenerationSession known = first.openGenerationSession();
        TextGenerationSession unknown = second.openGenerationSession()) {
      assertThat(TextGenerationSession.residentStateBytes(List.of(known))).isPresent();
      assertThat(TextGenerationSession.residentStateBytes(List.of(known, unknown))).isEmpty();
    }
  }

  private static String freshAnswer(String prompt) {
    try (InferencePipeline pipeline = new InferencePipeline(new LineageBackend());
        TextGenerationSession session = pipeline.openGenerationSession()) {
      return session.generate(prompt, OPTIONS);
    }
  }

  private static int commonPrefix(String left, String right) {
    int shared = 0;
    while (shared < Math.min(left.length(), right.length())
        && left.charAt(shared) == right.charAt(shared)) {
      shared++;
    }
    return shared;
  }

  private static InferencePipeline pipeline(LineageBackend backend, boolean continuousBatching) {
    return continuousBatching
        ? new InferencePipeline(
            backend, ContinuousBatchingOptions.builder().maximumBatchSize(2).build())
        : new InferencePipeline(backend);
  }
}
