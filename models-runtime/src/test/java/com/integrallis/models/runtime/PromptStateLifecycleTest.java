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

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.TokenStream;
import java.util.concurrent.CancellationException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Reset and discard lifecycle events of a session's retained prompt state (#395), checked against
 * the reuse execution then performs on the fixture backend whose output depends on its exact KV
 * history.
 */
class PromptStateLifecycleTest {
  private static final SamplingOptions OPTIONS =
      SamplingOptions.builder().temperature(0).maxTokens(4).build();
  private static final String BASE = "system: be brief\nuser: hi";
  private static final String EXTENDED = BASE + "\nassistant: ok\nuser: more";
  private static final String EARLY_EDIT = "system: be BRIEF\nuser: hi\nassistant: ok\nuser: more";

  @ParameterizedTest(name = "continuousBatching={0}")
  @ValueSource(booleans = {false, true})
  void generationsExtensionsAndEarlyEditsAreNotLifecycleEvents(boolean continuousBatching) {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = pipeline(backend, continuousBatching);
        TextGenerationSession session = pipeline.openGenerationSession()) {
      session.generate(BASE, OPTIONS);
      session.generate(EXTENDED, OPTIONS);
      session.generate(EARLY_EDIT, OPTIONS);

      // An early edit costs reuse, which the cache metrics report; it discards no lineage.
      assertThat(session.lastGenerationMetrics().promptCache().cacheReadInputTokens())
          .isEqualTo(commonPrefix(EXTENDED, EARLY_EDIT));
      assertThat(session.promptStateLifecycle()).isEqualTo(PromptStateLifecycle.none());
    }
  }

  @ParameterizedTest(name = "continuousBatching={0}")
  @ValueSource(booleans = {false, true})
  void aResetCountsTheRetainedTokensItDiscards(boolean continuousBatching) {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = pipeline(backend, continuousBatching);
        TextGenerationSession session = pipeline.openGenerationSession()) {
      session.generate(BASE, OPTIONS);
      PromptStateLifecycle before = session.promptStateLifecycle();

      session.resetContext();
      session.resetContext();

      PromptStateLifecycle events = session.promptStateLifecycle().since(before);
      assertThat(events.resets()).isEqualTo(2);
      // The second reset had nothing left to discard.
      assertThat(events.resetTokens()).isEqualTo(BASE.length());
      assertThat(events.discards()).isZero();
      int evaluatedBefore = backend.evaluatedPromptTokens;
      session.generate(EXTENDED, OPTIONS);
      assertThat(session.lastGenerationMetrics().promptCache().cacheReadInputTokens()).isZero();
      assertThat(backend.evaluatedPromptTokens - evaluatedBefore).isEqualTo(EXTENDED.length());
    }
  }

  @ParameterizedTest(name = "continuousBatching={0}")
  @ValueSource(booleans = {false, true})
  void aCancelledGenerationIsADiscardOfTheWholeLineage(boolean continuousBatching) {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = pipeline(backend, continuousBatching);
        TextGenerationSession session = pipeline.openGenerationSession()) {
      session.generate(BASE, OPTIONS);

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

      assertThat(session.promptStateLifecycle())
          .isEqualTo(new PromptStateLifecycle(0, 0, 1, BASE.length()));
      // Execution agrees: nothing is reused after the discard.
      session.generate(EXTENDED, OPTIONS);
      assertThat(session.lastGenerationMetrics().promptCache().cacheReadInputTokens()).isZero();
      assertThat(session.promptStateLifecycle().discards()).isEqualTo(1);
    }
  }

  @Test
  void aForkKeepsItsImmutablePrefixThroughAResetAndOwnsNoneOfIt() {
    LineageBackend backend = new LineageBackend();
    try (InferencePipeline pipeline = new InferencePipeline(backend)) {
      SharedPromptPrefix prefix = pipeline.prepareSharedPromptPrefix(ModelPrompt.text(BASE));
      try (TextGenerationSession fork = pipeline.openGenerationSession(prefix);
          TextGenerationSession plain = pipeline.openGenerationSession()) {
        fork.generate(EXTENDED, OPTIONS);

        fork.resetContext();

        assertThat(fork.promptStateLifecycle().resetTokens())
            .isEqualTo(EXTENDED.length() - BASE.length());
        assertThat(fork.sharedPrefixStorageBytes()).isEqualTo(prefix.sharedBytes()).isPositive();
        assertThat(plain.sharedPrefixStorageBytes()).isZero();
        fork.generate(EXTENDED, OPTIONS);
        assertThat(fork.lastGenerationMetrics().promptCache().cacheReadInputTokens())
            .isEqualTo(BASE.length());
      }
    }
  }

  @Test
  void theCountersStayReadableAfterClose() {
    LineageBackend backend = new LineageBackend();
    TextGenerationSession closed;
    try (InferencePipeline pipeline = new InferencePipeline(backend)) {
      closed = pipeline.openGenerationSession();
      closed.generate(BASE, OPTIONS);
      closed.resetContext();
      closed.close();
    }
    assertThat(closed.promptStateLifecycle().resets()).isEqualTo(1);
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
