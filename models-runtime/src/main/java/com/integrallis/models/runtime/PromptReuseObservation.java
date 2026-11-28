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

import java.time.Duration;
import java.util.Objects;
import java.util.OptionalInt;

/**
 * A read-only measurement of how much of one exact, tokenized prompt a generation session could
 * reuse from the prompt state it retains right now.
 *
 * <p>The observation compares the prompt's token IDs, produced by the session's own tokenizer, with
 * the token lineage the session's execution path retains. Taking it never advances, rewinds, resets
 * or allocates backend state and never generates a token. It is a prediction: execution recomputes
 * the reusable prefix independently from the state it actually holds, so an observation that has
 * gone stale costs recomputation, never a different answer.
 *
 * <p>Counts are present only when they are known. An unobserved or in-flight member reports empty
 * counts, never zero.
 *
 * @param status how the counts were obtained
 * @param promptTokens token count of the observed prompt, when it was tokenized
 * @param reusableTokens tokens execution is predicted to restore from retained state, when known
 * @param lineageEpoch the session's prompt-lineage version when observed; zero when not observed
 * @param tokenization time spent tokenizing the prompt for this observation
 * @param elapsed total observation cost, including tokenization and any caller-side rendering
 *     recorded through {@link #withAdditionalCost(Duration)}
 */
public record PromptReuseObservation(
    Status status,
    OptionalInt promptTokens,
    OptionalInt reusableTokens,
    long lineageEpoch,
    Duration tokenization,
    Duration elapsed) {

  /** How an observation was obtained, and therefore what its counts mean. */
  public enum Status {
    /** Compared against the session's current retained token lineage. */
    VERIFIED,
    /** The backend cannot retain prompt state; execution recomputes every token. */
    UNSUPPORTED,
    /** The prompt does not retain the session's immutable prepared prefix; execution rejects it. */
    INCOMPATIBLE,
    /** Background work on the session had not finished, so its state could not be read. */
    IN_FLIGHT,
    /** No observation was taken. */
    UNAVAILABLE
  }

  public PromptReuseObservation {
    Objects.requireNonNull(status, "status");
    Objects.requireNonNull(promptTokens, "promptTokens");
    Objects.requireNonNull(reusableTokens, "reusableTokens");
    tokenization = requireDuration(tokenization, "tokenization");
    elapsed = requireDuration(elapsed, "elapsed");
    boolean known = status == Status.VERIFIED || status == Status.UNSUPPORTED;
    if (known != reusableTokens.isPresent()) {
      throw new IllegalArgumentException(
          "reusable tokens must be present exactly when the status is VERIFIED or UNSUPPORTED");
    }
    if (promptTokens.isPresent() && promptTokens.getAsInt() < 0) {
      throw new IllegalArgumentException("promptTokens must not be negative");
    }
    if (reusableTokens.isPresent()) {
      int reusable = reusableTokens.getAsInt();
      if (promptTokens.isEmpty() || reusable < 0 || reusable > promptTokens.getAsInt()) {
        throw new IllegalArgumentException("reusable tokens must be within the observed prompt");
      }
      if (status == Status.UNSUPPORTED && reusable != 0) {
        throw new IllegalArgumentException("an unsupported prompt cache cannot predict reuse");
      }
    }
    if (lineageEpoch < 0) {
      throw new IllegalArgumentException("lineageEpoch must not be negative");
    }
  }

  /** Returns an observation that was not taken. */
  public static PromptReuseObservation unavailable() {
    return new PromptReuseObservation(
        Status.UNAVAILABLE,
        OptionalInt.empty(),
        OptionalInt.empty(),
        0,
        Duration.ZERO,
        Duration.ZERO);
  }

  /** Returns the observation of a session whose background work has not finished. */
  public static PromptReuseObservation inFlight() {
    return new PromptReuseObservation(
        Status.IN_FLIGHT,
        OptionalInt.empty(),
        OptionalInt.empty(),
        0,
        Duration.ZERO,
        Duration.ZERO);
  }

  /** Returns whether the reusable count is a measurement rather than unknown. */
  public boolean known() {
    return reusableTokens.isPresent();
  }

  /** Returns the tokens execution is predicted to compute, when the reusable count is known. */
  public OptionalInt uncachedTokens() {
    return reusableTokens.isPresent()
        ? OptionalInt.of(promptTokens.getAsInt() - reusableTokens.getAsInt())
        : OptionalInt.empty();
  }

  /** Returns this observation with caller-side work, such as template rendering, added to it. */
  public PromptReuseObservation withAdditionalCost(Duration additional) {
    requireDuration(additional, "additional");
    return new PromptReuseObservation(
        status, promptTokens, reusableTokens, lineageEpoch, tokenization, elapsed.plus(additional));
  }

  private static Duration requireDuration(Duration value, String name) {
    Objects.requireNonNull(value, name);
    if (value.isNegative()) {
      throw new IllegalArgumentException(name + " must not be negative");
    }
    return value;
  }
}
