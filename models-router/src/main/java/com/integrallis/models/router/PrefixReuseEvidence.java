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

import java.time.Duration;
import java.util.Objects;

/**
 * A verified count of how much of the current request one candidate could restore from KV state it
 * already holds, measured against that candidate's own rendered and tokenized prompt.
 *
 * <p>Counts are in the candidate's own tokens; they are not comparable across candidates with
 * different tokenizers, which is why cost-aware ranking converts them to time with that candidate's
 * own measured prefill rate.
 *
 * @param promptTokens tokens in the candidate's rendering of the current request
 * @param reusableTokens tokens execution is predicted to restore
 * @param observationCost time spent rendering, tokenizing and comparing for this observation
 */
public record PrefixReuseEvidence(int promptTokens, int reusableTokens, Duration observationCost) {
  public PrefixReuseEvidence {
    if (promptTokens < 0 || reusableTokens < 0 || reusableTokens > promptTokens) {
      throw new IllegalArgumentException("requires 0 <= reusableTokens <= promptTokens");
    }
    Objects.requireNonNull(observationCost, "observationCost");
    if (observationCost.isNegative()) {
      throw new IllegalArgumentException("observationCost must not be negative");
    }
  }

  /** Returns the tokens execution is predicted to evaluate. */
  public int uncachedTokens() {
    return promptTokens - reusableTokens;
  }
}
