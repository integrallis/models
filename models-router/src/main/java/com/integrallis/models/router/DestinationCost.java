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
import java.util.Locale;
import java.util.Objects;
import java.util.OptionalDouble;
import java.util.OptionalInt;

/**
 * One eligible destination's estimated time to first token, with each contribution.
 *
 * <p>Only produced when the experimental estimated-time ranking is enabled. The prefill rate and
 * pending work are measured from feedback; the total is an estimate built from them. Unknown parts
 * are empty, never zero, and {@code unknownReason} says which part was missing.
 *
 * @param modelId the destination
 * @param reusableTokens verified reusable tokens for the current request, when observed
 * @param uncachedTokens tokens the destination is predicted to evaluate, when observed
 * @param prefillMillisPerToken the destination's measured prefill rate, when fresh
 * @param uncachedPrefillMillis uncached tokens times the measured rate
 * @param pendingMillis estimated remaining time of work already assigned to the destination
 * @param pendingRequests in-flight assignments still holding a reservation
 * @param estimatedMillis {@code pendingMillis + uncachedPrefillMillis}, when every part is known
 * @param observationCost time already spent observing this destination for this request
 * @param unknownReason empty when the estimate is complete, otherwise the missing part
 */
public record DestinationCost(
    String modelId,
    OptionalInt reusableTokens,
    OptionalInt uncachedTokens,
    OptionalDouble prefillMillisPerToken,
    OptionalDouble uncachedPrefillMillis,
    OptionalDouble pendingMillis,
    int pendingRequests,
    OptionalDouble estimatedMillis,
    Duration observationCost,
    String unknownReason) {
  public DestinationCost {
    Objects.requireNonNull(modelId, "modelId");
    Objects.requireNonNull(reusableTokens, "reusableTokens");
    Objects.requireNonNull(uncachedTokens, "uncachedTokens");
    Objects.requireNonNull(prefillMillisPerToken, "prefillMillisPerToken");
    Objects.requireNonNull(uncachedPrefillMillis, "uncachedPrefillMillis");
    Objects.requireNonNull(pendingMillis, "pendingMillis");
    Objects.requireNonNull(estimatedMillis, "estimatedMillis");
    Objects.requireNonNull(observationCost, "observationCost");
    unknownReason = unknownReason == null ? "" : unknownReason;
    if (pendingRequests < 0) {
      throw new IllegalArgumentException("pendingRequests must not be negative");
    }
    if (estimatedMillis.isPresent() != unknownReason.isEmpty()) {
      throw new IllegalArgumentException("an estimate is present exactly when nothing is unknown");
    }
  }

  /** Returns whether every contribution to the estimate is known. */
  public boolean known() {
    return estimatedMillis.isPresent();
  }

  /** Renders the contributions without any prompt content. */
  public String explain() {
    StringBuilder text = new StringBuilder(modelId);
    if (known()) {
      text.append(
          String.format(
              Locale.ROOT,
              " est %.1fms = pending %.1fms (%d) + %d uncached tok x %.3fms",
              estimatedMillis.getAsDouble(),
              pendingMillis.getAsDouble(),
              pendingRequests,
              uncachedTokens.getAsInt(),
              prefillMillisPerToken.getAsDouble()));
    } else {
      text.append(" unknown (").append(unknownReason).append(')');
    }
    return text.append(
            String.format(Locale.ROOT, ", observed %.3fms", observationCost.toNanos() / 1.0e6))
        .toString();
  }
}
