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

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Request-time facts that determine whether conversation state can safely move between models.
 *
 * @param cachedPrefixTokens per-model cache hints supplied by the caller. They are not verified
 *     against the current prompt; supply {@code prefixObserver} for verified counts
 * @param prefixObserver read-only observation of each eligible candidate's reusable prefix for the
 *     current request. When it is not {@link PrefixReuseObserver#none()}, the router replaces the
 *     cache hints with verified observations for eligible candidates and gives unobserved
 *     candidates no cache credit
 */
public record RoutingContinuity(
    boolean activeToolLoop,
    boolean contextPortable,
    Map<String, Integer> cachedPrefixTokens,
    String ownerModelId,
    PrefixReuseObserver prefixObserver) {
  private static final RoutingContinuity NONE = new RoutingContinuity(false, true, Map.of());

  /** Retains the original constructor; session affinity supplies ownership when available. */
  public RoutingContinuity(
      boolean activeToolLoop, boolean contextPortable, Map<String, Integer> cachedPrefixTokens) {
    this(activeToolLoop, contextPortable, cachedPrefixTokens, null);
  }

  /** Retains the four-argument constructor; no prefix observer is configured. */
  public RoutingContinuity(
      boolean activeToolLoop,
      boolean contextPortable,
      Map<String, Integer> cachedPrefixTokens,
      String ownerModelId) {
    this(
        activeToolLoop,
        contextPortable,
        cachedPrefixTokens,
        ownerModelId,
        PrefixReuseObserver.none());
  }

  /** Returns whether a prefix observer supplies verified evidence for this request. */
  public boolean observesPrefixReuse() {
    return prefixObserver != PrefixReuseObserver.none();
  }

  /** Validates and defensively copies the evidence. */
  public RoutingContinuity {
    if (ownerModelId != null && ownerModelId.isBlank())
      throw new IllegalArgumentException("ownerModelId must not be blank");
    cachedPrefixTokens = Map.copyOf(cachedPrefixTokens);
    prefixObserver = prefixObserver == null ? PrefixReuseObserver.none() : prefixObserver;
    cachedPrefixTokens.forEach(
        (model, tokens) -> {
          if (model == null || model.isBlank()) {
            throw new IllegalArgumentException("cached-prefix model id must not be blank");
          }
          if (tokens == null || tokens < 0) {
            throw new IllegalArgumentException("cached-prefix tokens must not be negative");
          }
        });
  }

  /** Returns portable, non-tool-loop continuity with no cache evidence. */
  public static RoutingContinuity none() {
    return NONE;
  }

  public static Builder builder() {
    return new Builder();
  }

  /** Fluent builder. */
  public static final class Builder {
    private String ownerModelId;
    private boolean activeToolLoop;
    private boolean contextPortable = true;
    private final Map<String, Integer> cachedPrefixTokens = new LinkedHashMap<>();
    private PrefixReuseObserver prefixObserver = PrefixReuseObserver.none();

    private Builder() {}

    /** Supplies verified, on-demand reuse observations for eligible candidates. */
    public Builder prefixObserver(PrefixReuseObserver value) {
      this.prefixObserver = java.util.Objects.requireNonNull(value, "prefixObserver");
      return this;
    }

    /** Binds non-portable state to its producing model, even without a remembered session. */
    public Builder ownerModelId(String value) {
      this.ownerModelId = value;
      return this;
    }

    public Builder activeToolLoop(boolean value) {
      this.activeToolLoop = value;
      return this;
    }

    public Builder contextPortable(boolean value) {
      this.contextPortable = value;
      return this;
    }

    public Builder cachedPrefixTokens(String modelId, int tokens) {
      if (tokens < 0) {
        throw new IllegalArgumentException("cached-prefix tokens must not be negative");
      }
      cachedPrefixTokens.put(modelId, tokens);
      return this;
    }

    public RoutingContinuity build() {
      return new RoutingContinuity(
          activeToolLoop, contextPortable, cachedPrefixTokens, ownerModelId, prefixObserver);
    }
  }
}
