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

import java.util.Optional;

/**
 * Observes the current request's reusable prefix for one candidate, on demand.
 *
 * <p>The router calls it only for candidates that passed every eligibility filter and any
 * continuity lock, so an observation is never paid for a candidate that could not be chosen. An
 * empty result means unknown and earns no cache credit; it is never read as zero reuse.
 */
@FunctionalInterface
public interface PrefixReuseObserver {
  /** Returns verified evidence for the candidate, or empty when it could not be observed. */
  Optional<PrefixReuseEvidence> observe(String modelId);

  /** Returns an observer that observes nothing, so routing uses only supplied cache counts. */
  static PrefixReuseObserver none() {
    return NoObserver.INSTANCE;
  }

  /** The shared no-op observer; identity marks "no observer configured". */
  enum NoObserver implements PrefixReuseObserver {
    INSTANCE;

    @Override
    public Optional<PrefixReuseEvidence> observe(String modelId) {
      return Optional.empty();
    }
  }
}
