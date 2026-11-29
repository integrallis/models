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
import java.util.OptionalInt;

/** Read-only prefix arithmetic shared by every execution path that retains prompt tokens. */
final class PromptLineage {
  private PromptLineage() {}

  /**
   * Returns how many leading prompt tokens execution would restore from {@code cached}.
   *
   * <p>At least one prompt token is always evaluated so the request produces fresh logits.
   */
  static int reusablePrefixLength(int[] cached, int[] prompt) {
    if (cached == null) {
      return 0;
    }
    int shared = 0;
    int limit = Math.min(cached.length, prompt.length);
    while (shared < limit && cached[shared] == prompt[shared]) {
      shared++;
    }
    return Math.min(shared, prompt.length - 1);
  }

  /** Returns whether {@code prompt} keeps an immutable prepared prefix and extends it. */
  static boolean retainsPreparedPrefix(int[] retainedPrefix, int[] prompt) {
    if (retainedPrefix == null) {
      return true;
    }
    if (prompt.length <= retainedPrefix.length) {
      return false;
    }
    for (int index = 0; index < retainedPrefix.length; index++) {
      if (prompt[index] != retainedPrefix[index]) {
        return false;
      }
    }
    return true;
  }

  /** Builds the observation of one tokenized prompt against a retained-lineage snapshot. */
  static PromptReuseObservation observe(
      int[] prompt,
      int[] cached,
      int[] retainedPrefix,
      long epoch,
      boolean rewindable,
      Duration tokenization,
      Duration elapsed) {
    OptionalInt promptTokens = OptionalInt.of(prompt.length);
    if (!rewindable) {
      return new PromptReuseObservation(
          PromptReuseObservation.Status.UNSUPPORTED,
          promptTokens,
          OptionalInt.of(0),
          epoch,
          tokenization,
          elapsed);
    }
    if (!retainsPreparedPrefix(retainedPrefix, prompt)) {
      return new PromptReuseObservation(
          PromptReuseObservation.Status.INCOMPATIBLE,
          promptTokens,
          OptionalInt.empty(),
          epoch,
          tokenization,
          elapsed);
    }
    return new PromptReuseObservation(
        PromptReuseObservation.Status.VERIFIED,
        promptTokens,
        OptionalInt.of(reusablePrefixLength(cached, prompt)),
        epoch,
        tokenization,
        elapsed);
  }
}
