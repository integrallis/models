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

/**
 * Cumulative lifecycle events that discarded a session's retained, reusable prompt state (#395).
 *
 * <p>Counters only grow. Two snapshots of one session subtract to the events between them, which is
 * how a router explains a predicted reuse that execution did not find. A prefix edit or rewind is
 * not counted here: execution still reuses the common prefix, and the reuse counts already report
 * it.
 *
 * @param resets explicit {@link TextGenerationSession#resetContext()} calls
 * @param resetTokens retained prompt tokens those resets discarded; a session forked from an
 *     immutable prefix keeps that prefix through a reset, so it is not counted
 * @param discards times execution dropped the whole retained lineage without a reset: a failed or
 *     cancelled generation, prefill or scoring call
 * @param discardedTokens retained prompt tokens those discards dropped
 */
public record PromptStateLifecycle(
    long resets, long resetTokens, long discards, long discardedTokens) {
  public PromptStateLifecycle {
    if (resets < 0 || resetTokens < 0 || discards < 0 || discardedTokens < 0) {
      throw new IllegalArgumentException("lifecycle counters must not be negative");
    }
  }

  /** Returns a session's state before any lifecycle event. */
  public static PromptStateLifecycle none() {
    return new PromptStateLifecycle(0, 0, 0, 0);
  }

  /** Returns the events recorded after {@code earlier}, a previous snapshot of the same session. */
  public PromptStateLifecycle since(PromptStateLifecycle earlier) {
    return new PromptStateLifecycle(
        resets - earlier.resets,
        resetTokens - earlier.resetTokens,
        discards - earlier.discards,
        discardedTokens - earlier.discardedTokens);
  }

  /** Returns whether no event is recorded. */
  public boolean isEmpty() {
    return resets == 0 && discards == 0;
  }

  PromptStateLifecycle plusReset(int tokens) {
    return new PromptStateLifecycle(resets + 1, resetTokens + tokens, discards, discardedTokens);
  }

  PromptStateLifecycle plusDiscard(int tokens) {
    return new PromptStateLifecycle(resets, resetTokens, discards + 1, discardedTokens + tokens);
  }
}
