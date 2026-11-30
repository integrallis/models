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
package com.integrallis.models.bench.pools;

import com.integrallis.vectors.core.VectorUtil;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * The two arms of the #481 pool-sizing gate, applied before a model is loaded.
 *
 * <p>{@code default} clears the pool's property so it takes the build's own default; on this branch
 * that is the shared compute-thread count. {@code legacy} sets the property to the number the pool
 * resolved to before #481, so both arms run the same code and differ only in that count. The
 * resolved count is printed so the arm is observable in the log, not assumed.
 */
final class PoolArm {

  static final String DEFAULT = "default";
  static final String LEGACY = "legacy";

  private PoolArm() {}

  /** {@code availableProcessors()}: the embedding encoder before #481. */
  static int legacyProcessorCount() {
    return Math.max(1, Runtime.getRuntime().availableProcessors());
  }

  /** {@code processors - 2} above four: the DeBERTa reranker and GLiNER pools before #481. */
  static int legacyLeaveTwo() {
    int processors = legacyProcessorCount();
    return processors > 4 ? processors - 2 : processors;
  }

  static void apply(String pool, String property, String arm, int legacyThreads) {
    int resolved;
    switch (arm) {
      case DEFAULT -> {
        System.clearProperty(property);
        resolved = VectorUtil.computeThreads();
      }
      case LEGACY -> {
        System.setProperty(property, Integer.toString(legacyThreads));
        resolved = legacyThreads;
      }
      default -> throw new IllegalArgumentException("arm must be default or legacy: " + arm);
    }
    System.err.printf(
        "pool-sizing-481 pool=%s arm=%s %s=%d availableProcessors=%d computeThreads=%d%n",
        pool, arm, property, resolved, legacyProcessorCount(), VectorUtil.computeThreads());
  }

  static Path requiredPath(String property) {
    String value = System.getProperty(property);
    if (value == null || value.isBlank()) {
      throw new IllegalStateException("set -D" + property);
    }
    Path path = Path.of(value);
    if (!Files.exists(path)) {
      throw new IllegalStateException(property + " does not exist: " + path);
    }
    return path;
  }
}
