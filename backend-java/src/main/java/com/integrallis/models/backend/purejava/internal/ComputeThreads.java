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
package com.integrallis.models.backend.purejava.internal;

import com.integrallis.vectors.core.VectorUtil;

/**
 * The one place the inference modules decide how many threads a compute pool gets.
 *
 * <p>Every pool sizes itself to {@link VectorUtil#computeThreads()}: performance cores, then
 * physical cores, never more than the JVM's processor budget. 0.5.13 moved the GGUF executor and
 * the native kernel pool to that rule after MEASURING, on a 32-logical i9-14900HX (8 performance
 * cores, 16 efficiency), one typed decision at 2530 ms with {@code availableProcessors()} threads
 * and 877 ms with eight: a barrier makes each dispatch cost its slowest member, so one
 * efficiency-core thread held up the rest. The embedding encoder, the DeBERTa reranker and GLiNER
 * kept reading the processor count (#481); they now come here.
 *
 * <p>Nothing else in {@code backend-java}, {@code backend-native} or {@code models-audio} may call
 * {@code availableProcessors()}. {@code ProcessorCountSentinelTest} enforces it.
 *
 * <p>Internal backend infrastructure; not a public API.
 */
public final class ComputeThreads {

  private ComputeThreads() {}

  /**
   * The default size of a compute pool on this machine.
   *
   * <p>The provider's answer is guarded rather than trusted: a thread count must be at least one,
   * and a provider that cannot answer -- or a static replaced wholesale in a test, which makes an
   * unstubbed {@code int} return zero -- must degrade to the processor count instead of becoming a
   * settings failure far from its cause.
   */
  public static int defaultThreads() {
    int shared = VectorUtil.computeThreads();
    return shared > 0 ? shared : logicalProcessors();
  }

  /**
   * A pool's size: the system property if set, otherwise {@link #defaultThreads()}.
   *
   * @throws IllegalArgumentException if the property is set but is not an integer of at least one
   */
  public static int fromProperty(String property) {
    return resolve(property, System.getProperty(property), defaultThreads());
  }

  /**
   * A pool's size: the system property if set, otherwise {@code defaultThreads}. For a pool whose
   * measured default is not {@link #defaultThreads()}.
   *
   * @throws IllegalArgumentException if the property is set but is not an integer of at least one
   */
  public static int fromProperty(String property, int defaultThreads) {
    return resolve(property, System.getProperty(property), defaultThreads);
  }

  /**
   * The raw logical processor count, for reports and fingerprints that record the machine. Do not
   * size a pool with it; that is what {@link #defaultThreads()} is for, unless a measurement says
   * otherwise for that pool (the DeBERTa reranker, #481).
   */
  public static int logicalProcessors() {
    return Math.max(1, Runtime.getRuntime().availableProcessors());
  }

  static int resolve(String property, String configured, int defaultThreads) {
    if (configured == null || configured.isBlank()) {
      return defaultThreads;
    }
    int requested;
    try {
      requested = Integer.parseInt(configured.trim());
    } catch (NumberFormatException failure) {
      throw new IllegalArgumentException(property + " must be an integer: " + configured, failure);
    }
    if (requested < 1) {
      throw new IllegalArgumentException(property + " must be >= 1: " + requested);
    }
    return requested;
  }
}
