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
package com.integrallis.models.backend.purejava.deberta;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.vectors.core.VectorUtil;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;

/**
 * The DeBERTa reranker's pool follows the compute-thread rule the GGUF executor and the native
 * kernel pool use, not {@code availableProcessors() - 2} (#481).
 *
 * <p>On an SMT or hybrid machine the two numbers differ, and this is where the test can fail: on a
 * machine where they coincide it passes either way, which is why the source sentinel exists too.
 */
@Isolated
class DebertaParallelismTest {

  private static final String KEY = DebertaV2ForwardPass.PARALLELISM_PROPERTY;

  @Test
  void defaultsToTheSharedComputeThreadCount() {
    withProperty(
        null,
        () ->
            assertThat(DebertaV2ForwardPass.resolveParallelism())
                .isEqualTo(VectorUtil.computeThreads()));
  }

  @Test
  void anExplicitPropertyStillWins() {
    withProperty("3", () -> assertThat(DebertaV2ForwardPass.resolveParallelism()).isEqualTo(3));
  }

  @Test
  void aNonPositivePropertyIsRejected() {
    withProperty(
        "0",
        () ->
            assertThatThrownBy(DebertaV2ForwardPass::resolveParallelism)
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining(KEY));
  }

  static void withProperty(String value, Runnable body) {
    String previous = System.getProperty(KEY);
    try {
      if (value == null) {
        System.clearProperty(KEY);
      } else {
        System.setProperty(KEY, value);
      }
      body.run();
    } finally {
      if (previous == null) {
        System.clearProperty(KEY);
      } else {
        System.setProperty(KEY, previous);
      }
    }
  }
}
