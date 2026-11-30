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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.vectors.core.VectorUtil;
import org.junit.jupiter.api.Test;

/** One parsing contract for every pool's thread property (#481). */
class ComputeThreadsTest {

  @Test
  void theDefaultIsTheSharedComputeThreadCount() {
    assertThat(ComputeThreads.defaultThreads()).isEqualTo(VectorUtil.computeThreads());
  }

  @Test
  void anUnsetOrBlankPropertyTakesTheDefault() {
    assertThat(ComputeThreads.resolve("p", null, 6)).isEqualTo(6);
    assertThat(ComputeThreads.resolve("p", "  ", 6)).isEqualTo(6);
  }

  @Test
  void anExplicitCountWinsAndIsTrimmed() {
    assertThat(ComputeThreads.resolve("p", " 3 ", 6)).isEqualTo(3);
  }

  @Test
  void aNonPositiveCountIsRejectedNamingTheProperty() {
    assertThatThrownBy(() -> ComputeThreads.resolve("models.x.threads", "0", 6))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.x.threads");
  }

  @Test
  void aNonIntegerIsRejectedRatherThanSilentlyIgnored() {
    assertThatThrownBy(() -> ComputeThreads.resolve("models.x.threads", "eight", 6))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.x.threads must be an integer");
  }
}
