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
package com.integrallis.models.backend.nativekernel;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.core.VectorUtil;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;

/**
 * The GLiNER native DeBERTa pool and a bare {@link NativeKernelLibrary#open(java.nio.file.Path)}
 * follow the shared compute-thread rule, not {@code availableProcessors()} (#481).
 */
@Isolated
class PoolThreadCountTest {

  @Test
  void glinerDefaultsToTheSharedComputeThreadCount() {
    withProperty(
        "models.deberta.threads",
        null,
        () ->
            assertThat(RustGlinerClassificationModel.threadCount())
                .isEqualTo(VectorUtil.computeThreads()));
  }

  @Test
  void glinerHonoursTheDebertaThreadProperty() {
    withProperty(
        "models.deberta.threads",
        "3",
        () -> assertThat(RustGlinerClassificationModel.threadCount()).isEqualTo(3));
  }

  @Test
  void aBareLibraryOpenDefaultsToTheSharedComputeThreadCount() {
    withProperty(
        NativeKernelLibrary.THREAD_COUNT_PROPERTY,
        null,
        () ->
            assertThat(NativeKernelLibrary.configuredThreadCount())
                .isEqualTo(VectorUtil.computeThreads()));
  }

  private static void withProperty(String key, String value, Runnable body) {
    String previous = System.getProperty(key);
    try {
      if (value == null) {
        System.clearProperty(key);
      } else {
        System.setProperty(key, value);
      }
      body.run();
    } finally {
      if (previous == null) {
        System.clearProperty(key);
      } else {
        System.setProperty(key, previous);
      }
    }
  }
}
