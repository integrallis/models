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
package com.integrallis.models.backend.purejava;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.models.api.OptimizationDecision;
import com.integrallis.models.api.OptimizationStatus;
import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Issue #482. A comparison run through {@link PureJavaBackend#load(Path)} has no native batched
 * kernel, and one run through ModelJars has one; the diagnostics must say which, so a published
 * number can name its route.
 */
@Tag("unit")
class NativeKernelRouteDiagnosticsTest {

  /** Declines every shape; its presence, not its arithmetic, is what is reported. */
  static final class DecliningKernel implements GgufBatchedMatrixKernel {
    @Override
    public String implementation() {
      return "declining-test-kernel";
    }

    @Override
    public boolean supports(GgufTensorType type) {
      return false;
    }

    @Override
    public void multiply(
        float[] output,
        float[] input,
        MemorySegment weights,
        GgufTensorType type,
        int batchSize,
        int rows,
        int cols) {
      throw new AssertionError("declined shapes must not reach the kernel");
    }
  }

  private static Path model(Path dir) throws Exception {
    return PureJavaBackendTest.buildNanoModelFile(dir, new Random(42), GgufTensorType.F32, 2, 2);
  }

  @Test
  void theFileOnlyLoadReportsNoNativeKernels(@TempDir Path dir) throws Exception {
    try (PureJavaBackend backend = PureJavaBackend.load(model(dir))) {
      OptimizationDecision matrix =
          backend
              .diagnostics()
              .optimization(PureJavaBackend.NATIVE_BATCHED_MATRIX_KERNEL)
              .orElseThrow();
      OptimizationDecision attention =
          backend
              .diagnostics()
              .optimization(PureJavaBackend.NATIVE_BATCHED_ATTENTION_KERNEL)
              .orElseThrow();
      assertThat(matrix.status()).isEqualTo(OptimizationStatus.DISABLED);
      assertThat(matrix.settings()).containsEntry("implementation", "vector-api");
      assertThat(attention.status()).isEqualTo(OptimizationStatus.DISABLED);
      assertThat(attention.settings()).containsEntry("implementation", "java");
    }
  }

  @Test
  void suppliedKernelsAreReportedByImplementation(@TempDir Path dir) throws Exception {
    try (PureJavaBackend backend =
        PureJavaBackend.load(
            model(dir),
            new DecliningKernel(),
            new PortablePrefixAttentionOwnershipTest.RetainingKernel())) {
      OptimizationDecision matrix =
          backend
              .diagnostics()
              .optimization(PureJavaBackend.NATIVE_BATCHED_MATRIX_KERNEL)
              .orElseThrow();
      OptimizationDecision attention =
          backend
              .diagnostics()
              .optimization(PureJavaBackend.NATIVE_BATCHED_ATTENTION_KERNEL)
              .orElseThrow();
      assertThat(matrix.status()).isEqualTo(OptimizationStatus.ENABLED);
      assertThat(matrix.settings()).containsEntry("implementation", "declining-test-kernel");
      assertThat(attention.status()).isEqualTo(OptimizationStatus.ENABLED);
      assertThat(attention.settings())
          .containsEntry(
              "implementation",
              PortablePrefixAttentionOwnershipTest.RetainingKernel.class.getName());
    }
  }
}
