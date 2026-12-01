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
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.integrallis.models.api.BackendConfiguration;
import com.integrallis.models.api.OptimizationDecision;
import com.integrallis.models.api.OptimizationStatus;
import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import com.integrallis.models.backend.purejava.spi.GgufMatrixKernelProvider;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;
import java.util.ServiceLoader;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Issue #482. {@link PureJavaBackend#load(Path)} takes the bundled native batched kernel when the
 * library is present and falls back to the Vector API when it is absent or switched off; the
 * diagnostics must say which route ran and why, so a published number can name its route.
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

  /**
   * Whether {@link PureJavaBackend#load(Path)} can discover a native kernel library in this JVM:
   * asks the providers it asks. {@code testWithNativeKernels} configures the host library by
   * property, and the release build puts the platform artifact on the classpath, which the property
   * alone does not show.
   */
  private static boolean nativeLibraryDiscoverable() throws Exception {
    for (GgufMatrixKernelProvider provider :
        ServiceLoader.load(
            GgufMatrixKernelProvider.class, PureJavaBackend.class.getClassLoader())) {
      GgufMatrixKernelProvider.DefaultKernel found =
          provider.openDefault(BackendConfiguration.empty());
      if (found.kernel().isPresent()) {
        found.kernel().orElseThrow().close();
        return true;
      }
    }
    return false;
  }

  private static OptimizationDecision matrixDecision(PureJavaBackend backend) {
    return backend
        .diagnostics()
        .optimization(PureJavaBackend.NATIVE_BATCHED_MATRIX_KERNEL)
        .orElseThrow();
  }

  /**
   * The owner decision on #482: with the native library present, {@link PureJavaBackend#load(Path)}
   * takes the bundled Rust batched-matrix kernel, the same kernel {@code RustFfmBackend} opens.
   * Runs in {@code testWithNativeKernels}, which makes the host library discoverable.
   */
  @Test
  void theFileOnlyLoadTakesTheNativeKernelWhenTheLibraryIsPresent(@TempDir Path dir)
      throws Exception {
    assumeTrue(nativeLibraryDiscoverable(), "no native kernel library is discoverable in this JVM");
    try (PureJavaBackend backend = PureJavaBackend.load(model(dir))) {
      OptimizationDecision matrix = matrixDecision(backend);
      assertThat(matrix.status()).isEqualTo(OptimizationStatus.ENABLED);
      assertThat(matrix.settings()).containsEntry("source", "discovered");
      assertThat(matrix.settings().get("implementation")).startsWith("rust-ffm-quantized-");
      assertThat(backend.name()).isEqualTo("pure-java");
    }
  }

  /** A library that is present but cannot open fails the load and names the opt-out. */
  @Test
  void aPresentLibraryThatFailsToOpenNamesTheOptOut(@TempDir Path dir) throws Exception {
    assumeTrue(nativeLibraryDiscoverable(), "no native kernel library is discoverable in this JVM");
    Path broken = Files.write(dir.resolve("broken-kernels.lib"), new byte[] {1, 2, 3, 4});
    String previous = System.getProperty("models.native.kernels.library");
    System.setProperty("models.native.kernels.library", broken.toString());
    try {
      assertThatThrownBy(() -> PureJavaBackend.load(model(dir)))
          .isInstanceOf(IllegalStateException.class)
          .hasMessageContaining(PureJavaBackend.NATIVE_KERNELS_PROPERTY + "=false")
          .hasCauseInstanceOf(Throwable.class);
    } finally {
      if (previous == null) {
        System.clearProperty("models.native.kernels.library");
      } else {
        System.setProperty("models.native.kernels.library", previous);
      }
    }
  }

  /** Without the library the load falls back to the Vector API and says why. */
  @Test
  void theFileOnlyLoadFallsBackAndSaysWhyWhenNoLibraryIsPresent(@TempDir Path dir)
      throws Exception {
    assumeFalse(nativeLibraryDiscoverable(), "a native kernel library is discoverable in this JVM");
    try (PureJavaBackend backend = PureJavaBackend.load(model(dir))) {
      OptimizationDecision matrix = matrixDecision(backend);
      OptimizationDecision attention =
          backend
              .diagnostics()
              .optimization(PureJavaBackend.NATIVE_BATCHED_ATTENTION_KERNEL)
              .orElseThrow();
      assertThat(matrix.status()).isEqualTo(OptimizationStatus.DISABLED);
      assertThat(matrix.settings())
          .containsEntry("implementation", "vector-api")
          .containsEntry("source", "unavailable");
      assertThat(matrix.reason()).contains("no native kernel library");
      assertThat(attention.status()).isEqualTo(OptimizationStatus.DISABLED);
      assertThat(attention.settings()).containsEntry("implementation", "java");
    }
  }

  /** The switch keeps the file-only load on the Vector API whether or not the library exists. */
  @Test
  void theSwitchKeepsTheFileOnlyLoadOnTheVectorApi(@TempDir Path dir) throws Exception {
    String previous = System.getProperty(PureJavaBackend.NATIVE_KERNELS_PROPERTY);
    System.setProperty(PureJavaBackend.NATIVE_KERNELS_PROPERTY, "false");
    try (PureJavaBackend backend = PureJavaBackend.load(model(dir))) {
      OptimizationDecision matrix = matrixDecision(backend);
      assertThat(matrix.status()).isEqualTo(OptimizationStatus.DISABLED);
      assertThat(matrix.settings())
          .containsEntry("implementation", "vector-api")
          .containsEntry("source", "switched-off");
      assertThat(matrix.reason()).contains(PureJavaBackend.NATIVE_KERNELS_PROPERTY + "=false");
    } finally {
      restore(previous);
    }
  }

  /** A misspelt value fails the load instead of silently choosing a route. */
  @Test
  void anUnrecognisedSwitchValueIsRefused(@TempDir Path dir) throws Exception {
    Path model = model(dir);
    String previous = System.getProperty(PureJavaBackend.NATIVE_KERNELS_PROPERTY);
    System.setProperty(PureJavaBackend.NATIVE_KERNELS_PROPERTY, "flase");
    try {
      assertThatThrownBy(() -> PureJavaBackend.load(model).close())
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining(PureJavaBackend.NATIVE_KERNELS_PROPERTY)
          .hasMessageContaining("flase");
    } finally {
      restore(previous);
    }
  }

  /** Passing {@code none()} to a kernel-taking overload is the explicit pure-Java route. */
  @Test
  void suppliedNoneIsThePureJavaRouteWhetherOrNotTheLibraryIsPresent(@TempDir Path dir)
      throws Exception {
    try (PureJavaBackend backend =
        PureJavaBackend.load(
            model(dir), BackendConfiguration.empty(), GgufBatchedMatrixKernel.none())) {
      OptimizationDecision matrix = matrixDecision(backend);
      assertThat(matrix.status()).isEqualTo(OptimizationStatus.DISABLED);
      assertThat(matrix.settings())
          .containsEntry("implementation", "vector-api")
          .containsEntry("source", "supplied");
    }
  }

  private static void restore(String previous) {
    if (previous == null) {
      System.clearProperty(PureJavaBackend.NATIVE_KERNELS_PROPERTY);
    } else {
      System.setProperty(PureJavaBackend.NATIVE_KERNELS_PROPERTY, previous);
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
      assertThat(matrix.settings())
          .containsEntry("implementation", "declining-test-kernel")
          .containsEntry("source", "supplied");
      assertThat(attention.status()).isEqualTo(OptimizationStatus.ENABLED);
      assertThat(attention.settings())
          .containsEntry(
              "implementation",
              PortablePrefixAttentionOwnershipTest.RetainingKernel.class.getName());
    }
  }
}
