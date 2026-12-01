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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.integrallis.models.api.BackendConfiguration;
import com.integrallis.models.api.OptimizationStatus;
import com.integrallis.models.api.PortablePrefixCapabilities;
import com.integrallis.models.api.SharedInferencePrefix;
import com.integrallis.models.backend.nativekernel.RustGgufBatchedMatrixKernel;
import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * #482: portable prefixes on the route {@link PureJavaBackend#load(Path)} takes by default when the
 * native library is present.
 *
 * <p>The fixture's projections are Q4_0, a type the native kernel accepts, so the projections run
 * in Rust and not in the Vector API. Skipped when no native library is discoverable; {@code
 * testWithNativeKernels} makes the host library discoverable in every CI check.
 */
class NativeRoutePortablePrefixTest {

  private static final int[] PREFIX = {2, 3, 4, 5, 6, 7, 8, 9};
  private static final int[] SUFFIX = {10, 11, 12};
  private static final int GENERATED = 8;

  private static Path nativeLibrary() {
    String configured = System.getProperty("models.native.kernels.library");
    assumeTrue(configured != null, "models.native.kernels.library is not set");
    Path library = Path.of(configured);
    assumeTrue(Files.isRegularFile(library), library + " is not a file");
    return library;
  }

  private static Path model(Path dir) throws IOException {
    return PureJavaBackendTest.buildNanoModelFile(dir, new Random(42), GgufTensorType.Q4_0, 2, 2);
  }

  private static void requireNativeRoute(PureJavaBackend backend) {
    var matrix =
        backend
            .diagnostics()
            .optimization(PureJavaBackend.NATIVE_BATCHED_MATRIX_KERNEL)
            .orElseThrow();
    assertThat(matrix.status()).as(matrix.reason()).isEqualTo(OptimizationStatus.ENABLED);
    assertThat(matrix.settings().get("implementation")).startsWith("rust-ffm-quantized-");
  }

  private static byte[] export(PureJavaBackend backend, SharedInferencePrefix prefix, int tokens)
      throws IOException {
    var buffer = new ByteArrayOutputStream();
    backend.writePrefix(prefix, tokens, new DataOutputStream(buffer));
    return buffer.toByteArray();
  }

  private static SharedInferencePrefix importInto(PureJavaBackend backend, byte[] bytes, int tokens)
      throws IOException {
    return backend.readPrefix(
        new DataInputStream(new ByteArrayInputStream(bytes)), tokens, bytes.length);
  }

  private static byte[] prefillAndExport(PureJavaBackend backend) throws IOException {
    var session = backend.openSession();
    backend.prefill(session, PREFIX, 0);
    var prefix = backend.freezePrefix(session);
    return export(backend, prefix, PREFIX.length);
  }

  /** Prefills the suffix, then decodes greedily; every step's logits are returned. */
  private static float[][] continueGreedily(
      PureJavaBackend backend, com.integrallis.models.api.InferenceSession session) {
    float[][] steps = new float[GENERATED + 1][];
    float[] logits = backend.prefill(session, SUFFIX, PREFIX.length);
    steps[0] = logits.clone();
    int position = PREFIX.length + SUFFIX.length;
    for (int step = 1; step <= GENERATED; step++) {
      logits = backend.forward(session, argmax(logits), position++);
      steps[step] = logits.clone();
    }
    return steps;
  }

  private static int argmax(float[] logits) {
    int best = 0;
    for (int i = 1; i < logits.length; i++) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }

  private static int[] tokens(float[][] steps) {
    return Arrays.stream(steps).mapToInt(NativeRoutePortablePrefixTest::argmax).toArray();
  }

  @Test
  void aPrefixExportedOnTheDefaultNativeRouteContinuesExactlyAsRecomputingIt(@TempDir Path dir)
      throws Exception {
    nativeLibrary();
    Path model = model(dir);
    try (var donor = PureJavaBackend.load(model);
        var receiver = PureJavaBackend.load(model)) {
      requireNativeRoute(donor);
      requireNativeRoute(receiver);
      assertThat(donor.portablePrefixCapabilities())
          .isEqualTo(
              PortablePrefixCapabilities.supported(
                  PortablePrefixCapabilities.Truncation.ANY_PREFIX));
      assertThat(donor.portablePrefixFingerprint()).isEqualTo(receiver.portablePrefixFingerprint());

      byte[] exported = prefillAndExport(donor);
      assertThat((long) exported.length).isEqualTo(donor.portablePrefixBytes(PREFIX.length));
      // The receiver computing the same prefix itself produces the same bytes: identity and KV.
      assertThat(prefillAndExport(receiver)).isEqualTo(exported);

      var imported = importInto(receiver, exported, PREFIX.length);
      try (var fromImport = receiver.fork(imported);
          var recomputed = receiver.openSession()) {
        receiver.prefill(recomputed, PREFIX, 0);
        float[][] expected = continueGreedily(receiver, recomputed);
        float[][] actual = continueGreedily(receiver, fromImport);
        assertThat(tokens(actual)).containsExactly(tokens(expected));
        for (int step = 0; step < expected.length; step++) {
          assertThat(actual[step]).as("logits at step %d", step).containsExactly(expected[step]);
        }
      }
    }
  }

  /** The default route is the explicit-kernel route: a prefix moves between them. */
  @Test
  void theDefaultRouteAndAnExplicitlyOpenedKernelShareOneIdentity(@TempDir Path dir)
      throws Exception {
    Path library = nativeLibrary();
    Path model = model(dir);
    try (var donor = PureJavaBackend.load(model);
        var receiver =
            PureJavaBackend.load(
                model, BackendConfiguration.empty(), RustGgufBatchedMatrixKernel.open(library))) {
      requireNativeRoute(donor);
      byte[] exported = prefillAndExport(donor);
      var imported = importInto(receiver, exported, PREFIX.length);
      assertThat(imported.checkpoint()).isEqualTo(PREFIX.length);
    }
  }

  @Test
  void aPrefixFromADifferentNativeThreadCountIsRefused(@TempDir Path dir) throws Exception {
    Path library = nativeLibrary();
    Path model = model(dir);
    try (var donor = PureJavaBackend.load(model, RustGgufBatchedMatrixKernel.open(library, 2));
        var receiver = PureJavaBackend.load(model, RustGgufBatchedMatrixKernel.open(library, 3))) {
      assertThat(donor.portablePrefixFingerprint())
          .isNotEqualTo(receiver.portablePrefixFingerprint());
      byte[] exported = prefillAndExport(donor);
      assertThatThrownBy(() -> importInto(receiver, exported, PREFIX.length))
          .isInstanceOf(IOException.class)
          .hasMessageContaining("identity");
    }
  }

  /**
   * A second copy of the library with different bytes is a different library: its prefixes are
   * refused even though the code that runs may be the same. Trailing bytes after the last segment
   * leave the image loadable on ELF and Mach-O.
   */
  @Test
  void aPrefixFromADifferentLibraryIsRefused(@TempDir Path dir) throws Exception {
    Path library = nativeLibrary();
    Path model = model(dir);
    Path altered = dir.resolve("altered-" + library.getFileName());
    Files.copy(library, altered);
    Files.write(
        altered,
        new byte[] {0x4d, 0x4f, 0x44, 0x45, 0x4c, 0x53},
        java.nio.file.StandardOpenOption.APPEND);
    try (var donor = PureJavaBackend.load(model, RustGgufBatchedMatrixKernel.open(library, 2));
        var receiver = PureJavaBackend.load(model, RustGgufBatchedMatrixKernel.open(altered, 2))) {
      assertThat(donor.portablePrefixFingerprint())
          .isNotEqualTo(receiver.portablePrefixFingerprint());
      byte[] exported = prefillAndExport(donor);
      assertThatThrownBy(() -> importInto(receiver, exported, PREFIX.length))
          .isInstanceOf(IOException.class)
          .hasMessageContaining("identity");
    }
  }

  /**
   * The native kernel and the Vector API do not promise bit-identical KV state, so the contract
   * forbids moving a prefix between them, in either direction.
   */
  @Test
  void prefixesDoNotMoveBetweenTheNativeAndThePureJavaRoutes(@TempDir Path dir) throws Exception {
    nativeLibrary();
    Path model = model(dir);
    try (var nativeRoute = PureJavaBackend.load(model);
        var pureJava =
            PureJavaBackend.load(
                model, BackendConfiguration.empty(), GgufBatchedMatrixKernel.none())) {
      requireNativeRoute(nativeRoute);
      assertThat(pureJava.supportsPortablePrefixes()).isTrue();
      assertThat(nativeRoute.portablePrefixFingerprint())
          .isNotEqualTo(pureJava.portablePrefixFingerprint());

      byte[] fromNative = prefillAndExport(nativeRoute);
      assertThatThrownBy(() -> importInto(pureJava, fromNative, PREFIX.length))
          .isInstanceOf(IOException.class)
          .hasMessageContaining("identity");

      byte[] fromPureJava = prefillAndExport(pureJava);
      assertThatThrownBy(() -> importInto(nativeRoute, fromPureJava, PREFIX.length))
          .isInstanceOf(IOException.class)
          .hasMessageContaining("identity");
    }
  }
}
