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

import com.integrallis.models.api.BackendConfiguration;
import com.integrallis.models.api.InferenceSession;
import com.integrallis.models.api.OptimizationStatus;
import com.integrallis.models.api.SharedInferencePrefix;
import com.integrallis.models.backend.nativekernel.RustGgufBatchedMatrixKernel;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRegistry;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRequirement;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;

/**
 * #482 on real weights: portable prefixes on the route {@link PureJavaBackend#load(Path)} takes by
 * default when the native library is present, with Qwen3 0.6B Q4_0, whose Q4_0 projections the
 * native kernel executes.
 *
 * <p>Run by {@code :backend-java:nativeRoutePortablePrefixModelTest}, which builds the host
 * library, makes it discoverable and fetches the pinned fixture. The test fails rather than skips
 * when the library or the fixture is missing: that task exists only to run it.
 */
@Tag("integration")
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class NativeRoutePortablePrefixModelTest {

  private static final ModelFixtureRequirement QWEN3_0_6B_Q4_0 =
      ModelFixtureRequirement.of("hf://ggml-org/Qwen3-0.6B-GGUF")
          .version("[3.0.0,4.0.0)")
          .variant("q4_0")
          .backend("pure-java")
          .capability("text-generation");

  private static final String PREFIX_TEXT =
      "You are a careful assistant. The warehouse holds three kinds of crates: red crates weigh"
          + " twelve kilograms, blue crates weigh seven kilograms, and green crates weigh four"
          + " kilograms. A truck carries at most ninety kilograms.";
  private static final String SUFFIX_TEXT =
      " Question: how many blue crates fit on one truck? Answer:";
  private static final int GENERATED = 16;

  private Path model;
  private Path library;
  private int[] prefix;
  private int[] suffix;

  @BeforeAll
  void locate() throws IOException {
    model =
        ModelFixtureRegistry.fromClasspath()
            .resolve(QWEN3_0_6B_Q4_0)
            .orElseThrow()
            .localPath()
            .orElseThrow();
    assertThat(model).as("pinned Qwen3 0.6B Q4_0 fixture").isRegularFile();
    String configured = System.getProperty("models.native.kernels.library");
    assertThat(configured).as("models.native.kernels.library").isNotNull();
    library = Path.of(configured);
    assertThat(Files.isRegularFile(library)).as("%s is a file", library).isTrue();
    try (var backend =
        PureJavaBackend.load(model, BackendConfiguration.empty(), GgufBatchedMatrixKernel.none())) {
      prefix = backend.tokenizer().encode(PREFIX_TEXT);
      suffix = backend.tokenizer().encode(SUFFIX_TEXT);
    }
    assertThat(prefix.length).isGreaterThan(32);
  }

  private static void requireNativeRoute(PureJavaBackend backend) {
    var matrix =
        backend
            .diagnostics()
            .optimization(PureJavaBackend.NATIVE_BATCHED_MATRIX_KERNEL)
            .orElseThrow();
    assertThat(matrix.status()).as(matrix.reason()).isEqualTo(OptimizationStatus.ENABLED);
    assertThat(matrix.settings()).containsEntry("source", "discovered");
    assertThat(matrix.settings().get("implementation")).startsWith("rust-ffm-quantized-");
  }

  private byte[] prefillAndExport(PureJavaBackend backend) throws IOException {
    InferenceSession session = backend.openSession();
    backend.prefill(session, prefix, 0);
    SharedInferencePrefix frozen = backend.freezePrefix(session);
    var buffer = new ByteArrayOutputStream();
    backend.writePrefix(frozen, prefix.length, new DataOutputStream(buffer));
    return buffer.toByteArray();
  }

  private SharedInferencePrefix importInto(PureJavaBackend backend, byte[] bytes)
      throws IOException {
    return backend.readPrefix(
        new DataInputStream(new ByteArrayInputStream(bytes)), prefix.length, bytes.length);
  }

  private int[] continueGreedily(PureJavaBackend backend, InferenceSession session, float[][] out) {
    int[] tokens = new int[GENERATED];
    float[] logits = backend.prefill(session, suffix, prefix.length);
    int position = prefix.length + suffix.length;
    for (int step = 0; step < GENERATED; step++) {
      out[step] = logits.clone();
      tokens[step] = argmax(logits);
      logits = backend.forward(session, tokens[step], position++);
    }
    return tokens;
  }

  private static int argmax(float[] logits) {
    int best = 0;
    for (int i = 1; i < logits.length; i++) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }

  @Test
  void anImportedPrefixContinuesTokenForTokenAsRecomputingItOnTheNativeRoute() throws Exception {
    try (var donor = PureJavaBackend.load(model);
        var receiver = PureJavaBackend.load(model)) {
      requireNativeRoute(donor);
      requireNativeRoute(receiver);
      assertThat(donor.supportsPortablePrefixes()).isTrue();

      byte[] exported = prefillAndExport(donor);
      assertThat(prefillAndExport(receiver))
          .as("the receiver's own prefix: same identity, bit-identical KV")
          .isEqualTo(exported);

      var imported = importInto(receiver, exported);
      float[][] expectedLogits = new float[GENERATED][];
      float[][] actualLogits = new float[GENERATED][];
      int[] expected;
      int[] actual;
      try (var recomputed = receiver.openSession()) {
        receiver.prefill(recomputed, prefix, 0);
        expected = continueGreedily(receiver, recomputed, expectedLogits);
      }
      try (var fromImport = receiver.fork(imported)) {
        actual = continueGreedily(receiver, fromImport, actualLogits);
      }
      System.out.println(
          "native-route continuation tokens (recomputed / imported): "
              + Arrays.toString(expected)
              + " / "
              + Arrays.toString(actual));
      assertThat(actual).containsExactly(expected);
      for (int step = 0; step < GENERATED; step++) {
        assertThat(actualLogits[step])
            .as("logits at step %d", step)
            .containsExactly(expectedLogits[step]);
      }
    }
  }

  @Test
  void otherLibrarySettingsAndThePureJavaRouteAreRefused() throws Exception {
    try (var nativeRoute = PureJavaBackend.load(model);
        var otherThreads =
            PureJavaBackend.load(
                model,
                BackendConfiguration.empty(),
                RustGgufBatchedMatrixKernel.open(library, threadsOtherThanDefault()));
        var pureJava =
            PureJavaBackend.load(
                model, BackendConfiguration.empty(), GgufBatchedMatrixKernel.none())) {
      requireNativeRoute(nativeRoute);
      byte[] fromNative = prefillAndExport(nativeRoute);
      assertThatThrownBy(() -> importInto(otherThreads, fromNative))
          .isInstanceOf(IOException.class)
          .hasMessageContaining("identity");
      assertThatThrownBy(() -> importInto(pureJava, fromNative))
          .isInstanceOf(IOException.class)
          .hasMessageContaining("identity");
      byte[] fromPureJava = prefillAndExport(pureJava);
      assertThatThrownBy(() -> importInto(nativeRoute, fromPureJava))
          .isInstanceOf(IOException.class)
          .hasMessageContaining("identity");
    }
  }

  /** A worker count the default route does not use, so the two kernels' identities differ. */
  private static int threadsOtherThanDefault() {
    int defaultThreads =
        com.integrallis.models.backend.purejava.internal.ComputeThreads.defaultThreads();
    return defaultThreads == 1 ? 2 : defaultThreads - 1;
  }
}
