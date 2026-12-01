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
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.integrallis.models.api.BackendConfiguration;
import com.integrallis.models.api.PortablePrefixCapabilities;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.test.NanoGgufModel;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * #482: the kernel {@code PureJavaBackend.load(Path)} discovers, and the native library identity
 * that makes its portable prefixes exact.
 */
class NativeDefaultKernelTest {

  private static Path configuredLibrary() {
    return Path.of(System.getProperty(RustFfmBackend.LIBRARY_PATH_PROPERTY));
  }

  @Test
  void theDefaultKernelIsTheConfiguredLibraryOnThePortableTextPolicy() throws Exception {
    var provider = new NativeGgufMatrixKernelProvider();
    var discovered = provider.openDefault(BackendConfiguration.empty());
    assertThat(discovered.kernel()).isPresent();
    try (var kernel = discovered.kernel().orElseThrow()) {
      assertThat(kernel).isInstanceOf(RustGgufBatchedMatrixKernel.class);
      // Not the LLaVA image-prefill policy, whose prefix transfer is not qualified.
      assertThat(kernel.usesReferenceDecoderArithmetic()).isFalse();
      assertThat(kernel.supportsPortablePrefixes()).isTrue();
      assertThat(kernel.portablePrefixBlocker()).isEmpty();
    }
  }

  /** The same settings RustFfmBackend resolves: a catalog thread recommendation applies. */
  @Test
  void theDefaultKernelTakesTheBackendConfigurationsThreadRecommendation() throws Exception {
    var configuration =
        new BackendConfiguration(
            Map.of(), Map.of(NativeKernelLibrary.THREAD_COUNT_PROPERTY, "3"), List.of(), Map.of());
    var discovered = new NativeGgufMatrixKernelProvider().openDefault(configuration);
    try (var kernel = (RustGgufBatchedMatrixKernel) discovered.kernel().orElseThrow()) {
      assertThat(kernel.threadCount()).isEqualTo(3);
    }
  }

  @Test
  void withNoLibraryConfiguredOrBundledTheProviderSaysWhatWasMissing() {
    assumeTrue(
        System.getenv(RustFfmBackend.LIBRARY_PATH_ENV) == null,
        RustFfmBackend.LIBRARY_PATH_ENV + " is set in this environment");
    String saved = System.getProperty(RustFfmBackend.LIBRARY_PATH_PROPERTY);
    System.clearProperty(RustFfmBackend.LIBRARY_PATH_PROPERTY);
    try {
      var discovered =
          new NativeGgufMatrixKernelProvider().openDefault(BackendConfiguration.empty());
      assertThat(discovered.kernel()).isEmpty();
      assertThat(discovered.unavailableReason())
          .contains(NativeKernelPlatform.current().id())
          .contains(BundledNativeKernelLibrary.METADATA_FILE_NAME);
    } finally {
      System.setProperty(RustFfmBackend.LIBRARY_PATH_PROPERTY, saved);
    }
  }

  @Test
  void aClasspathWithoutThePlatformArtifactResolvesToNothing(@TempDir Path dir) throws Exception {
    try (var empty = new URLClassLoader(new URL[0], null)) {
      assertThat(
              BundledNativeKernelLibrary.resolveIfPresent(
                  empty, NativeKernelPlatform.current(), dir.resolve("cache")))
          .isEmpty();
    }
  }

  /**
   * The identity is the content of the library the kernel loaded, read when it opened: the path is
   * not part of it, and replacing the file afterwards does not change it.
   */
  @Test
  void theLibraryIdentityIsItsContentPinnedWhenTheKernelOpens(@TempDir Path dir) throws Exception {
    Path library = configuredLibrary();
    Path copy = Files.copy(library, dir.resolve("copy-" + library.getFileName()));
    try (var fromCopy = RustGgufBatchedMatrixKernel.open(copy, 2);
        var fromOriginal = RustGgufBatchedMatrixKernel.open(library, 2)) {
      String pinned = fromCopy.portablePrefixFingerprint();
      assertThat(pinned).isEqualTo(fromOriginal.portablePrefixFingerprint());
      // Different bytes now sit at the path the kernel was opened from. Windows refuses to delete
      // or overwrite a loaded library but allows renaming it, so the loaded copy is moved aside
      // first; on every platform the path then holds content the kernel never loaded.
      Files.move(copy, dir.resolve("moved-" + library.getFileName()));
      Files.write(copy, new byte[] {1, 2, 3, 4, 5, 6});
      assertThat(fromCopy.portablePrefixBlocker()).isEmpty();
      assertThat(fromCopy.portablePrefixFingerprint()).isEqualTo(pinned);
    }
  }

  @Test
  void anUnreadableFileHasNoLibraryIdentity(@TempDir Path dir) {
    assertThat(NativeLibraryIdentity.sha256(dir.resolve("absent.so"))).isEmpty();
  }

  /**
   * A kernel whose library identity could not be established cannot advertise portability, and a
   * backend on it reports why and writes nothing.
   */
  @Test
  void aKernelWithoutALibraryIdentityReportsNativeIdentityUnavailable(@TempDir Path dir)
      throws Exception {
    var kernel =
        RustGgufBatchedMatrixKernel.open(
            configuredLibrary(), new NativeKernelSettings(2), Optional.empty());
    assertThat(kernel.supportsPortablePrefixes()).isFalse();
    assertThat(kernel.portablePrefixBlocker())
        .contains(PortablePrefixCapabilities.Status.NATIVE_IDENTITY_UNAVAILABLE);
    assertThatThrownBy(kernel::portablePrefixFingerprint)
        .isInstanceOf(UnsupportedOperationException.class);
    try (var backend =
        PureJavaBackend.load(NanoGgufModel.write(dir.resolve("nano.gguf")), kernel)) {
      assertThat(backend.portablePrefixCapabilities())
          .isEqualTo(
              PortablePrefixCapabilities.unsupported(
                  PortablePrefixCapabilities.Status.NATIVE_IDENTITY_UNAVAILABLE));
      assertThat(backend.supportsPortablePrefixes()).isFalse();
      assertThatThrownBy(backend::portablePrefixFingerprint)
          .isInstanceOf(UnsupportedOperationException.class);
    }
  }
}
