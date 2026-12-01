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

import com.integrallis.models.api.BackendConfiguration;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import com.integrallis.models.backend.purejava.spi.GgufMatrixKernelProvider;
import java.nio.file.Path;
import java.util.Objects;
import java.util.Optional;

/**
 * Makes the shipping Rust GGUF kernels available to multimodal decoders, and supplies the kernel
 * {@code PureJavaBackend.load(Path)} takes by default.
 */
public final class NativeGgufMatrixKernelProvider implements GgufMatrixKernelProvider {
  @Override
  public Optional<GgufBatchedMatrixKernel> open(int threads) {
    Optional<Path> configured = NativeKernelLibraryLocation.configured();
    if (configured.isPresent())
      return Optional.of(
          imageKernel(RustGgufBatchedMatrixKernel.open(configured.orElseThrow(), threads)));
    try {
      return Optional.of(imageKernel(RustGgufBatchedMatrixKernel.openBundled(threads)));
    } catch (IllegalStateException unavailable) {
      System.getLogger(getClass().getName())
          .log(
              System.Logger.Level.DEBUG,
              "Native GGUF kernels unavailable: {0}",
              unavailable.getMessage());
      return Optional.empty();
    }
  }

  /**
   * The kernel {@code RustFfmBackend.load(Path, BackendConfiguration)} opens: the same library
   * lookup and the same settings, on the text policy whose prefixes transfer. Absent when no
   * library is configured and no platform artifact is on the classpath, or the platform has no
   * build; a configured or bundled library that fails to open is thrown.
   */
  @Override
  public DefaultKernel openDefault(BackendConfiguration configuration) {
    Objects.requireNonNull(configuration, "configuration");
    NativeKernelSettings settings =
        NativeKernelSettings.fromSystemProperties(configuration.recommendations());
    Optional<Path> library = NativeKernelLibraryLocation.configured();
    if (library.isEmpty()) {
      NativeKernelPlatform platform;
      try {
        platform = NativeKernelPlatform.current();
      } catch (UnsupportedOperationException unsupported) {
        return DefaultKernel.unavailable(unsupported.getMessage());
      }
      library = BundledNativeKernelLibrary.resolveIfPresent(platform);
      if (library.isEmpty()) {
        return DefaultKernel.unavailable(
            BundledNativeKernelLibrary.missingArtifactMessage(platform));
      }
    }
    return DefaultKernel.of(RustGgufBatchedMatrixKernel.open(library.orElseThrow(), settings));
  }

  private static GgufBatchedMatrixKernel imageKernel(RustGgufBatchedMatrixKernel kernel) {
    // Select the measured batch size only when the loaded library supports packing.
    // The ordinary Q4_K reduction contract remains unchanged.
    kernel.configureImagePrefill();
    return kernel;
  }

  @Override
  public com.integrallis.models.backend.purejava.spi.BatchedCausalAttentionKernel openAttention(
      int threads, GgufBatchedMatrixKernel matrix) {
    if (!(matrix instanceof RustGgufBatchedMatrixKernel nativeMatrix)
        || !nativeMatrix.supportsHeadMajorAttention())
      return com.integrallis.models.backend.purejava.spi.BatchedCausalAttentionKernel.none();
    Optional<Path> configured = NativeKernelLibraryLocation.configured();
    try {
      var dense =
          configured.isEmpty()
              ? NativeDebertaKernels.load(threads)
              : NativeDebertaKernels.load(configured.orElseThrow(), threads);
      if (dense.supportsVisionAttention()) return new NativeCausalAttention(dense);
      dense.close();
      return com.integrallis.models.backend.purejava.spi.BatchedCausalAttentionKernel.none();
    } catch (java.io.IOException failure) {
      throw new IllegalStateException("Cannot open causal attention kernels", failure);
    }
  }
}
