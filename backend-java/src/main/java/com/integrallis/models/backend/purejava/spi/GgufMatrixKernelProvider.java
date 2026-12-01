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
package com.integrallis.models.backend.purejava.spi;

import com.integrallis.models.api.BackendConfiguration;
import java.util.Objects;
import java.util.Optional;

/**
 * Optional owned matrix accelerator: the multimodal GGUF decoders' kernel, and the kernel {@code
 * PureJavaBackend.load(Path)} takes by default.
 */
public interface GgufMatrixKernelProvider {
  /** Opens a kernel; the receiving backend owns and closes it. */
  Optional<GgufBatchedMatrixKernel> open(int threads);

  /**
   * Opens the batched matrix kernel {@code PureJavaBackend.load(Path)} and {@code
   * PureJavaBackend.load(Path, BackendConfiguration)} take by default (#482), resolved from {@code
   * configuration} the way the provider's own backend resolves it. The receiving backend owns and
   * closes the kernel.
   *
   * <p>A provider whose library is absent returns {@link DefaultKernel#unavailable(String)} with
   * what was missing. A library that is present but cannot be opened is a failure, not an absence,
   * and is thrown.
   */
  default DefaultKernel openDefault(BackendConfiguration configuration) {
    return DefaultKernel.unavailable(getClass().getName() + " supplies no default kernel");
  }

  /** A discovered default kernel, or why there is none. */
  record DefaultKernel(Optional<GgufBatchedMatrixKernel> kernel, String unavailableReason) {
    public DefaultKernel {
      Objects.requireNonNull(kernel, "kernel");
      Objects.requireNonNull(unavailableReason, "unavailableReason");
      if (kernel.isPresent() != unavailableReason.isEmpty()) {
        throw new IllegalArgumentException("a kernel and an unavailable reason are exclusive");
      }
    }

    public static DefaultKernel of(GgufBatchedMatrixKernel kernel) {
      return new DefaultKernel(Optional.of(kernel), "");
    }

    public static DefaultKernel unavailable(String reason) {
      if (reason.isBlank()) throw new IllegalArgumentException("reason must not be blank");
      return new DefaultKernel(Optional.empty(), reason);
    }
  }

  /** Opens the matching retained attention kernel, when supported. */
  default BatchedCausalAttentionKernel openAttention(int threads, GgufBatchedMatrixKernel matrix) {
    return BatchedCausalAttentionKernel.none();
  }
}
