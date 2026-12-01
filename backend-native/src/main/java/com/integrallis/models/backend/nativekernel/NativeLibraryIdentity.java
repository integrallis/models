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

import com.integrallis.models.backend.purejava.cache.PrefixFingerprint;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Optional;

/**
 * The content identity of a native kernel library, read when a kernel opens it.
 *
 * <p>A portable prefix is exact only between kernels running the same library bytes. The digest is
 * taken immediately before the library is loaded, so a file replaced or removed afterwards does not
 * change what the kernel reports, and the path is not part of it: two copies of one build are one
 * identity. A library whose bytes cannot be read has no identity, and its kernel reports {@code
 * NATIVE_IDENTITY_UNAVAILABLE} instead of advertising portable prefixes.
 */
final class NativeLibraryIdentity {
  private NativeLibraryIdentity() {}

  /** The SHA-256 of the library's bytes as lowercase hex, or empty when they cannot be read. */
  static Optional<String> sha256(Path library) {
    try {
      return Optional.of(PrefixFingerprint.sha256Hex(library));
    } catch (IOException | SecurityException unreadable) {
      return Optional.empty();
    }
  }
}
