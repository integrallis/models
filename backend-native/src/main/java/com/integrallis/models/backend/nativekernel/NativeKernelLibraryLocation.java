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

import java.nio.file.Path;
import java.util.Optional;

/**
 * Where the Models native kernel library comes from: {@value RustFfmBackend#LIBRARY_PATH_PROPERTY},
 * then {@value RustFfmBackend#LIBRARY_PATH_ENV}, then the integrity-checked platform artifact on
 * the classpath. One lookup for every route that opens the library: {@code RustFfmBackend}, the
 * multimodal decoders' provider, and the kernel {@code PureJavaBackend.load(Path)} discovers.
 */
final class NativeKernelLibraryLocation {
  private NativeKernelLibraryLocation() {}

  /** The library a deployment named explicitly, if any. */
  static Optional<Path> configured() {
    String configured = System.getProperty(RustFfmBackend.LIBRARY_PATH_PROPERTY);
    if (configured == null || configured.isBlank()) {
      configured = System.getenv(RustFfmBackend.LIBRARY_PATH_ENV);
    }
    return configured == null || configured.isBlank()
        ? Optional.empty()
        : Optional.of(Path.of(configured));
  }

  /** The configured library, else the bundled one; throws when neither exists. */
  static Path require() {
    return configured().orElseGet(BundledNativeKernelLibrary::resolve);
  }
}
