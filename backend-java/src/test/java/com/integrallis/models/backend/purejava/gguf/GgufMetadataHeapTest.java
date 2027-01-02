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
package com.integrallis.models.backend.purejava.gguf;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Metadata arrays under a small heap, in a forked JVM so {@code -Xmx} is the test's to choose. A
 * 16 MiB uint8 array boxed one record per byte needs hundreds of MiB; stored compactly it needs
 * its own size. An array over the metadata budget is refused with a {@link MalformedGgufException}
 * before anything is allocated, not left to end in {@link OutOfMemoryError}.
 */
@Tag("unit")
class GgufMetadataHeapTest {

  private static final String HEAP = "-Xmx96m";

  @TempDir Path directory;

  @Test
  void sixteenMebibyteByteArrayParsesUnderASmallHeap() throws Exception {
    Path file = directory.resolve("blob16.gguf");
    GgufMetadataHeapProbe.write(file, 16L << 20);

    String output = probe(file);

    assertThat(output).contains("PARSED true").contains("arrayLength " + (16 << 20));
  }

  @Test
  void arrayOverTheMetadataBudgetIsRefusedCleanly() throws Exception {
    Path file = directory.resolve("blob80.gguf");
    GgufMetadataHeapProbe.write(file, 80L << 20);

    String output = probe(file);

    assertThat(output)
        .contains("FAILED " + MalformedGgufException.class.getName())
        .contains("metadata budget")
        .doesNotContain("OutOfMemoryError");
  }

  private static String probe(Path file) throws Exception {
    String classpath =
        Path.of(GgufParser.class.getProtectionDomain().getCodeSource().getLocation().toURI())
            + File.pathSeparator
            + Path.of(
                GgufMetadataHeapProbe.class
                    .getProtectionDomain()
                    .getCodeSource()
                    .getLocation()
                    .toURI());
    Path output = Files.createTempFile("gguf-metadata-heap-", ".log");
    Process process =
        new ProcessBuilder(
                Path.of(System.getProperty("java.home"), "bin", "java").toString(),
                HEAP,
                "-cp",
                classpath,
                GgufMetadataHeapProbe.class.getName(),
                "parse",
                file.toString())
            .redirectErrorStream(true)
            .redirectOutput(output.toFile())
            .start();
    try {
      assertThat(process.waitFor(120, TimeUnit.SECONDS)).as("heap probe finished").isTrue();
      String result = Files.readString(output);
      assertThat(process.exitValue()).as(result).isZero();
      return result;
    } finally {
      if (process.isAlive()) {
        process.destroyForcibly();
      }
      Files.deleteIfExists(output);
    }
  }
}
