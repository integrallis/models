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
package com.integrallis.models.backend.purejava.internal;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;

/**
 * No pool in the inference modules sizes itself by the processor count (#481).
 *
 * <p>0.5.13 moved the GGUF executor and the native kernel pool to the compute-thread rule
 * (performance cores, then physical cores, capped by the JVM's budget) after measuring 2.88x on a
 * hybrid i9-14900HX. Three more pools kept reading {@code availableProcessors()} and nothing
 * noticed, because a unit test of one pool says nothing about the next one somebody writes. This
 * scans the main sources of every module that runs inference and fails on any processor-count read
 * outside {@code ComputeThreads}, the one class allowed to make it.
 */
class ProcessorCountSentinelTest {

  private static final List<String> MODULES =
      List.of("backend-java", "backend-native", "models-audio");

  private static final Path ALLOWED =
      Path.of(
          "backend-java",
          "src",
          "main",
          "java",
          "com",
          "integrallis",
          "models",
          "backend",
          "purejava",
          "internal",
          "ComputeThreads.java");

  /** Any call shape: {@code Runtime.getRuntime().availableProcessors()}, a held Runtime, or JMX. */
  private static final Pattern PROCESSOR_COUNT =
      Pattern.compile("\\b(?:get)?[aA]vailableProcessors\\s*\\(");

  private static final Pattern BLOCK_COMMENT = Pattern.compile("(?s)/\\*.*?\\*/");
  private static final Pattern LINE_COMMENT = Pattern.compile("//[^\\n]*");

  @Test
  void onlyComputeThreadsReadsTheProcessorCount() throws IOException {
    Path root = repositoryRoot();
    assertThat(root.resolve(ALLOWED))
        .as("the one sanctioned reader must exist, or this test is scanning the wrong tree")
        .isRegularFile();
    List<String> offenders = new ArrayList<>();
    int scanned = 0;
    for (String module : MODULES) {
      Path sources = root.resolve(module).resolve("src").resolve("main").resolve("java");
      assertThat(sources).as("main sources of " + module).isDirectory();
      try (Stream<Path> files = Files.walk(sources)) {
        for (Path file : files.filter(path -> path.toString().endsWith(".java")).toList()) {
          scanned++;
          if (root.relativize(file).equals(ALLOWED)) {
            continue;
          }
          offenders.addAll(offences(root, file));
        }
      }
    }
    assertThat(scanned).as("java files scanned").isGreaterThan(100);
    assertThat(offenders)
        .as(
            "size pools with ComputeThreads.defaultThreads() (the 0.5.13 performance-core rule);"
                + " a report that needs the raw count uses ComputeThreads.logicalProcessors()")
        .isEmpty();
  }

  private static List<String> offences(Path root, Path file) {
    String source;
    try {
      source = Files.readString(file, StandardCharsets.UTF_8);
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
    // Comments may discuss the processor count; only code may not read it. Blanking keeps line
    // numbers so a failure points at the right line.
    String code = blank(LINE_COMMENT, blank(BLOCK_COMMENT, source));
    List<String> found = new ArrayList<>();
    Matcher matcher = PROCESSOR_COUNT.matcher(code);
    while (matcher.find()) {
      int line = 1;
      for (int index = 0; index < matcher.start(); index++) {
        if (code.charAt(index) == '\n') {
          line++;
        }
      }
      found.add(root.relativize(file) + ":" + line);
    }
    return found;
  }

  private static String blank(Pattern pattern, String text) {
    Matcher matcher = pattern.matcher(text);
    StringBuilder out = new StringBuilder(text.length());
    int last = 0;
    while (matcher.find()) {
      out.append(text, last, matcher.start());
      out.append(matcher.group().replaceAll("[^\\n]", " "));
      last = matcher.end();
    }
    return out.append(text, last, text.length()).toString();
  }

  private static Path repositoryRoot() {
    Path directory = Path.of("").toAbsolutePath();
    while (directory != null && !Files.isRegularFile(directory.resolve("settings.gradle.kts"))) {
      directory = directory.getParent();
    }
    assertThat(directory).as("repository root above " + Path.of("").toAbsolutePath()).isNotNull();
    return directory;
  }
}
