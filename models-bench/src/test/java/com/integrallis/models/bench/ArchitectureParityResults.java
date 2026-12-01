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
package com.integrallis.models.bench;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * The committed results of {@code experiments/architecture-parity}, read as data: one {@link Case}
 * per {@code results/<architecture>/} directory. A directory is replayed when its own artifacts
 * record a pass, by the two conditions {@code tools/run_parity.sh} prints PASS on:
 *
 * <ul>
 *   <li>{@code tokenization.txt} reads {@code tokenization equal: N N} (every prompt equal);
 *   <li>{@code comparison.json} ({@code logit-compare --json}) lists no failures.
 * </ul>
 *
 * <p>and it names its weights in {@code fixture.properties} ({@code fixture=<key>}, a key of {@code
 * backend-java/src/test/resources/model-fixtures.properties}). Anything else becomes a case with a
 * skip reason, so a failing or incomplete directory is reported, never silently dropped.
 */
final class ArchitectureParityResults {

  /** Fixtures at or above this size run under the {@code model-fixture} tag, not integration. */
  static final long HOSTED_RUNNER_FIXTURE_BYTES = 3_000_000_000L;

  static final String RESULTS_PROPERTY = "models.parity.results";
  static final String FIXTURE_FILE = "fixture.properties";
  static final String PROMPTS_DIRECTORY = "prompts";

  private static final Pattern TOKENIZATION = Pattern.compile("tokenization equal: (\\d+) (\\d+)");

  private ArchitectureParityResults() {}

  /** One {@code results/<architecture>/} directory. */
  record Case(String architecture, Path directory, String fixtureId, String skipReason) {

    boolean replayable() {
      return skipReason == null;
    }

    @Override
    public String toString() {
      return architecture;
    }
  }

  /** The results root: {@code -Dmodels.parity.results}, else the repository-relative default. */
  static Path root() {
    String configured = System.getProperty(RESULTS_PROPERTY);
    return configured != null
        ? Path.of(configured)
        : Path.of("..", "experiments", "architecture-parity", "results");
  }

  /** Every architecture directory under {@code root}, sorted by name. */
  static List<Case> discover(Path root) throws IOException {
    if (!Files.isDirectory(root)) {
      throw new IllegalStateException("architecture-parity results root not found: " + root);
    }
    List<Path> directories;
    try (Stream<Path> children = Files.list(root)) {
      directories = children.filter(Files::isDirectory).sorted().toList();
    }
    List<Case> cases = new ArrayList<>();
    for (Path directory : directories) {
      cases.add(read(directory));
    }
    return cases;
  }

  /** Reads one architecture directory. */
  static Case read(Path directory) throws IOException {
    String architecture = String.valueOf(directory.getFileName());
    String fixture = fixtureId(directory);
    String verdict = failedVerdict(directory);
    String reason;
    if (verdict != null) {
      reason = verdict;
    } else if (fixture == null) {
      reason = "passed, but names no pinned fixture (" + FIXTURE_FILE + " with fixture=<key>)";
    } else {
      reason = null;
    }
    return new Case(architecture, directory, fixture, reason);
  }

  /** The prompt files the oracle was given, in sequence order. */
  static List<Path> prompts(Path directory) throws IOException {
    Path prompts = directory.resolve(PROMPTS_DIRECTORY);
    if (!Files.isDirectory(prompts)) {
      throw new IllegalStateException(directory + " has no " + PROMPTS_DIRECTORY + "/ directory");
    }
    try (Stream<Path> files = Files.list(prompts)) {
      return files.filter(path -> path.toString().endsWith(".txt")).sorted().toList();
    }
  }

  private static String fixtureId(Path directory) throws IOException {
    Path file = directory.resolve(FIXTURE_FILE);
    if (!Files.isRegularFile(file)) {
      return null;
    }
    Properties properties = new Properties();
    try (Reader reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
      properties.load(reader);
    }
    String id = properties.getProperty("fixture");
    return id == null || id.isBlank() ? null : id.trim();
  }

  /** Why the directory's own artifacts do not record a pass, or {@code null} when they do. */
  private static String failedVerdict(Path directory) throws IOException {
    Path tokenization = directory.resolve("tokenization.txt");
    if (!Files.isRegularFile(tokenization)) {
      return "no tokenization.txt: the run did not complete";
    }
    String text = Files.readString(tokenization, StandardCharsets.UTF_8).trim();
    Matcher matcher = TOKENIZATION.matcher(text);
    if (!matcher.matches()) {
      return "tokenization.txt is not 'tokenization equal: N N': " + text;
    }
    if (!matcher.group(1).equals(matcher.group(2)) || "0".equals(matcher.group(2))) {
      return "verdict FAIL: prompt tokenization equal on "
          + matcher.group(1)
          + "/"
          + matcher.group(2)
          + " prompts";
    }
    Path comparison = directory.resolve("comparison.json");
    if (!Files.isRegularFile(comparison)) {
      return "no comparison.json: the run did not complete";
    }
    JsonNode failures = new ObjectMapper().readTree(comparison.toFile()).path("failures");
    if (!failures.isArray()) {
      return "comparison.json has no failures array";
    }
    if (!failures.isEmpty()) {
      List<String> listed = new ArrayList<>();
      failures.forEach(failure -> listed.add(failure.asText()));
      return "verdict FAIL: " + String.join("; ", listed);
    }
    return null;
  }
}
