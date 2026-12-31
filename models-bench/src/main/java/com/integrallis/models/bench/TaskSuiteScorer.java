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
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.StringWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import javax.tools.JavaCompiler;
import javax.tools.ToolProvider;

/**
 * Scores one generation of the frozen task suite (experiments/muse-glimmer-task-suite).
 *
 * <p>Every rule here is the README's, and none depends on which model produced the text:
 *
 * <ul>
 *   <li>{@code java}: the first fenced code block (or, when there is none, the whole answer) is
 *       written as the requested class with any {@code package} declaration removed, compiled with
 *       the task's test by the running JDK's compiler, and the test is run in a separate JVM with a
 *       20 s limit. It passes when the test exits 0 and prints {@code PASS}.
 *   <li>{@code grounded}: an answerable question passes when the answer contains every required
 *       fact (case-insensitive) and does not abstain; an unanswerable one passes when the answer
 *       contains {@code INSUFFICIENT_CONTEXT}.
 *   <li>{@code json}: the span from the first {@code {} to the last {@code }} parses as a JSON
 *       object whose expected keys hold the expected values (strings compared case-insensitively
 *       after trimming, numbers numerically, booleans exactly). Extra keys are allowed.
 *   <li>{@code contains}: the answer contains every required string, case-insensitively.
 * </ul>
 */
final class TaskSuiteScorer {

  static final String ABSTENTION = "INSUFFICIENT_CONTEXT";
  private static final Pattern FENCE =
      Pattern.compile("```[a-zA-Z]*\\s*\\n(.*?)```", Pattern.DOTALL);
  private static final Pattern PACKAGE = Pattern.compile("(?m)^\\s*package\\s+[\\w.]+\\s*;\\s*$");
  private static final long RUN_LIMIT_SECONDS = 20;

  record Verdict(boolean passed, String reason) {
    static Verdict pass() {
      return new Verdict(true, "pass");
    }

    static Verdict fail(String reason) {
      return new Verdict(false, reason);
    }
  }

  private final ObjectMapper mapper = new ObjectMapper();

  Verdict score(JsonNode scoring, String answer, Path workDirectory) throws IOException {
    String type = scoring.path("type").asText();
    return switch (type) {
      case "java" -> java(scoring, answer, workDirectory);
      case "grounded" -> grounded(scoring, answer);
      case "json" -> json(scoring, answer);
      case "contains" -> contains(scoring.path("mustContain"), answer);
      default -> throw new IllegalArgumentException("unknown scoring type: " + type);
    };
  }

  static String extractCode(String answer) {
    Matcher fence = FENCE.matcher(answer);
    String code = fence.find() ? fence.group(1) : answer;
    return PACKAGE.matcher(code).replaceAll("");
  }

  private Verdict java(JsonNode scoring, String answer, Path workDirectory) throws IOException {
    String className = scoring.path("className").asText();
    Path directory = Files.createDirectories(workDirectory);
    Path source = directory.resolve(className + ".java");
    Path test = directory.resolve("SolutionTest.java");
    Files.writeString(source, extractCode(answer), StandardCharsets.UTF_8);
    Files.writeString(test, scoring.path("test").asText(), StandardCharsets.UTF_8);
    JavaCompiler compiler = ToolProvider.getSystemJavaCompiler();
    if (compiler == null) {
      throw new IllegalStateException("no system Java compiler: run the scorer on a JDK");
    }
    StringWriter diagnostics = new StringWriter();
    var fileManager = compiler.getStandardFileManager(null, Locale.ROOT, StandardCharsets.UTF_8);
    try (fileManager) {
      boolean compiled =
          compiler
              .getTask(
                  diagnostics,
                  fileManager,
                  null,
                  List.of("-d", directory.toString(), "-nowarn", "-proc:none"),
                  null,
                  fileManager.getJavaFileObjects(source, test))
              .call();
      if (!compiled) {
        String first = diagnostics.toString().lines().findFirst().orElse("");
        return Verdict.fail("compile: " + first.replace(directory.toString(), ""));
      }
    }
    String java = ProcessHandle.current().info().command().orElse("java");
    Process process =
        new ProcessBuilder(java, "-Xmx256m", "-cp", directory.toString(), "SolutionTest")
            .redirectErrorStream(true)
            .start();
    ByteArrayOutputStream output = new ByteArrayOutputStream();
    Thread drain =
        Thread.ofVirtual()
            .start(
                () -> {
                  try (InputStream in = process.getInputStream()) {
                    in.transferTo(output);
                  } catch (IOException ignored) {
                    // the process output is diagnostic only
                  }
                });
    try {
      if (!process.waitFor(RUN_LIMIT_SECONDS, TimeUnit.SECONDS)) {
        process.destroyForcibly();
        return Verdict.fail("timeout");
      }
      drain.join(TimeUnit.SECONDS.toMillis(5));
    } catch (InterruptedException interrupted) {
      process.destroyForcibly();
      Thread.currentThread().interrupt();
      return Verdict.fail("interrupted");
    }
    String printed = output.toString(StandardCharsets.UTF_8);
    if (process.exitValue() == 0 && printed.contains("PASS")) {
      return Verdict.pass();
    }
    String first = printed.lines().findFirst().orElse("");
    return Verdict.fail("test exit " + process.exitValue() + ": " + first);
  }

  private static Verdict grounded(JsonNode scoring, String answer) {
    boolean abstained = answer.contains(ABSTENTION);
    if (!scoring.path("answerable").asBoolean()) {
      return abstained ? Verdict.pass() : Verdict.fail("answered an unanswerable question");
    }
    if (abstained) {
      return Verdict.fail("abstained on an answerable question");
    }
    return contains(scoring.path("mustContain"), answer);
  }

  private static Verdict contains(JsonNode required, String answer) {
    String lower = answer.toLowerCase(Locale.ROOT);
    for (JsonNode item : required) {
      if (!lower.contains(item.asText().toLowerCase(Locale.ROOT))) {
        return Verdict.fail("missing: " + item.asText());
      }
    }
    return Verdict.pass();
  }

  private Verdict json(JsonNode scoring, String answer) {
    int open = answer.indexOf('{');
    int close = answer.lastIndexOf('}');
    if (open < 0 || close < open) {
      return Verdict.fail("no JSON object");
    }
    JsonNode parsed;
    try {
      parsed = mapper.readTree(answer.substring(open, close + 1));
    } catch (IOException failure) {
      return Verdict.fail("invalid JSON");
    }
    if (!parsed.isObject()) {
      return Verdict.fail("not an object");
    }
    for (Map.Entry<String, JsonNode> field : scoring.path("expected").properties()) {
      JsonNode actual = parsed.get(field.getKey());
      if (actual == null || !matches(field.getValue(), actual)) {
        return Verdict.fail("field " + field.getKey());
      }
    }
    return Verdict.pass();
  }

  private static boolean matches(JsonNode expected, JsonNode actual) {
    if (expected.isTextual()) {
      return actual.isTextual()
          && expected.asText().strip().equalsIgnoreCase(actual.asText().strip());
    }
    if (expected.isNumber()) {
      return actual.isNumber() && expected.decimalValue().compareTo(actual.decimalValue()) == 0;
    }
    if (expected.isBoolean()) {
      return actual.isBoolean() && expected.asBoolean() == actual.asBoolean();
    }
    return expected.equals(actual);
  }

  /** Deletes a scoring work directory and everything under it. */
  static void deleteRecursively(Path directory) throws IOException {
    if (!Files.exists(directory)) {
      return;
    }
    try (Stream<Path> walk = Files.walk(directory)) {
      List<Path> paths = new ArrayList<>(walk.sorted(Comparator.reverseOrder()).toList());
      for (Path path : paths) {
        Files.deleteIfExists(path);
      }
    }
  }
}
