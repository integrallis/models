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
import com.fasterxml.jackson.databind.SerializationFeature;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.ToDoubleFunction;

/**
 * {@code compare-builds}: a candidate build against a baseline build of the same in-process
 * backend, from four benchmark reports taken in ABBA order on one host (#477).
 *
 * <p>Run the benchmark four times, baseline, candidate, candidate, baseline, with identical
 * options, then pass the four reports in that order. Speed is judged by {@link AbbaRule} on each
 * round's trial median of TTFT, prefill milliseconds per prompt token and decode milliseconds per
 * output token. Output is judged token-exact: every trial's output SHA-256 must be equal in all
 * four rounds. {@code --expect-output-change} declares that the candidate is meant to change
 * output; each build must then still repeat itself (R1 = R4 and R2 = R3), and the change is
 * reported.
 */
final class BuildComparisonCli {

  static final int SCHEMA_VERSION = 1;
  private static final Set<String> OPTIONS = Set.of("rounds", "json", "markdown");
  private static final String EXPECT_OUTPUT_CHANGE = "--expect-output-change";

  private BuildComparisonCli() {}

  /** The token-exact output check over the four rounds. */
  record OutputCheck(
      boolean expectOutputChange,
      boolean baselineRepeats,
      boolean candidateRepeats,
      boolean buildsAgree,
      List<String> failures) {
    OutputCheck {
      failures = List.copyOf(failures);
    }
  }

  record Report(
      int schemaVersion,
      String createdAt,
      String modelId,
      String artifactSha256,
      List<String> rounds,
      List<String> roundRevisions,
      Map<String, AbbaRule.Result> speed,
      OutputCheck outputs,
      List<String> failures) {
    Report {
      rounds = List.copyOf(rounds);
      roundRevisions = new ArrayList<>(roundRevisions);
      speed = new LinkedHashMap<>(speed);
      failures = List.copyOf(failures);
    }

    boolean passed() {
      return failures.isEmpty();
    }
  }

  static int run(String[] args) throws IOException {
    boolean expectOutputChange = false;
    List<String> remaining = new ArrayList<>();
    for (String arg : args) {
      if (EXPECT_OUTPUT_CHANGE.equals(arg)) {
        expectOutputChange = true;
      } else {
        remaining.add(arg);
      }
    }
    Map<String, String> values = options(remaining);
    String rounds = values.get("rounds");
    if (rounds == null || rounds.isBlank()) {
      throw new IllegalArgumentException(
          "--rounds baseline.json,candidate.json,candidate.json,baseline.json is required");
    }
    List<Path> files = Arrays.stream(rounds.split(",")).map(String::trim).map(Path::of).toList();
    ObjectMapper mapper = new ObjectMapper();
    List<BenchmarkReport> reports = new ArrayList<>();
    List<String> revisions = new ArrayList<>();
    for (Path file : files) {
      reports.add(mapper.readValue(file.toFile(), BenchmarkReport.class));
      revisions.add(revision(mapper, file));
    }
    Report report =
        compare(
            files.stream().map(Path::toString).toList(), reports, revisions, expectOutputChange);

    for (Map.Entry<String, AbbaRule.Result> metric : report.speed().entrySet()) {
      System.out.println(metric.getKey() + ": " + metric.getValue().describe());
    }
    System.out.printf(
        Locale.ROOT,
        "outputs: baseline repeats=%s candidate repeats=%s builds agree=%s%s%n",
        report.outputs().baselineRepeats(),
        report.outputs().candidateRepeats(),
        report.outputs().buildsAgree(),
        report.outputs().expectOutputChange() ? " (output change declared)" : "");
    report.failures().forEach(failure -> System.out.println("FAIL: " + failure));
    if (values.containsKey("json")) {
      Path json = Path.of(values.get("json"));
      createParent(json);
      new ObjectMapper()
          .enable(SerializationFeature.INDENT_OUTPUT)
          .writeValue(json.toFile(), report);
      RunProvenance.write(
          json,
          RunProvenance.meta(
              "compare-builds", Arrays.asList(args), false, RunProvenance.locate(), List.of()));
    }
    if (values.containsKey("markdown")) {
      Path markdown = Path.of(values.get("markdown"));
      createParent(markdown);
      Files.writeString(markdown, markdown(report));
    }
    return report.passed() ? 0 : 1;
  }

  static Report compare(
      List<String> names,
      List<BenchmarkReport> reports,
      List<String> revisions,
      boolean expectOutputChange) {
    if (reports.size() != 4) {
      throw new IllegalArgumentException(
          "compare-builds needs four reports in ABBA order: baseline, candidate, candidate,"
              + " baseline");
    }
    BenchmarkReport reference = reports.getFirst();
    for (BenchmarkReport report : reports) {
      requireEqual("backend", reference.backend(), report.backend());
      requireEqual("model ID", reference.modelId(), report.modelId());
      requireEqual("artifact SHA-256", reference.artifactSha256(), report.artifactSha256());
      requireEqual("benchmark run", reference.run(), report.run());
      requireEqual("benchmark environment", reference.environment(), report.environment());
      requireEqual(
          "input token series",
          reference.trials().stream().map(TrialMeasurement::inputTokens).toList(),
          report.trials().stream().map(TrialMeasurement::inputTokens).toList());
      if (report.trials().isEmpty()
          || report.trials().stream().anyMatch(trial -> !trial.successful())) {
        throw new IllegalArgumentException("every round needs successful trials");
      }
    }

    Map<String, AbbaRule.Result> speed = new LinkedHashMap<>();
    speed.put("ttftMillis", rule(reports, TrialMeasurement::ttftMillis));
    speed.put(
        "prefillMillisPerToken", rule(reports, trial -> 1000.0 / trial.prefillTokensPerSecond()));
    speed.put(
        "decodeMillisPerToken", rule(reports, trial -> 1000.0 / trial.decodeTokensPerSecond()));

    List<List<String>> outputs =
        reports.stream()
            .map(report -> report.trials().stream().map(TrialMeasurement::outputSha256).toList())
            .toList();
    boolean baselineRepeats = outputs.get(0).equals(outputs.get(3));
    boolean candidateRepeats = outputs.get(1).equals(outputs.get(2));
    boolean buildsAgree =
        baselineRepeats && candidateRepeats && outputs.get(0).equals(outputs.get(1));
    List<String> outputFailures = new ArrayList<>();
    if (!baselineRepeats) {
      outputFailures.add("the baseline build did not repeat its own outputs (R1 != R4)");
    }
    if (!candidateRepeats) {
      outputFailures.add("the candidate build did not repeat its own outputs (R2 != R3)");
    }
    if (!expectOutputChange && baselineRepeats && candidateRepeats && !buildsAgree) {
      outputFailures.add(
          "the candidate's outputs differ from the baseline's. If the change is meant to alter"
              + " output, pass "
              + EXPECT_OUTPUT_CHANGE
              + " and say so where the change is recorded");
    }
    OutputCheck outputCheck =
        new OutputCheck(
            expectOutputChange, baselineRepeats, candidateRepeats, buildsAgree, outputFailures);

    List<String> failures = new ArrayList<>();
    for (Map.Entry<String, AbbaRule.Result> metric : speed.entrySet()) {
      if (!metric.getValue().passed()) {
        failures.add(metric.getKey() + ": " + metric.getValue().describe());
      }
    }
    failures.addAll(outputFailures);
    if (revisions.get(0) != null
        && !Objects.equals(revisions.get(0), revisions.get(3))
        && revisions.get(3) != null) {
      failures.add("the two baseline rounds name different source revisions");
    }
    if (revisions.get(1) != null
        && !Objects.equals(revisions.get(1), revisions.get(2))
        && revisions.get(2) != null) {
      failures.add("the two candidate rounds name different source revisions");
    }
    return new Report(
        SCHEMA_VERSION,
        Instant.now().toString(),
        reference.modelId(),
        reference.artifactSha256(),
        names,
        revisions,
        speed,
        outputCheck,
        failures);
  }

  private static AbbaRule.Result rule(
      List<BenchmarkReport> reports, ToDoubleFunction<TrialMeasurement> metric) {
    List<List<Double>> rounds = new ArrayList<>();
    for (BenchmarkReport report : reports) {
      rounds.add(report.trials().stream().mapToDouble(metric).boxed().toList());
    }
    return AbbaRule.compareSamples(rounds);
  }

  static String markdown(Report report) {
    StringBuilder text = new StringBuilder();
    text.append("| metric | baseline | candidate | regression | bound | noise | verdict |\n")
        .append("| --- | ---: | ---: | ---: | ---: | ---: | --- |\n");
    for (Map.Entry<String, AbbaRule.Result> metric : report.speed().entrySet()) {
      AbbaRule.Result result = metric.getValue();
      text.append(
          String.format(
              Locale.ROOT,
              "| %s | %.3f | %.3f | %+.2f%% | %.2f%% | %.2f%% | %s |%n",
              metric.getKey(),
              result.baseline(),
              result.candidate(),
              result.regression() * 100,
              result.bound() * 100,
              result.noise() * 100,
              result.verdict()));
    }
    OutputCheck outputs = report.outputs();
    text.append('\n')
        .append(
            String.format(
                Locale.ROOT,
                "Outputs: baseline repeats %s, candidate repeats %s, builds agree %s%s.%n",
                outputs.baselineRepeats(),
                outputs.candidateRepeats(),
                outputs.buildsAgree(),
                outputs.expectOutputChange() ? " (output change declared)" : ""));
    if (!report.failures().isEmpty()) {
      text.append("\nFailed:\n");
      report.failures().forEach(failure -> text.append("- ").append(failure).append('\n'));
    }
    return text.toString();
  }

  /** The source revision the round's meta record names, when one sits beside the report. */
  private static String revision(ObjectMapper mapper, Path report) throws IOException {
    Path meta = RunProvenance.metaPath(report);
    if (!Files.isRegularFile(meta)) {
      return null;
    }
    JsonNode source = mapper.readTree(meta.toFile()).path("source");
    JsonNode revision = source.path("revision");
    return revision.isTextual() ? revision.asText() : null;
  }

  private static Map<String, String> options(List<String> args) {
    Map<String, String> values = new HashMap<>();
    for (int index = 0; index < args.size(); index += 2) {
      String option = args.get(index);
      if (!option.startsWith("--") || index + 1 >= args.size()) {
        throw new IllegalArgumentException("options must use --name value pairs: " + option);
      }
      String name = option.substring(2);
      if (!OPTIONS.contains(name)) {
        throw new IllegalArgumentException("unknown option: " + option);
      }
      if (values.put(name, args.get(index + 1)) != null) {
        throw new IllegalArgumentException("duplicate option: " + option);
      }
    }
    return values;
  }

  private static void createParent(Path output) throws IOException {
    Path parent = output.toAbsolutePath().getParent();
    if (parent != null) {
      Files.createDirectories(parent);
    }
  }

  private static void requireEqual(String field, Object expected, Object actual) {
    if (!Objects.equals(expected, actual)) {
      throw new IllegalArgumentException(field + " differs between the four rounds");
    }
  }
}
