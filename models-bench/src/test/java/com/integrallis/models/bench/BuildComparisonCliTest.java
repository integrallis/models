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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.integrallis.models.api.BackendDiagnostics;
import com.integrallis.models.runtime.SpeculativeGenerationOptions;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class BuildComparisonCliTest {

  @TempDir Path directory;

  @Test
  void theSameBuildFourTimesPasses() {
    BuildComparisonCli.Report report =
        compare(
            List.of(round(1.000, "a"), round(1.004, "a"), round(0.998, "a"), round(1.002, "a")),
            false);

    assertThat(report.failures()).isEmpty();
    assertThat(report.speed())
        .containsOnlyKeys("ttftMillis", "prefillMillisPerToken", "decodeMillisPerToken");
    assertThat(report.outputs().buildsAgree()).isTrue();
  }

  @Test
  void anInjectedThreePercentSlowdownIsCaughtAndReportedWithItsNoise() {
    BuildComparisonCli.Report report =
        compare(
            List.of(round(1.000, "a"), round(1.030, "a"), round(1.031, "a"), round(1.001, "a")),
            false);

    assertThat(report.passed()).isFalse();
    AbbaRule.Result decode = report.speed().get("decodeMillisPerToken");
    assertThat(decode.verdict()).isEqualTo(AbbaRule.Verdict.FAIL);
    assertThat(decode.regression()).isBetween(0.029, 0.031);
    assertThat(decode.noise()).isLessThan(0.002);
    assertThat(report.failures()).anyMatch(failure -> failure.startsWith("decodeMillisPerToken"));
    assertThat(BuildComparisonCli.markdown(report))
        .contains("| decodeMillisPerToken |")
        .contains("FAIL");
  }

  @Test
  void aNoisyRunIsInconclusiveAndFails() {
    BuildComparisonCli.Report report =
        compare(
            List.of(round(1.00, "a"), round(1.00, "a"), round(1.00, "a"), round(1.08, "a")), false);

    assertThat(report.speed().get("ttftMillis").verdict()).isEqualTo(AbbaRule.Verdict.INCONCLUSIVE);
    assertThat(report.passed()).isFalse();
  }

  @Test
  void changedOutputsFailUnlessDeclaredAndEachBuildMustStillRepeatItself() {
    List<BenchmarkReport> changed =
        List.of(round(1, "a"), round(1, "b"), round(1, "b"), round(1, "a"));

    BuildComparisonCli.Report undeclared = compare(changed, false);
    assertThat(undeclared.failures())
        .anyMatch(failure -> failure.contains("differ from the baseline's"));

    BuildComparisonCli.Report declared = compare(changed, true);
    assertThat(declared.failures()).isEmpty();
    assertThat(declared.outputs().buildsAgree()).isFalse();

    BuildComparisonCli.Report unstable =
        compare(List.of(round(1, "a"), round(1, "b"), round(1, "c"), round(1, "a")), true);
    assertThat(unstable.failures())
        .anyMatch(failure -> failure.contains("candidate build did not repeat"));
  }

  @Test
  void refusesRoundsThatDidNotMeasureTheSameThing() {
    BenchmarkReport other = withArtifact(round(1, "a"), "different-sha");

    assertThatThrownBy(
            () -> compare(List.of(round(1, "a"), round(1, "a"), round(1, "a"), other), false))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("artifact SHA-256");
    assertThatThrownBy(() -> compare(List.of(round(1, "a"), round(1, "a")), false))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("four reports");
  }

  @Test
  void commandReadsReportsAndMetaRevisionsAndExitsNonZeroOnFailure() throws Exception {
    ObjectMapper mapper = new ObjectMapper();
    List<String> files = new ArrayList<>();
    double[] factors = {1.0, 1.03, 1.03, 1.0};
    for (int index = 0; index < 4; index++) {
      Path file = directory.resolve("round-" + index + ".json");
      mapper.writeValue(file.toFile(), round(factors[index], "a"));
      String revision = index == 0 || index == 3 ? "base" : "cand";
      Files.writeString(
          directory.resolve("round-" + index + ".meta.json"),
          "{\"source\":{\"revision\":\"" + revision + "\"}}");
      files.add(file.toString());
    }
    Path json = directory.resolve("out/builds.json");

    int status =
        BuildComparisonCli.run(
            new String[] {"--rounds", String.join(",", files), "--json", json.toString()});

    assertThat(status).isEqualTo(1);
    assertThat(mapper.readTree(json.toFile()).path("roundRevisions").toString())
        .isEqualTo("[\"base\",\"cand\",\"cand\",\"base\"]");
    assertThat(directory.resolve("out/builds.meta.json")).isRegularFile();
  }

  private static BuildComparisonCli.Report compare(
      List<BenchmarkReport> reports, boolean expectOutputChange) {
    List<String> names = IntStream.range(0, reports.size()).mapToObj(i -> "r" + i).toList();
    List<String> revisions = new ArrayList<>();
    reports.forEach(ignored -> revisions.add(null));
    return BuildComparisonCli.compare(names, reports, revisions, expectOutputChange);
  }

  /** Ten trials whose every time is scaled by {@code factor}; outputs named by {@code output}. */
  private static BenchmarkReport round(double factor, String output) {
    List<TrialMeasurement> trials =
        IntStream.range(0, 10)
            .mapToObj(
                index -> {
                  double ttft = 200 * factor * (1 + 0.0005 * (index % 3));
                  double total = ttft + 1000 * factor;
                  return TrialMeasurement.success(
                      ttft, total, 40 * 1000 / ttft, 40, 64, 1L << 30, 1000, output + "-" + index);
                })
            .toList();
    BenchmarkRun run =
        new BenchmarkRun(
            "prompt-sha", "sha256-nonce-prefix-v1", 64, 2, 10, 2048, 8, 0, 1, 1, 1, true, 42);
    BenchmarkEnvironment environment =
        new BenchmarkEnvironment(
            "bench-host",
            "Linux",
            "6.8",
            "amd64",
            "EPYC",
            8,
            32L << 30,
            8L << 30,
            "25.0.3",
            "Temurin",
            "OpenJDK");
    PerformanceSummary summary = BenchmarkStatistics.summarize(100, trials);
    return new BenchmarkReport(
        BenchmarkReport.CURRENT_SCHEMA_VERSION,
        "2026-11-28T00:00:00Z",
        "pure-java",
        "development",
        "fixture",
        "fixture.gguf",
        "sha",
        1024,
        run,
        environment,
        new BackendDiagnostics("pure-java", "fixture-plan", Map.of(), List.of()),
        SpeculativeGenerationOptions.disabled(),
        summary,
        BenchmarkPolicy.classify(summary),
        trials);
  }

  private static BenchmarkReport withArtifact(BenchmarkReport report, String sha) {
    return new BenchmarkReport(
        report.schemaVersion(),
        report.createdAt(),
        report.backend(),
        report.backendVersion(),
        report.modelId(),
        report.model(),
        sha,
        report.artifactSizeBytes(),
        report.run(),
        report.environment(),
        report.backendDiagnostics(),
        report.speculativeOptions(),
        report.summary(),
        report.performanceTier(),
        report.trials());
  }
}
