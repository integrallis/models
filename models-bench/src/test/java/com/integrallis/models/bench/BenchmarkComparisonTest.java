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
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class BenchmarkComparisonTest {

  @TempDir Path directory;

  @Test
  void comparesThroughputOnlyWhenArtifactRunAndEnvironmentMatch() {
    ComparisonReport comparison =
        BenchmarkComparison.compare(
            List.of(report("pure-java", "sha", 10), report("llama.cpp", "sha", 20)));

    BackendComparison pureJava = comparison.backends().getFirst();
    assertThat(pureJava.backend()).isEqualTo("pure-java");
    assertThat(pureJava.decodeRatioToLlamaCpp()).isEqualTo(0.5);
    assertThat(pureJava.relativePerformance()).isEqualTo(RelativePerformance.VIABLE);
    assertThat(pureJava.outputMatchRateToLlamaCpp()).isEqualTo(1.0);
    assertThat(ComparisonMarkdown.render(comparison))
        .contains("| pure-java |")
        .contains("| llama.cpp |")
        .contains("Output match")
        .contains("50.0%")
        .contains("| VIABLE |");
  }

  @Test
  void retainsTheSelectedBackendPlanInBenchmarkEvidence() {
    assertThat(report("pure-java", "sha", 10).backendDiagnostics().planVersion())
        .isEqualTo("fixture-plan");
  }

  @Test
  void allowsOllamaToExcludeTerminalStopTokensFromItsOutputCount() {
    BenchmarkReport models = report("rust-ffm", "sha", 16);
    BenchmarkReport llamaCpp = report("llama.cpp", "sha", 20);
    BenchmarkReport ollama = withOutputTokens(report("ollama", "sha", 18), 63);

    ComparisonReport comparison = BenchmarkComparison.compare(List.of(models, llamaCpp, ollama));

    BackendComparison ollamaComparison = comparison.backends().get(2);
    assertThat(ollamaComparison.backend()).isEqualTo("ollama");
    assertThat(ollamaComparison.outputMatchRateToLlamaCpp()).isEqualTo(1.0);
  }

  @Test
  void rejectsDifferentModelBytes() {
    assertThatThrownBy(
            () ->
                BenchmarkComparison.compare(
                    List.of(report("pure-java", "sha-a", 10), report("llama.cpp", "sha-b", 20))))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("artifact SHA-256");
  }

  @Test
  void rejectsSummariesThatDoNotContainRawTrialEvidence() {
    BenchmarkReport report = report("pure-java", "sha", 10);
    BenchmarkReport withoutTrials =
        new BenchmarkReport(
            report.schemaVersion(),
            report.createdAt(),
            report.backend(),
            report.backendVersion(),
            report.modelId(),
            report.model(),
            report.artifactSha256(),
            report.artifactSizeBytes(),
            report.run(),
            report.environment(),
            report.backendDiagnostics(),
            report.speculativeOptions(),
            report.summary(),
            report.performanceTier(),
            List.of());

    assertThatThrownBy(
            () ->
                BenchmarkComparison.compare(List.of(withoutTrials, report("llama.cpp", "sha", 20))))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("raw measured trials");
  }

  @Test
  void compareCommandWritesJsonAndMarkdownEvidence() throws Exception {
    ObjectMapper mapper = new ObjectMapper();
    Path models = directory.resolve("models.json");
    Path llamaCpp = directory.resolve("llama.cpp.json");
    Path json = directory.resolve("comparison.json");
    Path markdown = directory.resolve("comparison.md");
    mapper.writeValue(models.toFile(), report("rust-ffm", "sha", 16));
    mapper.writeValue(llamaCpp.toFile(), report("llama.cpp", "sha", 20));

    InferenceBenchmarkCli.main(
        new String[] {
          "compare",
          "--models",
          models.toString(),
          "--llama-cpp",
          llamaCpp.toString(),
          "--json",
          json.toString(),
          "--markdown",
          markdown.toString()
        });

    assertThat(json).isRegularFile();
    assertThat(Files.readString(markdown)).contains("| rust-ffm |").contains("80.0%");
  }

  @Test
  void compareCommandReportsLogitParityBesideTheOutputMatch() throws Exception {
    ObjectMapper mapper = new ObjectMapper();
    Path models = directory.resolve("models.json");
    Path llamaCpp = directory.resolve("llama.cpp.json");
    Path logits = directory.resolve("logits.json");
    Path json = directory.resolve("comparison.json");
    Path markdown = directory.resolve("comparison.md");
    mapper.writeValue(models.toFile(), report("pure-java", "sha", 16));
    mapper.writeValue(llamaCpp.toFile(), report("llama.cpp", "sha", 20));
    Files.writeString(
        logits,
        """
        {"summary": {"records": 640, "vocabularySize": 151936, "top1Agreement": 0.995,
          "klMean": 1.5e-4, "klMedian": 2.0e-5, "klP99": 3.0e-3, "klMax": 0.2,
          "nllChangeMean": 1.0e-5, "sequences": 10, "exactSequences": 4,
          "exactSequenceRate": 0.4},
         "failures": ["p99 KL 0.003000 > 0.001000"], "sequences": [], "rows": []}
        """);

    InferenceBenchmarkCli.main(
        new String[] {
          "compare",
          "--models",
          models.toString(),
          "--llama-cpp",
          llamaCpp.toString(),
          "--logits",
          logits.toString(),
          "--json",
          json.toString(),
          "--markdown",
          markdown.toString()
        });

    assertThat(mapper.readTree(json.toFile()).path("schemaVersion").asInt()).isEqualTo(3);
    assertThat(mapper.readTree(json.toFile()).path("logitParity").path("klP99").asDouble())
        .isEqualTo(3.0e-3);
    assertThat(Files.readString(markdown))
        .contains("Logit parity of the Models row against llama.cpp: 640 prefixes over 10 prompts")
        .contains("top-1 agreement 99.50%")
        .contains("exact greedy continuations 40.0% (output match 100.0%)")
        .contains("- logit bound failed: p99 KL");
  }

  private static BenchmarkReport report(String backend, String sha, double decodeTokensPerSecond) {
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
    List<TrialMeasurement> trials =
        java.util.stream.IntStream.range(0, 10)
            .mapToObj(
                index ->
                    TrialMeasurement.success(
                        200,
                        200 + (63_000 / decodeTokensPerSecond),
                        100,
                        40,
                        64,
                        1L << 30,
                        1_000,
                        "output-" + index))
            .toList();
    PerformanceSummary summary = BenchmarkStatistics.summarize(100, trials);
    return new BenchmarkReport(
        BenchmarkReport.CURRENT_SCHEMA_VERSION,
        "2026-07-14T00:00:00Z",
        backend,
        "version",
        "fixture",
        "fixture.gguf",
        sha,
        1024,
        run,
        environment,
        new BackendDiagnostics(backend, "fixture-plan", Map.of(), List.of()),
        SpeculativeGenerationOptions.disabled(),
        summary,
        PerformanceTier.RESPONSIVE,
        trials);
  }

  private static BenchmarkReport withOutputTokens(BenchmarkReport report, int outputTokens) {
    List<TrialMeasurement> trials =
        report.trials().stream()
            .map(
                trial ->
                    TrialMeasurement.success(
                        trial.ttftMillis(),
                        trial.totalMillis(),
                        trial.prefillTokensPerSecond(),
                        trial.inputTokens(),
                        outputTokens,
                        trial.peakRssBytes(),
                        trial.cpuMillis(),
                        trial.outputSha256()))
            .toList();
    PerformanceSummary summary =
        BenchmarkStatistics.summarize(report.summary().loadMillis(), trials);
    return new BenchmarkReport(
        report.schemaVersion(),
        report.createdAt(),
        report.backend(),
        report.backendVersion(),
        report.modelId(),
        report.model(),
        report.artifactSha256(),
        report.artifactSizeBytes(),
        report.run(),
        report.environment(),
        report.backendDiagnostics(),
        report.speculativeOptions(),
        summary,
        BenchmarkPolicy.classify(summary),
        trials);
  }
}
