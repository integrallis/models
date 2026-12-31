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

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.integrallis.models.runtime.SpeculativeGenerationOptions;
import java.io.IOException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Runs comparable in-process Models, Ollama, and llama.cpp inference measurements. */
public final class InferenceBenchmarkCli {

  private static final Set<String> BACKENDS =
      Set.of("pure-java", "rust-ffm", "ollama", "llama.cpp");
  private static final String PROMPT_STRATEGY = "sha256-nonce-prefix-v1";
  private static final Set<String> OPTIONS =
      Set.of(
          "backend",
          "model",
          "model-id",
          "artifact",
          "endpoint",
          "prompt",
          "prompt-file",
          "max-tokens",
          "warmups",
          "iterations",
          "context",
          "backend-version",
          "threads",
          "pid",
          "load-ms",
          "speculation",
          "ngram-size",
          "draft-probe",
          "draft-min",
          "draft-max",
          "speculation-history",
          "speculation-window",
          "speculation-min-acceptance",
          "speculation-cooldown",
          "output");
  private static final String DEFAULT_PROMPT =
      "Explain why a reproducible local inference benchmark must use identical model bytes, "
          + "deterministic generation settings, explicit warmup, repeated trials, and a complete "
          + "hardware and software manifest. Give a concise answer suitable for a Java engineer.";

  private InferenceBenchmarkCli() {}

  public static void main(String[] args) throws Exception {
    if (args.length > 0 && dispatchCommand(args[0], Arrays.copyOfRange(args, 1, args.length))) {
      return;
    }
    RunProvenance.Arguments arguments = RunProvenance.arguments(args);
    BenchmarkConfiguration configuration = parse(arguments.array());
    RunProvenance.Source source = RunProvenance.requireMeasurable(arguments.allowDirty());
    BenchmarkReport report = run(configuration);
    write(configuration.output(), report);
    List<RunProvenance.ModelDigest> models =
        report.artifactSha256() == null
            ? List.of()
            : List.of(
                new RunProvenance.ModelDigest(
                    configuration.artifact().toAbsolutePath().toString(),
                    report.artifactSha256(),
                    report.artifactSizeBytes()));
    Path meta =
        RunProvenance.write(
            configuration.output(),
            RunProvenance.meta(
                "benchmark", Arrays.asList(args), arguments.allowDirty(), source, models));
    printSummary(report, configuration.output());
    System.out.println("meta: " + meta.toAbsolutePath());
  }

  /**
   * Subcommands that take a measurement: each refuses a dirty or unidentifiable source tree unless
   * given {@code --allow-dirty}, and writes a {@link RunProvenance} meta record beside its result
   * (#477). {@code task-index} measures only in {@code evaluate}, and {@code logit-fusion} only in
   * {@code run} and the gates in {@link #MEASURING_FUSION_GATES}; their other actions build an
   * artifact or read existing reports.
   */
  static final Set<String> MEASURING_COMMANDS =
      Set.of(
          "kv-routing-qualification",
          "profile-prefill",
          "profile-decode",
          "profile-sessions",
          "profile-runtime-sessions",
          "profile-ragged-prefill",
          "replay-session",
          "decode-churn",
          "triage-decisions",
          "logit-dump",
          "task-suite-generate",
          "determinism",
          "task-index",
          "vision-qualification",
          "embedding-equivalence",
          "needle2-tool-qualification",
          "tool-qualification",
          "cuda-kernel-gate",
          "logit-fusion",
          "activated-prefix-sharing",
          "activated-answerability-long-context",
          "activated-answerability",
          "activated-query-rewrite",
          "activated-decision-profile",
          "activated-hidden-decision-profile",
          "activated-hidden-calibrate",
          "activated-hidden-screen",
          "activated-transfer-calibrate",
          "activated-transfer-screen",
          "semantic-applicability-diagnostic",
          "activated-dual-decision-diagnostic",
          "activated-hybrid-development",
          "activated-hybrid-live-decision",
          "activated-long-context",
          "virtual-model-qualification",
          "needle-smollm-hybrid-qualification");

  /**
   * Subcommands that measure nothing themselves: they compare or summarize reports already written
   * (and record where those came from), analyze a recording, or generate an input. {@code
   * compare-builds} and {@code logit-compare} still write a meta record, without the refusal.
   */
  static final Set<String> NON_MEASURING_COMMANDS =
      Set.of(
          "kv-routing-compare",
          "compare",
          "compare-builds",
          "logit-prompts",
          "logit-compare",
          "task-suite-score",
          "router-evaluate",
          "synthesize-session",
          "profile-hotspots",
          "virtual-model-qualification-compare");

  private static boolean dispatchCommand(String command, String[] commandArgs) throws Exception {
    // Gate commands retain their process exit status; benchmark commands return normally.
    switch (command) {
      case "profile-prefill" -> PrefillProfileCli.run(commandArgs);
      case "profile-decode" -> DecodeProfileCli.run(commandArgs);
      case "profile-sessions" -> SessionBatchProfileCli.run(commandArgs);
      case "profile-runtime-sessions" -> RuntimeBatchProfileCli.run(commandArgs);
      case "profile-ragged-prefill" -> RaggedPrefillProfileCli.run(commandArgs);
      case "replay-session" -> SessionReplayCli.run(commandArgs);
      case "synthesize-session" -> SyntheticSessionCli.run(commandArgs);
      case "decode-churn" -> DecodeChurnCli.run(commandArgs);
      case "profile-hotspots" -> ProfileHotspotCli.run(commandArgs);
      case "triage-decisions" -> TriageDecisionBenchCli.run(commandArgs);
      case "compare" -> BenchmarkComparisonCli.run(commandArgs);
      case "compare-builds" -> System.exit(BuildComparisonCli.run(commandArgs));
      case "task-suite-generate" -> TaskSuiteCli.generate(commandArgs);
      case "task-suite-score" -> TaskSuiteCli.score(commandArgs);
      case "logit-prompts" -> LogitParityCli.prompts(commandArgs);
      case "logit-dump" -> LogitParityCli.dump(commandArgs);
      case "logit-compare" -> System.exit(LogitParityCli.compare(commandArgs));
      case "determinism" -> DeterminismAuditCli.run(commandArgs);
      case "router-evaluate" -> RouterSelectionEvaluationCli.run(commandArgs);
      case "task-index" -> System.exit(TaskIndexCli.run(commandArgs));
      case "vision-qualification" -> VisionQualificationCli.main(commandArgs);
      case "embedding-equivalence" -> System.exit(EmbeddingEquivalenceCli.run(commandArgs));
      case "needle2-tool-qualification" ->
          System.exit(Needle2ToolQualificationCli.run(commandArgs));
      case "tool-qualification" -> System.exit(ToolCallingQualificationCli.run(commandArgs));
      case "cuda-kernel-gate" -> System.exit(CudaKernelGateCli.run(commandArgs));
      case "logit-fusion" -> System.exit(logitFusion(commandArgs));
      case "activated-prefix-sharing" ->
          System.exit(ActivatedPrefixSharingBenchmarkCli.run(commandArgs));
      case "activated-answerability-long-context" ->
          System.exit(ActivatedAnswerabilityLongContextCli.run(commandArgs));
      case "activated-answerability" ->
          System.exit(ActivatedAnswerabilityQualificationCli.run(commandArgs));
      case "activated-query-rewrite" ->
          System.exit(ActivatedQueryRewriteQualificationCli.run(commandArgs));
      case "activated-decision-profile" ->
          System.exit(ActivatedDecisionProfileCli.run(commandArgs));
      case "activated-hidden-decision-profile" ->
          System.exit(ActivatedHiddenDecisionProfileCli.run(commandArgs));
      case "activated-hidden-calibrate" ->
          System.exit(ActivatedQ4CalibrationCli.runCalibration(commandArgs));
      case "activated-hidden-screen" ->
          System.exit(ActivatedQ4CalibrationCli.runScreen(commandArgs));
      case "activated-transfer-calibrate" ->
          System.exit(ActivatedQ4TransferCli.runCalibration(commandArgs));
      case "activated-transfer-screen" ->
          System.exit(ActivatedQ4TransferCli.runScreen(commandArgs));
      case "semantic-applicability-diagnostic" ->
          System.exit(SemanticApplicabilityDiagnosticCli.run(commandArgs));
      case "activated-dual-decision-diagnostic" ->
          System.exit(ActivatedDualDecisionDiagnosticCli.run(commandArgs));
      case "activated-hybrid-development" ->
          System.exit(ActivatedHybridDevelopmentCli.run(commandArgs));
      case "activated-hybrid-live-decision" ->
          System.exit(ActivatedHybridLiveDecisionCli.run(commandArgs));
      case "activated-long-context" ->
          System.exit(ActivatedLongContextQualificationCli.run(commandArgs));
      case "virtual-model-qualification" ->
          System.exit(VirtualModelQualificationCli.run(commandArgs));
      case "virtual-model-qualification-compare" ->
          System.exit(VirtualModelQualificationComparisonCli.run(commandArgs));
      case "kv-routing-qualification" -> System.exit(KvRoutingQualificationCli.run(commandArgs));
      case "kv-routing-compare" -> System.exit(KvRoutingComparisonCli.run(commandArgs));
      case "needle-smollm-hybrid-qualification" ->
          System.exit(NeedleSmolHybridQualificationCli.run(commandArgs));
      default -> {
        return false;
      }
    }
    return true;
  }

  /** The logit-fusion actions that load members and decode; the others read existing reports. */
  static final Set<String> MEASURING_FUSION_GATES = Set.of("g1", "g1-gated", "g2-dump", "g8");

  /**
   * Runs {@code logit-fusion}, applying run provenance to the actions that measure: {@code run} and
   * the gates that decode. The meta record goes beside the action's {@code --report} file, or
   * inside its {@code --out} directory.
   */
  static int logitFusion(String[] args) throws IOException {
    boolean measuring =
        args.length > 0
            && (args[0].equals("run")
                || (args[0].equals("gate")
                    && args.length > 1
                    && MEASURING_FUSION_GATES.contains(args[1])));
    if (!measuring) {
      return com.integrallis.models.bench.fusion.FusionCli.run(args);
    }
    String name = args[0].equals("gate") ? "logit-fusion gate " + args[1] : "logit-fusion run";
    RunProvenance.Run provenance = RunProvenance.begin(name, args);
    String[] remaining = provenance.arguments();
    int status = com.integrallis.models.bench.fusion.FusionCli.run(remaining);
    String result = optionValue(remaining, "--report");
    if (result == null) {
      result = optionValue(remaining, "--out");
    }
    if (result != null && Files.exists(Path.of(result))) {
      provenance.record(Path.of(result), List.of());
    }
    return status;
  }

  private static String optionValue(String[] args, String option) {
    for (int index = 0; index + 1 < args.length; index++) {
      if (option.equals(args[index])) {
        return args[index + 1];
      }
    }
    return null;
  }

  static BenchmarkConfiguration parse(String[] args) throws IOException {
    Map<String, String> values = parseOptions(args);
    String backend = required(values, "backend");
    if (!BACKENDS.contains(backend)) {
      throw new IllegalArgumentException("backend must be one of " + BACKENDS + ": " + backend);
    }
    String model;
    Path artifact;
    if (isInProcess(backend)) {
      if (values.containsKey("artifact")) {
        throw new IllegalArgumentException("--artifact cannot override an in-process model source");
      }
      PureJavaModelSource source = PureJavaModelSource.resolve(values.get("model"));
      model = source.identity();
      artifact = source.artifact();
    } else {
      model = required(values, "model");
      artifact = values.containsKey("artifact") ? Path.of(values.get("artifact")) : null;
    }
    String modelId = values.getOrDefault("model-id", safeModelId(model));
    if (artifact != null && !Files.isRegularFile(artifact)) {
      throw new IllegalArgumentException("artifact does not exist: " + artifact);
    }
    String prompt =
        values.containsKey("prompt-file")
            ? Files.readString(Path.of(values.get("prompt-file")))
            : values.getOrDefault("prompt", DEFAULT_PROMPT);
    URI endpoint =
        URI.create(
            values.getOrDefault(
                "endpoint",
                "ollama".equals(backend) ? "http://127.0.0.1:11434" : "http://127.0.0.1:8080"));
    int maxTokens = integer(values, "max-tokens", 64);
    int warmups = integer(values, "warmups", 2);
    int iterations = integer(values, "iterations", 10);
    int contextLength = integer(values, "context", 2_048);
    String backendVersion =
        values.getOrDefault("backend-version", isInProcess(backend) ? "development" : "unknown");
    int threads = integer(values, "threads", Runtime.getRuntime().availableProcessors());
    int availableProcessors = Runtime.getRuntime().availableProcessors();
    if (isInProcess(backend) && threads != availableProcessors) {
      throw new IllegalArgumentException(
          backend
              + " uses the JVM processor allocation; --threads must be "
              + availableProcessors
              + " for this process");
    }
    long backendPid = longValue(values, "pid", 0);
    double loadMillis = doubleValue(values, "load-ms", 0);
    SpeculativeGenerationOptions speculativeOptions = speculativeOptions(values, backend);
    String outputSuffix = speculativeOptions.enabled() ? "-ngram" : "";
    Path output =
        Path.of(
            values.getOrDefault(
                "output",
                "build/reports/inference/" + modelId + "-" + backend + outputSuffix + ".json"));
    return new BenchmarkConfiguration(
        backend,
        modelId,
        model,
        artifact,
        endpoint,
        prompt,
        maxTokens,
        warmups,
        iterations,
        contextLength,
        backendVersion,
        threads,
        backendPid,
        loadMillis,
        speculativeOptions,
        output);
  }

  private static BenchmarkReport run(BenchmarkConfiguration configuration) throws IOException {
    String artifactSha256 =
        configuration.artifact() == null ? null : Hashing.sha256(configuration.artifact());
    long artifactSize = configuration.artifact() == null ? 0 : Files.size(configuration.artifact());
    List<TrialMeasurement> trials = new ArrayList<>();

    try (BenchmarkTarget target = target(configuration)) {
      for (int warmup = 0; warmup < configuration.warmups(); warmup++) {
        TrialMeasurement result =
            target.generate(
                benchmarkPrompt(configuration.prompt(), "warmup", warmup),
                configuration.maxTokens());
        if (!result.successful()) {
          throw new IllegalStateException("warmup failed: " + result.error());
        }
      }
      for (int iteration = 0; iteration < configuration.iterations(); iteration++) {
        TrialMeasurement result =
            target.generate(
                benchmarkPrompt(configuration.prompt(), "measurement", iteration),
                configuration.maxTokens());
        trials.add(result);
        printTrial(iteration, configuration.iterations(), result);
      }

      PerformanceSummary summary = BenchmarkStatistics.summarize(target.loadMillis(), trials);
      return new BenchmarkReport(
          BenchmarkReport.CURRENT_SCHEMA_VERSION,
          Instant.now().toString(),
          configuration.backend(),
          configuration.backendVersion(),
          configuration.modelId(),
          configuration.model(),
          artifactSha256,
          artifactSize,
          new BenchmarkRun(
              Hashing.sha256(configuration.prompt()),
              PROMPT_STRATEGY,
              configuration.maxTokens(),
              configuration.warmups(),
              configuration.iterations(),
              configuration.contextLength(),
              configuration.threads(),
              0,
              1,
              1,
              1,
              true,
              42),
          BenchmarkEnvironment.capture(),
          target.diagnostics(),
          configuration.speculativeOptions(),
          summary,
          BenchmarkPolicy.classify(summary),
          List.copyOf(trials));
    }
  }

  private static BenchmarkTarget target(BenchmarkConfiguration configuration) {
    if ("pure-java".equals(configuration.backend())) {
      return PureJavaBenchmarkTarget.load(
          new PureJavaModelSource(configuration.model(), configuration.artifact()),
          configuration.contextLength(),
          configuration.speculativeOptions());
    }
    if ("rust-ffm".equals(configuration.backend())) {
      return PureJavaBenchmarkTarget.loadRust(
          configuration.artifact(),
          configuration.contextLength(),
          configuration.speculativeOptions());
    }
    return new HttpBenchmarkTarget(
        configuration.backend(),
        configuration.model(),
        configuration.endpoint(),
        configuration.contextLength(),
        configuration.threads(),
        configuration.backendPid(),
        configuration.loadMillis());
  }

  private static void write(Path output, BenchmarkReport report) throws IOException {
    Path parent = output.toAbsolutePath().getParent();
    if (parent != null) {
      Files.createDirectories(parent);
    }
    new ObjectMapper()
        .enable(SerializationFeature.INDENT_OUTPUT)
        .writeValue(output.toFile(), report);
  }

  private static void printSummary(BenchmarkReport report, Path output) {
    PerformanceSummary summary = report.summary();
    System.out.printf(
        "%s %s: tier=%s load=%.1fms p95-ttft=%.1fms p50-decode=%.2f tok/s "
            + "p95-tpot=%.1fms peak-rss=%d bytes%nreport: %s%n",
        report.modelId(),
        report.backend(),
        report.performanceTier(),
        summary.loadMillis(),
        summary.p95TtftMillis(),
        summary.p50DecodeTokensPerSecond(),
        summary.p95TpotMillis(),
        summary.peakRssBytes(),
        output.toAbsolutePath());
  }

  private static void printTrial(int iteration, int iterations, TrialMeasurement result) {
    System.out.printf(
        "trial %d/%d: %s ttft=%.1fms decode=%.2f tok/s",
        iteration + 1,
        iterations,
        result.successful() ? "ok" : "failed",
        result.ttftMillis(),
        result.decodeTokensPerSecond());
    if (result.speculation() != null && result.speculation().active()) {
      System.out.printf(
          " drafts=%d/%d accepted=%.1f%% verify=%.1fms",
          result.speculation().acceptedTokens(),
          result.speculation().proposedTokens(),
          result.speculation().acceptanceRate() * 100.0,
          result.speculation().verificationNanos() / 1_000_000.0);
    }
    System.out.println();
  }

  private static Map<String, String> parseOptions(String[] args) {
    Map<String, String> values = new HashMap<>();
    for (int index = 0; index < args.length; index += 2) {
      String option = args[index];
      if (!option.startsWith("--") || index + 1 >= args.length) {
        throw new IllegalArgumentException("options must use --name value pairs: " + option);
      }
      String name = option.substring(2);
      if (!OPTIONS.contains(name)) {
        throw new IllegalArgumentException("unknown option: " + option);
      }
      if (values.put(name, args[index + 1]) != null) {
        throw new IllegalArgumentException("duplicate option: " + option);
      }
    }
    return values;
  }

  private static int integer(Map<String, String> values, String name, int defaultValue) {
    String value = values.get(name);
    if (value == null) {
      return defaultValue;
    }
    try {
      return Integer.parseInt(value);
    } catch (NumberFormatException failure) {
      throw new IllegalArgumentException("--" + name + " must be an integer: " + value, failure);
    }
  }

  private static long longValue(Map<String, String> values, String name, long defaultValue) {
    String value = values.get(name);
    if (value == null) {
      return defaultValue;
    }
    try {
      return Long.parseLong(value);
    } catch (NumberFormatException failure) {
      throw new IllegalArgumentException("--" + name + " must be an integer: " + value, failure);
    }
  }

  private static double doubleValue(Map<String, String> values, String name, double defaultValue) {
    String value = values.get(name);
    if (value == null) {
      return defaultValue;
    }
    try {
      return Double.parseDouble(value);
    } catch (NumberFormatException failure) {
      throw new IllegalArgumentException("--" + name + " must be a number: " + value, failure);
    }
  }

  private static SpeculativeGenerationOptions speculativeOptions(
      Map<String, String> values, String backend) {
    String mode = values.getOrDefault("speculation", "none");
    if ("none".equals(mode)) {
      return SpeculativeGenerationOptions.disabled();
    }
    if (!"ngram".equals(mode)) {
      throw new IllegalArgumentException("--speculation must be none or ngram: " + mode);
    }
    if (!isInProcess(backend)) {
      throw new IllegalArgumentException(
          "--speculation ngram is supported only by in-process Models backends");
    }

    SpeculativeGenerationOptions defaults = SpeculativeGenerationOptions.builder().build();
    return SpeculativeGenerationOptions.builder()
        .ngramSize(integer(values, "ngram-size", defaults.ngramSize()))
        .confidenceProbeTokens(integer(values, "draft-probe", defaults.confidenceProbeTokens()))
        .minimumDraftTokens(integer(values, "draft-min", defaults.minimumDraftTokens()))
        .maximumDraftTokens(integer(values, "draft-max", defaults.maximumDraftTokens()))
        .historyWindow(integer(values, "speculation-history", defaults.historyWindow()))
        .adaptationWindow(integer(values, "speculation-window", defaults.adaptationWindow()))
        .minimumAcceptanceRate(
            (float)
                doubleValue(values, "speculation-min-acceptance", defaults.minimumAcceptanceRate()))
        .cooldownTokens(integer(values, "speculation-cooldown", defaults.cooldownTokens()))
        .build();
  }

  private static boolean isInProcess(String backend) {
    return "pure-java".equals(backend) || "rust-ffm".equals(backend);
  }

  private static String required(Map<String, String> values, String name) {
    String value = values.get(name);
    if (value == null || value.isBlank()) {
      throw new IllegalArgumentException("--" + name + " is required");
    }
    return value;
  }

  private static String safeModelId(String model) {
    Path modelPath = Path.of(model);
    Path fileName = modelPath.getFileName();
    String source = fileName == null ? modelPath.toString() : fileName.toString();
    String modelId = source.toLowerCase().replaceAll("[^a-z0-9]+", "_").replaceAll("^_+|_+$", "");
    return modelId.isBlank() ? "model" : modelId;
  }

  static String benchmarkPrompt(String basePrompt, String phase, int index) {
    if (basePrompt == null
        || basePrompt.isBlank()
        || phase == null
        || phase.isBlank()
        || index < 0) {
      throw new IllegalArgumentException("benchmark prompt inputs are invalid");
    }
    String identity =
        PROMPT_STRATEGY + '\0' + phase + '\0' + index + '\0' + Hashing.sha256(basePrompt);
    return Hashing.sha256(identity).substring(0, 16) + '\n' + basePrompt;
  }
}
