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
import com.integrallis.models.api.ActivatedAdapterMetadata;
import com.integrallis.models.api.BackendDiagnostics;
import com.integrallis.models.api.InferenceBackend;
import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.ToolCall;
import com.integrallis.models.api.ToolSpec;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import com.integrallis.models.runtime.ActivatedToolCallingModel;
import com.integrallis.models.runtime.ActivatedToolTurn;
import com.integrallis.models.runtime.GenerationLoop;
import com.integrallis.models.runtime.InModelContrastiveEmbeddingBackend;
import com.integrallis.models.runtime.SharedToolTurn;
import com.integrallis.models.runtime.TokenConstraint;
import com.integrallis.models.runtime.ToolCallTokenConstraints;
import com.integrallis.models.runtime.chat.ChatMessage;
import com.integrallis.models.runtime.chat.FlintToolCallConstraint;
import com.integrallis.models.runtime.chat.ToolCallScanner;
import com.integrallis.models.runtime.chat.ToolSpecRetriever;
import com.integrallis.models.runtime.chat.ToolSyntax;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;
import java.util.regex.Pattern;

/** Runs the shared small-model tool-calling gate through an owned in-process backend. */
final class ToolCallingQualificationCli {
  static final String POLICY_VERSION = "small-model-tool-conformance-v2";

  private static final Pattern REASONING_TAG =
      Pattern.compile("(?i)<(/?)(think|thinking|reasoning)>");

  private static final int PASS = 0;
  private static final int FAIL = 1;
  private static final Set<String> OPTIONS =
      Set.of(
          "candidate",
          "model",
          "adapter",
          "report",
          "max-tokens",
          "follow-up-max-tokens",
          "tool-constraints",
          "models-revision",
          "case",
          "backend");

  private ToolCallingQualificationCli() {}

  record Configuration(
      ToolCallingCandidate candidate,
      Path model,
      Path adapter,
      Path report,
      int maxTokens,
      int followUpMaxTokens,
      String modelsRevision,
      String caseId,
      String backend,
      String toolConstraints) {}

  record GenerationControls(
      double temperature,
      int maxTokens,
      int followUpMaxTokens,
      String promptTemplate,
      String toolConstraints) {}

  record SuiteIdentity(
      String id,
      String sha256,
      String sourceRepository,
      String sourceRevision,
      String sourcePath) {}

  record FollowUpResult(
      String id,
      boolean applicable,
      long endToEndMillis,
      String output,
      String initialToolOutput,
      String postResultToolOutput,
      boolean conversational,
      boolean grounded,
      boolean repeatedToolCall,
      boolean passed,
      List<String> diagnostics) {
    FollowUpResult {
      diagnostics = List.copyOf(diagnostics);
    }
  }

  record ActivatedFollowUp(String initialToolOutput, String postResultToolOutput, String answer) {}

  record Report(
      int schemaVersion,
      String createdAt,
      String policyVersion,
      String modelsRevision,
      String modelId,
      String model,
      String backend,
      String backendVersion,
      String artifactSha256,
      long artifactSizeBytes,
      SuiteIdentity suite,
      GenerationControls generation,
      BenchmarkEnvironment environment,
      BackendDiagnostics backendDiagnostics,
      ActivatedAdapterMetadata activatedAdapter,
      int plannedAttempts,
      List<String> inapplicableCases,
      boolean complete,
      Needle2ToolQualification.Summary summary,
      FollowUpResult followUp,
      boolean qualified,
      String verdict,
      List<Needle2ToolQualification.CaseResult> cases) {
    Report {
      inapplicableCases = List.copyOf(inapplicableCases);
      cases = List.copyOf(cases);
    }
  }

  static Configuration parse(String[] args) {
    Map<String, String> values = BenchmarkCliArguments.parse(args, OPTIONS);
    String candidateValue = values.get("candidate");
    if (candidateValue == null || candidateValue.isBlank()) {
      throw new IllegalArgumentException("--candidate is required");
    }
    ToolCallingCandidate candidate = ToolCallingCandidate.parse(candidateValue);
    String constraints = values.getOrDefault("tool-constraints", "default");
    if (!Set.of("default", "flint-schema").contains(constraints)
        || (constraints.equals("flint-schema")
            && candidate != ToolCallingCandidate.FLINT_40B_A2_5B)) {
      throw new IllegalArgumentException(
          "--tool-constraints must be default, or flint-schema with the Flint candidate");
    }
    String backend = values.getOrDefault("backend", "pure-java");
    if (!Set.of("pure-java", "rust-ffm").contains(backend)) {
      throw new IllegalArgumentException("--backend must be pure-java or rust-ffm");
    }
    String configuredModel = values.get("model");
    if (configuredModel == null || configuredModel.isBlank()) {
      throw new IllegalArgumentException("--model is required");
    }
    Path model = Path.of(configuredModel);
    if (!Files.isRegularFile(model)) {
      throw new IllegalArgumentException("artifact does not exist: " + model);
    }
    Path adapter = null;
    String configuredAdapter = values.get("adapter");
    if (configuredAdapter != null) {
      if (configuredAdapter.isBlank()) {
        throw new IllegalArgumentException("--adapter must not be blank");
      }
      adapter = Path.of(configuredAdapter);
      if (!Files.isDirectory(adapter)) {
        throw new IllegalArgumentException("adapter directory does not exist: " + adapter);
      }
      if (!candidate.supportsActivatedAdapter()) {
        throw new IllegalArgumentException(
            "activated adapter qualification currently requires a supported Qwen3 graph");
      }
      if (!"pure-java".equals(backend)) {
        throw new IllegalArgumentException(
            "activated adapter qualification requires --backend pure-java");
      }
    }
    int maxTokens = BenchmarkCliArguments.integer(values, "max-tokens", 256);
    if (maxTokens < 32 || maxTokens > 512) {
      throw new IllegalArgumentException("--max-tokens must be between 32 and 512");
    }
    int followUpMaxTokens =
        BenchmarkCliArguments.integer(values, "follow-up-max-tokens", Math.min(maxTokens, 96));
    if (followUpMaxTokens < 32 || followUpMaxTokens > 512) {
      throw new IllegalArgumentException("--follow-up-max-tokens must be between 32 and 512");
    }
    String revision = values.get("models-revision");
    if (revision == null || !revision.matches("[0-9a-f]{40}")) {
      throw new IllegalArgumentException("--models-revision must be an exact 40-character Git SHA");
    }
    Path report =
        Path.of(
            values.getOrDefault(
                "report", "build/reports/tool-qualification/" + candidate.key() + ".json"));
    String caseId = values.get("case");
    if (caseId != null && caseId.isBlank()) {
      throw new IllegalArgumentException("--case must not be blank");
    }
    if (candidate == ToolCallingCandidate.NEEDLE2 && !"pure-java".equals(backend)) {
      throw new IllegalArgumentException(
          "Needle 2 tool retrieval qualification requires --backend pure-java");
    }
    return new Configuration(
        candidate,
        model,
        adapter,
        report,
        maxTokens,
        followUpMaxTokens,
        revision,
        caseId,
        backend,
        constraints);
  }

  private static InferenceBackend loadBackend(Configuration configuration) {
    if ("pure-java".equals(configuration.backend())) {
      return PureJavaBackend.load(configuration.model(), GgufBatchedMatrixKernel.none());
    }
    try {
      Class<?> backendClass =
          Class.forName("com.integrallis.models.backend.nativekernel.RustFfmBackend");
      return (InferenceBackend)
          backendClass.getMethod("load", Path.class).invoke(null, configuration.model());
    } catch (ClassNotFoundException failure) {
      throw new IllegalStateException(
          "rust-ffm qualification requires the optional backend-native runtime; "
              + "rerun with -PmodelsBenchNative=true",
          failure);
    } catch (ReflectiveOperationException failure) {
      throw new IllegalStateException("Could not load the Models-owned Rust/FFM backend", failure);
    }
  }

  static int run(String[] args) throws IOException {
    RunProvenance.Run provenance = RunProvenance.begin("tool-qualification", args);
    Configuration configuration = parse(provenance.arguments());
    ToolCallingCandidate candidate = configuration.candidate();
    String artifactSha256 = Hashing.sha256(configuration.model());
    if (!candidate.artifactSha256().equals(artifactSha256)) {
      throw new IllegalArgumentException(
          "artifact digest does not match the pinned "
              + candidate.key()
              + " release: "
              + artifactSha256);
    }

    ObjectMapper mapper = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);
    Needle2ToolQualification.Suite suite = Needle2ToolQualification.loadSuite(mapper);
    List<String> inapplicable = inapplicableCases(suite, candidate);
    List<Needle2ToolQualification.Case> selected =
        selectCases(suite, candidate, configuration.caseId());
    String createdAt = Instant.now().toString();
    BenchmarkEnvironment environment = BenchmarkEnvironment.capture();
    SamplingOptions options =
        SamplingOptions.builder().temperature(0.0f).maxTokens(configuration.maxTokens()).build();
    List<Needle2ToolQualification.CaseResult> results = new ArrayList<>();
    BackendDiagnostics diagnostics;
    ActivatedAdapterMetadata activatedAdapter = null;
    FollowUpResult followUp;
    long loadStart = System.nanoTime();
    InferenceBackend backend =
        configuration.adapter() == null
            ? loadBackend(configuration)
            : PureJavaBackend.loadActivatedAdapter(configuration.model(), configuration.adapter());
    ActivatedToolCallingModel activatedModel = null;
    try {
      if (configuration.adapter() != null) {
        try {
          activatedModel = new ActivatedToolCallingModel((PureJavaBackend) backend, 1);
          activatedAdapter = activatedModel.adapter();
        } catch (RuntimeException | Error failure) {
          backend.close();
          throw failure;
        }
      }
      System.out.printf(
          "loaded %s%s in %.1f ms%n",
          candidate.modelId(),
          activatedModel == null
              ? ""
              : " with activated adapter " + activatedAdapter.adapterSha256(),
          (System.nanoTime() - loadStart) / 1_000_000.0);
      GenerationLoop generation = new GenerationLoop(backend);
      diagnostics = backend.diagnostics();
      for (Needle2ToolQualification.Case item : selected) {
        List<ToolSpec> declaredTools = item.toolSpecs(mapper);
        List<ToolSpec> tools = selectedTools(candidate, backend, item.query(), declaredTools);
        ModelPrompt prompt =
            candidate.template().render(List.of(ChatMessage.user(item.query())), tools);
        System.out.printf(
            "%-24s prompt=%d tools=%s%n",
            item.id(),
            backend.tokenizer().encode(prompt).length,
            tools.stream().map(ToolSpec::name).toList());
        long start = System.nanoTime();
        String output =
            activatedModel == null
                ? generate(
                    candidate,
                    backend,
                    generation,
                    prompt,
                    options,
                    tools,
                    configuration.toolConstraints())
                : generateActivated(activatedModel, prompt, options);
        long elapsedMillis = (System.nanoTime() - start) / 1_000_000L;
        Needle2ToolQualification.CaseResult result =
            Needle2ToolQualification.evaluate(
                mapper, item, output, elapsedMillis, candidate.template().toolSyntax());
        results.add(result);
        writeReport(
            configuration,
            artifactSha256,
            suite,
            createdAt,
            environment,
            diagnostics,
            activatedAdapter,
            selected.size(),
            inapplicable,
            results,
            null,
            false,
            mapper);
        System.out.printf(
            "%-24s %s %6d ms selection=%s schema=%s arguments=%d/%d%n",
            item.id(),
            result.passed() ? "PASS" : "FAIL",
            elapsedMillis,
            result.selectionExact(),
            result.schemaValid() && result.declaredArgumentsOnly(),
            result.expectedArgumentMatches(),
            result.expectedArguments());
      }
      followUp =
          runFollowUp(
              candidate,
              backend,
              generation,
              activatedModel,
              suite,
              mapper,
              configuration.followUpMaxTokens());
      if (followUp.applicable()) {
        System.out.printf(
            "%-24s %s %6d ms conversational=%s grounded=%s repeated-call=%s%n",
            followUp.id(),
            followUp.passed() ? "PASS" : "FAIL",
            followUp.endToEndMillis(),
            followUp.conversational(),
            followUp.grounded(),
            followUp.repeatedToolCall());
      }
    } finally {
      if (activatedModel != null) {
        activatedModel.close();
      } else {
        backend.close();
      }
    }

    Needle2ToolQualification.Summary summary = Needle2ToolQualification.summarize(results);
    writeReport(
        configuration,
        artifactSha256,
        suite,
        createdAt,
        environment,
        diagnostics,
        activatedAdapter,
        selected.size(),
        inapplicable,
        results,
        followUp,
        true,
        mapper);
    boolean qualified = summary.qualified() && (!followUp.applicable() || followUp.passed());
    provenance.record(configuration.report(), List.of(configuration.model()));
    System.out.printf(
        "%s selection=%.3f schema=%.3f arguments=%.3f refusal=%.3f follow-up=%s report=%s%n",
        qualified ? "PASS" : "FAIL",
        summary.toolSelectionExactRate(),
        summary.schemaValidityRate(),
        summary.expectedArgumentAccuracy(),
        summary.refusalAccuracy(),
        followUp.applicable() ? followUp.passed() : "host-rendered",
        configuration.report().toAbsolutePath());
    return qualified ? PASS : FAIL;
  }

  private static FollowUpResult runFollowUp(
      ToolCallingCandidate candidate,
      InferenceBackend backend,
      GenerationLoop generation,
      ActivatedToolCallingModel activatedModel,
      Needle2ToolQualification.Suite suite,
      ObjectMapper mapper,
      int maxTokens) {
    if (!candidate.synthesizesToolResults()) {
      return new FollowUpResult(
          "tool-result-follow-up",
          false,
          0,
          "",
          "",
          "",
          false,
          false,
          false,
          true,
          List.of(
              candidate.modelName()
                  + " is a tool selector; a host renderer or conversational model completes the turn"));
    }
    Needle2ToolQualification.Case weather =
        suite.cases().stream()
            .filter(item -> item.id().equals("spring-weather-zipcode"))
            .findFirst()
            .orElseThrow();
    List<ToolSpec> tools = weather.toolSpecs(mapper);
    String result =
        "{\"zipcode\":\"88252\",\"conditions\":\"Raining cats and dogs\","
            + "\"temperatureInFahrenheit\":78}";
    ModelPrompt resultPrompt =
        candidate
            .template()
            .render(
                List.of(
                    ChatMessage.user(weather.query()),
                    ChatMessage.assistantToolCalls(
                        "",
                        List.of(
                            ToolCall.of(0, "get-weather-for-zipcode", "{\"zipcode\":\"88252\"}"))),
                    ChatMessage.tool("get-weather-for-zipcode", result)),
                tools);
    SamplingOptions options =
        SamplingOptions.builder().temperature(0.0f).maxTokens(maxTokens).build();
    long start = System.nanoTime();
    String output;
    String initialToolOutput = "";
    String postResultToolOutput = "";
    if (activatedModel == null) {
      output = generation.generate(resultPrompt, options);
    } else {
      ModelPrompt selectionPrompt =
          candidate.template().render(List.of(ChatMessage.user(weather.query())), tools);
      Supplier<TokenConstraint> constraint =
          () ->
              ToolCallTokenConstraints.compile(
                      activatedModel.tokenizer(),
                      candidate.template().toolSyntax(),
                      tools,
                      ignored -> List.of("{\"zipcode\":\"88252\"}"),
                      activatedModel.toolAbstentionOutputs())
                  .orElseThrow();
      try (SharedToolTurn initial = activatedModel.openToolTurn(selectionPrompt)) {
        ActivatedFollowUp followUp =
            generateActivatedFollowUp(
                initial,
                resultPrompt,
                options,
                candidate.template().toolSyntax(),
                tools,
                constraint);
        initialToolOutput = followUp.initialToolOutput();
        postResultToolOutput = followUp.postResultToolOutput();
        output = followUp.answer();
      }
    }
    long elapsedMillis = (System.nanoTime() - start) / 1_000_000L;
    return evaluateFollowUp(
        mapper,
        candidate.template().toolSyntax(),
        tools,
        output,
        elapsedMillis,
        initialToolOutput,
        postResultToolOutput);
  }

  static FollowUpResult evaluateFollowUp(
      ObjectMapper mapper,
      ToolSyntax syntax,
      List<ToolSpec> tools,
      String output,
      long elapsedMillis) {
    return evaluateFollowUp(mapper, syntax, tools, output, elapsedMillis, "", "");
  }

  private static FollowUpResult evaluateFollowUp(
      ObjectMapper mapper,
      ToolSyntax syntax,
      List<ToolSpec> tools,
      String output,
      long elapsedMillis,
      String initialToolOutput,
      String postResultToolOutput) {
    String generated = output == null ? "" : output.strip();
    String visible = visibleFollowUp(generated);
    List<String> diagnostics = new ArrayList<>();
    boolean repeatedCall = ToolCallScanner.scan(generated, syntax, tools).hasCalls();
    if (repeatedCall) {
      diagnostics.add("model requested another tool instead of answering from the result");
    }
    boolean rawJson = false;
    if (visible.startsWith("{") && visible.endsWith("}")) {
      try {
        rawJson = mapper.readTree(visible).isObject();
      } catch (IOException ignored) {
        // Malformed JSON is assessed as ordinary non-conversational output below.
      }
    }
    boolean conversational =
        !visible.isBlank()
            && !rawJson
            && !visible.contains("<tool_call>")
            && !visible.contains("<function name=");
    if (!conversational) {
      diagnostics.add("follow-up was empty, raw JSON, or tool protocol instead of prose");
    }
    String normalized = visible.toLowerCase(java.util.Locale.ROOT);
    boolean grounded = normalized.contains("78") && normalized.contains("rain");
    if (!grounded) {
      diagnostics.add("follow-up did not preserve the temperature and conditions");
    }
    boolean passed = conversational && grounded && !repeatedCall;
    return new FollowUpResult(
        "tool-result-follow-up",
        true,
        elapsedMillis,
        generated,
        initialToolOutput,
        postResultToolOutput,
        conversational,
        grounded,
        repeatedCall,
        passed,
        diagnostics);
  }

  /** Score the user-facing answer while retaining the untouched completion in the report. */
  private static String visibleFollowUp(String text) {
    var visible = new StringBuilder();
    var reasoning = new ArrayDeque<String>();
    var tags = REASONING_TAG.matcher(text);
    int cursor = 0;
    while (tags.find()) {
      if (reasoning.isEmpty()) visible.append(text, cursor, tags.start());
      String name = tags.group(2).toLowerCase(java.util.Locale.ROOT);
      if (tags.group(1).isEmpty()) {
        reasoning.push(name);
      } else if (reasoning.isEmpty() || !reasoning.pop().equals(name)) {
        return "";
      }
      cursor = tags.end();
    }
    // An unclosed reasoning block contributes no answer text.
    if (reasoning.isEmpty()) visible.append(text, cursor, text.length());
    return visible.toString().strip();
  }

  static ActivatedFollowUp generateActivatedFollowUp(
      SharedToolTurn initial,
      ModelPrompt resultPrompt,
      SamplingOptions options,
      ToolSyntax syntax,
      List<ToolSpec> tools,
      Supplier<TokenConstraint> constraints) {
    SharedToolTurn current = initial;
    try {
      String initialOutput = current.generateToolCall(options, constraints.get());
      SharedToolTurn afterResult = current.continueToolSelection(resultPrompt);
      current.close();
      current = afterResult;
      String postResultOutput = current.generateToolCall(options, constraints.get());
      String answer =
          ToolCallScanner.scan(postResultOutput, syntax, tools).hasCalls()
              ? postResultOutput
              : current.generateBaseResponse(resultPrompt, options);
      return new ActivatedFollowUp(initialOutput, postResultOutput, answer);
    } finally {
      current.close();
    }
  }

  private static String generate(
      ToolCallingCandidate candidate,
      InferenceBackend backend,
      GenerationLoop generation,
      ModelPrompt prompt,
      SamplingOptions options,
      List<ToolSpec> tools,
      String constraints) {
    if (constraints.equals("flint-schema")) {
      return generation.generate(
          prompt, options, FlintToolCallConstraint.compile(backend.tokenizer(), tools));
    }
    if (candidate == ToolCallingCandidate.NEEDLE2) {
      return generation.generate(
          prompt,
          options,
          ToolCallTokenConstraints.compile(
                  backend.tokenizer(),
                  candidate.template().toolSyntax(),
                  tools,
                  ignored -> List.of())
              .orElseThrow());
    }
    return generation.generate(prompt, options);
  }

  private static String generateActivated(
      ActivatedToolCallingModel model, ModelPrompt prompt, SamplingOptions options) {
    try (ActivatedToolTurn turn = model.openToolTurn(prompt)) {
      return turn.generateToolCall(options, TokenConstraint.unrestricted());
    }
  }

  private static List<ToolSpec> selectedTools(
      ToolCallingCandidate candidate,
      InferenceBackend backend,
      String query,
      List<ToolSpec> declaredTools) {
    if (candidate != ToolCallingCandidate.NEEDLE2 || declaredTools.size() <= 5) {
      return declaredTools;
    }
    if (!(backend instanceof PureJavaBackend pureJavaBackend)) {
      throw new IllegalArgumentException("Needle 2 tool retrieval requires the pure-Java backend");
    }
    ToolSpecRetriever retriever =
        new ToolSpecRetriever(
            new InModelContrastiveEmbeddingBackend(pureJavaBackend), declaredTools);
    return retriever.select(query, 5).stream().map(ToolSpecRetriever.Match::tool).toList();
  }

  private static List<Needle2ToolQualification.Case> selectCases(
      Needle2ToolQualification.Suite suite, ToolCallingCandidate candidate, String selectedCase) {
    List<Needle2ToolQualification.Case> applicable =
        suite.cases().stream()
            .filter(
                item ->
                    candidate.template().toolSyntax().parallelCalls()
                        || item.expectedCalls().size() <= 1)
            .toList();
    if (selectedCase == null) {
      return applicable;
    }
    List<Needle2ToolQualification.Case> selected =
        applicable.stream().filter(item -> item.id().equals(selectedCase)).toList();
    if (selected.isEmpty()) {
      throw new IllegalArgumentException(
          "unknown or protocol-inapplicable tool qualification case: " + selectedCase);
    }
    return selected;
  }

  private static List<String> inapplicableCases(
      Needle2ToolQualification.Suite suite, ToolCallingCandidate candidate) {
    if (candidate.template().toolSyntax().parallelCalls()) {
      return List.of();
    }
    return suite.cases().stream()
        .filter(item -> item.expectedCalls().size() > 1)
        .map(Needle2ToolQualification.Case::id)
        .toList();
  }

  private static void writeReport(
      Configuration configuration,
      String artifactSha256,
      Needle2ToolQualification.Suite suite,
      String createdAt,
      BenchmarkEnvironment environment,
      BackendDiagnostics diagnostics,
      ActivatedAdapterMetadata activatedAdapter,
      int plannedAttempts,
      List<String> inapplicable,
      List<Needle2ToolQualification.CaseResult> results,
      FollowUpResult followUp,
      boolean complete,
      ObjectMapper mapper)
      throws IOException {
    ToolCallingCandidate candidate = configuration.candidate();
    Needle2ToolQualification.Summary summary = Needle2ToolQualification.summarize(results);
    boolean qualified =
        complete
            && summary.qualified()
            && (followUp == null || !followUp.applicable() || followUp.passed());
    Report report =
        new Report(
            2,
            createdAt,
            POLICY_VERSION,
            configuration.modelsRevision(),
            candidate.modelId(),
            candidate.modelName(),
            configuration.backend(),
            Needle2ToolQualificationCli.implementationVersion(configuration.modelsRevision()),
            artifactSha256,
            Files.size(configuration.model()),
            suiteIdentity(suite),
            new GenerationControls(
                0.0,
                configuration.maxTokens(),
                configuration.followUpMaxTokens(),
                candidate.template().id(),
                configuration.toolConstraints().equals("flint-schema")
                    ? "flint-schema-v1"
                    : "default"),
            environment,
            diagnostics,
            activatedAdapter,
            plannedAttempts,
            inapplicable,
            complete,
            summary,
            followUp,
            qualified,
            qualified ? "PASS" : "FAIL",
            results);
    write(configuration.report(), mapper, report);
  }

  private static SuiteIdentity suiteIdentity(Needle2ToolQualification.Suite suite)
      throws IOException {
    String suiteText;
    try (InputStream input =
        ToolCallingQualificationCli.class
            .getClassLoader()
            .getResourceAsStream(Needle2ToolQualification.SUITE_RESOURCE)) {
      if (input == null) {
        throw new IOException(
            "Missing qualification suite: " + Needle2ToolQualification.SUITE_RESOURCE);
      }
      suiteText = new String(input.readAllBytes(), StandardCharsets.UTF_8);
    }
    return new SuiteIdentity(
        suite.suiteId(),
        Hashing.sha256(suiteText),
        suite.sourceRepository(),
        suite.sourceRevision(),
        suite.sourcePath());
  }

  private static void write(Path output, ObjectMapper mapper, Report report) throws IOException {
    Path parent = output.toAbsolutePath().getParent();
    if (parent != null) {
      Files.createDirectories(parent);
    }
    Path temporary = output.resolveSibling(output.getFileName() + ".tmp");
    Files.writeString(temporary, mapper.writeValueAsString(report) + System.lineSeparator());
    try {
      Files.move(
          temporary, output, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
    } catch (java.nio.file.AtomicMoveNotSupportedException unsupported) {
      Files.move(temporary, output, StandardCopyOption.REPLACE_EXISTING);
    }
  }
}
