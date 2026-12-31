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
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.integrallis.models.api.BackendDiagnostics;
import com.integrallis.models.api.GenerationUsage;
import com.integrallis.models.api.InferenceBackend;
import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.StopReason;
import com.integrallis.models.api.TokenStream;
import com.integrallis.models.runtime.RuntimeTextGenerationModel;
import com.integrallis.models.runtime.chat.ChatMessage;
import com.integrallis.models.runtime.chat.ChatRole;
import com.integrallis.models.runtime.chat.ChatTemplate;
import java.io.BufferedWriter;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.atomic.AtomicReference;

/**
 * The frozen task suite of experiments/muse-glimmer-task-suite (#573).
 *
 * <p>{@code task-suite-generate} renders every task with a {@link ChatTemplate} and generates
 * greedily, either in process through the runtime an application uses ({@code --backend rust-ffm}
 * or {@code pure-java}) or from a running llama-server ({@code --backend llama-server --endpoint
 * URL}), which receives the identical rendered text. It writes one JSON line per task: the raw
 * completion, its user-visible text ({@link ChatTemplate#visibleText}), token counts, the stop
 * reason and wall time. {@code task-suite-score} applies {@link TaskSuiteScorer} to those lines.
 * The two are separate so a generation is scored without the model loaded, and re-scored without
 * regenerating.
 */
final class TaskSuiteCli {

  private static final Set<String> GENERATE_OPTIONS =
      Set.of("tasks", "model", "backend", "endpoint", "template", "context", "output", "label");
  private static final Set<String> SCORE_OPTIONS = Set.of("tasks", "generations", "output");
  private static final ObjectMapper MAPPER = new ObjectMapper();

  private TaskSuiteCli() {}

  /** {@code task-suite-generate}. */
  static void generate(String[] args) throws IOException {
    RunProvenance.Run run = RunProvenance.begin("task-suite-generate", args);
    Map<String, String> values = options(run.arguments(), GENERATE_OPTIONS);
    JsonNode suite = MAPPER.readTree(Path.of(required(values, "tasks")).toFile());
    ChatTemplate template = ChatTemplate.parse(required(values, "template"));
    String backendName = required(values, "backend");
    Path output = Path.of(required(values, "output"));
    int context = Integer.parseInt(values.getOrDefault("context", "4096"));
    Path parent = output.toAbsolutePath().getParent();
    if (parent != null) {
      Files.createDirectories(parent);
    }

    Generator generator;
    Path model = null;
    switch (backendName) {
      case "rust-ffm", "pure-java" -> {
        model = Path.of(required(values, "model"));
        System.setProperty("models.purejava.maxContextLength", Integer.toString(context));
        long start = System.nanoTime();
        InferenceBackend backend =
            "rust-ffm".equals(backendName)
                ? PureJavaBenchmarkTarget.loadNativeBackend(model)
                : PureJavaModelSource.resolve(model.toString()).load();
        double loadMillis = (System.nanoTime() - start) / 1e6;
        System.out.printf(
            "loaded %s on %s in %.0f ms%n", model.getFileName(), backendName, loadMillis);
        generator = new InProcess(backend, loadMillis);
      }
      case "llama-server" -> generator = new LlamaServer(URI.create(required(values, "endpoint")));
      default ->
          throw new IllegalArgumentException(
              "--backend must be rust-ffm, pure-java or llama-server: " + backendName);
    }

    try (generator;
        BufferedWriter writer = Files.newBufferedWriter(output, StandardCharsets.UTF_8)) {
      for (JsonNode task : suite.path("tasks")) {
        List<ChatMessage> messages = new ArrayList<>();
        for (JsonNode message : task.path("messages")) {
          messages.add(
              new ChatMessage(
                  role(message.path("role").asText()), message.path("content").asText()));
        }
        ModelPrompt prompt = template.render(messages);
        int maxTokens = task.path("maxTokens").asInt();
        long start = System.nanoTime();
        Generation generation = generator.generate(prompt, maxTokens);
        double wallMillis = (System.nanoTime() - start) / 1e6;
        ObjectNode line = MAPPER.createObjectNode();
        line.put("id", task.path("id").asText());
        line.put("category", task.path("category").asText());
        line.put("label", values.getOrDefault("label", backendName));
        line.put("backend", backendName);
        line.put("template", template.id());
        line.put("promptSha256", Hashing.sha256(prompt.text()));
        line.put("maxTokens", maxTokens);
        line.put("raw", generation.raw());
        line.put("visible", template.visibleText(generation.raw()));
        line.put("promptTokens", generation.promptTokens());
        line.put("completionTokens", generation.completionTokens());
        line.put("stopReason", generation.stopReason());
        line.put("wallMillis", wallMillis);
        writer.write(MAPPER.writeValueAsString(line));
        writer.newLine();
        writer.flush();
        System.out.printf(
            "%s %d tokens %.1f s stop=%s%n",
            task.path("id").asText(),
            generation.completionTokens(),
            wallMillis / 1000,
            generation.stopReason());
      }
    }
    ObjectNode diagnostics = MAPPER.createObjectNode();
    diagnostics.put("backend", backendName);
    diagnostics.put("loadMillis", generator.loadMillis());
    diagnostics.set("diagnostics", MAPPER.valueToTree(generator.diagnostics()));
    Files.writeString(
        Path.of(output + ".diagnostics.json"),
        MAPPER.writerWithDefaultPrettyPrinter().writeValueAsString(diagnostics));
    run.record(output, model == null ? List.of() : List.of(model));
  }

  /** {@code task-suite-score}. */
  static void score(String[] args) throws IOException {
    Map<String, String> values = options(args, SCORE_OPTIONS);
    JsonNode suite = MAPPER.readTree(Path.of(required(values, "tasks")).toFile());
    Map<String, JsonNode> tasks = new HashMap<>();
    for (JsonNode task : suite.path("tasks")) {
      tasks.put(task.path("id").asText(), task);
    }
    TaskSuiteScorer scorer = new TaskSuiteScorer();
    Path work = Files.createTempDirectory("task-suite-score");
    ArrayNode results = MAPPER.createArrayNode();
    Map<String, int[]> perCategory = new TreeMap<>();
    int seen = 0;
    try {
      for (String text : Files.readAllLines(Path.of(required(values, "generations")))) {
        if (text.isBlank()) {
          continue;
        }
        JsonNode line = MAPPER.readTree(text);
        JsonNode task = tasks.get(line.path("id").asText());
        if (task == null) {
          throw new IllegalArgumentException("generation for unknown task " + line.path("id"));
        }
        seen++;
        TaskSuiteScorer.Verdict verdict =
            scorer.score(
                task.path("scoring"),
                line.path("visible").asText(),
                work.resolve(line.path("id").asText()));
        ObjectNode result = MAPPER.createObjectNode();
        result.put("id", line.path("id").asText());
        result.put("category", task.path("category").asText());
        result.put("passed", verdict.passed());
        result.put("reason", verdict.reason());
        result.put("completionTokens", line.path("completionTokens").asInt());
        result.put("stopReason", line.path("stopReason").asText());
        results.add(result);
        int[] counts =
            perCategory.computeIfAbsent(task.path("category").asText(), key -> new int[2]);
        counts[1]++;
        if (verdict.passed()) {
          counts[0]++;
        }
      }
    } finally {
      TaskSuiteScorer.deleteRecursively(work);
    }
    if (seen != tasks.size()) {
      throw new IllegalStateException(
          "generations cover "
              + seen
              + " of "
              + tasks.size()
              + " tasks; a partial run is not scored");
    }
    ObjectNode summary = MAPPER.createObjectNode();
    summary.put("suite", suite.path("suite").asText());
    summary.put("generations", required(values, "generations"));
    ObjectNode categories = summary.putObject("categories");
    int passed = 0;
    for (Map.Entry<String, int[]> entry : perCategory.entrySet()) {
      ObjectNode category = categories.putObject(entry.getKey());
      category.put("passed", entry.getValue()[0]);
      category.put("total", entry.getValue()[1]);
      passed += entry.getValue()[0];
    }
    summary.put("passed", passed);
    summary.put("total", seen);
    summary.set("results", results);
    Files.writeString(
        Path.of(required(values, "output")),
        MAPPER.writerWithDefaultPrettyPrinter().writeValueAsString(summary));
    for (Map.Entry<String, int[]> entry : perCategory.entrySet()) {
      System.out.printf("%s %d/%d%n", entry.getKey(), entry.getValue()[0], entry.getValue()[1]);
    }
    System.out.printf("total %d/%d%n", passed, seen);
  }

  private static ChatRole role(String value) {
    return switch (value) {
      case "system" -> ChatRole.SYSTEM;
      case "user" -> ChatRole.USER;
      case "assistant" -> ChatRole.ASSISTANT;
      default -> throw new IllegalArgumentException("unsupported role: " + value);
    };
  }

  record Generation(String raw, int promptTokens, int completionTokens, String stopReason) {}

  private interface Generator extends AutoCloseable {
    Generation generate(ModelPrompt prompt, int maxTokens) throws IOException;

    double loadMillis();

    Object diagnostics();

    @Override
    void close() throws IOException;
  }

  /** The runtime an application reaches: {@link RuntimeTextGenerationModel}, greedy. */
  private static final class InProcess implements Generator {
    private final InferenceBackend backend;
    private final RuntimeTextGenerationModel model;
    private final double loadMillis;

    InProcess(InferenceBackend backend, double loadMillis) {
      this.backend = backend;
      this.model = new RuntimeTextGenerationModel(backend);
      this.loadMillis = loadMillis;
    }

    @Override
    public Generation generate(ModelPrompt prompt, int maxTokens) {
      StringBuilder raw = new StringBuilder();
      AtomicReference<GenerationUsage> usage = new AtomicReference<>();
      AtomicReference<StopReason> stop = new AtomicReference<>();
      AtomicReference<Throwable> failure = new AtomicReference<>();
      model.generate(
          prompt,
          SamplingOptions.builder().temperature(0.0f).maxTokens(maxTokens).build(),
          new TokenStream() {
            @Override
            public void onToken(String token) {
              raw.append(token);
            }

            @Override
            public void onComplete() {}

            @Override
            public void onComplete(GenerationUsage completed) {
              usage.set(completed);
            }

            @Override
            public void onComplete(GenerationUsage completed, StopReason reason) {
              usage.set(completed);
              stop.set(reason);
            }

            @Override
            public void onError(Throwable error) {
              failure.set(error);
            }
          });
      if (failure.get() != null) {
        throw new IllegalStateException("generation failed", failure.get());
      }
      GenerationUsage counted = usage.get();
      return new Generation(
          raw.toString(),
          counted == null ? -1 : counted.promptTokens(),
          counted == null ? -1 : counted.completionTokens(),
          stop.get() == null ? "unknown" : stop.get().name());
    }

    @Override
    public double loadMillis() {
      return loadMillis;
    }

    @Override
    public Object diagnostics() {
      BackendDiagnostics diagnostics = backend.diagnostics();
      Map<String, Object> view = new LinkedHashMap<>();
      view.put("backend", diagnostics.backend());
      view.put("environment", diagnostics.environment());
      return view;
    }

    @Override
    public void close() {
      backend.close();
    }
  }

  /** llama-server's /completion, greedy, given the same rendered text (it adds BOS itself). */
  private static final class LlamaServer implements Generator {
    private final URI endpoint;
    private final HttpClient client =
        HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(30)).build();

    LlamaServer(URI endpoint) {
      this.endpoint = endpoint;
    }

    @Override
    public Generation generate(ModelPrompt prompt, int maxTokens) throws IOException {
      ObjectNode body = MAPPER.createObjectNode();
      body.put("prompt", prompt.text());
      body.put("n_predict", maxTokens);
      body.put("temperature", 0);
      body.put("top_k", 1);
      body.put("top_p", 1);
      body.put("seed", 42);
      body.put("repeat_penalty", 1);
      body.put("cache_prompt", false);
      body.put("stream", false);
      HttpRequest request =
          HttpRequest.newBuilder(endpoint.resolve("/completion"))
              .timeout(Duration.ofMinutes(60))
              .header("Content-Type", "application/json")
              .POST(HttpRequest.BodyPublishers.ofString(MAPPER.writeValueAsString(body)))
              .build();
      try {
        HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());
        if (response.statusCode() != 200) {
          throw new IOException("HTTP " + response.statusCode() + ": " + response.body());
        }
        JsonNode json = MAPPER.readTree(response.body());
        return new Generation(
            json.path("content").asText(),
            json.path("tokens_evaluated").asInt(-1),
            json.path("tokens_predicted").asInt(-1),
            json.path("stop_type").asText("unknown"));
      } catch (InterruptedException interrupted) {
        Thread.currentThread().interrupt();
        throw new IOException(interrupted);
      }
    }

    @Override
    public double loadMillis() {
      return 0;
    }

    @Override
    public Object diagnostics() {
      return Map.of("endpoint", endpoint.toString());
    }

    @Override
    public void close() {
      client.close();
    }
  }

  private static Map<String, String> options(String[] args, Set<String> allowed) {
    Map<String, String> values = new HashMap<>();
    for (int index = 0; index < args.length; index += 2) {
      String option = args[index];
      if (!option.startsWith("--") || index + 1 >= args.length) {
        throw new IllegalArgumentException("options must use --name value pairs: " + option);
      }
      String name = option.substring(2);
      if (!allowed.contains(name)) {
        throw new IllegalArgumentException("unknown option: " + option);
      }
      if (values.put(name, args[index + 1]) != null) {
        throw new IllegalArgumentException("duplicate option: " + option);
      }
    }
    return values;
  }

  private static String required(Map<String, String> values, String name) {
    String value = values.get(name);
    if (value == null || value.isBlank()) {
      throw new IllegalArgumentException("--" + name + " is required");
    }
    return value;
  }
}
