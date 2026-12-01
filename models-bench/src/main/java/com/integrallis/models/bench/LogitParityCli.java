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
import com.integrallis.models.api.BackendDiagnostics;
import com.integrallis.models.api.InferenceBackend;
import com.integrallis.models.api.Tokenizer;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.stream.Stream;

/**
 * Next-token logit parity against llama.cpp: the three commands of the KL and top-1 gate (#477).
 *
 * <ol>
 *   <li>{@code logit-prompts} writes the prompt set a certified {@code Match} row measured: the
 *       base prompt behind the same per-trial nonce prefix the benchmark's measured trials carry.
 *   <li>{@code models-bench/oracle/llama-logits-oracle} (C++, links llama.cpp) greedily decodes
 *       each prompt and dumps the logits at every step.
 *   <li>{@code logit-dump} scores the reference dump's prefixes on Models, on the path generation
 *       takes: one prefill of the prompt, then one {@code forwardTransient} per token.
 *   <li>{@code logit-compare} reports top-1 agreement, mean/median/p99/max KL and NLL change, a KL
 *       for every row, and the per-prompt exact-continuation rate that reproduces {@code Match};
 *       {@code --min-top1}, {@code --max-mean-kl} and {@code --max-p99-kl} turn it into a gate.
 * </ol>
 */
final class LogitParityCli {

  private static final Set<String> PROMPT_OPTIONS =
      Set.of("prompt", "prompt-file", "iterations", "phase", "output");
  private static final Set<String> DUMP_OPTIONS =
      Set.of("model", "backend", "reference", "prompts", "context", "output");
  private static final Set<String> COMPARE_OPTIONS =
      Set.of("reference", "candidate", "min-top1", "max-mean-kl", "max-p99-kl", "json");

  private LogitParityCli() {}

  /** {@code logit-prompts}: the benchmark's measured prompt set as numbered text files. */
  static void prompts(String[] args) throws IOException {
    Map<String, String> values = options(args, PROMPT_OPTIONS);
    String prompt =
        values.containsKey("prompt-file")
            ? Files.readString(Path.of(values.get("prompt-file")))
            : values.get("prompt");
    if (prompt == null || prompt.isBlank()) {
      throw new IllegalArgumentException("--prompt or --prompt-file is required");
    }
    int iterations = positive(values, "iterations", 10);
    String phase = values.getOrDefault("phase", "measurement");
    Path output = Path.of(required(values, "output"));
    Files.createDirectories(output);
    try (Stream<Path> existing = Files.list(output)) {
      if (existing.anyMatch(path -> path.toString().endsWith(".txt"))) {
        throw new IllegalArgumentException(
            output + " already holds prompts; use an empty directory");
      }
    }
    for (int index = 0; index < iterations; index++) {
      Files.writeString(
          output.resolve(String.format(Locale.ROOT, "%03d.txt", index)),
          InferenceBenchmarkCli.benchmarkPrompt(prompt, phase, index),
          StandardCharsets.UTF_8);
    }
    System.out.printf(
        Locale.ROOT,
        "%d prompts (%s phase, base prompt sha256 %s) in %s%n",
        iterations,
        phase,
        Hashing.sha256(prompt),
        output.toAbsolutePath());
  }

  /** What {@code logit-dump} writes beside the dump as {@code dump.json}. */
  record DumpSummary(
      String engine,
      String backend,
      String model,
      String modelSha256,
      String reference,
      int records,
      int vocabularySize,
      BackendDiagnostics backendDiagnostics,
      List<PromptTokenization> promptTokenization) {}

  /** Whether this backend's tokenizer reproduces the reference's prompt tokens for one prompt. */
  record PromptTokenization(
      int sequence,
      String promptFile,
      boolean equal,
      int referenceTokens,
      int candidateTokens,
      int firstDifference,
      List<Integer> referenceAround,
      List<Integer> candidateAround) {}

  /** {@code logit-dump}: this backend's logits after every prefix the reference dump scored. */
  static void dump(String[] args) throws IOException {
    RunProvenance.Arguments arguments = RunProvenance.arguments(args);
    Map<String, String> values = options(arguments.array(), DUMP_OPTIONS);
    String backendName = values.getOrDefault("backend", "pure-java");
    if (!Set.of("pure-java", "rust-ffm").contains(backendName)) {
      throw new IllegalArgumentException("--backend must be pure-java or rust-ffm: " + backendName);
    }
    PureJavaModelSource model = PureJavaModelSource.resolve(values.get("model"));
    Path referenceDirectory = Path.of(required(values, "reference"));
    Path output = Path.of(required(values, "output"));
    if (output
        .toAbsolutePath()
        .normalize()
        .equals(referenceDirectory.toAbsolutePath().normalize())) {
      throw new IllegalArgumentException("--output must not be the reference directory");
    }
    RunProvenance.Source source = RunProvenance.requireMeasurable(arguments.allowDirty());
    RunProvenance.ModelDigest digest = RunProvenance.digest(model.artifact());

    try (LogitDump reference = LogitDump.open(referenceDirectory)) {
      int longest = 0;
      for (int sequence = 0; sequence < reference.sequenceCount(); sequence++) {
        longest = Math.max(longest, reference.sequence(sequence).length);
      }
      int context = positive(values, "context", longest);
      if (context < longest) {
        throw new IllegalArgumentException(
            "--context " + context + " is shorter than the longest sequence (" + longest + ")");
      }
      System.setProperty("models.purejava.maxContextLength", Integer.toString(context));
      InferenceBackend backend;
      BackendDiagnostics diagnostics;
      if ("pure-java".equals(backendName)) {
        PureJavaBackend loaded = model.load();
        backend = loaded;
        diagnostics = loaded.diagnostics();
      } else {
        backend = PureJavaBenchmarkTarget.loadNativeBackend(model.artifact());
        diagnostics = PureJavaBenchmarkTarget.nativeDiagnostics(backend);
      }
      List<PromptTokenization> tokenization;
      int records;
      try (backend) {
        tokenization = tokenization(backend, reference, values.get("prompts"));
        records = score(backend, reference, output);
      }
      DumpSummary summary =
          new DumpSummary(
              "models",
              backendName,
              model.artifact().toAbsolutePath().toString(),
              digest.sha256(),
              referenceDirectory.toAbsolutePath().toString(),
              records,
              reference.vocabularySize(),
              diagnostics,
              tokenization);
      new ObjectMapper()
          .enable(SerializationFeature.INDENT_OUTPUT)
          .writeValue(output.resolve("dump.json").toFile(), summary);
      RunProvenance.write(
          output,
          RunProvenance.meta(
              "logit-dump", Arrays.asList(args), arguments.allowDirty(), source, List.of(digest)));
      long unequal = tokenization.stream().filter(item -> !item.equal()).count();
      System.out.printf(
          Locale.ROOT,
          "%d records from %d sequences in %s%s%n",
          records,
          reference.sequenceCount(),
          output.toAbsolutePath(),
          tokenization.isEmpty()
              ? " (prompt tokenization not checked: no --prompts)"
              : String.format(
                  Locale.ROOT,
                  "; prompt tokenization equal to the reference's for %d/%d prompts",
                  tokenization.size() - unequal,
                  tokenization.size()));
    }
  }

  /**
   * Scores every record of {@code reference} on {@code backend} and writes the dump. Per sequence:
   * reset, prefill the shortest scored prefix from position zero, then feed the reference's own
   * next token one at a time, which is how a greedy generation reaches each later position.
   *
   * @return the number of records written
   */
  static int score(InferenceBackend backend, LogitDump reference, Path output) throws IOException {
    List<int[]> sequences = new ArrayList<>();
    for (int sequence = 0; sequence < reference.sequenceCount(); sequence++) {
      sequences.add(reference.sequence(sequence));
    }
    try (LogitDump.Writer writer = LogitDump.create(output, sequences)) {
      teacherForce(backend, reference.prefixes(), writer::append);
      return writer.written();
    }
  }

  /**
   * Receives this backend's logits after one scored prefix; the row is valid only during the call.
   */
  @FunctionalInterface
  interface PrefixLogits {
    void accept(int sequence, int prefix, float[] logits) throws IOException;
  }

  /**
   * Teacher-forces {@code backend} along every sequence of {@code prefixes} and hands {@code sink}
   * the logits after each scored prefix. Per sequence: reset, prefill the shortest scored prefix
   * from position zero, then feed the reference's own next token one at a time, which is how a
   * greedy generation reaches each later position. {@code logit-dump} and the architecture-parity
   * replay test both score through this method, so they cannot take different paths.
   */
  static void teacherForce(InferenceBackend backend, LogitDump.Prefixes prefixes, PrefixLogits sink)
      throws IOException {
    Map<Integer, TreeSet<Integer>> scored = new TreeMap<>();
    for (int record = 0; record < prefixes.records(); record++) {
      scored
          .computeIfAbsent(prefixes.recordSequence(record), ignored -> new TreeSet<>())
          .add(prefixes.recordPrefixLength(record));
    }
    for (Map.Entry<Integer, TreeSet<Integer>> entry : scored.entrySet()) {
      int sequence = entry.getKey();
      int[] tokens = prefixes.sequence(sequence);
      TreeSet<Integer> wanted = entry.getValue();
      int first = wanted.first();
      int last = wanted.last();
      backend.reset();
      float[] logits = backend.prefill(Arrays.copyOf(tokens, first), 0);
      sink.accept(sequence, first, logits);
      for (int position = first; position < last; position++) {
        logits = backend.forwardTransient(tokens[position], position);
        if (wanted.contains(position + 1)) {
          sink.accept(sequence, position + 1, logits);
        }
      }
    }
  }

  /**
   * The prompt's token ids as {@code logit-dump} compares them with the oracle's. The oracle
   * tokenizes the way llama-server tokenizes a /completion prompt: special-token text is parsed as
   * control tokens. Models has two calls for that, as an application has: {@code encode(String)}
   * for raw text, which treats special-token spellings as ordinary input, and {@code encodeControl}
   * for template-rendered text. A prompt is template text exactly when it spells a control token,
   * i.e. when the two calls split it differently past a leading BOS.
   */
  static int[] promptTokens(Tokenizer tokenizer, String text) {
    int[] raw = tokenizer.encode(text);
    int[] control = tokenizer.encodeControl(text);
    int bos = tokenizer.bosToken();
    return Arrays.equals(withoutLeading(raw, bos), withoutLeading(control, bos)) ? raw : control;
  }

  private static List<PromptTokenization> tokenization(
      InferenceBackend backend, LogitDump reference, String promptsDirectory) throws IOException {
    if (promptsDirectory == null) {
      return List.of();
    }
    List<Path> prompts;
    try (Stream<Path> files = Files.list(Path.of(promptsDirectory))) {
      prompts = files.filter(path -> path.toString().endsWith(".txt")).sorted().toList();
    }
    if (prompts.size() != reference.sequenceCount()) {
      throw new IllegalArgumentException(
          promptsDirectory
              + " holds "
              + prompts.size()
              + " prompts; the reference dump holds "
              + reference.sequenceCount()
              + " sequences");
    }
    List<PromptTokenization> result = new ArrayList<>();
    for (int sequence = 0; sequence < prompts.size(); sequence++) {
      String text = Files.readString(prompts.get(sequence));
      int[] ours = promptTokens(backend.tokenizer(), text);
      int length = reference.prefixes().promptLength(sequence);
      int[] theirs = Arrays.copyOf(reference.sequence(sequence), length);
      int first = Arrays.mismatch(ours, theirs);
      result.add(
          new PromptTokenization(
              sequence,
              String.valueOf(prompts.get(sequence).getFileName()),
              first < 0,
              theirs.length,
              ours.length,
              first,
              around(theirs, first),
              around(ours, first)));
    }
    return result;
  }

  private static int[] withoutLeading(int[] tokens, int bos) {
    return tokens.length > 0 && tokens[0] == bos
        ? Arrays.copyOfRange(tokens, 1, tokens.length)
        : tokens;
  }

  /** Up to four tokens either side of {@code index}, or none when the sequences are equal. */
  private static List<Integer> around(int[] tokens, int index) {
    if (index < 0) return List.of();
    int from = Math.max(0, index - 4);
    int to = Math.min(tokens.length, index + 5);
    return Arrays.stream(tokens, from, to).boxed().toList();
  }

  /** {@code logit-compare}: the comparison and its bounds; exit status 1 past a bound. */
  static int compare(String[] args) throws IOException {
    Map<String, String> values = options(args, COMPARE_OPTIONS);
    LogitComparison.Bounds bounds =
        new LogitComparison.Bounds(
            optionalDouble(values, "min-top1"),
            optionalDouble(values, "max-mean-kl"),
            optionalDouble(values, "max-p99-kl"));
    Path referenceDirectory = Path.of(required(values, "reference"));
    Path candidateDirectory = Path.of(required(values, "candidate"));
    LogitComparison.Report report;
    try (LogitDump reference = LogitDump.open(referenceDirectory);
        LogitDump candidate = LogitDump.open(candidateDirectory)) {
      report = LogitComparison.compare(reference, candidate, bounds);
    }
    System.out.println(report.describe());
    for (LogitComparison.SequenceSummary sequence : report.sequences()) {
      System.out.printf(
          Locale.ROOT,
          "  sequence %d: %d/%d top-1 agree, %s, KL mean %.3e max %.3e%n",
          sequence.sequence(),
          sequence.agreements(),
          sequence.records(),
          sequence.exact()
              ? "exact continuation"
              : "first disagreement after " + sequence.firstDisagreementPrefix() + " tokens",
          sequence.klMean(),
          sequence.klMax());
    }
    report.failures().forEach(failure -> System.out.println("FAIL: " + failure));
    if (values.containsKey("json")) {
      Path json = Path.of(values.get("json"));
      Path parent = json.toAbsolutePath().getParent();
      if (parent != null) {
        Files.createDirectories(parent);
      }
      new ObjectMapper()
          .enable(SerializationFeature.INDENT_OUTPUT)
          .writeValue(json.toFile(), report);
      RunProvenance.write(
          json,
          RunProvenance.meta(
              "logit-compare", Arrays.asList(args), false, RunProvenance.locate(), List.of()));
    }
    return report.passed() ? 0 : 1;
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
    if (values.containsKey("prompt") && values.containsKey("prompt-file")) {
      throw new IllegalArgumentException("--prompt and --prompt-file are mutually exclusive");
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

  private static int positive(Map<String, String> values, String name, int defaultValue) {
    String value = values.get(name);
    if (value == null) {
      return defaultValue;
    }
    int parsed;
    try {
      parsed = Integer.parseInt(value);
    } catch (NumberFormatException failure) {
      throw new IllegalArgumentException("--" + name + " must be an integer: " + value, failure);
    }
    if (parsed < 1) {
      throw new IllegalArgumentException("--" + name + " must be positive: " + value);
    }
    return parsed;
  }

  private static Double optionalDouble(Map<String, String> values, String name) {
    String value = values.get(name);
    if (value == null) {
      return null;
    }
    try {
      return Double.valueOf(value);
    } catch (NumberFormatException failure) {
      throw new IllegalArgumentException("--" + name + " must be a number: " + value, failure);
    }
  }
}
