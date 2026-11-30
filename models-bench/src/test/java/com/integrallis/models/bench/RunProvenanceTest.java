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

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.integrallis.models.test.NanoGgufModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

class RunProvenanceTest {

  @TempDir Path directory;

  @Test
  void takesTheBareAllowDirtyFlagOutOfTheArguments() {
    RunProvenance.Arguments arguments =
        RunProvenance.arguments(new String[] {"--model", "m.gguf", "--allow-dirty", "--x", "1"});

    assertThat(arguments.allowDirty()).isTrue();
    assertThat(arguments.remaining()).containsExactly("--model", "m.gguf", "--x", "1");
    assertThat(RunProvenance.arguments(new String[] {"--model", "m"}).allowDirty()).isFalse();
  }

  @Test
  void recordsACleanTreeAndRefusesItOnceItIsDirty() throws Exception {
    Path repository = repository();

    RunProvenance.Source clean = RunProvenance.inspect(repository);
    assertThat(clean.dirty()).isFalse();
    assertThat(clean.revision()).matches("[0-9a-f]{40}");
    assertThat(RunProvenance.check(clean, false)).isEqualTo(clean);

    Files.writeString(repository.resolve("tracked.txt"), "edited\n");
    Files.writeString(repository.resolve("untracked.txt"), "new\n");
    RunProvenance.Source dirty = RunProvenance.inspect(repository);
    assertThat(dirty.dirty()).isTrue();
    assertThat(dirty.changes()).containsExactlyInAnyOrder("M tracked.txt", "?? untracked.txt");
    assertThatThrownBy(() -> RunProvenance.check(dirty, false))
        .isInstanceOf(IllegalStateException.class)
        .hasMessageContaining("refusing to measure a dirty tree")
        .hasMessageContaining("--allow-dirty");
    assertThat(RunProvenance.check(dirty, true)).isEqualTo(dirty);
  }

  @Test
  void refusesATreeItCannotIdentifyUnlessAllowed() {
    RunProvenance.Source unknown = RunProvenance.inspect(directory);

    assertThat(unknown.dirty()).isNull();
    assertThatThrownBy(() -> RunProvenance.check(unknown, false))
        .isInstanceOf(IllegalStateException.class)
        .hasMessageContaining("cannot identify the source tree");
    assertThat(RunProvenance.check(unknown, true).revision()).isNull();
  }

  @Test
  void theSourceTreePropertyNamesTheTreeToInspect() throws Exception {
    Path repository = repository();
    String previous = System.getProperty(RunProvenance.SOURCE_TREE_PROPERTY);
    System.setProperty(RunProvenance.SOURCE_TREE_PROPERTY, repository.toString());
    try {
      assertThat(RunProvenance.requireMeasurable(false).workTree())
          .isEqualTo(repository.toRealPath().toString());
    } finally {
      restore(previous);
    }
  }

  @Test
  void theBenchmarkRunRefusesADirtyTreeBeforeItMeasuresAnything() throws Exception {
    Path repository = repository();
    Files.writeString(repository.resolve("tracked.txt"), "edited\n");
    String previous = System.getProperty(RunProvenance.SOURCE_TREE_PROPERTY);
    System.setProperty(RunProvenance.SOURCE_TREE_PROPERTY, repository.toString());
    String[] arguments = {
      "--backend", "llama.cpp",
      "--model", "fixture",
      "--endpoint", "http://127.0.0.1:9",
      "--warmups", "0",
      "--iterations", "1",
      "--output", directory.resolve("report.json").toString()
    };
    try {
      assertThatThrownBy(() -> InferenceBenchmarkCli.main(arguments))
          .isInstanceOf(IllegalStateException.class)
          .hasMessageContaining("refusing to measure a dirty tree");
      assertThat(directory.resolve("report.json")).doesNotExist();
    } finally {
      restore(previous);
    }
  }

  @Test
  void writesTheMetaRecordBesideAFileOrInsideADirectory() throws Exception {
    Path model = Files.write(directory.resolve("model.gguf"), new byte[] {1, 2, 3});
    RunProvenance.Meta meta =
        RunProvenance.meta(
            "benchmark",
            List.of("--model", model.toString()),
            false,
            new RunProvenance.Source("/tree", "abc", false, List.of()),
            List.of(RunProvenance.digest(model)));

    Path file = RunProvenance.write(directory.resolve("out/report.json"), meta);
    Path dump = Files.createDirectories(directory.resolve("dump"));
    Path inside = RunProvenance.write(dump, meta);

    assertThat(file).isEqualTo(directory.resolve("out/report.meta.json"));
    assertThat(inside).isEqualTo(dump.resolve("meta.json"));
    JsonNode json = new ObjectMapper().readTree(file.toFile());
    assertThat(json.path("schemaVersion").asInt()).isEqualTo(1);
    assertThat(json.path("source").path("revision").asText()).isEqualTo("abc");
    assertThat(json.path("models").get(0).path("sha256").asText())
        .isEqualTo("039058c6f2c0cb492c533b0a4d14ef77cc0f78abccced5287d84a1a2011cfb81");
    assertThat(json.path("environment").path("javaVersion").asText()).isNotBlank();
    assertThat(json.path("machine").path("logicalProcessors").asInt()).isPositive();
    assertThat(json.path("machine").path("javaRuntimeVersion").asText()).isNotBlank();
    assertThat(json.path("machine").has("cpuFlags")).isTrue();
  }

  @Test
  void everyDispatchedSubcommandIsClassifiedAsMeasuringOrNot() throws IOException {
    // Read from the dispatcher itself, so a subcommand added without a provenance decision fails
    // here instead of measuring silently from a dirty tree.
    String source =
        Files.readString(
            Path.of("src/main/java/com/integrallis/models/bench/InferenceBenchmarkCli.java"));
    String dispatcher =
        source.substring(
            source.indexOf("private static boolean dispatchCommand"),
            source.indexOf(
                "default -> {", source.indexOf("private static boolean dispatchCommand")));
    Set<String> dispatched = new TreeSet<>();
    Matcher matcher = Pattern.compile("case \"([a-z0-9-]+)\" ->").matcher(dispatcher);
    while (matcher.find()) {
      dispatched.add(matcher.group(1));
    }
    Set<String> classified = new TreeSet<>(InferenceBenchmarkCli.MEASURING_COMMANDS);
    classified.addAll(InferenceBenchmarkCli.NON_MEASURING_COMMANDS);

    assertThat(dispatched).hasSizeGreaterThan(30).isEqualTo(classified);
    assertThat(InferenceBenchmarkCli.MEASURING_COMMANDS)
        .doesNotContainAnyElementsOf(InferenceBenchmarkCli.NON_MEASURING_COMMANDS);
  }

  static Stream<String> measuringCommands() {
    // logit-dump validates its options before the check and has refused since it was added.
    return InferenceBenchmarkCli.MEASURING_COMMANDS.stream()
        .filter(command -> !command.equals("logit-dump"))
        .sorted();
  }

  @ParameterizedTest
  @MethodSource("measuringCommands")
  void everyMeasuringSubcommandRefusesADirtyTreeBeforeItLoadsAnything(String command)
      throws Exception {
    Path repository = repository();
    Files.writeString(repository.resolve("tracked.txt"), "edited\n");
    List<String> arguments = new ArrayList<>(List.of(command));
    if (command.equals("task-index")) {
      arguments.add("evaluate");
    } else if (command.equals("logit-fusion")) {
      arguments.add("run");
    }
    Path output = directory.resolve("result.json");
    arguments.addAll(List.of("--model", directory.resolve("absent.gguf").toString()));

    String previous = System.getProperty(RunProvenance.SOURCE_TREE_PROPERTY);
    System.setProperty(RunProvenance.SOURCE_TREE_PROPERTY, repository.toString());
    try {
      assertThatThrownBy(() -> InferenceBenchmarkCli.main(arguments.toArray(String[]::new)))
          .isInstanceOf(IllegalStateException.class)
          .hasMessageContaining("refusing to measure a dirty tree");
      assertThat(output).doesNotExist();
    } finally {
      restore(previous);
    }
  }

  @Test
  void theVisionTaskQualificationRefusesADirtyTree() throws Exception {
    Path repository = repository();
    Files.writeString(repository.resolve("tracked.txt"), "edited\n");
    String previous = System.getProperty(RunProvenance.SOURCE_TREE_PROPERTY);
    System.setProperty(RunProvenance.SOURCE_TREE_PROPERTY, repository.toString());
    try {
      assertThatThrownBy(() -> VisionTaskQualificationCli.main(new String[] {"a", "b", "c", "d"}))
          .isInstanceOf(IllegalStateException.class)
          .hasMessageContaining("refusing to measure a dirty tree");
    } finally {
      restore(previous);
    }
  }

  @Test
  void onlyTheMeasuringActionsOfMixedCommandsAreGated() throws Exception {
    Path repository = repository();
    Files.writeString(repository.resolve("tracked.txt"), "edited\n");
    String previous = System.getProperty(RunProvenance.SOURCE_TREE_PROPERTY);
    System.setProperty(RunProvenance.SOURCE_TREE_PROPERTY, repository.toString());
    try {
      // Reading reports and building an index are not measurements: they reach their own usage
      // errors (exit status 2) rather than the refusal.
      assertThat(InferenceBenchmarkCli.logitFusion(new String[] {"summarize"})).isEqualTo(2);
      assertThat(InferenceBenchmarkCli.logitFusion(new String[] {"gate", "g3"})).isEqualTo(2);
      assertThat(TaskIndexCli.run(new String[] {"build"})).isEqualTo(2);
      for (String[] measuring :
          List.of(
              new String[] {"run"},
              new String[] {"gate", "g1"},
              new String[] {"gate", "g1-gated"},
              new String[] {"gate", "g2-dump"},
              new String[] {"gate", "g8"})) {
        assertThatThrownBy(() -> InferenceBenchmarkCli.logitFusion(measuring))
            .isInstanceOf(IllegalStateException.class)
            .hasMessageContaining("refusing to measure a dirty tree");
      }
      assertThatThrownBy(() -> TaskIndexCli.run(new String[] {"evaluate"}))
          .isInstanceOf(IllegalStateException.class)
          .hasMessageContaining("refusing to measure a dirty tree");
    } finally {
      restore(previous);
    }
  }

  @Test
  void aProfilerRunWritesItsMetaRecordBesideTheReport() throws Exception {
    Path repository = repository();
    Path model = NanoGgufModel.writeHalfPrecisionProjections(directory.resolve("nano.gguf"));
    Path report = directory.resolve("reports/ragged.json");
    String previous = System.getProperty(RunProvenance.SOURCE_TREE_PROPERTY);
    System.setProperty(RunProvenance.SOURCE_TREE_PROPERTY, repository.toString());
    try {
      InferenceBenchmarkCli.main(raggedPrefill(model, report));
    } finally {
      restore(previous);
    }

    assertThat(report).isRegularFile();
    JsonNode meta =
        new ObjectMapper().readTree(directory.resolve("reports/ragged.meta.json").toFile());
    assertThat(meta.path("command").asText()).isEqualTo("profile-ragged-prefill");
    assertThat(meta.path("allowDirty").asBoolean()).isFalse();
    assertThat(meta.path("source").path("dirty").asBoolean()).isFalse();
    assertThat(meta.path("source").path("workTree").asText())
        .isEqualTo(repository.toRealPath().toString());
    assertThat(meta.path("source").path("revision").asText()).matches("[0-9a-f]{40}");
    assertThat(meta.path("models")).hasSize(1);
    assertThat(meta.path("models").get(0).path("sha256").asText()).isEqualTo(Hashing.sha256(model));
    assertThat(meta.path("models").get(0).path("sizeBytes").asLong()).isEqualTo(Files.size(model));
  }

  @Test
  void allowDirtyRunsTheProfilerAndRecordsTheTreeAsDirty() throws Exception {
    Path repository = repository();
    Files.writeString(repository.resolve("untracked.txt"), "new\n");
    Path model = NanoGgufModel.writeHalfPrecisionProjections(directory.resolve("nano.gguf"));
    Path report = directory.resolve("ragged.json");
    List<String> arguments = new ArrayList<>(List.of(raggedPrefill(model, report)));
    // The flag is accepted anywhere and never reaches the command's strict option parser.
    arguments.add(3, "--allow-dirty");
    String previous = System.getProperty(RunProvenance.SOURCE_TREE_PROPERTY);
    System.setProperty(RunProvenance.SOURCE_TREE_PROPERTY, repository.toString());
    try {
      InferenceBenchmarkCli.main(arguments.toArray(String[]::new));
    } finally {
      restore(previous);
    }

    JsonNode meta = new ObjectMapper().readTree(directory.resolve("ragged.meta.json").toFile());
    assertThat(meta.path("allowDirty").asBoolean()).isTrue();
    assertThat(meta.path("source").path("dirty").asBoolean()).isTrue();
    assertThat(meta.path("source").path("changes").get(0).asText()).isEqualTo("?? untracked.txt");
    assertThat(meta.path("arguments").toString()).contains("--allow-dirty");
  }

  private static String[] raggedPrefill(Path model, Path report) {
    return new String[] {
      "profile-ragged-prefill",
      "--model",
      model.toString(),
      "--prompt",
      "a b c",
      "--context",
      "64",
      "--concurrency",
      "2",
      "--warmups",
      "0",
      "--iterations",
      "1",
      "--output",
      report.toString()
    };
  }

  @Test
  void countsPhysicalCoresAcrossSocketsFromCpuInfo() {
    List<String> cpuInfo =
        List.of(
            "processor : 0",
            "physical id : 0",
            "core id : 0",
            "processor : 1",
            "physical id : 0",
            "core id : 0",
            "processor : 2",
            "physical id : 0",
            "core id : 1",
            "processor : 3",
            "physical id : 1",
            "core id : 0");

    assertThat(RunProvenance.linuxPhysicalCores(cpuInfo)).isEqualTo(3);
  }

  private Path repository() throws IOException, InterruptedException {
    Path repository = Files.createDirectories(directory.resolve("repo"));
    git(repository, "init", "-q");
    Files.writeString(repository.resolve("tracked.txt"), "original\n");
    git(repository, "add", "tracked.txt");
    git(
        repository,
        "-c",
        "user.name=bench",
        "-c",
        "user.email=bench@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "fixture");
    return repository;
  }

  private static void git(Path repository, String... arguments)
      throws IOException, InterruptedException {
    List<String> command = new java.util.ArrayList<>(List.of("git", "-C", repository.toString()));
    command.addAll(List.of(arguments));
    Process process = new ProcessBuilder(command).inheritIO().start();
    assertThat(process.waitFor()).isZero();
  }

  private static void restore(String previous) {
    if (previous == null) {
      System.clearProperty(RunProvenance.SOURCE_TREE_PROPERTY);
    } else {
      System.setProperty(RunProvenance.SOURCE_TREE_PROPERTY, previous);
    }
  }
}
