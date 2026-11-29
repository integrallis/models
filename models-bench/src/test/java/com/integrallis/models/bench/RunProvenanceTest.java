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
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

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
