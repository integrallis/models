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
import static org.assertj.core.api.Assertions.tuple;

import com.integrallis.models.backend.purejava.fixture.ModelFixtureDescriptor;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRegistry;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The results-directory parsing behind the architecture-parity replay, on the committed mistral3
 * run, so the plain test task (and CI) sees a malformed or unpinned results directory before any
 * real-weight run does.
 */
class ArchitectureParityResultsTest {

  private static final Path MISTRAL3 = ArchitectureParityResults.root().resolve("mistral3");

  @Test
  void everyPassingResultsDirectoryNamesAPinnedFixtureOfItsArchitecture() throws IOException {
    List<ArchitectureParityResults.Case> cases =
        ArchitectureParityResults.discover(ArchitectureParityResults.root());
    ModelFixtureRegistry registry = ModelFixtureRegistry.fromClasspath();

    assertThat(cases).extracting(ArchitectureParityResults.Case::architecture).contains("mistral3");
    for (ArchitectureParityResults.Case item : cases) {
      if (!item.replayable()) {
        continue;
      }
      ModelFixtureDescriptor descriptor =
          ArchitectureParityReplay.descriptor(registry, item.fixtureId());
      assertThat(descriptor.architecture())
          .as("%s names fixture %s", item.architecture(), descriptor.id())
          .isEqualTo(item.architecture());
      LogitDump.Prefixes prefixes = LogitDump.readPrefixes(item.directory());
      assertThat(ArchitectureParityResults.prompts(item.directory()))
          .as("%s commits one prompt per oracle sequence", item.architecture())
          .hasSize(prefixes.sequenceCount());
    }
  }

  @Test
  void theCommittedPassingArchitecturesAreExactlyTheReplayableOnes() throws IOException {
    List<ArchitectureParityResults.Case> cases =
        ArchitectureParityResults.discover(ArchitectureParityResults.root());

    // Evidence-only subdirectories (mistral3/c2bc7dd2, mellum/mellum2-converted) are not cases:
    // discovery lists only the direct children of results/.
    assertThat(cases)
        .filteredOn(ArchitectureParityResults.Case::replayable)
        .extracting(ArchitectureParityResults.Case::architecture)
        .containsExactly(
            "deepseek2",
            "gemma",
            "gemma2",
            "gemma3n",
            "gpt-oss",
            "hunyuan-dense",
            "lfm2",
            "lfm2moe",
            "mellum",
            "mistral3",
            "muse-glimmer",
            "phi3",
            "qwen35moe",
            "qwen3moe",
            "qwen3next");
  }

  @Test
  void committedMistral3RunIsReplayableOnItsPinnedFixtureUnderTheIntegrationTag()
      throws IOException {
    ArchitectureParityResults.Case mistral3 = ArchitectureParityResults.read(MISTRAL3);

    assertThat(mistral3.skipReason()).isNull();
    assertThat(mistral3.replayable()).isTrue();
    assertThat(mistral3.fixtureId()).isEqualTo("ministral3_3b_instruct_2512_q4_k_m");
    ModelFixtureDescriptor descriptor =
        ArchitectureParityReplay.descriptor(
            ModelFixtureRegistry.fromClasspath(), mistral3.fixtureId());
    assertThat(descriptor.sizeBytes()).contains(2_147_023_008L);
    assertThat(descriptor.sha256())
        .contains("9ed150d4367e68df0ac8e1540f6ddc65b42d0ee26378329d1ecbca60f93fc5f8");
    assertThat(descriptor.downloadUri().toString())
        .contains("/resolve/eb599d408350ea2bb60452cb86be7c7b2fc28227/");
    assertThat(descriptor.sizeBytes().orElseThrow())
        .isLessThan(ArchitectureParityResults.HOSTED_RUNNER_FIXTURE_BYTES);
  }

  @Test
  void committedMistral3PromptsAndContinuationsParse() throws IOException {
    LogitDump.Prefixes prefixes = LogitDump.readPrefixes(MISTRAL3);

    assertThat(prefixes.sequenceCount()).isEqualTo(4);
    assertThat(prefixes.records()).isEqualTo(128);
    assertThat(Stream.of(0, 1, 2, 3).map(prefixes::promptLength).toList())
        .containsExactly(157, 26, 555, 560);
    for (int sequence = 0; sequence < 4; sequence++) {
      // 32 greedy tokens: every prefix from the prompt to the token before the last is scored.
      assertThat(prefixes.sequence(sequence)).hasSize(prefixes.promptLength(sequence) + 32);
    }
    assertThat(ArchitectureParityResults.prompts(MISTRAL3))
        .extracting(path -> String.valueOf(path.getFileName()))
        .containsExactly("0-completion.txt", "1-code.txt", "2-question.txt", "3-question-de.txt");
  }

  @Test
  void aFailedVerdictIsSkippedWithTheComparisonsFailures(@TempDir Path root) throws IOException {
    Path failed = copyOfMistral3(root, "failed");
    // The committed pre-fix run of the same architecture, which failed all three KL/top-1 gates.
    Files.copy(
        MISTRAL3.resolve("before").resolve("comparison.json"),
        failed.resolve("comparison.json"),
        StandardCopyOption.REPLACE_EXISTING);

    ArchitectureParityResults.Case item = ArchitectureParityResults.read(failed);

    assertThat(item.replayable()).isFalse();
    assertThat(item.skipReason())
        .startsWith("verdict FAIL: ")
        .contains("top-1 agreement 0.8359 < 0.9500");
  }

  @Test
  void unequalPromptTokenizationIsAFailedVerdict(@TempDir Path root) throws IOException {
    Path failed = copyOfMistral3(root, "tokenizer");
    Files.writeString(failed.resolve("tokenization.txt"), "tokenization equal: 3 4\n");

    assertThat(ArchitectureParityResults.read(failed).skipReason())
        .isEqualTo("verdict FAIL: prompt tokenization equal on 3/4 prompts");
  }

  @Test
  void aPassWithoutAFixtureKeyIsSkippedWithTheReason(@TempDir Path root) throws IOException {
    Path unpinned = copyOfMistral3(root, "unpinned");
    Files.delete(unpinned.resolve(ArchitectureParityResults.FIXTURE_FILE));

    ArchitectureParityResults.Case item = ArchitectureParityResults.read(unpinned);

    assertThat(item.replayable()).isFalse();
    assertThat(item.skipReason()).contains("names no pinned fixture");
  }

  @Test
  void anIncompleteRunIsSkippedAndDiscoveryReportsEveryDirectory(@TempDir Path root)
      throws IOException {
    copyOfMistral3(root, "b-complete");
    Files.createDirectories(root.resolve("a-incomplete"));

    assertThat(ArchitectureParityResults.discover(root))
        .extracting(
            ArchitectureParityResults.Case::architecture,
            ArchitectureParityResults.Case::skipReason)
        .containsExactly(
            tuple("a-incomplete", "no tokenization.txt: the run did not complete"),
            tuple("b-complete", null));
  }

  private static Path copyOfMistral3(Path root, String name) throws IOException {
    Path target = Files.createDirectories(root.resolve(name));
    for (String file :
        List.of(
            "sequences.txt",
            "records.txt",
            "oracle.json",
            "tokenization.txt",
            "comparison.json",
            ArchitectureParityResults.FIXTURE_FILE)) {
      Files.copy(MISTRAL3.resolve(file), target.resolve(file));
    }
    return target;
  }
}
