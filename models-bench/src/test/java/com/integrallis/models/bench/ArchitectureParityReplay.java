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

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureDescriptor;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureInstaller;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRegistry;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.DynamicTest;

/**
 * The replay the architecture-parity protocol's "What passes produces" asks for, shared by the two
 * tagged test classes. For one passing {@code results/<architecture>/} directory it resolves the
 * pinned published weights, asserts that every committed prompt tokenizes to llama.cpp's committed
 * ids on the path {@code logit-dump} uses, and teacher-forces Models along llama.cpp's committed
 * greedy continuation through the same {@link LogitParityCli#teacherForce} {@code logit-dump}
 * scores with, asserting top-1 agreement at or above {@link #MIN_TOP1}.
 */
final class ArchitectureParityReplay {

  /** The protocol's top-1 gate, frozen in {@code experiments/architecture-parity/README.md}. */
  static final double MIN_TOP1 = 0.95;

  private ArchitectureParityReplay() {}

  /** What one replay measured. */
  record Outcome(
      int prompts,
      int promptsEqual,
      List<String> tokenizationDifferences,
      int records,
      int agreements,
      int[] sequenceRecords,
      int[] sequenceAgreements) {

    double agreement() {
      return records == 0 ? 0 : (double) agreements / records;
    }

    String describe(String architecture) {
      StringBuilder text =
          new StringBuilder(
              String.format(
                  Locale.ROOT,
                  "%s: prompt tokenization equal on %d/%d prompts; teacher-forced top-1 agreement"
                      + " %d/%d = %.6f (gate >= %.2f)",
                  architecture,
                  promptsEqual,
                  prompts,
                  agreements,
                  records,
                  agreement(),
                  MIN_TOP1));
      for (int sequence = 0; sequence < sequenceRecords.length; sequence++) {
        text.append(
            String.format(
                Locale.ROOT,
                "%n  sequence %d: %d/%d agree",
                sequence,
                sequenceAgreements[sequence],
                sequenceRecords[sequence]));
      }
      tokenizationDifferences.forEach(difference -> text.append("\n  ").append(difference));
      return text.toString();
    }
  }

  /**
   * One dynamic test per results directory. Directories that do not record a pass, and those whose
   * fixture belongs to the other tag, are aborted with the reason, so they show as skipped.
   *
   * @param largeFixtures {@code true} for the {@code model-fixture} class (fixtures at or above
   *     {@link ArchitectureParityResults#HOSTED_RUNNER_FIXTURE_BYTES}), {@code false} for the
   *     integration class
   */
  static Stream<DynamicTest> tests(boolean largeFixtures) throws IOException {
    ModelFixtureRegistry registry = ModelFixtureRegistry.fromClasspath();
    List<ArchitectureParityResults.Case> cases =
        ArchitectureParityResults.discover(ArchitectureParityResults.root());
    return cases.stream()
        .map(
            item ->
                DynamicTest.dynamicTest(
                    item.architecture(), () -> replayOrSkip(item, registry, largeFixtures)));
  }

  private static void replayOrSkip(
      ArchitectureParityResults.Case item, ModelFixtureRegistry registry, boolean largeFixtures)
      throws IOException {
    if (!item.replayable()) {
      skip(item.architecture() + " skipped: " + item.skipReason());
    }
    ModelFixtureDescriptor descriptor = descriptor(registry, item.fixtureId());
    long size = descriptor.sizeBytes().orElseThrow();
    boolean large = size >= ArchitectureParityResults.HOSTED_RUNNER_FIXTURE_BYTES;
    if (large != largeFixtures) {
      skip(
          String.format(
              Locale.ROOT,
              "%s runs under the %s tag: fixture %s is %d bytes",
              item.architecture(),
              large ? "model-fixture" : "integration",
              descriptor.id(),
              size));
    }
    Path artifact = ModelFixtureInstaller.install(descriptor);
    Outcome outcome = replay(item.directory(), artifact);
    System.out.println(outcome.describe(item.architecture()));
    assertThat(outcome.tokenizationDifferences())
        .as("%s: prompts must tokenize to llama.cpp's committed ids", item.architecture())
        .isEmpty();
    assertThat(outcome.agreement())
        .as(
            "%s: teacher-forced top-1 agreement with llama.cpp's greedy continuation",
            item.architecture())
        .isGreaterThanOrEqualTo(MIN_TOP1);
  }

  /** The descriptor a results directory names; an unknown key fails, it is not a skip. */
  static ModelFixtureDescriptor descriptor(ModelFixtureRegistry registry, String fixtureId) {
    return registry.descriptors().stream()
        .filter(candidate -> candidate.id().equals(fixtureId))
        .findFirst()
        .orElseThrow(
            () ->
                new AssertionError(
                    "fixture "
                        + fixtureId
                        + " is not a key of backend-java/src/test/resources/"
                        + "model-fixtures.properties"));
  }

  /** Replays the committed run in {@code directory} on the model at {@code artifact}. */
  static Outcome replay(Path directory, Path artifact) throws IOException {
    LogitDump.Prefixes prefixes = LogitDump.readPrefixes(directory);
    List<Path> prompts = ArchitectureParityResults.prompts(directory);
    if (prompts.size() != prefixes.sequenceCount()) {
      throw new IllegalStateException(
          directory
              + " holds "
              + prompts.size()
              + " prompts; sequences.txt holds "
              + prefixes.sequenceCount()
              + " sequences");
    }
    JsonNode oracle = new ObjectMapper().readTree(directory.resolve("oracle.json").toFile());
    int vocabulary = oracle.path("vocabularySize").asInt(0);
    int longest = 0;
    for (int sequence = 0; sequence < prefixes.sequenceCount(); sequence++) {
      longest = Math.max(longest, prefixes.sequence(sequence).length);
    }
    // The context the committed run used (logit-dump --context, recorded by the oracle as its
    // own), so the replay loads the model exactly as the run did.
    int context = Math.max(longest, oracle.path("context").asInt(longest));
    String previous = System.getProperty("models.purejava.maxContextLength");
    System.setProperty("models.purejava.maxContextLength", Integer.toString(context));
    try (PureJavaBackend backend = PureJavaBackend.load(artifact)) {
      List<String> differences = new ArrayList<>();
      for (int sequence = 0; sequence < prompts.size(); sequence++) {
        String text = Files.readString(prompts.get(sequence), StandardCharsets.UTF_8);
        int[] ours = LogitParityCli.promptTokens(backend.tokenizer(), text);
        int[] theirs = Arrays.copyOf(prefixes.sequence(sequence), prefixes.promptLength(sequence));
        int first = Arrays.mismatch(ours, theirs);
        if (first >= 0) {
          differences.add(
              String.format(
                  Locale.ROOT,
                  "%s: %d tokens vs llama.cpp's %d, first difference at %d: ours %s, llama.cpp %s",
                  prompts.get(sequence).getFileName(),
                  ours.length,
                  theirs.length,
                  first,
                  around(ours, first),
                  around(theirs, first)));
        }
      }
      int[] sequenceRecords = new int[prefixes.sequenceCount()];
      int[] sequenceAgreements = new int[prefixes.sequenceCount()];
      LogitParityCli.teacherForce(
          backend,
          prefixes,
          (sequence, prefix, logits) -> {
            if (vocabulary > 0 && logits.length != vocabulary) {
              throw new IllegalStateException(
                  "Models produced "
                      + logits.length
                      + " logits; the oracle's vocabulary is "
                      + vocabulary);
            }
            sequenceRecords[sequence]++;
            if (LogitComparison.argmax(logits) == prefixes.sequence(sequence)[prefix]) {
              sequenceAgreements[sequence]++;
            }
          });
      return new Outcome(
          prompts.size(),
          prompts.size() - differences.size(),
          List.copyOf(differences),
          Arrays.stream(sequenceRecords).sum(),
          Arrays.stream(sequenceAgreements).sum(),
          sequenceRecords,
          sequenceAgreements);
    } finally {
      if (previous == null) {
        System.clearProperty("models.purejava.maxContextLength");
      } else {
        System.setProperty("models.purejava.maxContextLength", previous);
      }
    }
  }

  private static void skip(String reason) {
    System.out.println(reason);
    Assumptions.abort(reason);
  }

  private static String around(int[] tokens, int index) {
    int from = Math.max(0, index - 4);
    int to = Math.min(tokens.length, index + 5);
    return Arrays.toString(Arrays.copyOfRange(tokens, from, to));
  }
}
