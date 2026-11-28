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

import com.integrallis.models.api.Tokenizer;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.runtime.chat.ChatTemplate;
import com.integrallis.models.test.NanoGgufModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.api.io.TempDir;

/**
 * The session-replay instrument (#475) on the nano llama GGUF through the real pure-Java backend:
 * the replay arm reuses exactly the common token prefix the runtime can keep, the cold arm reuses
 * nothing, and greedy outputs are identical between them.
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class SessionReplayCliTest {

  /** Nano vocabulary pieces that encode one token each when concatenated with no separator. */
  static final SyntheticWorkload.Vocabulary NANO =
      new SyntheticWorkload.Vocabulary(
          "nano-pieces", IntStream.range(10, 32).mapToObj(index -> "t" + index).toList(), "", "");

  @TempDir Path directory;

  private Path model;
  private Path sessionFile;
  private SessionRecording session;

  @BeforeAll
  void writeFixtures() throws IOException {
    Path fixtures = Files.createTempDirectory("session-replay-");
    model = NanoGgufModel.writeHalfPrecisionProjections(fixtures.resolve("nano.gguf"));
    try (PureJavaBackend backend = PureJavaBackend.load(model)) {
      session =
          SyntheticWorkload.growingConversation(
              backend.tokenizer(),
              ChatTemplate.RAW,
              new SyntheticWorkload.ConversationParameters(12, 44, 4, 4, 4, 7),
              NANO,
              model.toString(),
              "unused");
    }
    sessionFile = fixtures.resolve("session.json");
    session.write(sessionFile);
  }

  @Test
  void syntheticConversationGrowsAndIsLabelledSynthetic() throws IOException {
    assertThat(session.synthetic()).isTrue();
    assertThat(session.provenance().generator())
        .containsEntry("name", SyntheticWorkload.GROWING_CONVERSATION)
        .containsEntry("vocabulary", "nano-pieces");
    assertThat(session.provenance().notes()).startsWith("SYNTHETIC");
    List<Integer> lengths =
        session.turns().stream().map(SessionRecording.Turn::recordedPromptTokens).toList();
    assertThat(lengths).hasSize(4).isSorted().doesNotHaveDuplicates();
    assertThat(lengths.getFirst()).isLessThanOrEqualTo(12);
    assertThat(lengths.getLast()).isBetween(30, 44);
    SessionRecording reread = SessionRecording.read(sessionFile);
    assertThat(reread.turns()).isEqualTo(session.turns());
    assertThat(reread.provenance().kind()).isEqualTo("synthetic");
    assertThat(reread.provenance().generator()).containsEntry("vocabulary", "nano-pieces");
  }

  @Test
  void replayReusesTheCommonPrefixAndMatchesColdOutputs() throws Exception {
    SessionReplayCli.Result result =
        replay(configuration(SessionReplayCli.Reuse.SESSION, 1, false));

    List<int[]> tokens = tokenized();
    List<SessionReplayCli.TurnMeasurement> replay = arm(result, "replay");
    List<SessionReplayCli.TurnMeasurement> cold = arm(result, "cold");
    assertThat(replay).hasSize(4);
    assertThat(cold).hasSize(4);
    for (int turn = 0; turn < 4; turn++) {
      int[] current = tokens.get(turn);
      int expected =
          turn == 0 ? 0 : Math.min(commonPrefix(tokens.get(turn - 1), current), current.length - 1);
      SessionReplayCli.TurnMeasurement played = replay.get(turn);
      assertThat(played.successful()).as("turn %d: %s", turn, played.error()).isTrue();
      assertThat(played.promptTokens()).isEqualTo(current.length);
      assertThat(played.recordedPromptTokens()).isEqualTo(current.length);
      assertThat(played.tokensReused()).as("turn %d reused", turn).isEqualTo(expected);
      assertThat(played.tokensPrefilled()).isEqualTo(current.length - expected);
      assertThat(cold.get(turn).tokensReused()).isZero();
      assertThat(cold.get(turn).tokensPrefilled()).isEqualTo(current.length);
      assertThat(played.outputSha256()).isEqualTo(cold.get(turn).outputSha256());
    }
    // every prompt extends the one before it, so the replay reuses all of the previous prompt
    assertThat(replay.get(3).tokensReused()).isEqualTo(tokens.get(2).length);
    assertThat(result.outputsIdenticalToCold()).isTrue();
    assertThat(result.comparison())
        .hasSize(4)
        .allMatch(SessionReplayCli.TurnComparison::outputsIdentical);
    assertThat(result.synthetic()).isTrue();
    assertThat(result.sessions().getFirst().kind()).isEqualTo("synthetic");

    SessionReplayCli.SessionTotals replayTotal = total(result, "replay");
    SessionReplayCli.SessionTotals coldTotal = total(result, "cold");
    long promptTotal = tokens.stream().mapToLong(prompt -> prompt.length).sum();
    assertThat(replayTotal.promptTokens()).isEqualTo(promptTotal);
    assertThat(coldTotal.tokensPrefilled()).isEqualTo(promptTotal);
    assertThat(replayTotal.tokensReused() + replayTotal.tokensPrefilled()).isEqualTo(promptTotal);
    assertThat(replayTotal.tokensReused()).isPositive();
  }

  @Test
  void writesAReportThatCarriesTheSyntheticLabelAndSourceRevision() throws Exception {
    SessionReplayCli.Result result =
        replay(configuration(SessionReplayCli.Reuse.SESSION, 1, false));
    Path report = directory.resolve("replay-report.json");
    SessionReplayCli.write(report, result);

    com.fasterxml.jackson.databind.JsonNode json =
        new com.fasterxml.jackson.databind.ObjectMapper().readTree(report.toFile());
    assertThat(json.get("kind").asText()).isEqualTo("session-replay");
    assertThat(json.get("synthetic").asBoolean()).isTrue();
    assertThat(json.has("sourceRevision")).isTrue();
    assertThat(json.get("sourceRevision").has("dirty")).isTrue();
    assertThat(json.get("turns")).hasSize(8);
    assertThat(json.get("sessions").get(0).get("generator").get("name").asText())
        .isEqualTo(SyntheticWorkload.GROWING_CONVERSATION);
  }

  @Test
  void alternateOrderPutsEachArmFirstOnAlternateTurns() throws Exception {
    SessionReplayCli.Result result =
        replay(configuration(SessionReplayCli.Reuse.SESSION, 1, false));

    List<String> armOrder =
        result.turns().stream().map(SessionReplayCli.TurnMeasurement::arm).toList();
    assertThat(armOrder)
        .containsExactly("replay", "cold", "cold", "replay", "replay", "cold", "cold", "replay");
  }

  @Test
  void prefixCacheReplayReusesThePublishedPrefix() throws Exception {
    SessionReplayCli.Result result =
        replay(configuration(SessionReplayCli.Reuse.PREFIX_CACHE, 1, false));

    List<int[]> tokens = tokenized();
    List<SessionReplayCli.TurnMeasurement> replay = arm(result, "replay");
    for (int turn = 0; turn < 4; turn++) {
      int[] current = tokens.get(turn);
      int expected = 0;
      if (turn > 0) {
        // the cache publishes each prompt less its last token, the generation cue
        int[] previous = tokens.get(turn - 1);
        int[] published = java.util.Arrays.copyOf(previous, previous.length - 1);
        expected = Math.min(commonPrefix(published, current), current.length - 1);
      }
      assertThat(replay.get(turn).tokensReused()).as("turn %d reused", turn).isEqualTo(expected);
    }
    assertThat(result.outputsIdenticalToCold()).isTrue();
    assertThat(result.prefixCache()).isNotNull();
    assertThat(result.prefixCache().lookups()).isEqualTo(4);
  }

  @Test
  void concurrentReplayThroughTheSchedulerReusesAndMatchesCold() throws Exception {
    SessionReplayCli.Result result = replay(configuration(SessionReplayCli.Reuse.SESSION, 2, true));

    List<int[]> tokens = tokenized();
    for (int conversation = 0; conversation < 2; conversation++) {
      int index = conversation;
      List<SessionReplayCli.TurnMeasurement> replay =
          arm(result, "replay").stream().filter(turn -> turn.session() == index).toList();
      assertThat(replay).hasSize(4);
      for (int turn = 1; turn < 4; turn++) {
        int[] current = tokens.get(turn);
        assertThat(replay.get(turn).tokensReused())
            .isEqualTo(Math.min(commonPrefix(tokens.get(turn - 1), current), current.length - 1));
      }
    }
    assertThat(arm(result, "cold")).hasSize(8).allMatch(turn -> turn.tokensReused() == 0);
    assertThat(result.outputsIdenticalToCold()).isTrue();
    assertThat(result.scheduler()).isNotNull();
    assertThat(result.scheduler().completedRequests()).isEqualTo(16);
    // the two conversations really shared physical decode steps
    assertThat(result.scheduler().largestBatch()).isEqualTo(2);
    assertThat(result.configuration().maximumPrefillChunkTokens()).isEqualTo(8);
  }

  @Test
  void recordedSessionsMustNameTheirClientAndSyntheticOnesTheirGenerator() {
    assertThatThrownBy(
            () ->
                new SessionRecording.Provenance(
                    "recorded", null, "1.0", "task", "model", null, null, null, "shim", null, null))
        .hasMessageContaining("client");
    assertThatThrownBy(
            () ->
                new SessionRecording.Provenance(
                    "synthetic", null, null, null, null, null, null, null, null, null, null))
        .hasMessageContaining("generator");
    assertThatThrownBy(
            () ->
                new SessionRecording.Provenance(
                    "estimated", null, null, null, null, null, null, null, null, null, null))
        .hasMessageContaining("recorded or synthetic");
  }

  @Test
  void unknownFieldsInASessionFileAreRefused() throws IOException {
    Path file = directory.resolve("typo.json");
    Files.writeString(
        file,
        """
        {"format":"models-bench-session/v1",
         "provenance":{"kind":"synthetic","generator":{"name":"x"}},
         "turns":[{"prompt":[{"kind":"text","text":"t10"}],"maxToken":4}]}
        """);
    assertThatThrownBy(() -> SessionRecording.read(file)).hasMessageContaining("maxToken");
  }

  @Test
  void parsesCommandLineIntoConfiguration() throws IOException {
    SessionReplayCli.Configuration parsed =
        SessionReplayCli.parse(
            new String[] {
              "--model", model.toString(),
              "--session", sessionFile + "," + sessionFile,
              "--concurrency", "2",
              "--chunk-tokens", "512",
              "--arms", "cold",
              "--order", "cold-first"
            });
    assertThat(parsed.sessions()).hasSize(2);
    assertThat(parsed.continuousBatching()).isTrue();
    assertThat(parsed.chunkTokens()).isEqualTo(512);
    assertThat(parsed.arms()).containsExactly(SessionReplayCli.Arm.COLD);
    assertThatThrownBy(
            () ->
                SessionReplayCli.parse(
                    new String[] {
                      "--model",
                      model.toString(),
                      "--session",
                      sessionFile.toString(),
                      "--reuse",
                      "prefix-cache",
                      "--repetitions",
                      "2"
                    }))
        .hasMessageContaining("one repetition per process");
  }

  private SessionReplayCli.Configuration configuration(
      SessionReplayCli.Reuse reuse, int concurrency, boolean batching) {
    return new SessionReplayCli.Configuration(
        new PureJavaModelSource(model.toString(), model),
        List.of(sessionFile),
        0,
        false,
        1,
        List.of(SessionReplayCli.Arm.REPLAY, SessionReplayCli.Arm.COLD),
        reuse,
        1L << 30,
        concurrency,
        batching,
        8,
        false,
        Duration.ZERO,
        1,
        SessionReplayCli.Order.ALTERNATE,
        1,
        0,
        directory.resolve("report.json"));
  }

  private SessionReplayCli.Result replay(SessionReplayCli.Configuration configuration)
      throws Exception {
    return SessionReplayCli.profile(
        PureJavaBackend.load(model),
        configuration,
        SessionReplayCli.load(configuration.sessions()));
  }

  private List<int[]> tokenized() {
    try (PureJavaBackend backend = PureJavaBackend.load(model)) {
      Tokenizer tokenizer = backend.tokenizer();
      List<int[]> tokens = new ArrayList<>();
      for (SessionRecording.Turn turn : session.turns()) {
        tokens.add(tokenizer.encode(turn.modelPrompt()));
      }
      return tokens;
    }
  }

  private static List<SessionReplayCli.TurnMeasurement> arm(
      SessionReplayCli.Result result, String arm) {
    return result.turns().stream().filter(turn -> turn.arm().equals(arm)).toList();
  }

  private static SessionReplayCli.SessionTotals total(SessionReplayCli.Result result, String arm) {
    return result.totals().stream()
        .filter(total -> total.arm().equals(arm))
        .findFirst()
        .orElseThrow();
  }

  static int commonPrefix(int[] left, int[] right) {
    int shared = 0;
    int limit = Math.min(left.length, right.length);
    while (shared < limit && left[shared] == right[shared]) {
      shared++;
    }
    return shared;
  }
}
