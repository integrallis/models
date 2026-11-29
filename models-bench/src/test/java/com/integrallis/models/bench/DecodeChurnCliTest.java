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

import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.test.NanoGgufModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;

/**
 * The decode-churn instrument (#478 step 1) on the nano llama GGUF through the real continuous
 * batching scheduler. These tests check the instrument's structure, never a timing: how many gaps
 * it records, that the arrival really prefilled while the decoders were decoding, and that the
 * chunk setting shows up in how many decode steps the decoders took during that prefill.
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class DecodeChurnCliTest {

  /** Hard cap on decoder tokens; with cancellation after the arrivals it is never reached. */
  private static final int DECODE_CAP = 50;

  private static final int GATE_TOKENS = 4;
  private static final int TAIL_TOKENS = 4;
  private static final int ARRIVAL_TOKENS = 48;

  private Path model;
  private DecodeChurnCli.Result result;

  @BeforeAll
  void run() throws Exception {
    Path fixtures = Files.createTempDirectory("decode-churn-");
    model = NanoGgufModel.writeHalfPrecisionProjections(fixtures.resolve("nano.gguf"));
    result =
        DecodeChurnCli.profile(
            () -> PureJavaBackend.load(model),
            configuration(List.of(4, 64), List.of(ARRIVAL_TOKENS), 0));
  }

  @Test
  void recordsEveryDecoderGapAndClassifiesEachOnce() {
    assertThat(result.synthetic()).isTrue();
    assertThat(result.settings()).hasSize(2);
    for (DecodeChurnCli.SettingResult setting : result.settings()) {
      assertThat(setting.decoders()).hasSize(2);
      int recordedGaps = 0;
      int gatedGaps = 0;
      for (DecodeChurnCli.DecoderMeasurement decoder : setting.decoders()) {
        assertThat(decoder.error()).isNull();
        // decoders stop by cancellation after the arrivals, never at the cap
        assertThat(decoder.stopReason()).isEqualTo("CANCELLED");
        assertThat(decoder.completionTokens()).isLessThan(DECODE_CAP);
        assertThat(decoder.gaps()).isEqualTo(decoder.completionTokens() - 1);
        assertThat(decoder.tokenTimesMicros()).hasSize(decoder.completionTokens()).isSorted();
        // At most one gap per decoder spans the hold. The holding decoder always has one; a decoder
        // that had not yet emitted a token when the hold began (admitted later on a slow host) has
        // none, because no gap of its own straddles the hold.
        assertThat(decoder.gatedGaps()).isBetween(0, 1);
        gatedGaps += decoder.gatedGaps();
        recordedGaps += decoder.gaps() - decoder.gatedGaps();
      }
      assertThat(gatedGaps).isPositive();
      assertThat(setting.allGaps().count()).isEqualTo(recordedGaps);
      assertThat(setting.contendedGaps().count() + setting.uncontendedGaps().count())
          .isEqualTo(setting.allGaps().count());
      assertThat(setting.allGaps().p50Millis()).isLessThanOrEqualTo(setting.allGaps().p99Millis());
      assertThat(setting.decodersOutlivedArrivals()).isTrue();
      assertThat(setting.scheduler().completedRequests()).isEqualTo(3);
      assertThat(setting.scheduler().largestBatch()).isGreaterThanOrEqualTo(2);
    }
    // with chunked prefill the arrival spans several decode steps, so some gaps are contended
    assertThat(result.settings().getFirst().contendedGaps().count()).isPositive();
  }

  @Test
  void theArrivalPrefillsWhileTheDecodersDecode() {
    for (DecodeChurnCli.SettingResult setting : result.settings()) {
      DecodeChurnCli.ArrivalMeasurement arrival = setting.arrivals().getFirst();
      assertThat(arrival.error()).isNull();
      assertThat(arrival.promptTokens()).isBetween(ARRIVAL_TOKENS - 2, ARRIVAL_TOKENS);
      assertThat(arrival.tokensReused()).isZero();
      assertThat(arrival.completionTokens()).isEqualTo(2);
      assertThat(arrival.ttftMillis()).isNotNull().isPositive();
      // submitted while the scheduler was held at a decoder's gate token
      assertThat(setting.decoders())
          .anySatisfy(
              decoder ->
                  assertThat(decoder.tokenTimesMicros().get(GATE_TOKENS - 1))
                      .isLessThanOrEqualTo(arrival.submittedMicros()));
      // and every decoder kept decoding past its first token
      for (DecodeChurnCli.DecoderMeasurement decoder : setting.decoders()) {
        assertThat(arrival.firstTokenMicros()).isLessThan(decoder.tokenTimesMicros().getLast());
      }
    }
    assertThat(result.settings().getFirst().arrivals().getFirst().concurrentWithDecode()).isTrue();
  }

  @Test
  void theChunkSettingIsAppliedAndVisibleInDecodeStepsDuringPrefill() {
    DecodeChurnCli.SettingResult small = result.settings().get(0);
    DecodeChurnCli.SettingResult whole = result.settings().get(1);
    assertThat(small.chunkTokens()).isEqualTo(4);
    assertThat(whole.chunkTokens()).isEqualTo(64);

    DecodeChurnCli.ArrivalMeasurement chunked = small.arrivals().getFirst();
    int chunks = (chunked.promptTokens() + 3) / 4;
    assertThat(chunked.expectedPrefillChunks()).isEqualTo(chunks);
    // Each scheduler step runs one prefill chunk and then one decode step, on one thread. The
    // arrival is queued while the scheduler is held, so it is admitted at the next step; its first
    // token comes in the step of its last chunk, before that step's decode. A decoder therefore
    // emits chunks - 1 tokens in the window, plus one if its gate-step token came after the hold.
    assertThat(chunked.decoderTokensDuringPrefill())
        .hasSize(2)
        .allSatisfy(count -> assertThat(count).isBetween(chunks - 1, chunks));

    DecodeChurnCli.ArrivalMeasurement unchunked = whole.arrivals().getFirst();
    assertThat(unchunked.expectedPrefillChunks()).isEqualTo(1);
    assertThat(unchunked.decoderTokensDuringPrefill())
        .allSatisfy(count -> assertThat(count).isBetween(0, 1));
  }

  @Test
  void writesRawTokenTimesIntoTheReport() throws IOException {
    Path report = Files.createTempDirectory("decode-churn-report-").resolve("churn.json");
    DecodeChurnCli.write(report, result);

    com.fasterxml.jackson.databind.JsonNode json =
        new com.fasterxml.jackson.databind.ObjectMapper().readTree(report.toFile());
    assertThat(json.get("kind").asText()).isEqualTo("decode-churn");
    assertThat(json.get("synthetic").asBoolean()).isTrue();
    assertThat(json.get("sourceRevision").has("gitCommit")).isTrue();
    assertThat(json.get("settings").get(0).get("decoders").get(0).get("tokenTimesMicros"))
        .hasSize(result.settings().get(0).decoders().get(0).completionTokens());
  }

  @Test
  void refusesAWorkloadTheContextCannotHold() {
    DecodeChurnCli.Configuration tooLong =
        new DecodeChurnCli.Configuration(
            new PureJavaModelSource(model.toString(), model),
            0,
            false,
            1,
            1,
            4,
            8,
            2,
            List.of(80),
            2,
            2,
            0,
            List.of(16),
            0,
            false,
            Duration.ZERO,
            true,
            0,
            3,
            SessionReplayCliTest.NANO,
            model.resolveSibling("unused.json"));
    assertThatThrownBy(() -> DecodeChurnCli.profile(() -> PureJavaBackend.load(model), tooLong))
        .hasMessageContaining("raise --context");
  }

  @Test
  void parsesSweepsFromTheCommandLine() throws IOException {
    DecodeChurnCli.Configuration parsed =
        DecodeChurnCli.parse(
            new String[] {
              "--model", model.toString(),
              "--arrival-lengths", "2048, 8192,32768",
              "--chunk-tokens", "128,2048",
              "--decoder-eos", "allow"
            });
    assertThat(parsed.arrivalLengths()).containsExactly(2048, 8192, 32768);
    assertThat(parsed.chunkTokens()).containsExactly(128, 2048);
    assertThat(parsed.suppressDecoderEndOfGeneration()).isFalse();
    assertThat(parsed.vocabulary()).isEqualTo(SyntheticWorkload.DEFAULT_VOCABULARY);
  }

  private DecodeChurnCli.Configuration configuration(
      List<Integer> chunks, List<Integer> arrivals, int intervalMillis) {
    return new DecodeChurnCli.Configuration(
        new PureJavaModelSource(model.toString(), model),
        0,
        false,
        1,
        2,
        4,
        DECODE_CAP,
        TAIL_TOKENS,
        arrivals,
        2,
        GATE_TOKENS,
        intervalMillis,
        chunks,
        0,
        false,
        Duration.ZERO,
        true,
        0,
        11,
        SessionReplayCliTest.NANO,
        model.resolveSibling("decode-churn.json"));
  }
}
