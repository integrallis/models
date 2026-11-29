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
import static org.assertj.core.api.Assertions.within;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class AbbaRuleTest {

  @Test
  void identicalRoundsPassWithZeroNoise() {
    AbbaRule.Result result = AbbaRule.compare(100, 100, 100, 100);

    assertThat(result.noise()).isZero();
    assertThat(result.regression()).isZero();
    assertThat(result.bound()).isEqualTo(AbbaRule.REGRESSION_FLOOR);
    assertThat(result.verdict()).isEqualTo(AbbaRule.Verdict.PASS);
    assertThat(result.passed()).isTrue();
  }

  @Test
  void sameBuildTwiceWithOrdinaryDriftPasses() {
    // Hand computed: b = (100 + 101.5) / 2 = 100.75, c = (101 + 100.5) / 2 = 100.75.
    // noise = max(1.5 / 100.75, 0.5 / 100.75) = 0.0148883; bound = max(0.02, 0.0297767).
    AbbaRule.Result result = AbbaRule.compare(100, 101, 100.5, 101.5);

    assertThat(result.baseline()).isEqualTo(100.75);
    assertThat(result.candidate()).isEqualTo(100.75);
    assertThat(result.regression()).isZero();
    assertThat(result.noise()).isCloseTo(1.5 / 100.75, within(1e-15));
    assertThat(result.bound()).isCloseTo(3.0 / 100.75, within(1e-15));
    assertThat(result.verdict()).isEqualTo(AbbaRule.Verdict.PASS);
  }

  @Test
  void aThreePercentSlowdownOnAQuietRunFailsAtTheTwoPercentFloor() {
    // b = (100 + 100.4) / 2 = 100.2, c = (103 + 103.2) / 2 = 103.1.
    // regression = 103.1 / 100.2 - 1 = 0.028942; noise = 0.4 / 100.2 = 0.003992 -> bound 0.02.
    AbbaRule.Result result = AbbaRule.compare(100, 103, 103.2, 100.4);

    assertThat(result.regression()).isCloseTo(103.1 / 100.2 - 1, within(1e-15));
    assertThat(result.noise()).isCloseTo(0.4 / 100.2, within(1e-15));
    assertThat(result.bound()).isEqualTo(0.02);
    assertThat(result.verdict()).isEqualTo(AbbaRule.Verdict.FAIL);
    assertThat(result.passed()).isFalse();
    assertThat(result.describe()).startsWith("FAIL").contains("noise 0.40%");
  }

  @Test
  void theBoundWidensWithMeasuredNoiseAndIsInclusive() {
    // b = 100, c = 103; noise = 1.5 / 101.5... choose candidate pair spread to give exactly 3%.
    // Candidate rounds 101.47 and 104.53: c = 103, noise = 3.06 / 103 = 0.029709 -> bound 0.059417.
    AbbaRule.Result widened = AbbaRule.compare(100, 101.47, 104.53, 100);
    assertThat(widened.bound()).isCloseTo(2 * 3.06 / 103, within(1e-12));
    assertThat(widened.verdict()).isEqualTo(AbbaRule.Verdict.PASS);

    // Just under the floor passes and just over fails, on a run with no noise at all.
    assertThat(AbbaRule.compare(100, 101.99, 101.99, 100).verdict())
        .isEqualTo(AbbaRule.Verdict.PASS);
    assertThat(AbbaRule.compare(100, 102.01, 102.01, 100).verdict())
        .isEqualTo(AbbaRule.Verdict.FAIL);
  }

  @Test
  void noiseAboveFivePercentIsInconclusiveAndFailsEvenWhenTheCandidateIsFaster() {
    // b = (100 + 106) / 2 = 103, noise = 6 / 103 = 0.058252 > 0.05; the candidate reads 2.9%
    // faster.
    AbbaRule.Result result = AbbaRule.compare(100, 100, 100, 106);

    assertThat(result.regression()).isNegative();
    assertThat(result.noise()).isCloseTo(6.0 / 103, within(1e-15));
    assertThat(result.verdict()).isEqualTo(AbbaRule.Verdict.INCONCLUSIVE);
    assertThat(result.passed()).isFalse();
    assertThat(result.describe()).startsWith("INCONCLUSIVE (rerun on a quiet host)");
  }

  @Test
  void noiseOfExactlyFivePercentIsStillConclusive() {
    // b = 100 (rounds 97.5 and 102.5), noise = 5 / 100 = 0.05 exactly.
    AbbaRule.Result result = AbbaRule.compare(97.5, 100, 100, 102.5);

    assertThat(result.noise()).isEqualTo(0.05);
    assertThat(result.verdict()).isEqualTo(AbbaRule.Verdict.PASS);
  }

  @Test
  void roundsContributeTheirMedian() {
    AbbaRule.Result result =
        AbbaRule.compareSamples(
            List.of(
                List.of(10.0, 30.0, 20.0),
                List.of(11.0, 13.0),
                List.of(12.0),
                List.of(20.0, 19.0, 21.0, 1000.0)));

    // Medians: 20, 12, 12, 20.5.
    assertThat(result.rounds()).containsExactly(20.0, 12.0, 12.0, 20.5);
  }

  @Test
  void rejectsMalformedInput() {
    assertThatThrownBy(() -> AbbaRule.compare(0, 1, 1, 1))
        .isInstanceOf(IllegalArgumentException.class);
    assertThatThrownBy(() -> AbbaRule.compare(-1, 1, 1, 1))
        .isInstanceOf(IllegalArgumentException.class);
    assertThatThrownBy(() -> AbbaRule.compare(Double.NaN, 1, 1, 1))
        .isInstanceOf(IllegalArgumentException.class);
    assertThatThrownBy(() -> AbbaRule.compare(Double.POSITIVE_INFINITY, 1, 1, 1))
        .isInstanceOf(IllegalArgumentException.class);
    assertThatThrownBy(() -> AbbaRule.compareSamples(List.of(List.of(1.0), List.of(1.0))))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("four rounds");
    assertThatThrownBy(
            () ->
                AbbaRule.compareSamples(
                    List.of(List.of(1.0), List.of(), List.of(1.0), List.of(1.0))))
        .isInstanceOf(IllegalArgumentException.class);
    assertThatThrownBy(
            () ->
                AbbaRule.compareSamples(
                    List.of(List.of(1.0, Double.NaN), List.of(1.0), List.of(1.0), List.of(1.0))))
        .isInstanceOf(IllegalArgumentException.class);
  }

  @Test
  void simulatedSameBuildPassesAndSimulatedThreePercentSlowdownIsCaught() {
    // Fifteen samples a round with 1% per-sample jitter, the same seeds for both experiments: the
    // only difference between the two runs is the injected 3% on the candidate rounds.
    AbbaRule.Result same = AbbaRule.compareSamples(simulatedRounds(1.0));
    AbbaRule.Result slowed = AbbaRule.compareSamples(simulatedRounds(1.03));

    assertThat(same.verdict()).isEqualTo(AbbaRule.Verdict.PASS);
    assertThat(same.noise()).isLessThan(0.01);
    assertThat(slowed.verdict()).isEqualTo(AbbaRule.Verdict.FAIL);
    assertThat(slowed.regression()).isGreaterThan(0.02);
    assertThat(slowed.bound()).isEqualTo(AbbaRule.REGRESSION_FLOOR);
  }

  @Test
  void commandLinePrintsOneJsonVerdict() {
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    PrintStream original = System.out;
    try (PrintStream capture = new PrintStream(bytes, true, StandardCharsets.UTF_8)) {
      System.setOut(capture);
      AbbaRule.main(new String[] {"100", "103,103", "103.2", "100.4,100.4"});
    } finally {
      System.setOut(original);
    }
    String json = bytes.toString(StandardCharsets.UTF_8).trim();

    assertThat(json)
        .startsWith("{\"verdict\":\"FAIL\",\"passed\":false,")
        .contains("\"rounds\":[100.0,103.0,103.2,100.4]")
        .contains("\"bound\":0.02");
  }

  private static List<List<Double>> simulatedRounds(double candidateFactor) {
    Random random = new Random(477);
    List<List<Double>> rounds = new ArrayList<>();
    double[] factors = {1.0, candidateFactor, candidateFactor, 1.0};
    for (double factor : factors) {
      List<Double> samples = new ArrayList<>();
      for (int sample = 0; sample < 15; sample++) {
        samples.add(50.0 * factor * (1 + 0.01 * random.nextGaussian()));
      }
      rounds.add(samples);
    }
    return rounds;
  }
}
