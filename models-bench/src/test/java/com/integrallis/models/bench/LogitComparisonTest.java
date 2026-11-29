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

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class LogitComparisonTest {

  private static final double LN2 = Math.log(2);

  @TempDir Path directory;

  @Test
  void logSoftmaxIsShiftInvariantAndStableForLargeLogits() {
    double[] small = LogitComparison.logSoftmax(new float[] {0f, 0f});
    double[] large = LogitComparison.logSoftmax(new float[] {1000f, 1000f});

    assertThat(small[0]).isCloseTo(-LN2, within(1e-15));
    assertThat(large).containsExactly(small);
  }

  @Test
  void klOfAHandComputedPairIsHalfLnFourThirds() {
    // p = (1/2, 1/2); q = (3/4, 1/4) from logits (ln 3, 0).
    // KL(p || q) = 1/2 ln(2/3) + 1/2 ln 2 = 1/2 ln(4/3).
    double kl =
        LogitComparison.kl(
            LogitComparison.logSoftmax(new float[] {0f, 0f}),
            LogitComparison.logSoftmax(new float[] {(float) Math.log(3), 0f}));

    assertThat(kl).isCloseTo(0.5 * Math.log(4.0 / 3.0), within(1e-7));
  }

  @Test
  void klOfAPermutedTopPairIsTheProbabilityDifference() {
    // p from (2, 1, 0), q from (1, 2, 0): KL = p0 (2 - 1) + p1 (1 - 2) = (e^2 - e) / (e^2 + e + 1).
    double expected = (Math.exp(2) - Math.E) / (Math.exp(2) + Math.E + 1);

    double kl =
        LogitComparison.kl(
            LogitComparison.logSoftmax(new float[] {2f, 1f, 0f}),
            LogitComparison.logSoftmax(new float[] {1f, 2f, 0f}));

    assertThat(kl).isCloseTo(expected, within(1e-12));
  }

  @Test
  void argmaxTakesTheFirstOfTiedMaxima() {
    assertThat(LogitComparison.argmax(new float[] {1f, 3f, 3f, 2f})).isEqualTo(1);
  }

  @Test
  void percentileInterpolatesLinearlyBetweenOrderStatistics() {
    double[] values = {4, 1, 3, 2};

    assertThat(LogitComparison.percentile(values, 50)).isEqualTo(2.5);
    assertThat(LogitComparison.percentile(values, 99)).isCloseTo(3.97, within(1e-12));
    assertThat(LogitComparison.percentile(values, 100)).isEqualTo(4);
    assertThat(LogitComparison.percentile(new double[] {7}, 99)).isEqualTo(7);
  }

  @Test
  void comparesDumpsRecordByRecordAndSummarizes() throws IOException {
    // Two sequences. Sequence 0 = [5, 1, 0]: records after 1 and 2 tokens. Sequence 1 = [6, 1]:
    // one record after 1 token. Vocabulary of two.
    List<int[]> sequences = List.of(new int[] {5, 1, 0}, new int[] {6, 1});
    Path reference = directory.resolve("reference");
    Path candidate = directory.resolve("candidate");
    try (LogitDump.Writer writer = LogitDump.create(reference, sequences)) {
      writer.append(0, 1, new float[] {0f, 0f});
      writer.append(0, 2, new float[] {3f, 0f});
      writer.append(1, 1, new float[] {0f, 2f});
    }
    // The candidate holds the same prefixes in another order.
    try (LogitDump.Writer writer = LogitDump.create(candidate, sequences)) {
      writer.append(1, 1, new float[] {2f, 0f}); // flips the argmax
      writer.append(0, 2, new float[] {3f, 0f}); // identical
      writer.append(0, 1, new float[] {(float) Math.log(3), 0f}); // shifted, same argmax
    }

    LogitComparison.Report report;
    try (LogitDump expected = LogitDump.open(reference);
        LogitDump actual = LogitDump.open(candidate)) {
      report = LogitComparison.compare(expected, actual, LogitComparison.Bounds.none());
    }

    double klShifted = 0.5 * Math.log(4.0 / 3.0);
    double pFlip = Math.exp(2) / (Math.exp(2) + 1);
    // Reference (0, 2) and candidate (2, 0): KL = p1 * 2 + p0 * (-2) = 2 (p1 - p0).
    double klFlip = 2 * (pFlip - (1 - pFlip));
    LogitComparison.Summary summary = report.summary();
    assertThat(summary.records()).isEqualTo(3);
    assertThat(summary.top1Agreement()).isCloseTo(2.0 / 3.0, within(1e-15));
    assertThat(summary.klMax()).isCloseTo(klFlip, within(1e-6));
    assertThat(summary.klMean()).isCloseTo((klShifted + 0 + klFlip) / 3, within(1e-6));
    assertThat(summary.klMedian()).isCloseTo(klShifted, within(1e-6));
    // NLL change of the following token, candidate minus reference:
    // seq0@1 follows with 1: ln(1/2) - ln(1/4) = ln 2; seq0@2 identical: 0;
    // seq1@1 follows with 1: log p1 - log q1 = log(pFlip) - log(1 - pFlip) = 2.
    assertThat(summary.nllChangeMean()).isCloseTo((LN2 + 0 + 2) / 3, within(1e-6));
    assertThat(summary.sequences()).isEqualTo(2);
    assertThat(summary.exactSequences()).isEqualTo(1);
    assertThat(report.sequences().get(0).exact()).isTrue();
    assertThat(report.sequences().get(0).firstDisagreementPrefix()).isEqualTo(-1);
    assertThat(report.sequences().get(1).exact()).isFalse();
    assertThat(report.sequences().get(1).firstDisagreementPrefix()).isEqualTo(1);
    assertThat(report.rows()).hasSize(3);
    assertThat(report.rows()).allSatisfy(row -> assertThat(row.kl()).isNotNegative());
    assertThat(report.failures()).isEmpty();
  }

  @Test
  void boundsReportEveryFailure() throws IOException {
    List<int[]> sequences = List.<int[]>of(new int[] {1, 1});
    Path reference = directory.resolve("r");
    Path candidate = directory.resolve("c");
    try (LogitDump.Writer writer = LogitDump.create(reference, sequences)) {
      writer.append(0, 1, new float[] {0f, 2f});
    }
    try (LogitDump.Writer writer = LogitDump.create(candidate, sequences)) {
      writer.append(0, 1, new float[] {2f, 0f});
    }

    LogitComparison.Report report;
    try (LogitDump expected = LogitDump.open(reference);
        LogitDump actual = LogitDump.open(candidate)) {
      report =
          LogitComparison.compare(expected, actual, new LogitComparison.Bounds(0.99, 1e-3, 1e-2));
    }

    assertThat(report.failures())
        .hasSize(3)
        .anySatisfy(failure -> assertThat(failure).startsWith("top-1 agreement"))
        .anySatisfy(failure -> assertThat(failure).startsWith("mean KL"))
        .anySatisfy(failure -> assertThat(failure).startsWith("p99 KL"));
    assertThat(report.passed()).isFalse();
  }

  @Test
  void refusesACandidateMissingAReferencePrefixOrWithAnotherVocabulary() throws IOException {
    List<int[]> sequences = List.<int[]>of(new int[] {1, 2, 3});
    Path reference = directory.resolve("ref");
    Path missing = directory.resolve("missing");
    Path wider = directory.resolve("wider");
    try (LogitDump.Writer writer = LogitDump.create(reference, sequences)) {
      writer.append(0, 1, new float[] {0f, 1f});
      writer.append(0, 2, new float[] {0f, 1f});
    }
    try (LogitDump.Writer writer = LogitDump.create(missing, sequences)) {
      writer.append(0, 1, new float[] {0f, 1f});
    }
    try (LogitDump.Writer writer = LogitDump.create(wider, sequences)) {
      writer.append(0, 1, new float[] {0f, 1f, 2f});
      writer.append(0, 2, new float[] {0f, 1f, 2f});
    }

    try (LogitDump expected = LogitDump.open(reference);
        LogitDump short1 = LogitDump.open(missing);
        LogitDump wide = LogitDump.open(wider)) {
      assertThatThrownBy(
              () -> LogitComparison.compare(expected, short1, LogitComparison.Bounds.none()))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("lacks 1");
      assertThatThrownBy(
              () -> LogitComparison.compare(expected, wide, LogitComparison.Bounds.none()))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("vocabular");
    }
  }

  @Test
  void readsADumpWrittenByAnotherEngineInTheSharedLayout() throws IOException {
    // What numpy's tofile writes for float32 rows, little endian, beside the two text files.
    Path dump = Files.createDirectories(directory.resolve("foreign"));
    Files.writeString(dump.resolve("sequences.txt"), "7 8 9\n", StandardCharsets.UTF_8);
    Files.writeString(dump.resolve("records.txt"), "0 2\n\n", StandardCharsets.UTF_8);
    ByteBuffer bytes = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN);
    bytes.putFloat(1.5f).putFloat(-2f).putFloat(0.25f);
    Files.write(dump.resolve("logits.f32"), bytes.array());

    try (LogitDump read = LogitDump.open(dump)) {
      assertThat(read.records()).isEqualTo(1);
      assertThat(read.vocabularySize()).isEqualTo(3);
      assertThat(read.prefixKey(0)).containsExactly(7, 8);
      assertThat(read.nextToken(0)).isEqualTo(9);
      assertThat(read.row(0)).containsExactly(1.5f, -2f, 0.25f);
    }
  }

  @Test
  void refusesARecordThatIsNotAProperPrefix() throws IOException {
    Path dump = Files.createDirectories(directory.resolve("bad"));
    Files.writeString(dump.resolve("sequences.txt"), "7 8\n", StandardCharsets.UTF_8);
    Files.writeString(dump.resolve("records.txt"), "0 2\n", StandardCharsets.UTF_8);
    Files.write(dump.resolve("logits.f32"), new byte[8]);

    assertThatThrownBy(() -> LogitDump.open(dump))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("no proper prefix");
  }
}
