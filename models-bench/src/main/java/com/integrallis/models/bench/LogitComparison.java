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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;

/**
 * Compares two {@link LogitDump}s by their next-token distributions, in binary64 (#477).
 *
 * <p>Records are matched by the tokens of their prefixes, so the dumps may hold them in any order;
 * the candidate must hold every prefix of the reference. Per record: the KL divergence of the
 * candidate's softmax from the reference's, {@code KL(p || q) = sum p_i (log p_i - log q_i)} with
 * {@code p} the reference; whether the two most likely tokens agree (first index on a tie, as
 * numpy's argmax); and the change in the negative log likelihood of the token the sequence goes on
 * with, {@code log p(next) - log q(next)}, positive when the candidate finds it less likely.
 *
 * <p>Per sequence it also reports whether every record agrees on the top token. When the records of
 * a sequence are the positions of a greedy continuation (prompt end onward), agreement at all of
 * them is exactly the condition for a greedy decode to reproduce the reference's continuation, so
 * the share of exact sequences is the per-prompt output match that {@code Match} reports as a
 * SHA-256 equality, here with a size attached to every row.
 *
 * <p>After Splash's {@code dev/benchmarks/logit_compare.py} (Apache-2.0); the same summary fields
 * and the same three bounds.
 */
final class LogitComparison {

  private LogitComparison() {}

  /** Optional gate bounds; a null bound is not checked. */
  record Bounds(Double minTop1, Double maxMeanKl, Double maxP99Kl) {
    static Bounds none() {
      return new Bounds(null, null, null);
    }
  }

  /** One compared record. */
  record Row(
      int sequence,
      int prefix,
      int nextToken,
      int referenceTop1,
      int candidateTop1,
      boolean agree,
      double kl,
      double nllChange) {}

  /** The records of one reference sequence, in prefix order. */
  record SequenceSummary(
      int sequence,
      int records,
      int agreements,
      int firstDisagreementPrefix,
      boolean exact,
      double klMean,
      double klMax) {}

  /** The whole comparison. */
  record Summary(
      int records,
      int vocabularySize,
      double top1Agreement,
      double klMean,
      double klMedian,
      double klP99,
      double klMax,
      double nllChangeMean,
      int sequences,
      int exactSequences,
      double exactSequenceRate) {}

  record Report(
      Summary summary,
      Bounds bounds,
      List<String> failures,
      List<SequenceSummary> sequences,
      List<Row> rows) {
    Report {
      failures = List.copyOf(failures);
      sequences = List.copyOf(sequences);
      rows = List.copyOf(rows);
    }

    boolean passed() {
      return failures.isEmpty();
    }

    String describe() {
      return String.format(
          Locale.ROOT,
          "%d prefixes over %d sequences: top-1 agreement %.4f, exact sequences %d/%d, KL mean %.3e"
              + " median %.3e p99 %.3e max %.3e, next-token NLL change %+.2e",
          summary.records(),
          summary.sequences(),
          summary.top1Agreement(),
          summary.exactSequences(),
          summary.sequences(),
          summary.klMean(),
          summary.klMedian(),
          summary.klP99(),
          summary.klMax(),
          summary.nllChangeMean());
    }
  }

  static Report compare(LogitDump reference, LogitDump candidate, Bounds bounds) {
    if (reference.vocabularySize() != candidate.vocabularySize()) {
      throw new IllegalArgumentException(
          "the dumps have different vocabularies: "
              + reference.vocabularySize()
              + " and "
              + candidate.vocabularySize());
    }
    Map<List<Integer>, Integer> candidateRecords = new HashMap<>();
    for (int record = 0; record < candidate.records(); record++) {
      candidateRecords.put(candidate.prefixKey(record), record);
    }
    int missing = 0;
    for (int record = 0; record < reference.records(); record++) {
      if (!candidateRecords.containsKey(reference.prefixKey(record))) {
        missing++;
      }
    }
    if (missing > 0) {
      throw new IllegalArgumentException(
          "the candidate lacks " + missing + " of the reference's prefixes");
    }

    List<Row> rows = new ArrayList<>(reference.records());
    for (int record = 0; record < reference.records(); record++) {
      float[] expected = reference.row(record);
      float[] actual = candidate.row(candidateRecords.get(reference.prefixKey(record)));
      double[] p = logSoftmax(expected);
      double[] q = logSoftmax(actual);
      int next = reference.nextToken(record);
      int referenceTop1 = argmax(expected);
      int candidateTop1 = argmax(actual);
      rows.add(
          new Row(
              reference.recordSequence(record),
              reference.recordPrefixLength(record),
              next,
              referenceTop1,
              candidateTop1,
              referenceTop1 == candidateTop1,
              kl(p, q),
              p[next] - q[next]));
    }
    rows.sort(Comparator.comparingInt(Row::sequence).thenComparingInt(Row::prefix));

    Map<Integer, List<Row>> bySequence = new TreeMap<>();
    for (Row row : rows) {
      bySequence.computeIfAbsent(row.sequence(), ignored -> new ArrayList<>()).add(row);
    }
    List<SequenceSummary> sequences = new ArrayList<>();
    for (Map.Entry<Integer, List<Row>> entry : bySequence.entrySet()) {
      List<Row> sequenceRows = entry.getValue();
      int agreements = 0;
      int firstDisagreement = -1;
      double klSum = 0;
      double klMax = 0;
      for (Row row : sequenceRows) {
        if (row.agree()) {
          agreements++;
        } else if (firstDisagreement < 0) {
          firstDisagreement = row.prefix();
        }
        klSum += row.kl();
        klMax = Math.max(klMax, row.kl());
      }
      sequences.add(
          new SequenceSummary(
              entry.getKey(),
              sequenceRows.size(),
              agreements,
              firstDisagreement,
              firstDisagreement < 0,
              klSum / sequenceRows.size(),
              klMax));
    }

    double[] kls = rows.stream().mapToDouble(Row::kl).toArray();
    long agreements = rows.stream().filter(Row::agree).count();
    int exact = (int) sequences.stream().filter(SequenceSummary::exact).count();
    Summary summary =
        new Summary(
            rows.size(),
            reference.vocabularySize(),
            agreements / (double) rows.size(),
            Arrays.stream(kls).average().orElseThrow(),
            percentile(kls, 50),
            percentile(kls, 99),
            Arrays.stream(kls).max().orElseThrow(),
            rows.stream().mapToDouble(Row::nllChange).average().orElseThrow(),
            sequences.size(),
            exact,
            exact / (double) sequences.size());
    return new Report(summary, bounds, failures(summary, bounds), sequences, rows);
  }

  private static List<String> failures(Summary summary, Bounds bounds) {
    List<String> failures = new ArrayList<>();
    if (bounds.minTop1() != null && !(summary.top1Agreement() >= bounds.minTop1())) {
      failures.add(
          "top-1 agreement " + number(summary.top1Agreement()) + " < " + number(bounds.minTop1()));
    }
    if (bounds.maxMeanKl() != null && !(summary.klMean() <= bounds.maxMeanKl())) {
      failures.add("mean KL " + number(summary.klMean()) + " > " + number(bounds.maxMeanKl()));
    }
    if (bounds.maxP99Kl() != null && !(summary.klP99() <= bounds.maxP99Kl())) {
      failures.add("p99 KL " + number(summary.klP99()) + " > " + number(bounds.maxP99Kl()));
    }
    return failures;
  }

  private static String number(double value) {
    return String.format(Locale.ROOT, "%.4g", value);
  }

  /** {@code log softmax} of a row in binary64, shifted by its maximum for stability. */
  static double[] logSoftmax(float[] row) {
    double max = Double.NEGATIVE_INFINITY;
    for (float value : row) {
      if (Float.isNaN(value) || value == Float.POSITIVE_INFINITY) {
        throw new IllegalArgumentException("logits row holds a non-finite value: " + value);
      }
      max = Math.max(max, value);
    }
    if (max == Double.NEGATIVE_INFINITY) {
      throw new IllegalArgumentException("logits row has no finite value");
    }
    double sum = 0;
    for (float value : row) {
      sum += Math.exp(value - max);
    }
    double logSum = Math.log(sum);
    double[] result = new double[row.length];
    for (int index = 0; index < row.length; index++) {
      result[index] = (row[index] - max) - logSum;
    }
    return result;
  }

  /** {@code KL(p || q)} from log probabilities; a token impossible under {@code p} adds nothing. */
  static double kl(double[] logP, double[] logQ) {
    double total = 0;
    for (int index = 0; index < logP.length; index++) {
      double probability = Math.exp(logP[index]);
      if (probability > 0) {
        total += probability * (logP[index] - logQ[index]);
      }
    }
    // Rounding can leave an identical pair a hair below zero; KL is non-negative by definition.
    return Math.max(0, total);
  }

  /** The index of the largest logit; the first one on a tie. */
  static int argmax(float[] row) {
    int best = 0;
    for (int index = 1; index < row.length; index++) {
      if (row[index] > row[best]) {
        best = index;
      }
    }
    return best;
  }

  /**
   * The {@code q}-th percentile by linear interpolation between order statistics (numpy's default).
   */
  static double percentile(double[] values, double q) {
    if (values.length == 0) {
      throw new IllegalArgumentException("no values");
    }
    double[] sorted = values.clone();
    Arrays.sort(sorted);
    double position = q / 100.0 * (sorted.length - 1);
    int lower = (int) Math.floor(position);
    int upper = Math.min(lower + 1, sorted.length - 1);
    double fraction = position - lower;
    return sorted[lower] + fraction * (sorted[upper] - sorted[lower]);
  }
}
