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
import java.util.List;
import java.util.Locale;

/**
 * The speed rule for comparing a candidate build with a baseline build of the same engine (#477).
 *
 * <p>A comparison runs four rounds on one host in ABBA order: R1 baseline, R2 candidate, R3
 * candidate, R4 baseline. Each round contributes the median of its samples of a metric where lower
 * is better (milliseconds, milliseconds per token). With {@code b = (R1 + R4) / 2} and {@code c =
 * (R2 + R3) / 2}, the run's own spread is {@code noise = max(|R1 - R4| / b, |R2 - R3| / c)} and the
 * candidate's regression is {@code c / b - 1} (positive: slower).
 *
 * <p>A regression passes up to {@code max(2%, 2 x noise)}: the floor catches a 3% regression on a
 * quiet host, and scaling with the measured spread avoids false alarms on a warm one without
 * widening the bound silently, because the noise and the bound are both reported. A spread above 5%
 * measures nothing: the comparison is {@link Verdict#INCONCLUSIVE}, which fails. A noisy run is
 * never a pass. Linear drift across the four rounds lands equally on both arms, which is why the
 * order is ABBA rather than ABAB.
 *
 * <p>The rule is the one Splash's release check uses ({@code dev/benchmarks/abba.py}, Apache-2.0),
 * reimplemented here; the source note is {@code research/splash-techniques-for-models.md}.
 * Throughput metrics (tokens per second) must be converted to time per unit before they reach this
 * class.
 */
public final class AbbaRule {

  /** The least regression bound, whatever the measured noise. */
  public static final double REGRESSION_FLOOR = 0.02;

  /** The largest pair spread at which a comparison still measures anything. */
  public static final double NOISE_LIMIT = 0.05;

  private AbbaRule() {}

  /** The outcome of one comparison. Only {@link #PASS} passes. */
  public enum Verdict {
    PASS,
    FAIL,
    INCONCLUSIVE
  }

  /**
   * One comparison of a lower-is-better metric.
   *
   * @param rounds the four round medians in ABBA order
   * @param baseline mean of the two baseline rounds
   * @param candidate mean of the two candidate rounds
   * @param noise the larger relative spread of the two pairs
   * @param regression {@code candidate / baseline - 1}; positive is slower
   * @param bound the regression this run allows, {@code max(2%, 2 x noise)}
   * @param verdict the outcome
   */
  public record Result(
      List<Double> rounds,
      double baseline,
      double candidate,
      double noise,
      double regression,
      double bound,
      Verdict verdict) {

    public Result {
      rounds = List.copyOf(rounds);
    }

    /** Whether the verdict is {@link Verdict#PASS}. */
    public boolean passed() {
      return verdict == Verdict.PASS;
    }

    /** One line for a log: the verdict, the regression, its bound and the noise. */
    public String describe() {
      String note = verdict == Verdict.INCONCLUSIVE ? " (rerun on a quiet host)" : "";
      return String.format(
          Locale.ROOT,
          "%s%s: baseline %.3f, candidate %.3f, regression %+.2f%% (bound %.2f%%), noise %.2f%%",
          verdict,
          note,
          baseline,
          candidate,
          regression * 100,
          bound * 100,
          noise * 100);
    }

    /** The result as one JSON object, for callers that are not on this classpath. */
    public String toJson() {
      StringBuilder json = new StringBuilder();
      json.append("{\"verdict\":\"")
          .append(verdict)
          .append("\",\"passed\":")
          .append(passed())
          .append(",\"rounds\":[");
      for (int index = 0; index < rounds.size(); index++) {
        json.append(index == 0 ? "" : ",").append(rounds.get(index));
      }
      json.append("],\"baseline\":")
          .append(baseline)
          .append(",\"candidate\":")
          .append(candidate)
          .append(",\"noise\":")
          .append(noise)
          .append(",\"regression\":")
          .append(regression)
          .append(",\"bound\":")
          .append(bound)
          .append('}');
      return json.toString();
    }
  }

  /**
   * The verdict on the round medians of a lower-is-better metric.
   *
   * @param r1 first baseline round
   * @param r2 first candidate round
   * @param r3 second candidate round
   * @param r4 second baseline round
   * @return the comparison
   * @throws IllegalArgumentException when a round is not a positive finite number
   */
  public static Result compare(double r1, double r2, double r3, double r4) {
    double[] rounds = {r1, r2, r3, r4};
    for (double round : rounds) {
      requirePositive(round, "ABBA round medians must be positive finite numbers");
    }
    double baseline = (r1 + r4) / 2;
    double candidate = (r2 + r3) / 2;
    double noise = Math.max(Math.abs(r1 - r4) / baseline, Math.abs(r2 - r3) / candidate);
    double regression = candidate / baseline - 1;
    double bound = Math.max(REGRESSION_FLOOR, 2 * noise);
    Verdict verdict;
    if (noise > NOISE_LIMIT) {
      verdict = Verdict.INCONCLUSIVE;
    } else if (regression <= bound) {
      verdict = Verdict.PASS;
    } else {
      verdict = Verdict.FAIL;
    }
    return new Result(
        List.of(r1, r2, r3, r4), baseline, candidate, noise, regression, bound, verdict);
  }

  /**
   * {@link #compare} of the medians of four rounds' samples, in ABBA order.
   *
   * @param rounds four non-empty sample lists: baseline, candidate, candidate, baseline
   * @return the comparison
   */
  public static Result compareSamples(List<? extends List<Double>> rounds) {
    if (rounds == null || rounds.size() != 4) {
      throw new IllegalArgumentException("an ABBA comparison needs samples from four rounds");
    }
    double[] medians = new double[4];
    for (int index = 0; index < 4; index++) {
      List<Double> samples = rounds.get(index);
      if (samples == null || samples.isEmpty()) {
        throw new IllegalArgumentException("ABBA round " + (index + 1) + " has no samples");
      }
      double[] values = new double[samples.size()];
      for (int sample = 0; sample < values.length; sample++) {
        Double boxed = samples.get(sample);
        double value = boxed == null ? Double.NaN : boxed;
        requirePositive(value, "ABBA samples must be positive finite numbers");
        values[sample] = value;
      }
      medians[index] = median(values);
    }
    return compare(medians[0], medians[1], medians[2], medians[3]);
  }

  /**
   * Prints {@link Result#toJson()} for four rounds of samples, each a comma-separated list, in ABBA
   * order. The reranker canary's Gradle task runs this so that the rule has one implementation.
   *
   * @param args four comma-separated sample lists
   */
  public static void main(String[] args) {
    if (args.length != 4) {
      throw new IllegalArgumentException(
          "usage: AbbaRule <baseline samples> <candidate samples> <candidate samples>"
              + " <baseline samples>, each a comma-separated list");
    }
    List<List<Double>> rounds = new ArrayList<>();
    for (String round : args) {
      rounds.add(Arrays.stream(round.split(",")).map(String::trim).map(Double::valueOf).toList());
    }
    System.out.println(compareSamples(rounds).toJson());
  }

  static double median(double[] values) {
    double[] sorted = values.clone();
    Arrays.sort(sorted);
    int middle = sorted.length / 2;
    return sorted.length % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  }

  private static void requirePositive(double value, String message) {
    if (!(Double.isFinite(value) && value > 0)) {
      throw new IllegalArgumentException(message + ": " + value);
    }
  }
}
