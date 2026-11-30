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

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.stream.Stream;

/**
 * Applies the frozen decision rule of the local KV-routing qualification (#398) to the raw reports
 * a run left, and writes the verdict with every number it used.
 *
 * <p>Layout read: {@code ROOT/<workload>/block-<k>/r1-static, r2-kv-aware, r3-kv-aware, r4-static},
 * each holding a {@code report.json} from {@link KvRoutingQualificationCli}. Control arms beside
 * them ({@code c*-}) are checked for validity only. Each metric is compared with {@link AbbaRule}
 * over the per-position medians across blocks. The thresholds below are the protocol's, written
 * before any candidate measurement; they are constants so a reader can see they did not move.
 */
final class KvRoutingComparisonCli {
  /** Primary benefit: kv-aware p90 TTFT on reusable turns at least this much lower. */
  static final double BENEFIT_THRESHOLD = -0.10;

  /** Output identity may fall at most this far below the arms' own A/A identity. */
  static final double IDENTITY_TOLERANCE = 0.01;

  /** Workloads on which a benefit can qualify; every workload is a guard. */
  static final Set<String> PRIMARY_WORKLOADS = Set.of("mt-bench", "bfcl-multi-turn-base");

  private static final ObjectMapper JSON =
      new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);
  private static final Set<String> OPTIONS = Set.of("root", "output");
  private static final List<String> POSITIONS =
      List.of("r1-static", "r2-kv-aware", "r3-kv-aware", "r4-static");

  private KvRoutingComparisonCli() {}

  enum Verdict {
    QUALIFIED,
    NOT_QUALIFIED,
    INVALID
  }

  record MetricComparison(String metric, boolean guard, AbbaRule.Result result) {}

  record WorkloadVerdict(
      String workload,
      int blocks,
      boolean valid,
      List<String> invalidReasons,
      MetricComparison primary,
      boolean benefit,
      List<MetricComparison> guards,
      int staticErrors,
      int kvAwareErrors,
      double identityStaticAa,
      double identityKvAwareAa,
      double identityAcrossArms,
      int divergedPredictions,
      int matchedPredictions,
      List<String> failedGuards) {}

  record Decision(
      String protocol,
      double benefitThreshold,
      double identityTolerance,
      Verdict verdict,
      List<String> reasons,
      List<WorkloadVerdict> workloads) {}

  static int run(String[] args) throws IOException {
    Map<String, String> values = BenchmarkCliArguments.parse(args, OPTIONS);
    Path root = Path.of(values.getOrDefault("root", ""));
    if (!Files.isDirectory(root)) {
      throw new IllegalArgumentException("--root must be a run directory: " + root);
    }
    Decision decision = decide(root);
    Path output = Path.of(values.getOrDefault("output", root.resolve("verdict.json").toString()));
    JSON.writeValue(output.toFile(), decision);
    System.out.println(decision.verdict() + " " + decision.reasons());
    System.out.println("verdict: " + output.toAbsolutePath());
    return decision.verdict() == Verdict.INVALID ? 1 : 0;
  }

  static Decision decide(Path root) throws IOException {
    List<WorkloadVerdict> workloads = new ArrayList<>();
    try (Stream<Path> children = Files.list(root)) {
      for (Path directory : children.filter(Files::isDirectory).sorted().toList()) {
        workloads.add(workload(directory));
      }
    }
    List<String> reasons = new ArrayList<>();
    Verdict verdict;
    if (workloads.isEmpty() || workloads.stream().anyMatch(w -> !w.valid())) {
      verdict = Verdict.INVALID;
      workloads.stream()
          .filter(w -> !w.valid())
          .forEach(w -> reasons.add(w.workload() + ": " + w.invalidReasons()));
      if (workloads.isEmpty()) {
        reasons.add("no workload directories under " + root);
      }
    } else {
      boolean benefit =
          workloads.stream().anyMatch(w -> PRIMARY_WORKLOADS.contains(w.workload()) && w.benefit());
      workloads.stream()
          .filter(w -> !w.failedGuards().isEmpty())
          .forEach(w -> reasons.add(w.workload() + " guard failed: " + w.failedGuards()));
      if (!benefit) {
        reasons.add("no primary workload met the benefit threshold");
      }
      verdict = benefit && reasons.isEmpty() ? Verdict.QUALIFIED : Verdict.NOT_QUALIFIED;
    }
    return new Decision(
        KvRoutingQualificationCli.PROTOCOL,
        BENEFIT_THRESHOLD,
        IDENTITY_TOLERANCE,
        verdict,
        reasons,
        workloads);
  }

  static WorkloadVerdict workload(Path directory) throws IOException {
    String name = String.valueOf(directory.toAbsolutePath().normalize().getFileName());
    List<String> invalid = new ArrayList<>();
    List<List<KvRoutingQualificationCli.Report>> blocks = new ArrayList<>();
    try (Stream<Path> children = Files.list(directory)) {
      for (Path block :
          children
              .filter(path -> path.getFileName().toString().startsWith("block-"))
              .sorted()
              .toList()) {
        List<KvRoutingQualificationCli.Report> rounds = new ArrayList<>();
        for (String position : POSITIONS) {
          Path report = block.resolve(position).resolve("report.json");
          if (!Files.isRegularFile(report)) {
            invalid.add(block.getFileName() + "/" + position + " missing");
            continue;
          }
          KvRoutingQualificationCli.Report read = KvRoutingQualificationCli.read(report);
          if (!read.valid()) {
            invalid.add(block.getFileName() + "/" + position + " failed its control checks");
          }
          if (!read.workload().equals(name)) {
            invalid.add(block.getFileName() + "/" + position + " is " + read.workload());
          }
          rounds.add(read);
        }
        try (Stream<Path> controls = Files.list(block)) {
          for (Path control :
              controls
                  .filter(Files::isDirectory)
                  .filter(path -> path.getFileName().toString().startsWith("c"))
                  .toList()) {
            Path report = control.resolve("report.json");
            if (!Files.isRegularFile(report) || !KvRoutingQualificationCli.read(report).valid()) {
              invalid.add(block.getFileName() + "/" + control.getFileName() + " invalid control");
            }
          }
        }
        blocks.add(rounds);
      }
    }
    if (blocks.isEmpty()) {
      invalid.add("no blocks");
    }
    if (!invalid.isEmpty()) {
      return new WorkloadVerdict(
          name,
          blocks.size(),
          false,
          invalid,
          null,
          false,
          List.of(),
          0,
          0,
          0,
          0,
          0,
          0,
          0,
          List.of());
    }
    MetricComparison primary =
        metric(blocks, "ttft-p90-later-turns", false, s -> s.timeToFirstTokenLaterTurns().p90());
    List<MetricComparison> guards =
        List.of(
            metric(blocks, "ttft-p50", true, s -> s.timeToFirstToken().p50()),
            metric(blocks, "ttft-p99", true, s -> s.timeToFirstToken().p99()),
            metric(blocks, "ttft-p90-first-turns", true, s -> s.timeToFirstTokenFirstTurns().p90()),
            metric(blocks, "completion-p50", true, s -> s.completion().p50()),
            metric(blocks, "inter-token-p50", true, s -> s.interToken().p50()));
    int staticErrors = 0;
    int kvErrors = 0;
    int diverged = 0;
    int matched = 0;
    double aaStatic = 1.0;
    double aaKv = 1.0;
    double across = 1.0;
    for (List<KvRoutingQualificationCli.Report> rounds : blocks) {
      staticErrors += rounds.get(0).summary().errors() + rounds.get(3).summary().errors();
      kvErrors += rounds.get(1).summary().errors() + rounds.get(2).summary().errors();
      for (int position : List.of(1, 2)) {
        Map<String, Integer> outcomes = rounds.get(position).summary().reuseOutcomes();
        diverged += outcomes.getOrDefault("DIVERGED", 0);
        matched += outcomes.getOrDefault("MATCHED", 0);
      }
      aaStatic = Math.min(aaStatic, identity(rounds.get(0), rounds.get(3)));
      aaKv = Math.min(aaKv, identity(rounds.get(1), rounds.get(2)));
      across =
          Math.min(
              across,
              Math.min(
                  identity(rounds.get(0), rounds.get(1)), identity(rounds.get(3), rounds.get(2))));
    }
    boolean benefit =
        primary.result().noise() <= AbbaRule.NOISE_LIMIT
            && primary.result().regression() <= BENEFIT_THRESHOLD;
    List<String> failed = new ArrayList<>();
    for (MetricComparison guard : guards) {
      if (!guard.result().passed()) {
        failed.add(guard.metric() + " " + guard.result().verdict());
      }
    }
    if (kvErrors > staticErrors) {
      failed.add("errors kv-aware " + kvErrors + " > static " + staticErrors);
    }
    if (across < Math.min(aaStatic, aaKv) - IDENTITY_TOLERANCE) {
      failed.add(
          "output identity across arms " + across + " below A/A " + Math.min(aaStatic, aaKv));
    }
    if (diverged > 0) {
      failed.add(diverged + " DIVERGED reuse predictions");
    }
    return new WorkloadVerdict(
        name,
        blocks.size(),
        true,
        List.of(),
        primary,
        benefit,
        guards,
        staticErrors,
        kvErrors,
        aaStatic,
        aaKv,
        across,
        diverged,
        matched,
        failed);
  }

  private static MetricComparison metric(
      List<List<KvRoutingQualificationCli.Report>> blocks,
      String name,
      boolean guard,
      Function<KvRoutingQualificationCli.Summary, Double> field) {
    List<List<Double>> rounds = new ArrayList<>();
    for (int position = 0; position < 4; position++) {
      List<Double> samples = new ArrayList<>();
      for (List<KvRoutingQualificationCli.Report> block : blocks) {
        samples.add(field.apply(block.get(position).summary()));
      }
      rounds.add(samples);
    }
    return new MetricComparison(name, guard, AbbaRule.compareSamples(rounds));
  }

  /** Fraction of turns present in both reports whose outputs have the same digest. */
  static double identity(
      KvRoutingQualificationCli.Report left, KvRoutingQualificationCli.Report right) {
    Map<String, String> outputs = new HashMap<>();
    for (KvRoutingQualificationCli.TurnRecord turn : left.turns()) {
      if (turn.outputSha256() != null) {
        outputs.put(turn.conversation() + "#" + turn.turn(), turn.outputSha256());
      }
    }
    int shared = 0;
    int equal = 0;
    for (KvRoutingQualificationCli.TurnRecord turn : right.turns()) {
      String other = outputs.get(turn.conversation() + "#" + turn.turn());
      if (other != null && turn.outputSha256() != null) {
        shared++;
        equal += other.equals(turn.outputSha256()) ? 1 : 0;
      }
    }
    return shared == 0 ? 0.0 : (double) equal / shared;
  }
}
