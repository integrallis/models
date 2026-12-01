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

import com.integrallis.models.api.ToolSpec;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.runtime.InferencePipeline;
import com.integrallis.models.runtime.chat.ChatTemplate;
import com.integrallis.models.test.NanoGgufModel;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.api.io.TempDir;

/**
 * The KV-routing qualification runner (#398) end to end on the nano llama GGUF through the real
 * pure-Java backend, two replicas of it as virtual-model members, and the shipped router.
 *
 * <p>The trace files here are small files in the published MT-Bench and BFCL formats, read with
 * digest verification off; they test parsing and plumbing, never a measurement. Timings from this
 * test mean nothing and are not asserted.
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class KvRoutingQualificationCliTest {

  @TempDir Path directory;

  private Path model;
  private Path workloads;

  @BeforeAll
  void writeFixtures() throws IOException {
    Path fixtures = Files.createTempDirectory("kv-routing-");
    model = NanoGgufModel.writeHalfPrecisionProjections(fixtures.resolve("nano.gguf"));
    workloads = fixtures.resolve("workloads");
    // MT-Bench's question.jsonl schema; nano vocabulary pieces encode as one token each.
    write(
        "mt_bench/question.jsonl",
        "{\"question_id\": 1, \"category\": \"format\", \"turns\": [\"t10t11\", \"t12\","
            + " \"t13t14\"]}\n"
            + "{\"question_id\": 2, \"category\": \"format\", \"turns\": [\"t15\", \"t16t17\"]}\n"
            + "{\"question_id\": 3, \"category\": \"format\", \"turns\": [\"t18\"]}\n");
    // BFCL v3 multi-turn schema, with the miss_func withholding of one function until turn 2.
    write(
        "bfcl/BFCL_v3_multi_turn_miss_func.json",
        "{\"id\": \"multi_turn_miss_func_0\", \"question\": [[{\"role\": \"user\", \"content\":"
            + " \"first\"}], [{\"role\": \"user\", \"content\": \"second\"}], []],"
            + " \"initial_config\": {}, \"path\": [], \"involved_classes\": [\"MathAPI\"],"
            + " \"missed_function\": {\"2\": [\"add\"]}}\n");
    write(
        "bfcl/multi_turn_func_doc/math_api.json",
        "{\"name\": \"absolute_value\", \"description\": \"abs\", \"parameters\": {\"type\":"
            + " \"dict\", \"properties\": {\"number\": {\"type\": \"float\"}}, \"required\":"
            + " [\"number\"]}, \"response\": {}}\n"
            + "{\"name\": \"add\", \"description\": \"add\", \"parameters\": {\"type\": \"dict\","
            + " \"properties\": {}, \"required\": []}}\n");
  }

  @Test
  void bfclTracesDeclareTheirClassToolsAndWithholdMissedFunctionsUntilTheirTurn()
      throws IOException {
    KvRoutingWorkload.Trace trace =
        KvRoutingWorkload.load(
            KvRoutingWorkload.Source.BFCL_MULTI_TURN_MISS_FUNC, workloads, 10, false);

    assertThat(trace.conversations()).hasSize(1);
    List<KvRoutingWorkload.Request> requests = trace.conversations().getFirst().requests();
    assertThat(requests).hasSize(3).allMatch(request -> request.taskType().equals("tool-use"));
    assertThat(names(requests.get(0).tools())).containsExactly("absolute_value");
    assertThat(names(requests.get(1).tools())).containsExactly("absolute_value");
    assertThat(names(requests.get(2).tools())).containsExactly("absolute_value", "add");
    assertThat(requests.get(2).toolsChanged()).isTrue();
    assertThat(requests.get(2).input().text())
        .isEqualTo(KvRoutingWorkload.BFCL_ADDED_FUNCTIONS_PROMPT);
    assertThat(requests.get(0).tools().getFirst().inputSchema()).contains("\"number\"");
    assertThat(trace.files())
        .containsKeys(
            "bfcl/BFCL_v3_multi_turn_miss_func.json", "bfcl/multi_turn_func_doc/math_api.json");
  }

  @Test
  void aTraceThatIsNotThePinnedFileIsRefused() {
    assertThatThrownBy(
            () -> KvRoutingWorkload.load(KvRoutingWorkload.Source.MT_BENCH, workloads, 10))
        .isInstanceOf(IOException.class)
        .hasMessageContaining("not the pinned");
    assertThatThrownBy(
            () ->
                KvRoutingWorkload.load(
                    KvRoutingWorkload.Source.BFCL_MULTI_TURN_BASE, workloads, 10, false))
        .hasMessageContaining("workload file missing");
  }

  @Test
  void everyArmRunsAndEachControlHasItsObservableEffect() throws Exception {
    KvRoutingWorkload.Trace trace =
        KvRoutingWorkload.load(KvRoutingWorkload.Source.MT_BENCH, workloads, 10, false);
    Map<String, KvRoutingQualificationCli.Report> reports = new LinkedHashMap<>();
    reports.put("static", run(trace, KvRoutingQualificationCli.Policy.STATIC, true, true, false));
    reports.put(
        "kv-aware", run(trace, KvRoutingQualificationCli.Policy.KV_AWARE, true, true, false));
    reports.put(
        "no-cache-credit",
        run(trace, KvRoutingQualificationCli.Policy.KV_AWARE, false, true, false));
    reports.put(
        "no-prefix-reuse",
        run(trace, KvRoutingQualificationCli.Policy.KV_AWARE, true, false, false));
    reports.put("warming", run(trace, KvRoutingQualificationCli.Policy.KV_AWARE, true, true, true));

    reports.forEach(
        (arm, report) -> {
          assertThat(report.valid()).as("%s checks %s", arm, report.controlChecks()).isTrue();
          assertThat(report.summary().errors()).as("%s errors %s", arm, report.turns()).isZero();
          assertThat(report.summary().completedTurns()).as(arm).isEqualTo(6);
          assertThat(report.summary().conversations()).as(arm).isEqualTo(3);
        });
    KvRoutingQualificationCli.Summary kvAware = reports.get("kv-aware").summary();
    assertThat(kvAware.observedMembers()).isPositive();
    assertThat(kvAware.routedReusedTokens()).isPositive();
    assertThat(kvAware.reuseOutcomes()).doesNotContainKey("DIVERGED");
    assertThat(kvAware.realizedReusedTokensWherePredicted())
        .isEqualTo(kvAware.predictedReusableTokens());
    assertThat(reports.get("static").summary().turnsWithCacheAffinityTerm()).isPositive();
    assertThat(reports.get("static").summary().observedMembers()).isZero();
    KvRoutingQualificationCli.Summary noCredit = reports.get("no-cache-credit").summary();
    assertThat(noCredit.turnsWithCacheAffinityTerm()).isZero();
    assertThat(noCredit.turnsWithPrefillTimeTerm()).isZero();
    assertThat(noCredit.observedMembers()).isZero();
    assertThat(reports.get("no-prefix-reuse").summary().routedReusedTokens()).isZero();
    assertThat(reports.get("warming").summary().inactivePrefillRequests()).isPositive();
    assertThat(reports.get("warming").summary().totalComputedTokens())
        .isGreaterThan(reports.get("warming").summary().routedComputedTokens());
    assertThat(reports.get("kv-aware").summary().inactivePrefillRequests()).isZero();
    // Same weights, greedy decoding: whichever replica serves and whatever it reuses, the answers
    // are the same. This is the state-correctness check the protocol's identity gate applies.
    assertThat(KvRoutingComparisonCli.identity(reports.get("static"), reports.get("kv-aware")))
        .isEqualTo(1.0);
    assertThat(
            KvRoutingComparisonCli.identity(reports.get("static"), reports.get("no-prefix-reuse")))
        .isEqualTo(1.0);
    assertThat(reports.get("kv-aware").turns())
        .allSatisfy(
            turn -> {
              assertThat(turn.timeToFirstTokenMillis()).isNotNull();
              assertThat(turn.outputSha256()).isNotNull();
            });
  }

  @Test
  void aControlThatDidNotTakeEffectInvalidatesTheRun() {
    KvRoutingQualificationCli.Configuration configuration =
        configuration(KvRoutingQualificationCli.Policy.KV_AWARE, false, false, false);
    KvRoutingQualificationCli.Summary leaked =
        KvRoutingQualificationCli.summarize(
            List.of(turn(1, 5, true), turn(0, 0, false)), List.of(), 10.0);

    List<KvRoutingQualificationCli.ControlCheck> checks =
        KvRoutingQualificationCli.checks(configuration, leaked, List.of(turn(1, 5, true)));

    assertThat(checks)
        .filteredOn(check -> !check.passed())
        .extracting(KvRoutingQualificationCli.ControlCheck::name)
        .containsExactlyInAnyOrder("cache-credit-off", "prefix-reuse-off");
  }

  @Test
  void theDecisionReadsTheAbbaLayoutAndRefusesAnIncompleteRun() throws Exception {
    KvRoutingWorkload.Trace trace =
        KvRoutingWorkload.load(KvRoutingWorkload.Source.MT_BENCH, workloads, 10, false);
    Path root = directory.resolve("decision");
    Path block = root.resolve("mt-bench").resolve("block-1");
    KvRoutingQualificationCli.Report staticArm =
        run(trace, KvRoutingQualificationCli.Policy.STATIC, true, true, false);
    KvRoutingQualificationCli.Report kvAware =
        run(trace, KvRoutingQualificationCli.Policy.KV_AWARE, true, true, false);
    KvRoutingQualificationCli.write(block.resolve("r1-static"), staticArm);
    KvRoutingQualificationCli.write(block.resolve("r2-kv-aware"), kvAware);
    KvRoutingQualificationCli.write(block.resolve("r3-kv-aware"), kvAware);

    KvRoutingComparisonCli.Decision incomplete = KvRoutingComparisonCli.decide(root);
    assertThat(incomplete.verdict()).isEqualTo(KvRoutingComparisonCli.Verdict.INVALID);
    assertThat(incomplete.reasons().toString()).contains("r4-static missing");

    KvRoutingQualificationCli.write(block.resolve("r4-static"), staticArm);
    KvRoutingComparisonCli.Decision complete = KvRoutingComparisonCli.decide(root);
    assertThat(complete.verdict()).isNotEqualTo(KvRoutingComparisonCli.Verdict.INVALID);
    KvRoutingComparisonCli.WorkloadVerdict workload = complete.workloads().getFirst();
    assertThat(workload.identityAcrossArms()).isEqualTo(1.0);
    assertThat(workload.primary().result().rounds()).hasSize(4);
    assertThat(KvRoutingQualificationCli.read(block.resolve("r2-kv-aware").resolve("report.json")))
        .isEqualTo(kvAware);
  }

  @Test
  void parsesMembersAndRejectsAWeightForTheStaticPolicy() throws IOException {
    Path other = Files.copy(model, directory.resolve("other.gguf"));
    List<KvRoutingQualificationCli.Member> members =
        KvRoutingQualificationCli.members("a=" + model + ",b=" + other + "@chat");
    assertThat(members.get(0).capabilities()).containsExactlyInAnyOrder("chat", "tool-use");
    assertThat(members.get(1).capabilities()).containsExactly("chat");
    assertThatThrownBy(
            () ->
                KvRoutingQualificationCli.parse(
                    new String[] {
                      "--workload", "mt-bench",
                      "--workload-dir", workloads.toString(),
                      "--policy", "static",
                      "--prefill-time-weight", "1.0",
                      "--members", "a=" + model,
                      "--run-id", "x"
                    }))
        .hasMessageContaining("only to --policy kv-aware");
  }

  private KvRoutingQualificationCli.Report run(
      KvRoutingWorkload.Trace trace,
      KvRoutingQualificationCli.Policy policy,
      boolean cacheCredit,
      boolean prefixReuse,
      boolean warming)
      throws Exception {
    KvRoutingQualificationCli.Configuration configuration =
        configuration(policy, cacheCredit, prefixReuse, warming);
    List<AutoCloseable> resources = new ArrayList<>();
    try {
      Map<String, InferencePipeline> pipelines = new LinkedHashMap<>();
      for (KvRoutingQualificationCli.Member member : configuration.members()) {
        PureJavaBackend backend = PureJavaBackend.load(member.artifact());
        resources.add(backend);
        InferencePipeline pipeline = new InferencePipeline(backend);
        resources.add(pipeline);
        pipelines.put(member.id(), pipeline);
      }
      return KvRoutingQualificationCli.execute(configuration, trace, pipelines, List.of(), 0);
    } finally {
      for (AutoCloseable resource : resources.reversed()) {
        resource.close();
      }
    }
  }

  private KvRoutingQualificationCli.Configuration configuration(
      KvRoutingQualificationCli.Policy policy,
      boolean cacheCredit,
      boolean prefixReuse,
      boolean warming) {
    return new KvRoutingQualificationCli.Configuration(
        KvRoutingWorkload.Source.MT_BENCH,
        workloads,
        policy,
        policy == KvRoutingQualificationCli.Policy.KV_AWARE ? 1.0 : 0.0,
        cacheCredit,
        prefixReuse,
        warming,
        List.of(
            new KvRoutingQualificationCli.Member("replica-a", model, Set.of("chat")),
            new KvRoutingQualificationCli.Member("replica-b", model, Set.of("chat"))),
        ChatTemplate.RAW,
        10,
        3,
        1,
        0,
        false,
        1,
        "test",
        directory.resolve("unused"));
  }

  private static KvRoutingQualificationCli.TurnRecord turn(
      int index, int reused, boolean cacheTerm) {
    return new KvRoutingQualificationCli.TurnRecord(
        "c",
        index,
        "chat",
        0,
        false,
        "replica-a",
        "SAME_MODEL",
        cacheTerm,
        false,
        "r",
        10,
        "VERIFIED",
        reused,
        "MATCHED",
        reused,
        10 - reused,
        2,
        0.1,
        0.2,
        0.1,
        1.0,
        2.0,
        3.0,
        3,
        1.5,
        5.0,
        false,
        "sha",
        null);
  }

  private static List<String> names(List<ToolSpec> tools) {
    return tools.stream().map(ToolSpec::name).toList();
  }

  private void write(String relative, String content) throws IOException {
    Path file = workloads.resolve(relative);
    Files.createDirectories(file.getParent());
    Files.writeString(file, content, StandardCharsets.UTF_8);
  }
}
