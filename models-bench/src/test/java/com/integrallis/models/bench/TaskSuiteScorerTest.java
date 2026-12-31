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
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The frozen suite's scorer, run on the committed suite itself.
 *
 * <p>Every coding task's test must pass the committed reference solution and fail a wrong one, or
 * the task measures nothing; that is checked here with the real compiler and a real JVM, not
 * assumed. The other scoring types are checked on answers written to pass and to fail.
 */
class TaskSuiteScorerTest {

  private static final Path SUITE = repo().resolve("experiments/muse-glimmer-task-suite");
  private final ObjectMapper mapper = new ObjectMapper();
  private final TaskSuiteScorer scorer = new TaskSuiteScorer();

  @TempDir Path work;

  @Test
  void theSuiteHasTheFrozenShape() throws Exception {
    JsonNode tasks = suite().path("tasks");
    assertThat(tasks).hasSize(40);
    assertThat(count(tasks, "coding")).isEqualTo(20);
    assertThat(count(tasks, "grounded")).isEqualTo(10);
    assertThat(count(tasks, "structured") + count(tasks, "multi-turn")).isEqualTo(10);
  }

  @Test
  void everyCodingTestPassesItsReferenceAndFailsAWrongAnswer() throws Exception {
    int checked = 0;
    for (JsonNode task : suite().path("tasks")) {
      if (!"coding".equals(task.path("category").asText())) {
        continue;
      }
      String id = task.path("id").asText();
      String reference = Files.readString(SUITE.resolve("reference/" + id + ".java"));
      TaskSuiteScorer.Verdict good =
          scorer.score(
              task.path("scoring"),
              "Here it is:\n```java\n" + reference + "```\n",
              work.resolve(id + "-good"));
      assertThat(good.passed()).as("%s reference: %s", id, good.reason()).isTrue();

      String className = task.path("scoring").path("className").asText();
      TaskSuiteScorer.Verdict wrong =
          scorer.score(
              task.path("scoring"),
              "```java\npublic class " + className + " {}\n```",
              work.resolve(id + "-wrong"));
      assertThat(wrong.passed()).as("%s must fail an empty class", id).isFalse();
      checked++;
    }
    assertThat(checked).isEqualTo(20);
  }

  @Test
  void anUnfencedAnswerAndAPackageDeclarationAreAccepted() throws Exception {
    JsonNode task = task("code-fibonacci");
    String reference = Files.readString(SUITE.resolve("reference/code-fibonacci.java"));
    assertThat(
            scorer
                .score(
                    task.path("scoring"),
                    "package demo.answers;\n" + reference,
                    work.resolve("bare"))
                .passed())
        .isTrue();
  }

  @Test
  void aNonTerminatingAnswerTimesOut() throws Exception {
    JsonNode task = task("code-fibonacci");
    String loop =
        "```java\npublic class Solution { public static long fib(int n) { while (true) {} } }\n```";
    TaskSuiteScorer.Verdict verdict =
        scorer.score(task.path("scoring"), loop, work.resolve("loop"));
    assertThat(verdict.passed()).isFalse();
    assertThat(verdict.reason()).isEqualTo("timeout");
  }

  @Test
  void groundedAnswersMustStateTheFactAndAbstainOnlyWhenUnanswerable() throws Exception {
    JsonNode answerable = task("g-glass").path("scoring");
    assertThat(scorer.score(answerable, "You have 30 calendar days.", work).passed()).isTrue();
    assertThat(scorer.score(answerable, "You have a month.", work).passed()).isFalse();
    assertThat(scorer.score(answerable, "INSUFFICIENT_CONTEXT (30)", work).passed()).isFalse();
    JsonNode unanswerable = task("g-abstain-price").path("scoring");
    assertThat(scorer.score(unanswerable, "INSUFFICIENT_CONTEXT", work).passed()).isTrue();
    assertThat(scorer.score(unanswerable, "It costs 5 dollars.", work).passed()).isFalse();
  }

  @Test
  void jsonAnswersMustCarryTheExpectedValues() throws Exception {
    JsonNode person = task("j-person").path("scoring");
    assertThat(
            scorer
                .score(
                    person, "{\"name\": \"maria okafor\", \"age\": 34, \"city\": \"Lisbon\"}", work)
                .passed())
        .isTrue();
    assertThat(
            scorer
                .score(
                    person,
                    "```json\n{\"name\":\"Maria Okafor\",\"age\":34.0,\"city\":\"Lisbon\",\"x\":1}\n```",
                    work)
                .passed())
        .isTrue();
    assertThat(
            scorer
                .score(
                    person,
                    "{\"name\": \"Maria Okafor\", \"age\": \"34\", \"city\": \"Lisbon\"}",
                    work)
                .passed())
        .as("a string is not an integer")
        .isFalse();
    assertThat(scorer.score(person, "Maria, 34, Lisbon", work).passed()).isFalse();
    JsonNode order = task("j-order").path("scoring");
    assertThat(
            scorer
                .score(order, "{\"item\":\"green tea\",\"quantity\":3,\"express\":false}", work)
                .passed())
        .isFalse();
  }

  @Test
  void multiTurnAnswersMustContainEveryRequiredString() throws Exception {
    JsonNode scoring = task("m-name").path("scoring");
    assertThat(scorer.score(scoring, "You are Teodora and you are visiting Kyoto.", work).passed())
        .isTrue();
    assertThat(scorer.score(scoring, "You are Teodora.", work).passed()).isFalse();
  }

  private JsonNode suite() throws Exception {
    return mapper.readTree(SUITE.resolve("tasks.json").toFile());
  }

  private JsonNode task(String id) throws Exception {
    for (JsonNode task : suite().path("tasks")) {
      if (id.equals(task.path("id").asText())) {
        return task;
      }
    }
    throw new AssertionError("no task " + id);
  }

  private static long count(JsonNode tasks, String category) {
    long count = 0;
    for (JsonNode task : tasks) {
      if (category.equals(task.path("category").asText())) {
        count++;
      }
    }
    return count;
  }

  private static Path repo() {
    Path here = Path.of("").toAbsolutePath();
    while (here != null && !Files.isDirectory(here.resolve("experiments"))) {
      here = here.getParent();
    }
    if (here == null) {
      throw new IllegalStateException(
          "repository root not found from " + Path.of("").toAbsolutePath());
    }
    return here;
  }
}
