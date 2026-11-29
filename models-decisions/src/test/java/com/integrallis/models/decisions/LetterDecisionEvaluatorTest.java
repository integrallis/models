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
package com.integrallis.models.decisions;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/** The lettered-prompt decision path: what the model is shown, and what is read back. */
@Tag("unit")
class LetterDecisionEvaluatorTest {

  private static final String STATE = "The invoice was paid twice.";
  private static final Choice ROUTE =
      new Choice(
          "Which team owns this?",
          List.of("billing", "support"),
          Map.of("billing", "money was charged or refunded"));
  private static final Noul DUPLICATE = new Noul("Was the customer charged more than once?");
  private static final Score URGENCY =
      new Score("How urgent is this?", List.of("low", "medium", "high"));

  /** Softmax over the letter logits, computed here rather than by the code under test. */
  private static double[] expected(String prompt, int options) {
    float[] logits = ScriptedPrefixBackend.logitsAfter(prompt);
    double[] weights = new double[options];
    double total = 0;
    for (int index = 0; index < options; index++) {
      weights[index] = Math.exp(logits['A' + index]);
      total += weights[index];
    }
    for (int index = 0; index < options; index++) {
      weights[index] /= total;
    }
    return weights;
  }

  @Test
  void theSuffixPutsTheRubricBeforeTheQuestionAndTheLettersAfterIt() {
    assertThat(LetterDecisionEvaluator.questionSuffix(ROUTE))
        .isEqualTo(
            "\nOptions:\n- billing: money was charged or refunded\n- support: support"
                + "\nWhich team owns this?\nA: billing\nB: support\nAnswer:");
    assertThat(LetterDecisionEvaluator.questionSuffix(DUPLICATE))
        .isEqualTo("\nWas the customer charged more than once?\nA: false\nB: true\nAnswer:");
  }

  @Test
  void theLetterTokenIsTheLastTokenOfSpaceLetter() {
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();

    assertThat(LetterDecisionEvaluator.letterTokens(backend.tokenizer(), 3))
        .containsExactly('A', 'B', 'C');
  }

  @Test
  void oneQuestionReadsTheWholePromptOnceAndScoresTheLetters() {
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
    String prompt = STATE + LetterDecisionEvaluator.questionSuffix(ROUTE);

    LetterDecisionBatch batch =
        new LetterDecisionEvaluator(backend, 1.0).evaluate(STATE, List.of(ROUTE));

    assertThat(backend.scoredPrompts).containsExactly(prompt);
    assertThat(batch.verdicts()).hasSize(1);
    assertThat(batch.verdicts().get(0).probabilities())
        .containsExactly(expected(prompt, 2), within(1e-12));
    assertThat(batch.statePrefills()).isEqualTo(1);
    assertThat(batch.sharedPrefixProven()).isFalse();
    assertThat(batch.inputTokens()).isEqualTo(prompt.length());
  }

  @Test
  void severalQuestionsReadTheStateOnceAndGiveTheSameAnswersAsAskingEachAlone() {
    List<AnswerSpace> spaces = List.of(ROUTE, DUPLICATE, URGENCY);
    ScriptedPrefixBackend shared = new ScriptedPrefixBackend();

    LetterDecisionBatch batch = new LetterDecisionEvaluator(shared, 1.0).evaluate(STATE, spaces);

    assertThat(shared.freezes).isEqualTo(1);
    assertThat(batch.statePrefills()).isEqualTo(1);
    assertThat(batch.sharedPrefixProven()).isTrue();
    assertThat(shared.scoredPrompts.get(0)).isEqualTo(STATE);
    assertThat(batch.inputTokens())
        .isEqualTo(
            STATE.length()
                + spaces.stream()
                    .mapToInt(space -> LetterDecisionEvaluator.questionSuffix(space).length())
                    .sum());
    for (int index = 0; index < spaces.size(); index++) {
      AnswerSpace space = spaces.get(index);
      String prompt = STATE + LetterDecisionEvaluator.questionSuffix(space);
      assertThat(batch.verdicts().get(index).space()).isEqualTo(space);
      assertThat(batch.verdicts().get(index).probabilities())
          .containsExactly(expected(prompt, space.size()), within(1e-12));
      assertThat(
              new LetterDecisionEvaluator(new ScriptedPrefixBackend(), 1.0)
                  .evaluate(STATE, List.of(space))
                  .verdicts()
                  .get(0)
                  .probabilities())
          .containsExactly(batch.verdicts().get(index).probabilities(), within(1e-12));
    }
  }

  @Test
  void aBackendThatCannotShareAPrefixReadsTheStateForEveryQuestionAndSaysSo() {
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
    backend.sharedPrefixes = false;

    LetterDecisionBatch batch =
        new LetterDecisionEvaluator(backend, 1.0).evaluate(STATE, List.of(ROUTE, DUPLICATE));

    assertThat(backend.freezes).isZero();
    assertThat(batch.statePrefills()).isEqualTo(2);
    assertThat(batch.sharedPrefixProven()).isFalse();
    assertThat(batch.verdicts().get(1).probabilities())
        .containsExactly(
            expected(STATE + LetterDecisionEvaluator.questionSuffix(DUPLICATE), 2), within(1e-12));
  }

  @Test
  void sharingIsReportedAsUnprovenWhenTheBackendCannotProveIt() {
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
    backend.proveSharing = false;

    LetterDecisionBatch batch =
        new LetterDecisionEvaluator(backend, 1.0).evaluate(STATE, List.of(ROUTE, DUPLICATE));

    assertThat(batch.statePrefills()).isEqualTo(1);
    assertThat(batch.sharedPrefixProven()).isFalse();
  }

  @Test
  void temperatureFlattensTheDistributionWithoutChangingItsOrder() {
    double[] cold =
        new LetterDecisionEvaluator(new ScriptedPrefixBackend(), 1.0)
            .evaluate(STATE, List.of(URGENCY))
            .verdicts()
            .get(0)
            .probabilities();
    double[] warm =
        new LetterDecisionEvaluator(new ScriptedPrefixBackend(), 4.0)
            .evaluate(STATE, List.of(URGENCY))
            .verdicts()
            .get(0)
            .probabilities();

    double coldSpread =
        java.util.Arrays.stream(cold).max().orElseThrow()
            - java.util.Arrays.stream(cold).min().orElseThrow();
    double warmSpread =
        java.util.Arrays.stream(warm).max().orElseThrow()
            - java.util.Arrays.stream(warm).min().orElseThrow();
    assertThat(warmSpread).isLessThan(coldSpread);
  }

  @Test
  void anEmptyStateOrNoQuestionsIsRefused() {
    LetterDecisionEvaluator evaluator =
        new LetterDecisionEvaluator(new ScriptedPrefixBackend(), 1.0);

    assertThatThrownBy(() -> evaluator.evaluate("", List.of(ROUTE)))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("no tokens");
    assertThatThrownBy(() -> evaluator.evaluate(STATE, List.of()))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("at least one");
  }

  // --- Fitted questions --------------------------------------------------------------------------

  /**
   * A fitted artifact over the scripted backend's hidden state, with a temperature that is not 1.
   */
  private static DecisionArtifact artifactFor(AnswerSpace space) {
    int width = ScriptedPrefixBackend.HIDDEN;
    double[] mean = new double[width];
    double[] scale = new double[width];
    double[][] weights = new double[space.size()][width];
    double[] bias = new double[space.size()];
    for (int lane = 0; lane < width; lane++) {
      mean[lane] = 0.05 * lane;
      scale[lane] = 0.5 + 0.1 * lane;
      for (int outcome = 0; outcome < space.size(); outcome++) {
        weights[outcome][lane] = Math.sin(1.0 + outcome * 7 + lane);
      }
    }
    for (int outcome = 0; outcome < space.size(); outcome++) {
      bias[outcome] = 0.1 * outcome;
    }
    return new DecisionArtifact(
        space,
        FeatureStandardizer.of(mean, scale),
        new LinearDecisionHead(space, weights, bias),
        1.7,
        "scripted",
        "");
  }

  @Test
  void aFittedQuestionIsAnsweredByItsArtifactFromTheHiddenStateOfTheSamePrompt() {
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
    DecisionArtifact fitted = artifactFor(DUPLICATE);

    LetterDecisionBatch batch =
        new LetterDecisionEvaluator(backend, 1.0)
            .evaluate(STATE, List.of(ROUTE, DUPLICATE), Map.of(1, fitted));

    // The fitted question forked the one read of the state, like the letter question beside it.
    assertThat(batch.statePrefills()).isEqualTo(1);
    assertThat(batch.sharedPrefixProven()).isTrue();
    assertThat(backend.hiddenReads).isEqualTo(1);
    float[] hidden =
        ScriptedPrefixBackend.hiddenAfter(
            STATE + LetterDecisionEvaluator.questionSuffix(DUPLICATE));
    assertThat(batch.verdicts().get(1).probabilities())
        .containsExactly(fitted.decide(hidden).probabilities());
    // The letter question is answered exactly as it is without the artifact.
    assertThat(batch.verdicts().get(0).probabilities())
        .containsExactly(
            new LetterDecisionEvaluator(new ScriptedPrefixBackend(), 1.0)
                .evaluate(STATE, List.of(ROUTE, DUPLICATE))
                .verdicts()
                .get(0)
                .probabilities());
  }

  @Test
  void aFittedQuestionOnItsOwnReadsTheWholePromptOnce() {
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
    DecisionArtifact fitted = artifactFor(URGENCY);

    LetterDecisionBatch batch =
        new LetterDecisionEvaluator(backend, 1.0)
            .evaluate(STATE, List.of(URGENCY), Map.of(0, fitted));

    String prompt = STATE + LetterDecisionEvaluator.questionSuffix(URGENCY);
    assertThat(backend.scoredPrompts).containsExactly(prompt);
    assertThat(batch.verdicts().get(0).probabilities())
        .containsExactly(fitted.decide(ScriptedPrefixBackend.hiddenAfter(prompt)).probabilities());
  }

  @Test
  void anArtifactFittedForAnotherQuestionIsRefused() {
    LetterDecisionEvaluator evaluator =
        new LetterDecisionEvaluator(new ScriptedPrefixBackend(), 1.0);
    Noul reworded = new Noul("Was the customer charged twice?");

    assertThatThrownBy(
            () -> evaluator.evaluate(STATE, List.of(reworded), Map.of(0, artifactFor(DUPLICATE))))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("fitted for");
    assertThatThrownBy(
            () -> evaluator.evaluate(STATE, List.of(DUPLICATE), Map.of(1, artifactFor(DUPLICATE))))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("question 1");
  }

  @Test
  void anArtifactOverABackendWithoutHiddenStatesIsRefusedBeforeAnyRead() {
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
    backend.hiddenStates = false;

    assertThatThrownBy(
            () ->
                new LetterDecisionEvaluator(backend, 1.0)
                    .evaluate(STATE, List.of(DUPLICATE), Map.of(0, artifactFor(DUPLICATE))))
        .isInstanceOf(IllegalStateException.class)
        .hasMessageContaining("hidden states");
    assertThat(backend.prefillCalls).isZero();
  }

  @Test
  void sharingThePrefixFeedsEachQuestionTheTokensItReadsAlone() {
    // The state ends in '?' and every suffix starts with a newline, so the boundary merges in the
    // whole prompt but not in the state encoded alone. A question must read the same tokens shared
    // as alone, letter or fitted, or its answer depends on what else was asked.
    String state = "Was the invoice paid twice?";
    DecisionArtifact fitted = artifactFor(DUPLICATE);
    ScriptedPrefixBackend shared = new ScriptedPrefixBackend();
    shared.mergeQuestionNewline = true;

    LetterDecisionBatch together =
        new LetterDecisionEvaluator(shared, 1.0)
            .evaluate(state, List.of(ROUTE, DUPLICATE), Map.of(1, fitted));

    assertThat(together.statePrefills()).isEqualTo(1);
    assertThat(together.sharedPrefixProven()).isTrue();
    for (int index = 0; index < 2; index++) {
      ScriptedPrefixBackend alone = new ScriptedPrefixBackend();
      alone.mergeQuestionNewline = true;
      AnswerSpace space = List.of(ROUTE, DUPLICATE).get(index);
      LetterDecisionBatch single =
          new LetterDecisionEvaluator(alone, 1.0)
              .evaluate(state, List.of(space), index == 1 ? Map.of(0, fitted) : Map.of());
      assertThat(shared.scoredPrompts).contains(alone.scoredPrompts.get(0));
      assertThat(together.verdicts().get(index).probabilities())
          .containsExactly(single.verdicts().get(0).probabilities());
    }
  }

  @Test
  void aStateThatSharesNoTokenWithItsPromptsIsReadOncePerQuestion() {
    // "?" alone is one token, but every prompt starts with the merged "?\n" token, so no token of
    // the state is a prefix of any prompt. Nothing can be shared; each question reads its whole
    // prompt, exactly as it does alone.
    String state = "?";
    ScriptedPrefixBackend shared = new ScriptedPrefixBackend();
    shared.mergeQuestionNewline = true;

    LetterDecisionBatch together =
        new LetterDecisionEvaluator(shared, 1.0).evaluate(state, List.of(ROUTE, DUPLICATE));

    assertThat(together.statePrefills()).isEqualTo(2);
    assertThat(together.sharedPrefixProven()).isFalse();
    for (int index = 0; index < 2; index++) {
      ScriptedPrefixBackend alone = new ScriptedPrefixBackend();
      alone.mergeQuestionNewline = true;
      LetterDecisionBatch single =
          new LetterDecisionEvaluator(alone, 1.0)
              .evaluate(state, List.of(List.of(ROUTE, DUPLICATE).get(index)));
      assertThat(together.verdicts().get(index).probabilities())
          .containsExactly(single.verdicts().get(0).probabilities());
    }
  }
}
