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
package com.integrallis.models.spring.ai.decision;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.models.decisions.AnswerSpace;
import com.integrallis.models.decisions.LetterDecisionEvaluator;
import com.integrallis.models.decisions.LogisticHeadTrainer;
import com.integrallis.models.spring.ai.decision.SealedSetCalibration.Item;
import com.integrallis.models.spring.ai.decision.SealedSetCalibration.Result;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.springframework.ai.decision.question.ChoiceQuestion;
import org.springframework.ai.decision.question.DecisionQuestion;
import org.springframework.ai.decision.question.YesNoQuestion;

/**
 * The seal-set protocol through Spring AI on the scripted backend: the fitted path's sealed-split
 * ECE through {@code DecisionModel} equals the direct {@code DecisionArtifact} result exactly, item
 * by item and in aggregate, and every sealed answer says it came from the artifact.
 *
 * <p>The corpus is synthetic, like {@code NoulEvaluationTest}'s: each item's label is a noisy
 * linear function of the scripted hidden state for its prompt, so a head can learn it and a
 * temperature has something to correct. These numbers say nothing about any real model; {@code
 * RealModelSealedSetCalibrationIntegrationTest} runs the same protocol on one.
 */
@Tag("unit")
class SealedSetCalibrationTest {

  private static final LogisticHeadTrainer TRAINER = new LogisticHeadTrainer(300, 0.2, 0.01);

  /** Train, calibration, train, calibration, sealed: 2/5 train, 2/5 calibration, 1/5 sealed. */
  private static String split(int index) {
    return switch (index % 5) {
      case 0, 2 -> "train";
      case 1, 3 -> "calibration";
      default -> "sealed";
    };
  }

  /**
   * Items whose label is the argmax of a fixed linear map of the prompt's hidden state, with one
   * label in five replaced by a pseudo-random one so the problem is learnable but not clean.
   */
  private static List<Item> corpus(String name, DecisionQuestion question, int count) {
    AnswerSpace space = ModelsSpringAiDecisionModel.answerSpace(name, question);
    List<Item> items = new ArrayList<>(count);
    long noise = 17L;
    for (int index = 0; index < count; index++) {
      String text = "Ticket " + index + ": customer reference " + (index * 7919 % 10007) + ".";
      float[] hidden =
          ScriptedPrefixBackend.hiddenAfter(text + LetterDecisionEvaluator.questionSuffix(space));
      int outcome = 0;
      double best = Double.NEGATIVE_INFINITY;
      for (int label = 0; label < space.size(); label++) {
        double score = 0;
        for (int lane = 0; lane < hidden.length; lane++) {
          score += Math.sin(2.0 * label + lane + 0.5) * hidden[lane];
        }
        if (score > best) {
          best = score;
          outcome = label;
        }
      }
      noise = noise * 6364136223846793005L + 1442695040888963407L;
      if (((noise >>> 33) % 5) == 0) {
        outcome = (int) ((noise >>> 40) % space.size());
      }
      items.add(new Item("item-" + index, split(index), text, outcome));
    }
    return items;
  }

  private static void assertFittedPathEqualsDirect(Result result) {
    assertThat(result.identicalItems()).isEqualTo(result.sealed());
    assertThat(result.maxAbsDifference()).isZero();
    assertThat(result.fittedEce()).isEqualTo(result.directEce());
    assertThat(result.fittedAccuracy()).isEqualTo(result.directAccuracy());
    assertThat(result.fittedPathsReported()).isEqualTo(result.sealed());
  }

  @Test
  void aYesNoArtifactThroughSpringReproducesTheSealedSplitExactly() {
    YesNoQuestion question =
        YesNoQuestion.builder()
            .text("Does the customer want money back?")
            .whenYes("a refund or a reversed charge is requested")
            .whenNo("anything else")
            .build();
    List<Item> items = corpus("refund", question, 600);

    Result result =
        SealedSetCalibration.run(
            new ScriptedPrefixBackend(),
            "synthetic-yes-no",
            "refund",
            question,
            items,
            TRAINER,
            "scripted-base",
            "");
    System.out.println(result.summary("synthetic-yes-no"));

    assertFittedPathEqualsDirect(result);
    // The scripted problem is learnable, so the head must beat the floor; otherwise the equality
    // above could be the equality of two constant answers.
    assertThat(result.directAccuracy()).isGreaterThan(result.majorityFloor());
  }

  @Test
  void aChoiceArtifactThroughSpringReproducesTheSealedSplitExactly() {
    ChoiceQuestion question =
        ChoiceQuestion.builder()
            .text("Which team should handle this ticket?")
            .option("billing", "charges, refunds and invoices")
            .option("shipping", "delivery and tracking")
            .option("technical", "bugs and outages")
            .build();
    List<Item> items = corpus("team", question, 600);

    Result result =
        SealedSetCalibration.run(
            new ScriptedPrefixBackend(),
            "synthetic-choice",
            "team",
            question,
            items,
            TRAINER,
            "scripted-base",
            "");
    System.out.println(result.summary("synthetic-choice"));

    assertFittedPathEqualsDirect(result);
    assertThat(result.directAccuracy()).isGreaterThan(result.majorityFloor());
  }
}
