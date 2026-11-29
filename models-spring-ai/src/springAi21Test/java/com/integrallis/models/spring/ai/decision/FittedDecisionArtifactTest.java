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
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.decisions.AnswerSpace;
import com.integrallis.models.decisions.DecisionArtifact;
import com.integrallis.models.decisions.FeatureStandardizer;
import com.integrallis.models.decisions.LetterDecisionEvaluator;
import com.integrallis.models.decisions.LinearDecisionHead;
import com.integrallis.models.spring.ai.decision.ModelsSpringAiDecisionModel.AnswerPath;
import io.micrometer.observation.ObservationRegistry;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.ai.decision.DecisionModel;
import org.springframework.ai.decision.DecisionResponse;
import org.springframework.ai.decision.answer.ChoiceAnswer;
import org.springframework.ai.decision.answer.ScoreAnswer;
import org.springframework.ai.decision.question.ChoiceQuestion;
import org.springframework.ai.decision.question.DecisionQuestion;
import org.springframework.ai.decision.question.ScoreQuestion;
import org.springframework.ai.decision.question.YesNoQuestion;

/**
 * The opt-in fitted path, through Spring AI's own {@link DecisionModel} interface and types: a
 * registered question name is answered by its artifact from the hidden state of the same prompt the
 * letter path reads, with the artifact's temperature; every other name is answered as before; the
 * response says which path answered; a mismatched base or question is refused.
 *
 * <p>Expected probabilities are computed here by calling {@link DecisionArtifact#decide} on the
 * scripted backend's hidden state for the prompt the model should have read, not by the adapter.
 */
@Tag("unit")
class FittedDecisionArtifactTest {

  private static final String STATE = "Ticket: I was billed twice for March and want a refund.";

  private static final YesNoQuestion BILLED_TWICE =
      YesNoQuestion.builder()
          .text("Was the customer billed more than once?")
          .whenYes("two or more charges for one period")
          .build();

  private static final ChoiceQuestion TEAM =
      ChoiceQuestion.builder()
          .text("Which team should handle this ticket?")
          .option("billing", "charges, refunds and invoices")
          .option("shipping", "delivery and tracking")
          .option("technical")
          .build();

  private static final ScoreQuestion URGENCY =
      ScoreQuestion.builder()
          .text("How urgent is this ticket?")
          .level("low", "can wait a week")
          .level("medium")
          .level("high", "money or access is at stake")
          .build();

  @TempDir Path temp;

  private static AnswerSpace space(String name, DecisionQuestion question) {
    return ModelsSpringAiDecisionModel.answerSpace(name, question);
  }

  /** A deterministic artifact over the scripted hidden state. */
  static DecisionArtifact artifact(AnswerSpace space, double temperature, String digest) {
    int width = ScriptedPrefixBackend.HIDDEN;
    // Statistics fitted on scripted rows, so the standardiser is a real one.
    float[][] rows = new float[16][];
    for (int row = 0; row < rows.length; row++) {
      rows[row] = ScriptedPrefixBackend.hiddenAfter("row " + row);
    }
    double[][] weights = new double[space.size()][width];
    double[] bias = new double[space.size()];
    for (int outcome = 0; outcome < space.size(); outcome++) {
      bias[outcome] = 0.2 * outcome;
      for (int lane = 0; lane < width; lane++) {
        weights[outcome][lane] = Math.cos(3.0 * outcome + lane);
      }
    }
    return new DecisionArtifact(
        space,
        FeatureStandardizer.fit(rows),
        new LinearDecisionHead(space, weights, bias),
        temperature,
        "scripted-base",
        digest);
  }

  private static double[] expected(DecisionArtifact artifact) {
    String prompt = STATE + LetterDecisionEvaluator.questionSuffix(artifact.space());
    return artifact.decide(ScriptedPrefixBackend.hiddenAfter(prompt)).probabilities();
  }

  private static Map<String, DecisionQuestion> allThree() {
    Map<String, DecisionQuestion> questions = new LinkedHashMap<>();
    questions.put("billedTwice", BILLED_TWICE);
    questions.put("team", TEAM);
    questions.put("urgency", URGENCY);
    return questions;
  }

  @Test
  void aRegisteredNameIsAnsweredByItsArtifactAndTheOthersByTheLetters() {
    DecisionArtifact team = artifact(space("team", TEAM), 1.6, "");
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
    DecisionModel model =
        new ModelsSpringAiDecisionModel(
            backend, "scripted", 1.0, ObservationRegistry.NOOP, Map.of("team", team));

    DecisionResponse response = model.call(STATE, allThree());

    ChoiceAnswer answer = response.getChoice("team");
    double[] expected = expected(team);
    List<String> labels = team.space().labels();
    for (int index = 0; index < labels.size(); index++) {
      assertThat(answer.getProbabilities().get(labels.get(index))).isEqualTo(expected[index]);
    }
    assertThat(backend.hiddenReads).isEqualTo(1);

    // The unregistered names are answered exactly as an adapter with no artifacts answers them.
    DecisionResponse lettersOnly =
        new ModelsSpringAiDecisionModel(new ScriptedPrefixBackend(), "scripted")
            .call(STATE, allThree());
    assertThat(response.getYesNo("billedTwice").getProbability())
        .isEqualTo(lettersOnly.getYesNo("billedTwice").getProbability());
    assertThat(response.getScore("urgency").getProbabilities())
        .isEqualTo(lettersOnly.getScore("urgency").getProbabilities());
    assertThat(response.getChoice("team").getProbabilities())
        .isNotEqualTo(lettersOnly.getChoice("team").getProbabilities());

    // One read of the input still serves every question.
    assertThat(response.getMetadata().<Integer>get(ModelsSpringAiDecisionModel.STATE_PREFILLS))
        .isEqualTo(1);
    assertThat(
            response.getMetadata().<Boolean>get(ModelsSpringAiDecisionModel.SHARED_PREFIX_PROVEN))
        .isTrue();
  }

  @Test
  void theResponseSaysWhichPathAnsweredEachQuestion() {
    DecisionModel model =
        new ModelsSpringAiDecisionModel(
            new ScriptedPrefixBackend(),
            "scripted",
            1.0,
            ObservationRegistry.NOOP,
            Map.of("billedTwice", artifact(space("billedTwice", BILLED_TWICE), 1.0, "")));

    DecisionResponse response = model.call(STATE, allThree());

    assertThat(ModelsSpringAiDecisionModel.answerPath(response, "billedTwice"))
        .isEqualTo(AnswerPath.FITTED_ARTIFACT);
    assertThat(ModelsSpringAiDecisionModel.answerPath(response, "team"))
        .isEqualTo(AnswerPath.LETTER_DISTRIBUTION);
    assertThat(ModelsSpringAiDecisionModel.answerPath(response, "urgency"))
        .isEqualTo(AnswerPath.LETTER_DISTRIBUTION);
    // Read through Spring AI's own per-result metadata, not only the helper.
    List<Object> paths = new ArrayList<>();
    response.getResults().forEach(result -> paths.add(result.getMetadata()));
    assertThat(paths)
        .containsExactly(
            AnswerPath.FITTED_ARTIFACT,
            AnswerPath.LETTER_DISTRIBUTION,
            AnswerPath.LETTER_DISTRIBUTION);
    assertThatThrownBy(() -> ModelsSpringAiDecisionModel.answerPath(response, "absent"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("absent");
  }

  @Test
  void aNameRegisteredOnlyUnderAnotherCaseIsRefusedNotAnsweredByTheLetters() {
    // Spring Boot lowercases map keys bound from environment variables, so a registration made as
    // INTEGRALLIS_MODELS_DECISION_ARTIFACTS_BILLEDTWICE arrives as "billedtwice". Answering
    // "billedTwice" by the letters would hide that the artifact never ran.
    DecisionModel model =
        new ModelsSpringAiDecisionModel(
            new ScriptedPrefixBackend(),
            "scripted",
            1.0,
            ObservationRegistry.NOOP,
            Map.of("billedtwice", artifact(space("billedTwice", BILLED_TWICE), 1.0, "")));

    assertThatThrownBy(() -> model.call(STATE, allThree()))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("'billedTwice' is not registered")
        .hasMessageContaining("'billedtwice' is");
  }

  @Test
  void anAdapterWithoutArtifactsReportsTheLetterPathForEveryQuestion() {
    DecisionResponse response =
        new ModelsSpringAiDecisionModel(new ScriptedPrefixBackend()).call(STATE, allThree());

    for (String name : allThree().keySet()) {
      assertThat(ModelsSpringAiDecisionModel.answerPath(response, name))
          .isEqualTo(AnswerPath.LETTER_DISTRIBUTION);
    }
  }

  @Test
  void everyQuestionTypeIsAnsweredByItsArtifactExactly() {
    DecisionArtifact billed = artifact(space("billedTwice", BILLED_TWICE), 0.7, "");
    DecisionArtifact team = artifact(space("team", TEAM), 2.5, "");
    DecisionArtifact urgency = artifact(space("urgency", URGENCY), 1.3, "");
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
    DecisionModel model =
        new ModelsSpringAiDecisionModel(
            backend,
            "scripted",
            1.0,
            ObservationRegistry.NOOP,
            Map.of("billedTwice", billed, "team", team, "urgency", urgency));

    DecisionResponse response = model.call(STATE, allThree());

    assertThat(response.getYesNo("billedTwice").getProbability()).isEqualTo(expected(billed)[1]);
    double[] teamExpected = expected(team);
    assertThat(response.getChoice("team").getProbabilities().values())
        .containsExactly(teamExpected[0], teamExpected[1], teamExpected[2]);
    double[] urgencyExpected = expected(urgency);
    ScoreAnswer score = response.getScore("urgency");
    assertThat(score.getProbabilities())
        .containsExactly(urgencyExpected[0], urgencyExpected[1], urgencyExpected[2]);
    assertThat(score.getValue())
        .isEqualTo(0 * urgencyExpected[0] + 1 * urgencyExpected[1] + 2 * urgencyExpected[2]);
    assertThat(backend.hiddenReads).isEqualTo(3);
  }

  @Test
  void aSingleFittedQuestionReadsTheWholePromptOnce() {
    DecisionArtifact team = artifact(space("team", TEAM), 1.6, "");
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
    DecisionModel model =
        new ModelsSpringAiDecisionModel(
            backend, "scripted", 1.0, ObservationRegistry.NOOP, Map.of("team", team));

    DecisionResponse response = model.call(STATE, Map.of("team", TEAM));

    assertThat(backend.scoredPrompts)
        .containsExactly(STATE + LetterDecisionEvaluator.questionSuffix(team.space()));
    assertThat(response.getChoice("team").getProbabilities().values())
        .containsExactly(expected(team)[0], expected(team)[1], expected(team)[2]);
  }

  @Test
  void theArtifactsTemperatureAppliesAndTheAdaptersDoesNot() {
    AnswerSpace teamSpace = space("team", TEAM);
    DecisionResponse coolArtifactHotAdapter =
        new ModelsSpringAiDecisionModel(
                new ScriptedPrefixBackend(),
                "scripted",
                9.0,
                ObservationRegistry.NOOP,
                Map.of("team", artifact(teamSpace, 1.0, "")))
            .call(STATE, Map.of("team", TEAM));
    DecisionResponse coolArtifactCoolAdapter =
        new ModelsSpringAiDecisionModel(
                new ScriptedPrefixBackend(),
                "scripted",
                1.0,
                ObservationRegistry.NOOP,
                Map.of("team", artifact(teamSpace, 1.0, "")))
            .call(STATE, Map.of("team", TEAM));
    DecisionResponse hotArtifact =
        new ModelsSpringAiDecisionModel(
                new ScriptedPrefixBackend(),
                "scripted",
                1.0,
                ObservationRegistry.NOOP,
                Map.of("team", artifact(teamSpace, 9.0, "")))
            .call(STATE, Map.of("team", TEAM));

    assertThat(coolArtifactHotAdapter.getChoice("team").getProbabilities())
        .isEqualTo(coolArtifactCoolAdapter.getChoice("team").getProbabilities());
    assertThat(hotArtifact.getChoice("team").getProbabilities())
        .isNotEqualTo(coolArtifactCoolAdapter.getChoice("team").getProbabilities());
  }

  @Test
  void aDifferentQuestionUnderARegisteredNameIsRefusedWithTheName() {
    DecisionModel model =
        new ModelsSpringAiDecisionModel(
            new ScriptedPrefixBackend(),
            "scripted",
            1.0,
            ObservationRegistry.NOOP,
            Map.of("team", artifact(space("team", TEAM), 1.0, "")));
    ChoiceQuestion withoutRubric =
        ChoiceQuestion.of(
            "Which team should handle this ticket?", "billing", "shipping", "technical");

    assertThatThrownBy(() -> model.call(STATE, Map.of("team", withoutRubric)))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("'team'")
        .hasMessageContaining("fitted for");
    assertThatThrownBy(() -> model.call(STATE, Map.of("team", BILLED_TWICE)))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("'team'");
  }

  @Test
  void anArtifactIsCheckedAgainstTheFileTheBackendLoaded() throws Exception {
    Path loaded = Files.writeString(temp.resolve("loaded.gguf"), "the weights that were loaded");
    Path other = Files.writeString(temp.resolve("other.gguf"), "some other weights");
    AnswerSpace teamSpace = space("team", TEAM);
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
    backend.weights = loaded;

    DecisionArtifact matching = artifact(teamSpace, 1.0, DecisionArtifact.digestOf(loaded));
    DecisionResponse response =
        new ModelsSpringAiDecisionModel(
                backend, "scripted", 1.0, ObservationRegistry.NOOP, Map.of("team", matching))
            .call(STATE, Map.of("team", TEAM));
    assertThat(ModelsSpringAiDecisionModel.answerPath(response, "team"))
        .isEqualTo(AnswerPath.FITTED_ARTIFACT);

    DecisionArtifact mismatched = artifact(teamSpace, 1.0, DecisionArtifact.digestOf(other));
    assertThatThrownBy(
            () ->
                new ModelsSpringAiDecisionModel(
                    backend, "scripted", 1.0, ObservationRegistry.NOOP, Map.of("team", mismatched)))
        .isInstanceOf(IllegalStateException.class)
        .hasMessageContaining("base mismatch for question 'team'")
        .hasMessageContaining(DecisionArtifact.digestOf(loaded))
        .hasMessageContaining(DecisionArtifact.digestOf(other));
  }

  @Test
  void anArtifactWithADigestOverABackendThatCannotNameItsFileIsRefused() throws Exception {
    Path somewhere = Files.writeString(temp.resolve("base.gguf"), "weights");
    DecisionArtifact pinned =
        artifact(space("team", TEAM), 1.0, DecisionArtifact.digestOf(somewhere));

    assertThatThrownBy(
            () ->
                new ModelsSpringAiDecisionModel(
                    new ScriptedPrefixBackend(),
                    "scripted",
                    1.0,
                    ObservationRegistry.NOOP,
                    Map.of("team", pinned)))
        .isInstanceOf(IllegalStateException.class)
        .hasMessageContaining("'team'")
        .hasMessageContaining("does not name the file it loaded");
  }

  @Test
  void anArtifactOverABackendWithoutHiddenStatesIsRefusedAtConstruction() {
    ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
    backend.hiddenStates = false;

    assertThatThrownBy(
            () ->
                new ModelsSpringAiDecisionModel(
                    backend,
                    "scripted",
                    1.0,
                    ObservationRegistry.NOOP,
                    Map.of("team", artifact(space("team", TEAM), 1.0, ""))))
        .isInstanceOf(IllegalStateException.class)
        .hasMessageContaining("hidden states");
    // Without artifacts such a backend is fine: the letter path never reads a hidden state.
    assertThat(new ModelsSpringAiDecisionModel(backend).call(STATE, Map.of("team", TEAM)))
        .isNotNull();
  }

  @Test
  void aFittedAnswerDoesNotDependOnWhatElseIsAskedWhenTheTokenizerMergesTheBoundary() {
    // Measured on Qwen3 1.7B: " ?" then "\n" encode as one token in the whole prompt, so a state
    // ending in '?' read on its own and then forked gave the fitted head a different hidden state
    // from the one it was harvested on (TREC sealed items moved by up to 0.42).
    String question = "Ticket: was I billed twice?";
    DecisionArtifact team = artifact(space("team", TEAM), 1.6, "");
    ScriptedPrefixBackend together = new ScriptedPrefixBackend();
    together.mergeQuestionNewline = true;
    ScriptedPrefixBackend alone = new ScriptedPrefixBackend();
    alone.mergeQuestionNewline = true;

    DecisionResponse shared =
        new ModelsSpringAiDecisionModel(
                together, "scripted", 1.0, ObservationRegistry.NOOP, Map.of("team", team))
            .call(question, allThree());
    DecisionResponse single =
        new ModelsSpringAiDecisionModel(
                alone, "scripted", 1.0, ObservationRegistry.NOOP, Map.of("team", team))
            .call(question, Map.of("team", TEAM));

    assertThat(shared.getMetadata().<Integer>get(ModelsSpringAiDecisionModel.STATE_PREFILLS))
        .isEqualTo(1);
    assertThat(shared.getChoice("team").getProbabilities())
        .isEqualTo(single.getChoice("team").getProbabilities());
  }
}
