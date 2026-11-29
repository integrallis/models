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
package com.integrallis.models.spring.boot.decision;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.models.decisions.AnswerSpace;
import com.integrallis.models.decisions.DecisionArtifact;
import com.integrallis.models.decisions.FeatureStandardizer;
import com.integrallis.models.decisions.LinearDecisionHead;
import com.integrallis.models.decisions.Noul;
import com.integrallis.models.spring.ai.decision.ModelsSpringAiDecisionModel;
import com.integrallis.models.spring.ai.decision.ModelsSpringAiDecisionModel.AnswerPath;
import com.integrallis.models.spring.boot.ModelsAutoConfiguration;
import io.micrometer.observation.ObservationRegistry;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.ai.decision.DecisionModel;
import org.springframework.ai.decision.DecisionResponse;
import org.springframework.ai.decision.question.ChoiceQuestion;
import org.springframework.ai.decision.question.DecisionQuestion;
import org.springframework.ai.decision.question.YesNoQuestion;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

/**
 * {@code integrallis.models.decision.artifacts.<question-name>=<path>}: the file is read at
 * startup, checked against the backend's weights, and its question is answered by the artifact
 * through the auto-configured {@link DecisionModel}, exactly as the adapter answers it when built
 * by hand.
 */
@Tag("unit")
class ModelsDecisionArtifactsAutoConfigurationTest {

  private static final String INPUT = "Ticket: billed twice in March, wants one charge refunded.";

  private static final YesNoQuestion BILLED_TWICE =
      YesNoQuestion.of("Was the customer billed more than once?");

  private static final ChoiceQuestion TEAM =
      ChoiceQuestion.builder()
          .text("Which team should handle this ticket?")
          .option("billing", "charges and refunds")
          .option("shipping", "deliveries")
          .build();

  private final ApplicationContextRunner runner =
      new ApplicationContextRunner()
          .withConfiguration(
              AutoConfigurations.of(
                  ModelsAutoConfiguration.class, ModelsDecisionAutoConfiguration.class));

  @TempDir Path temp;

  private static Map<String, DecisionQuestion> questions(String yesNoName) {
    Map<String, DecisionQuestion> questions = new LinkedHashMap<>();
    questions.put(yesNoName, BILLED_TWICE);
    questions.put("team", TEAM);
    return questions;
  }

  /** An artifact for {@link #BILLED_TWICE} over the scripted hidden state. */
  private static DecisionArtifact billedTwiceArtifact(String digest) {
    AnswerSpace space = new Noul(BILLED_TWICE.getText());
    float[][] rows = new float[12][];
    for (int row = 0; row < rows.length; row++) {
      rows[row] = ScriptedPrefixBackend.hiddenAfter("row " + row);
    }
    double[][] weights = new double[2][ScriptedPrefixBackend.HIDDEN];
    for (int lane = 0; lane < ScriptedPrefixBackend.HIDDEN; lane++) {
      weights[0][lane] = Math.sin(lane);
      weights[1][lane] = Math.cos(lane);
    }
    return new DecisionArtifact(
        space,
        FeatureStandardizer.fit(rows),
        new LinearDecisionHead(space, weights, new double[] {0.0, 0.3}),
        1.8,
        "scripted-base",
        digest);
  }

  private Path written(DecisionArtifact artifact) throws Exception {
    Path file = Files.createTempFile(temp, "artifact", ".idsn");
    artifact.write(file);
    return file;
  }

  @Test
  void aConfiguredArtifactAnswersItsQuestionExactlyAsTheAdapterDoes() throws Exception {
    DecisionArtifact artifact = billedTwiceArtifact("");
    Path file = written(artifact);

    runner
        .withBean(ScriptedPrefixBackend.class, ScriptedPrefixBackend::new)
        .withPropertyValues(
            "integrallis.models.decision.enabled=true",
            "integrallis.models.decision.artifacts.billedTwice=" + file)
        .run(
            context -> {
              DecisionResponse viaBoot =
                  context.getBean(DecisionModel.class).call(INPUT, questions("billedTwice"));
              DecisionResponse byHand =
                  new ModelsSpringAiDecisionModel(
                          new ScriptedPrefixBackend(),
                          "scripted",
                          1.0,
                          ObservationRegistry.NOOP,
                          Map.of("billedTwice", DecisionArtifact.read(file)))
                      .call(INPUT, questions("billedTwice"));
              DecisionResponse lettersOnly =
                  new ModelsSpringAiDecisionModel(new ScriptedPrefixBackend())
                      .call(INPUT, questions("billedTwice"));

              assertThat(ModelsSpringAiDecisionModel.answerPath(viaBoot, "billedTwice"))
                  .isEqualTo(AnswerPath.FITTED_ARTIFACT);
              assertThat(ModelsSpringAiDecisionModel.answerPath(viaBoot, "team"))
                  .isEqualTo(AnswerPath.LETTER_DISTRIBUTION);
              assertThat(viaBoot.getYesNo("billedTwice").getProbability())
                  .isEqualTo(byHand.getYesNo("billedTwice").getProbability())
                  .isNotEqualTo(lettersOnly.getYesNo("billedTwice").getProbability());
              assertThat(viaBoot.getChoice("team").getProbabilities())
                  .isEqualTo(lettersOnly.getChoice("team").getProbabilities());
            });
  }

  @Test
  void aQuestionNameWithADotIsKeptByTheBracketForm() throws Exception {
    Path file = written(billedTwiceArtifact(""));

    runner
        .withBean(ScriptedPrefixBackend.class, ScriptedPrefixBackend::new)
        .withPropertyValues(
            "integrallis.models.decision.enabled=true",
            "integrallis.models.decision.artifacts[ticket.billed-twice]=" + file)
        .run(
            context -> {
              DecisionResponse response =
                  context
                      .getBean(DecisionModel.class)
                      .call(INPUT, questions("ticket.billed-twice"));
              assertThat(ModelsSpringAiDecisionModel.answerPath(response, "ticket.billed-twice"))
                  .isEqualTo(AnswerPath.FITTED_ARTIFACT);
            });
  }

  @Test
  void withoutTheArtifactsPropertyEveryQuestionTakesTheLetterPath() {
    runner
        .withBean(ScriptedPrefixBackend.class, ScriptedPrefixBackend::new)
        .withPropertyValues("integrallis.models.decision.enabled=true")
        .run(
            context -> {
              DecisionResponse response =
                  context.getBean(DecisionModel.class).call(INPUT, questions("billedTwice"));
              assertThat(ModelsSpringAiDecisionModel.answerPath(response, "billedTwice"))
                  .isEqualTo(AnswerPath.LETTER_DISTRIBUTION);
              assertThat(ModelsSpringAiDecisionModel.answerPath(response, "team"))
                  .isEqualTo(AnswerPath.LETTER_DISTRIBUTION);
            });
  }

  @Test
  void anUnreadableArtifactFailsStartupNamingTheProperty() throws Exception {
    Path notAnArtifact = Files.writeString(temp.resolve("notes.txt"), "not an artifact");

    runner
        .withBean(ScriptedPrefixBackend.class, ScriptedPrefixBackend::new)
        .withPropertyValues(
            "integrallis.models.decision.enabled=true",
            "integrallis.models.decision.artifacts.billedTwice=" + notAnArtifact)
        .run(
            context ->
                assertThat(context)
                    .hasFailed()
                    .getFailure()
                    .rootCause()
                    .hasMessageContaining("is not a decision artifact"));
    runner
        .withBean(ScriptedPrefixBackend.class, ScriptedPrefixBackend::new)
        .withPropertyValues(
            "integrallis.models.decision.enabled=true",
            "integrallis.models.decision.artifacts.billedTwice=" + notAnArtifact)
        .run(
            context ->
                assertThat(context)
                    .getFailure()
                    .hasStackTraceContaining("integrallis.models.decision.artifacts.billedTwice="));
  }

  @Test
  void anArtifactFittedAgainstAnotherBaseFailsStartup() throws Exception {
    Path loaded = Files.writeString(temp.resolve("loaded.gguf"), "the weights that were loaded");
    Path other = Files.writeString(temp.resolve("other.gguf"), "other weights");
    Path mismatched = written(billedTwiceArtifact(DecisionArtifact.digestOf(other)));
    Path matching = written(billedTwiceArtifact(DecisionArtifact.digestOf(loaded)));

    runner
        .withBean(
            ScriptedPrefixBackend.class,
            () -> {
              ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
              backend.weights = loaded;
              return backend;
            })
        .withPropertyValues(
            "integrallis.models.decision.enabled=true",
            "integrallis.models.decision.artifacts.billedTwice=" + mismatched)
        .run(
            context ->
                assertThat(context)
                    .hasFailed()
                    .getFailure()
                    .rootCause()
                    .hasMessageContaining("base mismatch for question 'billedTwice'"));
    runner
        .withBean(
            ScriptedPrefixBackend.class,
            () -> {
              ScriptedPrefixBackend backend = new ScriptedPrefixBackend();
              backend.weights = loaded;
              return backend;
            })
        .withPropertyValues(
            "integrallis.models.decision.enabled=true",
            "integrallis.models.decision.artifacts.billedTwice=" + matching)
        .run(context -> assertThat(context).hasNotFailed().hasSingleBean(DecisionModel.class));
  }
}
