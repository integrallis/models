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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.decisions.AnswerSpace;
import com.integrallis.models.decisions.DecisionArtifact;
import com.integrallis.models.decisions.LogisticHeadTrainer;
import com.integrallis.models.spring.ai.decision.ModelsSpringAiDecisionModel.AnswerPath;
import com.integrallis.models.spring.ai.decision.SealedSetCalibration.Item;
import com.integrallis.models.spring.ai.decision.SealedSetCalibration.Result;
import io.micrometer.observation.ObservationRegistry;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.springframework.ai.decision.DecisionModel;
import org.springframework.ai.decision.DecisionResponse;
import org.springframework.ai.decision.question.ChoiceQuestion;
import org.springframework.ai.decision.question.DecisionQuestion;
import org.springframework.ai.decision.question.YesNoQuestion;

/**
 * The seal-set protocol through Spring AI on a real model and a published labelled corpus.
 *
 * <p>Every item is harvested on the loaded GGUF; {@code TypedEvaluation} fits a head on the train
 * split and its temperature on the calibration split and reads the sealed split once; the sealed
 * items are then asked through Spring AI's {@link DecisionModel}, first on the letter path and then
 * with the released artifact registered under the question's name (its base digest checked against
 * the loaded file). It asserts that the fitted path through Spring reproduces the direct artifact
 * result exactly, and prints the letter-path and fitted ECE beside the majority floor. One corpus
 * and one model: the printed figures describe this run, not the method in general.
 *
 * <p>Corpora, selected with {@code -Dmodels.fixtures.calibrationCorpus}:
 *
 * <ul>
 *   <li>{@code trec} (default): TREC question classification, the 500-question TREC 10 test set (Li
 *       and Roth 2002), {@code https://cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label}, SHA-256
 *       {@value #TREC_SHA256}, at {@code -Dmodels.fixtures.trecLabels};
 *   <li>{@code snips}: the SNIPS 2017 intent validation sets, {@code validate_<Intent>.json} for
 *       the seven intents from {@code github.com/sonos/nlu-benchmark}, in the directory {@code
 *       -Dmodels.fixtures.snipsDirectory}.
 * </ul>
 *
 * <p>The option descriptions are the rubrics the routing-accuracy experiment wrote from each
 * corpus's class definitions. Skipped when the model or the corpus is absent. Run with {@code
 * ./gradlew :models-spring-ai:decisionCalibrationIntegrationTest}.
 */
@Tag("integration")
class RealModelSealedSetCalibrationIntegrationTest {

  static final String TREC_SHA256 =
      "033f22c028c2bbba9ca682f68ffe204dc1aa6e1cf35dd6207f2d4ca67f0d0e8e";

  private static final String MODEL_FILE =
      System.getProperty("models.fixtures.decisionModel", "Qwen3-1.7B-Q8_0.gguf");

  /** The trainer settings the repository's release tools use. */
  private static final LogisticHeadTrainer TRAINER = new LogisticHeadTrainer(400, 0.1, 1.0);

  private static final long SEED = 20261128L;

  private static Path model() {
    return Path.of(
        System.getProperty(
            "models.fixtures.directory",
            Path.of(System.getProperty("user.home"), ".jvllm", "models").toString()),
        MODEL_FILE);
  }

  /** A corpus: its question, and its items in file order, splits not yet assigned. */
  private record Corpus(String name, ChoiceQuestion question, List<String[]> textAndLabel) {}

  private static Corpus trec(Path file) throws IOException {
    String digest = DecisionArtifact.digestOf(file);
    assertThat(digest).as("TREC_10.label digest").isEqualTo(TREC_SHA256);
    ChoiceQuestion question =
        ChoiceQuestion.builder()
            .text("What kind of answer does this question ask for?")
            .option("ABBR", "the answer is an abbreviation or what an abbreviation stands for")
            .option(
                "DESC",
                "the answer is a description, a definition, a reason or a manner of doing"
                    + " something")
            .option(
                "ENTY",
                "the answer is a thing: an animal, a colour, a product, a technique, a word, an"
                    + " event")
            .option("HUM", "the answer is a person, a group of people or an organisation")
            .option("LOC", "the answer is a place: a city, a country, a mountain, an address")
            .option(
                "NUM",
                "the answer is a number: a count, a date, a distance, a price, a period, a"
                    + " percentage")
            .build();
    List<String[]> rows = new ArrayList<>();
    // The file is ISO-8859-1 in the original distribution; read it as such.
    for (String line : Files.readAllLines(file, StandardCharsets.ISO_8859_1)) {
      if (line.isBlank()) {
        continue;
      }
      int colon = line.indexOf(':');
      int space = line.indexOf(' ');
      rows.add(new String[] {line.substring(space + 1).strip(), line.substring(0, colon)});
    }
    return new Corpus("trec", question, rows);
  }

  private static Corpus snips(Path directory) throws IOException {
    Map<String, String> rubric = new LinkedHashMap<>();
    rubric.put("AddToPlaylist", "the speaker wants a song, album or artist added to a playlist");
    rubric.put(
        "BookRestaurant", "the speaker wants a table, reservation or booking at a place to eat");
    rubric.put(
        "GetWeather",
        "the speaker asks about weather, forecast, temperature or conditions somewhere");
    rubric.put(
        "PlayMusic", "the speaker wants music played now, by artist, song, album or station");
    rubric.put("RateBook", "the speaker gives a book a rating, a number of stars or points");
    rubric.put(
        "SearchCreativeWork",
        "the speaker is looking for a specific work such as a film, show, book, song or painting");
    rubric.put(
        "SearchScreeningEvent",
        "the speaker is looking for a film showing, cinema times or a screening nearby");
    ChoiceQuestion question =
        ChoiceQuestion.builder()
            .text("Which label describes this request?")
            .options(rubric)
            .build();
    ObjectMapper json = new ObjectMapper();
    List<String[]> rows = new ArrayList<>();
    for (String intent : rubric.keySet()) {
      JsonNode root = json.readTree(directory.resolve("validate_" + intent + ".json").toFile());
      for (JsonNode example : root.get(intent)) {
        StringBuilder text = new StringBuilder();
        for (JsonNode chunk : example.get("data")) {
          text.append(chunk.get("text").asText());
        }
        rows.add(new String[] {text.toString().strip(), intent});
      }
    }
    return new Corpus("snips", question, rows);
  }

  /** Seeded shuffle, then 60% train, 20% calibration, 20% sealed. */
  private static List<Item> items(Corpus corpus, AnswerSpace space, int limit) {
    List<String[]> rows = new ArrayList<>(corpus.textAndLabel());
    Collections.shuffle(rows, new Random(SEED));
    if (limit > 0 && limit < rows.size()) {
      rows = rows.subList(0, limit);
    }
    List<Item> items = new ArrayList<>(rows.size());
    for (int index = 0; index < rows.size(); index++) {
      String split =
          switch (index % 10) {
            case 6, 7 -> "calibration";
            case 8, 9 -> "sealed";
            default -> "train";
          };
      int outcome = space.labels().indexOf(rows.get(index)[1]);
      assertThat(outcome).as("label " + rows.get(index)[1]).isNotNegative();
      items.add(new Item(corpus.name() + "-" + index, split, rows.get(index)[0], outcome));
    }
    return items;
  }

  @Test
  void theFittedPathThroughSpringReproducesTheSealedSplitOnARealModel() throws Exception {
    Path model = model();
    assumeTrue(Files.isRegularFile(model), "no model fixture at " + model);
    String corpusName = System.getProperty("models.fixtures.calibrationCorpus", "trec");
    Corpus corpus;
    if (corpusName.equals("snips")) {
      Path directory = Path.of(System.getProperty("models.fixtures.snipsDirectory", "absent"));
      assumeTrue(Files.isDirectory(directory), "no SNIPS directory at " + directory);
      corpus = snips(directory);
    } else {
      Path file = Path.of(System.getProperty("models.fixtures.trecLabels", "absent"));
      assumeTrue(Files.isRegularFile(file), "no TREC_10.label at " + file);
      corpus = trec(file);
    }
    int limit = Integer.getInteger("models.fixtures.calibrationLimit", 0);
    String name = "answerType";

    try (PureJavaBackend backend = PureJavaBackend.load(model)) {
      AnswerSpace space = ModelsSpringAiDecisionModel.answerSpace(name, corpus.question());
      List<Item> items = items(corpus, space, limit);
      String digest = DecisionArtifact.digestOf(model);
      long start = System.nanoTime();
      Result result =
          SealedSetCalibration.run(
              backend, corpus.name(), name, corpus.question(), items, TRAINER, MODEL_FILE, digest);
      System.out.printf(
          "REAL-CALIBRATION model=%s sha256=%s corpus=%s items=%d%n  %s%n  wall %.1f s%n",
          MODEL_FILE,
          digest,
          corpus.name(),
          items.size(),
          result.summary(corpus.name()),
          (System.nanoTime() - start) / 1e9);

      assertThat(result.identicalItems()).isEqualTo(result.sealed());
      assertThat(result.fittedEce()).isEqualTo(result.directEce());
      assertThat(result.fittedAccuracy()).isEqualTo(result.directAccuracy());
      assertThat(result.fittedPathsReported()).isEqualTo(result.sealed());

      // The same artifact asked beside a letter question: the input is read once and the fitted
      // question forks it. Reported, not asserted equal: a forked read and a whole-prompt read are
      // different backend calls, and whether they agree bit for bit is the backend's property.
      DecisionModel shared =
          new ModelsSpringAiDecisionModel(
              backend, MODEL_FILE, 1.0, ObservationRegistry.NOOP, Map.of(name, result.artifact()));
      YesNoQuestion aboutAPerson = YesNoQuestion.of("Is this about a person?");
      int identical = 0;
      int sealed = 0;
      double maxDifference = 0;
      for (Item item : items) {
        if (!item.split().equals("sealed")) {
          continue;
        }
        sealed++;
        Map<String, DecisionQuestion> questions = new LinkedHashMap<>();
        questions.put(name, corpus.question());
        questions.put("person", aboutAPerson);
        DecisionResponse response = shared.call(item.text(), questions);
        assertThat(ModelsSpringAiDecisionModel.answerPath(response, name))
            .isEqualTo(AnswerPath.FITTED_ARTIFACT);
        assertThat(ModelsSpringAiDecisionModel.answerPath(response, "person"))
            .isEqualTo(AnswerPath.LETTER_DISTRIBUTION);
        double[] direct =
            result
                .artifact()
                .decide(SealedSetCalibration.directHidden(backend, item.text(), space))
                .probabilities();
        boolean same = true;
        for (int label = 0; label < space.size(); label++) {
          double viaSpring =
              response.getChoice(name).getProbabilities().get(space.labels().get(label));
          maxDifference = Math.max(maxDifference, Math.abs(viaSpring - direct[label]));
          same &= Double.doubleToLongBits(viaSpring) == Double.doubleToLongBits(direct[label]);
        }
        identical += same ? 1 : 0;
      }
      System.out.printf(
          "REAL-CALIBRATION shared-prefix arm (fitted + letter question per call): identical"
              + " %d/%d, max |diff| %.3g, shared prefix supported %s%n",
          identical, sealed, maxDifference, backend.supportsSharedPrefixes());
      assertThat(maxDifference).as("shared-prefix arm max |diff|").isLessThan(1e-4);
    }
  }
}
