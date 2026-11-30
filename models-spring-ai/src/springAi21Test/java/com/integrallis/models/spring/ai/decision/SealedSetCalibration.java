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

import com.integrallis.models.api.InferenceSession;
import com.integrallis.models.api.SharedPrefixInferenceBackend;
import com.integrallis.models.decisions.AnswerSpace;
import com.integrallis.models.decisions.Calibration;
import com.integrallis.models.decisions.DecisionArtifact;
import com.integrallis.models.decisions.HarvestRecord;
import com.integrallis.models.decisions.LetterDecisionEvaluator;
import com.integrallis.models.decisions.LogisticHeadTrainer;
import com.integrallis.models.decisions.Noul;
import com.integrallis.models.decisions.NoulEvaluation;
import com.integrallis.models.decisions.TypedEvaluation;
import com.integrallis.models.decisions.TypedRecord;
import io.micrometer.observation.ObservationRegistry;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.springframework.ai.decision.DecisionModel;
import org.springframework.ai.decision.DecisionResponse;
import org.springframework.ai.decision.answer.ChoiceAnswer;
import org.springframework.ai.decision.question.ChoiceQuestion;
import org.springframework.ai.decision.question.DecisionQuestion;
import org.springframework.ai.decision.question.YesNoQuestion;

/**
 * The seal-set protocol of {@code models-decisions}, run through Spring AI.
 *
 * <p>Every item is harvested the direct way: one session reads the item's text followed by the
 * question's {@link LetterDecisionEvaluator#questionSuffix suffix}, and the final hidden state is
 * kept. {@link NoulEvaluation} (yes/no) or {@link TypedEvaluation} (choice) fits the head on the
 * train split, its temperature on the calibration split, and reads the sealed split once through
 * the artifact; its report is the direct result. The sealed items are then asked through Spring
 * AI's {@link DecisionModel} twice: once with the question unregistered (the letter path, what the
 * adapter answers without the opt-in) and once with the artifact registered under the question's
 * name. The expected calibration error is computed from the Spring answers with the definition the
 * evaluation uses, so the fitted Spring figure can be compared with the direct one exactly.
 */
final class SealedSetCalibration {

  /** Bins used by {@code NoulEvaluation} and {@code TypedEvaluation}. */
  static final int BINS = 15;

  /**
   * When set, the sealed items' Spring answers are written to this file as TSV, one row per item,
   * so that a confidence interval on the ECE difference can be computed from the run's own items.
   */
  static final String ITEMS_OUT_PROPERTY = "models.fixtures.calibrationItemsOut";

  /** One labelled item: its text, its split, and the index of its correct label. */
  record Item(String id, String split, String text, int outcome) {}

  /**
   * What one run measured.
   *
   * @param sealed sealed items
   * @param majorityFloor share of the most common sealed outcome
   * @param letterAccuracy accuracy of the letter path on the sealed split, through Spring
   * @param letterEce ECE of the letter path on the sealed split, through Spring
   * @param directAccuracy accuracy of the artifact on the sealed split, as the evaluation reports
   *     it
   * @param directEce ECE of the artifact on the sealed split, as the evaluation reports it
   * @param fittedAccuracy accuracy of the fitted path on the sealed split, through Spring
   * @param fittedEce ECE of the fitted path on the sealed split, through Spring
   * @param temperature the fitted temperature
   * @param identicalItems sealed items whose Spring probabilities equal the direct ones bit for bit
   * @param maxAbsDifference largest absolute difference between a Spring and a direct probability
   * @param fittedPathsReported sealed answers whose metadata says the fitted artifact answered
   * @param artifact the artifact the evaluation released
   */
  record Result(
      int sealed,
      double majorityFloor,
      double letterAccuracy,
      double letterEce,
      double directAccuracy,
      double directEce,
      double fittedAccuracy,
      double fittedEce,
      double temperature,
      int identicalItems,
      double maxAbsDifference,
      int fittedPathsReported,
      DecisionArtifact artifact) {

    String summary(String corpus) {
      return String.format(
          "%s: sealed n=%d floor=%.4f | letter path acc=%.4f ECE=%.4f | fitted direct acc=%.4f"
              + " ECE=%.6f T=%.4f | fitted via Spring acc=%.4f ECE=%.6f | identical %d/%d,"
              + " max |diff| %.3g, fitted path reported %d/%d",
          corpus,
          sealed,
          majorityFloor,
          letterAccuracy,
          letterEce,
          directAccuracy,
          directEce,
          temperature,
          fittedAccuracy,
          fittedEce,
          identicalItems,
          sealed,
          maxAbsDifference,
          fittedPathsReported,
          sealed);
    }
  }

  private SealedSetCalibration() {}

  /** The direct harvest: one session, the whole prompt, its final hidden state. */
  static float[] directHidden(
      SharedPrefixInferenceBackend backend, String text, AnswerSpace space) {
    int[] prompt = backend.tokenizer().encode(text + LetterDecisionEvaluator.questionSuffix(space));
    try (InferenceSession session = backend.openSession()) {
      return backend.prefillHiddenState(session, prompt, 0);
    }
  }

  /**
   * Runs the protocol for one question over one corpus.
   *
   * @param question a {@link YesNoQuestion} (outcome 1 is yes) or a {@link ChoiceQuestion}
   */
  static Result run(
      SharedPrefixInferenceBackend backend,
      String corpus,
      String name,
      DecisionQuestion question,
      List<Item> items,
      LogisticHeadTrainer trainer,
      String baseModel,
      String baseDigest) {
    AnswerSpace space = ModelsSpringAiDecisionModel.answerSpace(name, question);
    List<Item> sealedItems = new ArrayList<>();
    for (Item item : items) {
      if (item.split().equals("sealed")) {
        sealedItems.add(item);
      }
    }

    DecisionModel letters = new ModelsSpringAiDecisionModel(backend, "letters");
    double[][] letterProbabilities = askAll(letters, name, question, space, sealedItems);

    // Harvest and evaluate the direct way. The sealed split is read once, here.
    double[][] directProbabilities = new double[sealedItems.size()][];
    double directEce;
    double directAccuracy;
    double temperature;
    DecisionArtifact artifact;
    boolean binary = space instanceof Noul;
    List<float[]> hidden = new ArrayList<>(items.size());
    for (Item item : items) {
      hidden.add(directHidden(backend, item.text(), space));
    }
    if (binary) {
      List<HarvestRecord> records = new ArrayList<>();
      for (int index = 0; index < items.size(); index++) {
        Item item = items.get(index);
        records.add(
            new HarvestRecord(
                item.id(), item.split(), item.outcome() == 1, false, false, 0L, hidden.get(index)));
      }
      NoulEvaluation evaluation =
          new NoulEvaluation(corpus, space, records, trainer, baseModel, baseDigest);
      var report = evaluation.scoreSealedOnce();
      artifact = evaluation.artifact();
      directEce = report.expectedCalibrationError();
      directAccuracy = report.headAccuracy();
      temperature = report.temperature();
    } else {
      List<TypedRecord> records = new ArrayList<>();
      for (int index = 0; index < items.size(); index++) {
        Item item = items.get(index);
        records.add(
            new TypedRecord(item.id(), item.split(), item.outcome(), false, hidden.get(index)));
      }
      TypedEvaluation evaluation =
          new TypedEvaluation(corpus, space, records, trainer, baseModel, baseDigest);
      var report = evaluation.scoreSealedOnce();
      artifact = evaluation.artifact();
      directEce = report.expectedCalibrationError();
      directAccuracy = report.accuracy();
      temperature = report.temperature();
    }
    int sealedIndex = 0;
    for (int index = 0; index < items.size(); index++) {
      if (items.get(index).split().equals("sealed")) {
        directProbabilities[sealedIndex++] = artifact.decide(hidden.get(index)).probabilities();
      }
    }

    ModelsSpringAiDecisionModel fittedModel =
        new ModelsSpringAiDecisionModel(
            backend, "fitted", 1.0, ObservationRegistry.NOOP, Map.of(name, artifact));
    int[] fittedPaths = new int[1];
    double[][] fittedProbabilities =
        askAll(fittedModel, name, question, space, sealedItems, fittedPaths);

    int identical = 0;
    double maxDifference = 0;
    for (int index = 0; index < sealedItems.size(); index++) {
      boolean same = true;
      for (int label = 0; label < space.size(); label++) {
        // A yes/no answer carries p(yes) only, so only that lane is compared for it.
        if (binary && label == 0) {
          continue;
        }
        double difference =
            Math.abs(fittedProbabilities[index][label] - directProbabilities[index][label]);
        maxDifference = Math.max(maxDifference, difference);
        same &=
            Double.doubleToLongBits(fittedProbabilities[index][label])
                == Double.doubleToLongBits(directProbabilities[index][label]);
      }
      identical += same ? 1 : 0;
    }

    String itemsOut = System.getProperty(ITEMS_OUT_PROPERTY);
    if (itemsOut != null && !itemsOut.isBlank()) {
      writeItems(
          Path.of(itemsOut), corpus, sealedItems, letterProbabilities, fittedProbabilities, binary);
    }

    int[] perOutcome = new int[space.size()];
    for (Item item : sealedItems) {
      perOutcome[item.outcome()]++;
    }
    int majority = 0;
    for (int count : perOutcome) {
      majority = Math.max(majority, count);
    }

    return new Result(
        sealedItems.size(),
        (double) majority / sealedItems.size(),
        accuracy(letterProbabilities, sealedItems, binary),
        ece(letterProbabilities, sealedItems, binary),
        directAccuracy,
        directEce,
        accuracy(fittedProbabilities, sealedItems, binary),
        ece(fittedProbabilities, sealedItems, binary),
        temperature,
        identical,
        maxDifference,
        fittedPaths[0],
        artifact);
  }

  /**
   * One TSV row per sealed item, in sealed order: the outcome, then for the letter path and the
   * fitted path the predicted label, the confidence {@link #ece} bins, whether it was correct, and
   * the full probability vector. The confidences are the exact values the ECE is computed from.
   */
  private static void writeItems(
      Path file,
      String corpus,
      List<Item> sealedItems,
      double[][] letterProbabilities,
      double[][] fittedProbabilities,
      boolean binary) {
    StringBuilder tsv =
        new StringBuilder(
            "corpus\tid\toutcome\tletter_predicted\tletter_confidence\tletter_correct"
                + "\tfitted_predicted\tfitted_confidence\tfitted_correct\tletter_probabilities"
                + "\tfitted_probabilities\n");
    for (int index = 0; index < sealedItems.size(); index++) {
      Item item = sealedItems.get(index);
      tsv.append(corpus).append('\t').append(item.id()).append('\t').append(item.outcome());
      for (double[] p : new double[][] {letterProbabilities[index], fittedProbabilities[index]}) {
        int predicted = predicted(p, binary);
        double confidence = binary ? Math.max(p[1], 1.0 - p[1]) : p[predicted];
        tsv.append('\t')
            .append(predicted)
            .append('\t')
            .append(Double.toString(confidence))
            .append('\t')
            .append(predicted == item.outcome());
      }
      for (double[] p : new double[][] {letterProbabilities[index], fittedProbabilities[index]}) {
        tsv.append('\t');
        for (int label = 0; label < p.length; label++) {
          tsv.append(label == 0 ? "" : ",").append(Double.toString(p[label]));
        }
      }
      tsv.append('\n');
    }
    try {
      Path parent = file.toAbsolutePath().getParent();
      if (parent != null) {
        Files.createDirectories(parent);
      }
      Files.writeString(file, tsv, StandardCharsets.UTF_8);
    } catch (IOException failure) {
      throw new UncheckedIOException("could not write " + file, failure);
    }
  }

  private static double[][] askAll(
      DecisionModel model,
      String name,
      DecisionQuestion question,
      AnswerSpace space,
      List<Item> sealedItems) {
    return askAll(model, name, question, space, sealedItems, new int[1]);
  }

  /** Asks every sealed item through Spring AI and reads the answers back as label probabilities. */
  private static double[][] askAll(
      DecisionModel model,
      String name,
      DecisionQuestion question,
      AnswerSpace space,
      List<Item> sealedItems,
      int[] fittedPaths) {
    double[][] probabilities = new double[sealedItems.size()][];
    for (int index = 0; index < sealedItems.size(); index++) {
      DecisionResponse response = model.call(sealedItems.get(index).text(), Map.of(name, question));
      if (ModelsSpringAiDecisionModel.answerPath(response, name)
          == ModelsSpringAiDecisionModel.AnswerPath.FITTED_ARTIFACT) {
        fittedPaths[0]++;
      }
      if (space instanceof Noul) {
        double yes = response.getYesNo(name).getProbability();
        probabilities[index] = new double[] {1.0 - yes, yes};
      } else {
        ChoiceAnswer answer = response.getChoice(name);
        double[] perLabel = new double[space.size()];
        for (int label = 0; label < space.size(); label++) {
          perLabel[label] = answer.getProbabilities().get(space.labels().get(label));
        }
        probabilities[index] = perLabel;
      }
    }
    return probabilities;
  }

  /** The evaluation's own definitions: p(yes) at 0.5 for yes/no, the first maximum otherwise. */
  private static int predicted(double[] probabilities, boolean binary) {
    if (binary) {
      return probabilities[1] >= 0.5 ? 1 : 0;
    }
    int best = 0;
    for (int label = 1; label < probabilities.length; label++) {
      if (probabilities[label] > probabilities[best]) {
        best = label;
      }
    }
    return best;
  }

  private static double accuracy(double[][] probabilities, List<Item> items, boolean binary) {
    int hits = 0;
    for (int index = 0; index < items.size(); index++) {
      hits += predicted(probabilities[index], binary) == items.get(index).outcome() ? 1 : 0;
    }
    return (double) hits / items.size();
  }

  private static double ece(double[][] probabilities, List<Item> items, boolean binary) {
    double[] confidences = new double[items.size()];
    boolean[] correct = new boolean[items.size()];
    for (int index = 0; index < items.size(); index++) {
      double[] p = probabilities[index];
      int predicted = predicted(p, binary);
      correct[index] = predicted == items.get(index).outcome();
      // NoulEvaluation: max(p, 1 - p) of p(yes); TypedEvaluation: the predicted label's
      // probability.
      confidences[index] = binary ? Math.max(p[1], 1.0 - p[1]) : p[predicted];
    }
    return Calibration.expectedCalibrationError(confidences, correct, BINS);
  }
}
