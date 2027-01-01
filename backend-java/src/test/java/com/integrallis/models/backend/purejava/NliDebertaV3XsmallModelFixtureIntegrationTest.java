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
package com.integrallis.models.backend.purejava;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRegistry;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRequirement;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;

/**
 * The N-label DeBERTa head on cross-encoder/nli-deberta-v3-xsmall against Transformers (#355).
 *
 * <p>Protocol, fixed set and tolerance were committed before any score was collected: {@code
 * benchmark-results/nli/nli-deberta-v3-xsmall/README.md}. The oracle is that directory's {@code
 * transformers-reference.json}. {@code -Dmodels.nliDeberta.report=FILE} writes this run's logits.
 */
@Tag("model-fixture")
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class NliDebertaV3XsmallModelFixtureIntegrationTest {

  private static final Path EVIDENCE =
      Path.of("..", "benchmark-results", "nli", "nli-deberta-v3-xsmall");
  private static final double LOGIT_TOLERANCE = 0.001;

  private Path directory;
  private SafetensorsPairClassifier classifier;
  private List<String[]> pairs;
  private List<String> referenceLabels;
  private List<Map<String, Object>> reference;

  @BeforeAll
  void load() throws IOException {
    directory =
        ModelFixtureRegistry.fromClasspath()
            .resolve(
                ModelFixtureRequirement.of("hf://cross-encoder/nli-deberta-v3-xsmall")
                    .variant("model"))
            .orElseThrow()
            .localPath()
            .orElseThrow()
            .getParent();
    classifier = SafetensorsPairClassifier.load(directory);
    pairs = new ArrayList<>();
    for (Object entry : list(map(read(EVIDENCE.resolve("pairs.json"))).get("pairs"))) {
      Map<String, Object> pair = map(entry);
      pairs.add(new String[] {(String) pair.get("premise"), (String) pair.get("hypothesis")});
    }
    Map<String, Object> oracle = map(read(EVIDENCE.resolve("transformers-reference.json")));
    referenceLabels = new ArrayList<>();
    for (Object label : list(oracle.get("labels"))) {
      referenceLabels.add((String) label);
    }
    reference = new ArrayList<>();
    for (Object row : list(oracle.get("pairs"))) {
      reference.add(map(row));
    }
    assertThat(reference).hasSameSizeAs(pairs);
  }

  @AfterAll
  void close() {
    if (classifier != null) {
      classifier.close();
    }
  }

  @Test
  void theLabelsAreTheConfigsId2LabelInIndexOrder() {
    assertThat(classifier.labels()).containsExactlyElementsOf(referenceLabels);
    assertThat(classifier.labels()).containsExactly("contradiction", "entailment", "neutral");
  }

  @Test
  void everyPairsTokensEqualTransformersIncludingTheTruncatedOne() {
    for (int index = 0; index < pairs.size(); index++) {
      assertThat(classifier.tokens(pairs.get(index)[0], pairs.get(index)[1]))
          .as("pair %d", index)
          .containsExactly(ints(reference.get(index).get("tokens")));
    }
    Map<String, Object> last = reference.get(reference.size() - 1);
    assertThat(((Number) last.get("untruncatedTokens")).intValue()).isGreaterThan(512);
  }

  @Test
  void everyLogitIsWithinTheFrozenToleranceAndEveryPredictionIsTransformers() throws IOException {
    double maximum = 0;
    double total = 0;
    int count = 0;
    StringBuilder report = new StringBuilder("{\"tolerance\":" + LOGIT_TOLERANCE + ",\"pairs\":[");
    List<float[]> all = new ArrayList<>();
    for (int index = 0; index < pairs.size(); index++) {
      float[] ours = classifier.logits(pairs.get(index)[0], pairs.get(index)[1]);
      all.add(ours);
      double[] theirs = doubles(reference.get(index).get("logits"));
      report.append(index == 0 ? "" : ",").append("{\"ours\":[");
      for (int label = 0; label < ours.length; label++) {
        double difference = Math.abs(ours[label] - theirs[label]);
        maximum = Math.max(maximum, difference);
        total += difference;
        count++;
        report.append(label == 0 ? "" : ",").append(Float.toString(ours[label]));
      }
      report.append("],\"prediction\":\"").append(classifier.labels().get(argmax(ours)));
      report.append("\"}");
    }
    report.append(
        String.format(
            Locale.ROOT,
            "],\"logits\":%d,\"maxAbsDiff\":%.9f,\"meanAbsDiff\":%.9f}\n",
            count,
            maximum,
            total / count));
    String output = System.getProperty("models.nliDeberta.report");
    if (output != null) {
      Files.writeString(Path.of(output), report.toString(), StandardCharsets.UTF_8);
    }

    for (int index = 0; index < pairs.size(); index++) {
      float[] ours = all.get(index);
      double[] theirs = doubles(reference.get(index).get("logits"));
      assertThat(ours).as("pair %d label count", index).hasSize(theirs.length);
      for (int label = 0; label < ours.length; label++) {
        assertThat(Math.abs(ours[label] - theirs[label]))
            .as(
                "pair %d %s: ours %s, transformers %s",
                index, referenceLabels.get(label), ours[label], theirs[label])
            .isLessThanOrEqualTo(LOGIT_TOLERANCE);
      }
      assertThat(classifier.labels().get(argmax(ours)))
          .as("pair %d", index)
          .isEqualTo(reference.get(index).get("prediction"));
    }
  }

  @Test
  void repeatedLogitsAreBitIdentical() {
    float[] first = classifier.logits(pairs.get(0)[0], pairs.get(0)[1]);
    classifier.logits(pairs.get(1)[0], pairs.get(1)[1]);
    assertThat(classifier.logits(pairs.get(0)[0], pairs.get(0)[1])).containsExactly(first);
  }

  @Test
  void theOneLogitRerankerRefusesAThreeLabelCheckpointInsteadOfScoringLogitZero() {
    assertThatThrownBy(() -> SafetensorsRerankingModel.load(directory))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("3 labels");
  }

  @Test
  void theClassifierCountsTruncation() {
    long before = classifier.truncationReport().truncatedPairs();
    String[] longPair = pairs.get(pairs.size() - 1);
    classifier.logits(longPair[0], longPair[1]);
    assertThat(classifier.truncationReport().truncatedPairs()).isEqualTo(before + 1);
  }

  private static int argmax(float[] values) {
    int best = 0;
    for (int index = 1; index < values.length; index++) {
      if (values[index] > values[best]) {
        best = index;
      }
    }
    return best;
  }

  private static int[] ints(Object value) {
    List<Object> items = list(value);
    int[] result = new int[items.size()];
    for (int index = 0; index < result.length; index++) {
      result[index] = ((Number) items.get(index)).intValue();
    }
    return result;
  }

  private static double[] doubles(Object value) {
    List<Object> items = list(value);
    double[] result = new double[items.size()];
    for (int index = 0; index < result.length; index++) {
      result[index] = ((Number) items.get(index)).doubleValue();
    }
    return result;
  }

  @SuppressWarnings("unchecked")
  private static Map<String, Object> map(Object value) {
    return (Map<String, Object>) value;
  }

  @SuppressWarnings("unchecked")
  private static List<Object> list(Object value) {
    return (List<Object>) value;
  }

  private static Object read(Path file) throws IOException {
    try (JsonParser parser = new JsonFactory().createParser(file.toFile())) {
      parser.nextToken();
      return value(parser);
    }
  }

  private static Object value(JsonParser parser) throws IOException {
    JsonToken token = parser.currentToken();
    switch (token) {
      case START_OBJECT -> {
        Map<String, Object> object = new LinkedHashMap<>();
        while (parser.nextToken() != JsonToken.END_OBJECT) {
          String name = parser.currentName();
          parser.nextToken();
          object.put(name, value(parser));
        }
        return object;
      }
      case START_ARRAY -> {
        List<Object> array = new ArrayList<>();
        while (parser.nextToken() != JsonToken.END_ARRAY) {
          array.add(value(parser));
        }
        return array;
      }
      case VALUE_STRING -> {
        return parser.getText();
      }
      case VALUE_NUMBER_INT -> {
        return parser.getLongValue();
      }
      case VALUE_NUMBER_FLOAT -> {
        return parser.getDoubleValue();
      }
      case VALUE_TRUE, VALUE_FALSE -> {
        return parser.getBooleanValue();
      }
      case VALUE_NULL -> {
        return null;
      }
      default -> throw new IOException("unexpected JSON token " + token);
    }
  }
}
