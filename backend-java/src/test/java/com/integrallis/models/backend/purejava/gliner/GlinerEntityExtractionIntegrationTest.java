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
package com.integrallis.models.backend.purejava.gliner;

import static org.assertj.core.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import com.integrallis.models.api.EntityExtractionModel;
import com.integrallis.models.api.EntityExtractionModel.EntityType;
import com.integrallis.models.backend.nativekernel.RustGlinerClassificationModel;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRegistry;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRequirement;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Replays the architecture-parity GLiNER2 row against the pinned {@code fastino/gliner2-base-v1}
 * snapshot through the production loader and the public extraction API: on each of the ten WNUT-17
 * sentences, the spans and labels must equal those the publisher's gliner2 2.2.0 predicted, and
 * every score must be within 1e-3 of the publisher's (the row's frozen rule). The expected
 * predictions are the committed {@code experiments/architecture-parity/results/gliner2/
 * reference.jsonl}; {@code ./gradlew :backend-java:glinerEntityExtractionIntegrationTest} fetches
 * the snapshot and runs this. Skipped when the snapshot is not installed.
 */
@Tag("model-fixture")
class GlinerEntityExtractionIntegrationTest {
  private static final double SCORE_TOLERANCE = 1e-3;
  private static final double THRESHOLD = 0.5;
  private static final List<String> VARIANTS =
      List.of("model", "config", "encoder-config", "tokenizer");

  record Span(String label, int start, int end, String text) {}

  record Case(String id, String text, List<String> labels) {}

  private static Path snapshot() {
    var registry = ModelFixtureRegistry.fromClasspath();
    Path snapshot = null;
    for (String variant : VARIANTS) {
      Path file =
          registry
              .resolve(ModelFixtureRequirement.of("hf://fastino/gliner2-base-v1").variant(variant))
              .orElseThrow()
              .localPath()
              .orElseThrow();
      assumeTrue(Files.isRegularFile(file), "GLiNER2 base snapshot file not installed: " + file);
      if (variant.equals("model")) {
        snapshot = file.getParent();
      }
    }
    return snapshot;
  }

  private static Path experimentFile(String property) {
    String value = System.getProperty(property);
    assumeTrue(value != null, property + " is not set");
    return Path.of(value);
  }

  @Test
  void spansLabelsAndScoresMatchThePublisherOnTheParitySentences() throws IOException {
    Path snapshot = snapshot();
    List<Case> cases = readCases(experimentFile("models.gliner2.parity.cases"));
    Map<String, Map<Span, Double>> expected =
        readReference(experimentFile("models.gliner2.parity.reference"));
    assertThat(cases).hasSize(10);
    assertThat(expected.keySet())
        .containsExactlyInAnyOrderElementsOf(cases.stream().map(Case::id).toList());
    // The Gradle task points this at the host library it just built; otherwise the bundled one.
    String library = System.getProperty("models.native.kernels.library");
    try (var model =
        library == null
            ? RustGlinerClassificationModel.load(snapshot)
            : RustGlinerClassificationModel.load(snapshot, Path.of(library))) {
      for (Case c : cases) {
        var request =
            new EntityExtractionModel.Request(
                c.text(), c.labels().stream().map(EntityType::new).toList(), THRESHOLD);
        Map<Span, Double> actual = new HashMap<>();
        for (var entity : model.extract(request)) {
          // The reference counts Python code points; the parity texts are all in the BMP.
          actual.put(
              new Span(
                  entity.label(),
                  c.text().codePointCount(0, entity.start()),
                  c.text().codePointCount(0, entity.end()),
                  entity.text()),
              entity.score());
        }
        Map<Span, Double> reference = expected.get(c.id());
        assertThat(actual.keySet()).as(c.id()).isEqualTo(reference.keySet());
        for (var span : reference.entrySet()) {
          assertThat(actual.get(span.getKey()))
              .as("%s %s", c.id(), span.getKey())
              .isCloseTo(span.getValue(), within(SCORE_TOLERANCE));
        }
      }
    }
  }

  private static List<Case> readCases(Path file) throws IOException {
    var factory = new JsonFactory();
    List<Case> cases = new ArrayList<>();
    for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
      if (line.isBlank()) {
        continue;
      }
      try (JsonParser p = factory.createParser(line)) {
        p.nextToken();
        String id = null;
        String text = null;
        List<String> labels = new ArrayList<>();
        while (p.nextToken() == JsonToken.FIELD_NAME) {
          String key = p.currentName();
          p.nextToken();
          switch (key) {
            case "id" -> id = p.getText();
            case "text" -> text = p.getText();
            case "labels" -> {
              while (p.nextToken() != JsonToken.END_ARRAY) {
                labels.add(p.getText());
              }
            }
            default -> p.skipChildren();
          }
        }
        cases.add(new Case(id, text, labels));
      }
    }
    return cases;
  }

  /** Reads {@code id -> span -> score} from the reference arm's rows, skipping its ready row. */
  private static Map<String, Map<Span, Double>> readReference(Path file) throws IOException {
    var factory = new JsonFactory();
    Map<String, Map<Span, Double>> result = new HashMap<>();
    for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
      if (line.isBlank()) {
        continue;
      }
      try (JsonParser p = factory.createParser(line)) {
        p.nextToken();
        String id = null;
        Map<Span, Double> spans = new HashMap<>();
        while (p.nextToken() == JsonToken.FIELD_NAME) {
          String key = p.currentName();
          p.nextToken();
          if (key.equals("id")) {
            id = p.getText();
          } else if (key.equals("spans")) {
            while (p.nextToken() == JsonToken.START_OBJECT) {
              String label = null;
              String text = null;
              int start = -1;
              int end = -1;
              double score = Double.NaN;
              while (p.nextToken() == JsonToken.FIELD_NAME) {
                String field = p.currentName();
                p.nextToken();
                switch (field) {
                  case "label" -> label = p.getText();
                  case "text" -> text = p.getText();
                  case "start" -> start = p.getIntValue();
                  case "end" -> end = p.getIntValue();
                  case "score" -> score = p.getDoubleValue();
                  default -> p.skipChildren();
                }
              }
              spans.put(new Span(label, start, end, text), score);
            }
          } else {
            p.skipChildren();
          }
        }
        if (id != null) {
          result.put(id, spans);
        }
      }
    }
    return result;
  }
}
