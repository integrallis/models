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

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class GlinerConfigTest {
  @TempDir Path directory;

  private GlinerConfig parse(String json) throws IOException {
    Path file = directory.resolve("config.json");
    Files.writeString(file, json);
    return GlinerConfig.parse(file);
  }

  @Test
  void acceptsThePublishersLegacyExtractorConfigAsASpanCheckpoint() throws IOException {
    // config.json of fastino/gliner2-base-v1 at f9634218e535, verbatim.
    var config =
        parse(
            """
            {
              "_attn_implementation_autoset": true,
              "counting_layer": "count_lstm_v2",
              "max_width": 8,
              "model_name": "microsoft/deberta-v3-base",
              "model_type": "extractor",
              "token_pooling": "first",
              "transformers_version": "4.51.0"
            }
            """);
    assertThat(config.countingLayer()).isEqualTo("count_lstm_v2");
    assertThat(config.maxWidth()).isEqualTo(8);
  }

  @Test
  void appliesThePublishersDefaultsAndSpanHeadPrecedence() throws IOException {
    var current =
        parse(
            """
            {"model_type": "gliner2", "architecture": "span", "token_pooling": "first",
             "use_moe": false}
            """);
    assertThat(current.countingLayer()).isEqualTo("count_lstm");
    assertThat(current.maxWidth()).isEqualTo(8);
    var nested =
        parse(
            """
            {"model_type": "extractor", "max_width": 12, "span_head": {"max_width": 5}}
            """);
    assertThat(nested.maxWidth()).isEqualTo(5);
    assertThat(parse("{\"model_type\": \"extractor\", \"architecture\": \" SPAN \"}").maxWidth())
        .isEqualTo(8);
  }

  @Test
  void refusesGraphsItDoesNotImplement() {
    for (String json :
        new String[] {
          "{\"model_type\": \"bert\"}",
          "{\"model_type\": \"extractor\", \"architecture\": \"boundary\"}",
          "{\"model_type\": \"extractor\", \"token_pooling\": \"mean\"}",
          "{\"model_type\": \"gliner2\", \"use_moe\": true}",
          "{\"model_type\": \"extractor\", \"max_width\": 0}",
          "[]",
        }) {
      assertThatThrownBy(() -> parse(json)).as(json).isInstanceOf(IllegalArgumentException.class);
    }
  }
}
