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

import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Locale;

/**
 * The fields of a GLiNER2 {@code config.json} this runtime reads, resolved as gliner2 2.2.0
 * resolves them ({@code migrate_config_dict} and {@code ExtractorConfig.__init__} in {@code
 * gliner2/configuration.py}, Apache License 2.0, Copyright the GLiNER2 authors, Fastino AI): a
 * missing {@code architecture} is a span checkpoint, a missing {@code counting_layer} is {@code
 * count_lstm}, {@code span_head.max_width} wins over a top-level {@code max_width}, and the width
 * defaults to 8. A token pooling other than {@code mean} or {@code max} is {@code first}, as {@code
 * SchemaTransformer} treats it.
 *
 * @param countingLayer the count-embedding module the checkpoint was trained with
 * @param maxWidth the widest span, in words
 */
record GlinerConfig(String countingLayer, int maxWidth) {
  private static final int DEFAULT_MAX_WIDTH = 8;

  static GlinerConfig parse(Path file) throws IOException {
    String modelType = null;
    String architecture = null;
    String pooling = null;
    boolean moe = false;
    String countingLayer = null;
    Integer topWidth = null;
    Integer headWidth = null;
    try (var parser = new JsonFactory().createParser(file.toFile())) {
      if (parser.nextToken() != JsonToken.START_OBJECT) {
        throw new IllegalArgumentException("invalid GLiNER config");
      }
      while (parser.nextToken() != JsonToken.END_OBJECT) {
        String key = fieldName(parser);
        JsonToken value = parser.nextToken();
        switch (key) {
          case "model_type" -> modelType = parser.getValueAsString();
          case "architecture" -> architecture = parser.getValueAsString();
          case "token_pooling" -> pooling = parser.getValueAsString();
          case "use_moe" -> moe = parser.getValueAsBoolean();
          case "counting_layer" -> countingLayer = parser.getValueAsString();
          case "max_width" ->
              topWidth = value == JsonToken.VALUE_NULL ? null : parser.getIntValue();
          case "span_head" -> headWidth = spanHeadWidth(parser, value);
          default -> parser.skipChildren();
        }
      }
      if (parser.nextToken() != null) {
        throw new IllegalArgumentException("trailing GLiNER config content");
      }
    }
    String resolvedArchitecture =
        architecture == null || architecture.isEmpty()
            ? "span"
            : architecture.strip().toLowerCase(Locale.ROOT);
    boolean firstPooling = !"mean".equals(pooling) && !"max".equals(pooling);
    if (!("gliner2".equals(modelType) || "extractor".equals(modelType))
        || !"span".equals(resolvedArchitecture)
        || !firstPooling
        || moe) {
      throw new IllegalArgumentException(
          "unsupported GLiNER graph: needs a span-architecture checkpoint with first-token"
              + " pooling and no mixture of experts");
    }
    int maxWidth = headWidth != null ? headWidth : topWidth != null ? topWidth : DEFAULT_MAX_WIDTH;
    if (maxWidth <= 0) {
      throw new IllegalArgumentException("GLiNER max_width must be positive");
    }
    return new GlinerConfig(
        countingLayer == null || countingLayer.isEmpty() ? "count_lstm" : countingLayer, maxWidth);
  }

  private static Integer spanHeadWidth(JsonParser parser, JsonToken value) throws IOException {
    if (value == JsonToken.VALUE_NULL) {
      return null;
    }
    if (value != JsonToken.START_OBJECT) {
      throw new IllegalArgumentException("invalid GLiNER span_head");
    }
    Integer width = null;
    while (parser.nextToken() != JsonToken.END_OBJECT) {
      String key = fieldName(parser);
      parser.nextToken();
      if (key.equals("max_width")) {
        width = parser.getIntValue();
      } else {
        parser.skipChildren();
      }
    }
    return width;
  }

  private static String fieldName(JsonParser parser) throws IOException {
    if (parser.currentToken() != JsonToken.FIELD_NAME) {
      throw new IllegalArgumentException("invalid GLiNER config field");
    }
    return parser.currentName();
  }
}
