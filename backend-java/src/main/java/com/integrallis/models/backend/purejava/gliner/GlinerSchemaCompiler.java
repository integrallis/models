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

import com.integrallis.models.api.EntityExtractionModel;
import com.integrallis.models.api.EntityExtractionModel.EntityType;
import com.integrallis.models.api.InputTooLongException;
import com.integrallis.models.api.SchemaClassificationModel.Label;
import com.integrallis.models.api.SchemaClassificationModel.Request;
import com.integrallis.models.api.SchemaClassificationModel.Task;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.function.Function;
import java.util.regex.Pattern;

/** Publisher-compatible structural slots, independent of marker spellings in user text. */
public final class GlinerSchemaCompiler {
  private static final String WORD = "[\\p{L}\\p{N}\\p{M}_\\u200c\\u200d]";
  private static final Pattern SPLITTER =
      Pattern.compile(
          "https?://[^\\s]+|www\\.[^\\s]+|[a-z0-9._%+-]+@[a-z0-9.-]+\\.[a-z]{2,}"
              + "|@[a-z0-9_]+|"
              + WORD
              + "+(?:[-_]"
              + WORD
              + "+)*|\\S",
          Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE | Pattern.UNICODE_CHARACTER_CLASS);
  private final Function<String, int[]> tokenizer;
  private final int maximumTokens;

  public GlinerSchemaCompiler(Function<String, int[]> tokenizer, int maximumTokens) {
    this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer");
    if (maximumTokens < 1) {
      throw new IllegalArgumentException("maximumTokens must be positive");
    }
    this.maximumTokens = maximumTokens;
  }

  /** Caller-owned token IDs and classification marker indices. */
  public record Encoded(int[] tokenIds, int[] markerPositions) {
    public Encoded {
      tokenIds = tokenIds.clone();
      markerPositions = markerPositions.clone();
    }

    @Override
    public int[] tokenIds() {
      return tokenIds.clone();
    }

    @Override
    public int[] markerPositions() {
      return markerPositions.clone();
    }
  }

  /**
   * Caller-owned token IDs and the encoder slots the span head reads: the {@code [P]} prompt
   * marker, one {@code [E]} marker per entity type, and the first subword of every text word, with
   * every word's character range in the caller's text.
   */
  public record EncodedEntities(
      int[] tokenIds,
      int promptPosition,
      int[] labelPositions,
      int[] wordPositions,
      int[] wordStarts,
      int[] wordEnds) {
    public EncodedEntities {
      tokenIds = tokenIds.clone();
      labelPositions = labelPositions.clone();
      wordPositions = wordPositions.clone();
      wordStarts = wordStarts.clone();
      wordEnds = wordEnds.clone();
    }

    @Override
    public int[] tokenIds() {
      return tokenIds.clone();
    }

    @Override
    public int[] labelPositions() {
      return labelPositions.clone();
    }

    @Override
    public int[] wordPositions() {
      return wordPositions.clone();
    }

    @Override
    public int[] wordStarts() {
      return wordStarts.clone();
    }

    @Override
    public int[] wordEnds() {
      return wordEnds.clone();
    }
  }

  /**
   * The publisher's entity schema, {@code ( [P] entities ( [E] type ... ) ) [SEP_TEXT] words}, as
   * built by gliner2 2.2.0 {@code SchemaTransformer._transform_schema} and {@code
   * _format_input_with_mapping} ({@code gliner2/processor.py}, Apache License 2.0, Copyright the
   * GLiNER2 authors, Fastino AI). Word offsets come from the same splitter as classification,
   * matched against the punctuation-normalized text, with ends clamped to the caller's text length
   * as {@code _transform_record} clamps them.
   */
  public EncodedEntities compileEntities(EntityExtractionModel.Request request) {
    Objects.requireNonNull(request, "request");
    List<Integer> ids = new ArrayList<>();
    Map<String, int[]> pieces = new HashMap<>();
    StringBuilder prompt = new StringBuilder("entities");
    for (EntityType type : request.entityTypes()) {
      if (!type.description().isEmpty()) {
        prompt
            .append(" [DESCRIPTION] ")
            .append(type.name())
            .append(": ")
            .append(type.description());
      }
    }
    append(ids, pieces, "(");
    int promptPosition = ids.size();
    append(ids, pieces, "[P]");
    append(ids, pieces, prompt.toString());
    append(ids, pieces, "(");
    int[] labelPositions = new int[request.entityTypes().size()];
    for (int index = 0; index < labelPositions.length; index++) {
      labelPositions[index] = ids.size();
      append(ids, pieces, "[E]");
      append(ids, pieces, request.entityTypes().get(index).name());
    }
    append(ids, pieces, ")");
    append(ids, pieces, ")");
    append(ids, pieces, "[SEP_TEXT]");
    String callerText = request.text();
    String text = normalize(callerText);
    List<Integer> positions = new ArrayList<>();
    List<Integer> starts = new ArrayList<>();
    List<Integer> ends = new ArrayList<>();
    var words = SPLITTER.matcher(text);
    while (words.find()) {
      // A word without subwords keeps a placeholder at the next subword, as the publisher does.
      positions.add(ids.size());
      starts.add(words.start());
      ends.add(Math.min(words.end(), callerText.length()));
      append(ids, pieces, words.group().toLowerCase(Locale.ROOT));
    }
    requireWithinLimit(ids);
    if (!positions.isEmpty() && positions.getLast() >= ids.size()) {
      throw new IllegalArgumentException("final text word produced no tokens");
    }
    return new EncodedEntities(
        ids.stream().mapToInt(Integer::intValue).toArray(),
        promptPosition,
        labelPositions,
        positions.stream().mapToInt(Integer::intValue).toArray(),
        starts.stream().mapToInt(Integer::intValue).toArray(),
        ends.stream().mapToInt(Integer::intValue).toArray());
  }

  private static String normalize(String text) {
    return text.isEmpty() || !(text.endsWith(".") || text.endsWith("!") || text.endsWith("?"))
        ? text + "."
        : text;
  }

  public Encoded compile(Request request) {
    Objects.requireNonNull(request, "request");
    List<Integer> ids = new ArrayList<>();
    List<Integer> markers = new ArrayList<>();
    Map<String, int[]> pieces = new HashMap<>();
    for (Task task : request.tasks()) {
      if (!ids.isEmpty()) {
        append(ids, pieces, "[SEP_STRUCT]");
      }
      StringBuilder description = new StringBuilder(task.name());
      for (Label label : task.labels()) {
        if (!label.description().isEmpty()) {
          description
              .append(" [DESCRIPTION] ")
              .append(label.name())
              .append(": ")
              .append(label.description());
        }
      }
      append(ids, pieces, "(");
      append(ids, pieces, "[P]");
      append(ids, pieces, description.toString());
      append(ids, pieces, "(");
      for (Label label : task.labels()) {
        markers.add(ids.size());
        append(ids, pieces, "[L]");
        append(ids, pieces, label.name());
      }
      append(ids, pieces, ")");
      append(ids, pieces, ")");
    }
    append(ids, pieces, "[SEP_TEXT]");
    var words = SPLITTER.matcher(normalize(request.text()));
    while (words.find()) {
      append(ids, pieces, words.group().toLowerCase(Locale.ROOT));
    }
    requireWithinLimit(ids);
    return new Encoded(
        ids.stream().mapToInt(Integer::intValue).toArray(),
        markers.stream().mapToInt(Integer::intValue).toArray());
  }

  private void append(List<Integer> ids, Map<String, int[]> pieces, String piece) {
    for (int token : pieces.computeIfAbsent(piece, tokenizer)) {
      ids.add(token);
    }
  }

  private void requireWithinLimit(List<Integer> ids) {
    if (ids.size() > maximumTokens) {
      throw new InputTooLongException(
          "schema plus text exceeds " + maximumTokens + " tokens; no truncation applied",
          ids.size(),
          maximumTokens);
    }
  }
}
