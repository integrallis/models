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
package com.integrallis.models.api;

import java.util.HashSet;
import java.util.List;
import java.util.Objects;

/**
 * A non-generative model that finds spans of a text belonging to caller-declared entity types.
 *
 * <p>The caller names the entity types at request time; the model does not need to have been
 * trained on those exact names. Each returned {@link Entity} is a contiguous span of the request
 * text with the type it was scored against and the model's score for that pairing.
 */
public interface EntityExtractionModel extends AutoCloseable {
  /**
   * One entity type to look for.
   *
   * @param name the label the model scores spans against, for example {@code "person"}; it is also
   *     the {@link Entity#label()} of every span found for this type
   * @param description an optional explanation of the type given to the model, or the empty string
   *     for none
   */
  record EntityType(String name, String description) {
    /** Validates the type; the name must not be blank. */
    public EntityType {
      if (Objects.requireNonNull(name, "name").isBlank()) {
        throw new IllegalArgumentException("entity type name must not be blank");
      }
      description = Objects.requireNonNull(description, "description");
    }

    /** An entity type without a description. */
    public EntityType(String name) {
      this(name, "");
    }
  }

  /**
   * One extraction request.
   *
   * @param text the text to search; returned offsets index this string
   * @param entityTypes the types to look for, in order (1 to 256, names unique)
   * @param threshold the minimum score, in {@code [0,1]}, for a span to be returned; a span whose
   *     score equals the threshold is returned
   */
  record Request(String text, List<EntityType> entityTypes, double threshold) {
    /** Copies the type list and validates the request. */
    public Request {
      text = Objects.requireNonNull(text, "text");
      entityTypes = List.copyOf(entityTypes);
      if (entityTypes.isEmpty() || entityTypes.size() > 256) {
        throw new IllegalArgumentException("request must contain 1..256 entity types");
      }
      HashSet<String> names = new HashSet<>();
      for (EntityType type : entityTypes) {
        if (!names.add(type.name())) {
          throw new IllegalArgumentException("duplicate entity type: " + type.name());
        }
      }
      if (!Double.isFinite(threshold) || threshold < 0 || threshold > 1) {
        throw new IllegalArgumentException("threshold must be in [0,1]");
      }
    }
  }

  /**
   * One extracted span. This record makes no calibrated-confidence claim: the score is the model's
   * output for this span and type.
   *
   * @param label the {@link EntityType#name()} this span was found for
   * @param text the span's text, {@code request.text().substring(start, end)} without leading or
   *     trailing whitespace
   * @param start the inclusive start offset in the request text, in {@code char} units as {@link
   *     String#substring(int, int)} counts them
   * @param end the exclusive end offset in the request text
   * @param score the model score in {@code [0,1]}
   */
  record Entity(String label, String text, int start, int end, double score) {
    /** Validates the span. */
    public Entity {
      label = Objects.requireNonNull(label, "label");
      text = Objects.requireNonNull(text, "text");
      if (start < 0 || end <= start) {
        throw new IllegalArgumentException("entity span must satisfy 0 <= start < end");
      }
      if (!Double.isFinite(score) || score < 0 || score > 1) {
        throw new IllegalArgumentException("entity score must be finite in [0,1]");
      }
    }
  }

  /**
   * Finds the spans of {@code request.text()} that score at or above the request threshold.
   *
   * <p>Results are grouped by entity type in request order; within one type they are ordered by
   * descending score. Spans returned for one type never overlap each other; spans of different
   * types may.
   *
   * @param request the text, types and threshold
   * @return the extracted spans, possibly empty, never {@code null}
   * @throws UnsupportedOperationException if the loaded model cannot extract entities
   * @throws IllegalArgumentException if the text and types do not fit the model's input limit
   */
  List<Entity> extract(Request request);

  /** Releases the model's resources. */
  @Override
  void close();
}
