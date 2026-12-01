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

import com.integrallis.models.api.EntityExtractionModel.Entity;
import com.integrallis.models.api.EntityExtractionModel.Request;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * The publisher's entity decode for span checkpoints: threshold, span-to-character mapping and the
 * confidence-first greedy overlap rule, per entity type.
 *
 * <p>Translated from gliner2 2.2.0 (Apache License 2.0, Copyright the GLiNER2 authors, Fastino AI,
 * https://github.com/fastino-ai/GLiNER2): {@code ExtractorRuntimeMixin._extract_entities} and
 * {@code _find_spans} in {@code gliner2/inference/runtime.py}, and {@code finalize_spans} with
 * {@code overlap_policy=None} (the span architecture's default) in {@code
 * gliner2/inference/candidate_decoder.py}. Only the default list-typed entity path is translated:
 * no per-type thresholds, validators, attribute groups or explicit overlap policies.
 */
public final class GlinerEntityDecoder {
  private GlinerEntityDecoder() {}

  /**
   * Decodes span probabilities into entities.
   *
   * @param request the request whose types and threshold apply
   * @param scores sigmoid scores indexed {@code [type][startWord][width]}; the span covers words
   *     {@code startWord .. startWord + width}
   * @param wordStarts inclusive character start of every word in the request text
   * @param wordEnds exclusive character end of every word, clamped to the request text length
   * @return entities grouped by type in request order, each group by descending score
   */
  public static List<Entity> decode(
      Request request, float[][][] scores, int[] wordStarts, int[] wordEnds) {
    int words = wordStarts.length;
    if (scores.length != request.entityTypes().size() || wordEnds.length != words) {
      throw new IllegalArgumentException("span scores do not match the request");
    }
    // The publisher compares a float32 tensor with a Python float, which casts the threshold.
    float threshold = (float) request.threshold();
    String text = request.text();
    List<Entity> results = new ArrayList<>();
    for (int type = 0; type < scores.length; type++) {
      if (scores[type].length != words) {
        throw new IllegalArgumentException("span scores do not match the word count");
      }
      String label = request.entityTypes().get(type).name();
      List<Entity> candidates = new ArrayList<>();
      for (int start = 0; start < words; start++) {
        float[] byWidth = scores[type][start];
        for (int width = 0; width < byWidth.length; width++) {
          int end = start + width + 1;
          if (!(byWidth[width] >= threshold) || end > words) {
            continue;
          }
          int charStart = wordStarts[start];
          int charEnd = wordEnds[end - 1];
          if (charEnd <= charStart) {
            continue;
          }
          String surface = strip(text.substring(charStart, charEnd));
          if (!surface.isEmpty()) {
            candidates.add(new Entity(label, surface, charStart, charEnd, byWidth[width]));
          }
        }
      }
      // Stable sort: equal scores keep start-then-width order, as Python's sorted() does.
      candidates.sort(Comparator.comparingDouble(Entity::score).reversed());
      List<Entity> kept = new ArrayList<>();
      for (Entity candidate : candidates) {
        boolean overlaps = false;
        for (Entity existing : kept) {
          if (candidate.start() < existing.end() && existing.start() < candidate.end()) {
            overlaps = true;
            break;
          }
        }
        if (!overlaps) {
          kept.add(candidate);
        }
      }
      results.addAll(kept);
    }
    return List.copyOf(results);
  }

  /** Python's {@code str.strip()} with no arguments: strips characters it calls whitespace. */
  private static String strip(String value) {
    int begin = 0;
    int end = value.length();
    while (begin < end && isPythonSpace(value.charAt(begin))) {
      begin++;
    }
    while (end > begin && isPythonSpace(value.charAt(end - 1))) {
      end--;
    }
    return value.substring(begin, end);
  }

  private static boolean isPythonSpace(char c) {
    return Character.isWhitespace(c) || Character.isSpaceChar(c) || c == '\u0085';
  }
}
