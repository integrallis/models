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

import com.integrallis.models.api.EntityExtractionModel.Entity;
import com.integrallis.models.api.EntityExtractionModel.EntityType;
import com.integrallis.models.api.EntityExtractionModel.Request;
import java.util.List;
import org.junit.jupiter.api.Test;

class GlinerEntityDecoderTest {
  // "New York is big ." split as the publisher's word splitter does.
  private static final String TEXT = "New York is big .";
  private static final int[] STARTS = {0, 4, 9, 12, 16};
  private static final int[] ENDS = {3, 8, 11, 15, 17};

  private static float[][][] scores(int types) {
    return new float[types][STARTS.length][3];
  }

  @Test
  void thresholdIsInclusiveAndSpansMapToCharacterOffsets() {
    var request = new Request(TEXT, List.of(new EntityType("city")), .5);
    float[][][] scores = scores(1);
    scores[0][0][1] = .5f; // "New York": start word 0, width 1 -> words 0..1
    scores[0][3][0] = .4999f;
    List<Entity> found = GlinerEntityDecoder.decode(request, scores, STARTS, ENDS);
    assertThat(found).containsExactly(new Entity("city", "New York", 0, 8, .5f));
  }

  @Test
  void greedyKeepsHigherScoringSpanAndDropsOverlapsWithinOneTypeOnly() {
    var request = new Request(TEXT, List.of(new EntityType("city"), new EntityType("place")), .3);
    float[][][] scores = scores(2);
    scores[0][0][0] = .6f; // "New"
    scores[0][0][1] = .9f; // "New York" wins and suppresses both overlapping spans
    scores[0][1][0] = .7f; // "York"
    scores[0][3][0] = .4f; // "big" does not overlap
    scores[1][1][0] = .8f; // a different type may overlap "New York"
    List<Entity> found = GlinerEntityDecoder.decode(request, scores, STARTS, ENDS);
    assertThat(found)
        .containsExactly(
            new Entity("city", "New York", 0, 8, .9f),
            new Entity("city", "big", 12, 15, .4f),
            new Entity("place", "York", 4, 8, .8f));
  }

  @Test
  void equalScoresKeepTheEarlierSpanInStartThenWidthOrder() {
    var request = new Request(TEXT, List.of(new EntityType("city")), .5);
    float[][][] scores = scores(1);
    scores[0][0][1] = .75f; // words 0..1
    scores[0][1][0] = .75f; // words 1..1, overlaps and comes later
    assertThat(GlinerEntityDecoder.decode(request, scores, STARTS, ENDS))
        .containsExactly(new Entity("city", "New York", 0, 8, .75f));
  }

  @Test
  void spansPastTheLastWordAndBlankSurfacesAreDropped() {
    // The publisher appends "." to text without final punctuation and clamps its offsets to the
    // caller's text, so a span over only that word has no surface and is dropped.
    String text = "Paris";
    int[] starts = {0, 5};
    int[] ends = {5, 5};
    var request = new Request(text, List.of(new EntityType("city")), 0);
    float[][][] scores = new float[1][2][3];
    scores[0][0][0] = .9f;
    List<Entity> found = GlinerEntityDecoder.decode(request, scores, starts, ends);
    // Threshold 0 admits every in-bounds span: "Paris", "Paris" plus the clamped period (same
    // offsets, suppressed as an overlap), and the period alone (blank, dropped).
    assertThat(found).containsExactly(new Entity("city", "Paris", 0, 5, .9f));
  }

  @Test
  void rejectsScoresThatDoNotMatchTheRequest() {
    var request = new Request(TEXT, List.of(new EntityType("city")), .5);
    assertThatThrownBy(() -> GlinerEntityDecoder.decode(request, scores(2), STARTS, ENDS))
        .isInstanceOf(IllegalArgumentException.class);
    assertThatThrownBy(() -> GlinerEntityDecoder.decode(request, new float[1][4][3], STARTS, ENDS))
        .isInstanceOf(IllegalArgumentException.class);
  }
}
