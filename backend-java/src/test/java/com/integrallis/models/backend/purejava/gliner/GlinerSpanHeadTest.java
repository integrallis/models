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

import com.integrallis.models.backend.purejava.safetensors.SafetensorsBundle;
import com.integrallis.models.backend.purejava.tensor.SafetensorsTensorSource;
import com.integrallis.models.backend.purejava.tensor.TensorSource;
import java.lang.foreign.Arena;
import java.lang.foreign.ValueLayout;
import java.net.URISyntaxException;
import java.nio.ByteOrder;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

/**
 * Replays the publisher's span heads at toy width. The fixture holds seeded random weights under
 * the checkpoint's tensor names plus the gliner2 2.2.0 outputs for one input; it is written by
 * experiments/architecture-parity/tools/gliner2/make_span_head_fixture.py.
 */
class GlinerSpanHeadTest {
  private static final int HIDDEN = 8;
  private static final int MAX_WIDTH = 3;
  private static final int LABELS = 3;
  private static final int WORDS = 5;

  private static Path fixture() throws URISyntaxException {
    return Path.of(
        GlinerSpanHeadTest.class.getResource("/gliner/span-head-tiny.safetensors").toURI());
  }

  private static float[] read(TensorSource source, String name) {
    return source
        .tensor(name)
        .data()
        .toArray(ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN));
  }

  private static float[][] rows(float[] flat, int rows) {
    int width = flat.length / rows;
    float[][] result = new float[rows][width];
    for (int row = 0; row < rows; row++) {
      System.arraycopy(flat, row * width, result[row], 0, width);
    }
    return result;
  }

  @Test
  void countQueriesAndSpanLogitsMatchThePublisherHeads() throws Exception {
    try (Arena arena = Arena.ofConfined()) {
      TensorSource source = new SafetensorsTensorSource(SafetensorsBundle.open(fixture(), arena));
      GlinerSpanHead head = GlinerSpanHead.load(source, HIDDEN, MAX_WIDTH);
      float[] prompt = read(source, "test.prompt");
      float[][] labels = rows(read(source, "test.labels"), LABELS);
      float[][] words = rows(read(source, "test.words"), WORDS);

      float[] countLogits = read(source, "test.count_logits");
      int expectedCount = 0;
      for (int i = 1; i < countLogits.length; i++) {
        if (countLogits[i] > countLogits[expectedCount]) {
          expectedCount = i;
        }
      }
      assertThat(expectedCount).isPositive();
      assertThat(head.predictedCount(prompt)).isEqualTo(expectedCount);

      float[][] queries = head.queries(labels);
      float[][] expectedQueries = rows(read(source, "test.queries"), LABELS);
      for (int label = 0; label < LABELS; label++) {
        assertThat(queries[label]).containsExactly(expectedQueries[label], within(1e-5f));
      }

      float[][][] logits = head.logits(queries, words);
      float[] expected = read(source, "test.logits");
      float[] valid = read(source, "test.valid");
      assertThat(logits.length).isEqualTo(LABELS);
      for (int label = 0; label < LABELS; label++) {
        assertThat(logits[label]).hasDimensions(WORDS, MAX_WIDTH);
        for (int start = 0; start < WORDS; start++) {
          for (int width = 0; width < MAX_WIDTH; width++) {
            int flat = (label * WORDS + start) * MAX_WIDTH + width;
            float actual = logits[label][start][width];
            if (valid[flat] == 0) {
              assertThat(actual).isEqualTo(Float.NEGATIVE_INFINITY);
            } else {
              assertThat(actual).isCloseTo(expected[flat], within(1e-4f));
            }
          }
        }
      }
    }
  }

  @Test
  void rejectsWrongHeadShapes() throws Exception {
    try (Arena arena = Arena.ofConfined()) {
      TensorSource source = new SafetensorsTensorSource(SafetensorsBundle.open(fixture(), arena));
      assertThatThrownBy(() -> GlinerSpanHead.load(source, HIDDEN * 2, MAX_WIDTH))
          .isInstanceOf(IllegalArgumentException.class);
      GlinerSpanHead head = GlinerSpanHead.load(source, HIDDEN, MAX_WIDTH);
      assertThatThrownBy(() -> head.predictedCount(new float[HIDDEN + 1]))
          .isInstanceOf(IllegalArgumentException.class);
    }
  }
}
