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

/** Internal execution contract shared by whole-sequence encoder architectures. */
public interface SequenceEncoder {

  /** Encodes one complete token sequence into the model's pooled, unnormalized vector. */
  float[] encode(int[] tokens);

  /**
   * Encodes several independent sequences, returning one freshly allocated vector per sequence in
   * input order.
   *
   * <p>Each result must equal, bit for bit, what {@link #encode(int[])} returns for that sequence
   * alone: no sequence may attend to, pool over, or otherwise depend on another. An encoder that
   * packs the sequences into one pass for its row-wise projections overrides this; the default
   * encodes them one at a time and is what an architecture without a packed pass keeps.
   *
   * @param sequences one complete token sequence per document; none may be empty
   * @return one pooled, unnormalized vector per sequence
   */
  default float[][] encodeAll(int[][] sequences) {
    java.util.Objects.requireNonNull(sequences, "sequences");
    float[][] rows = new float[sequences.length][];
    for (int index = 0; index < sequences.length; index++) {
      rows[index] = encode(sequences[index]);
    }
    return rows;
  }
}
