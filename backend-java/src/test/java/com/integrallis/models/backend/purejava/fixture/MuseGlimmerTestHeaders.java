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
package com.integrallis.models.backend.purejava.fixture;

import com.integrallis.models.backend.purejava.gguf.GgufMetadata;
import com.integrallis.models.backend.purejava.gguf.GgufMetadataValue;
import com.integrallis.models.backend.purejava.gguf.GgufValueType;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Muse Glimmer 1.5 30B's declared architecture keys, as read off the published artifact.
 *
 * <p>Transcribed from {@code Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}
 * (meta-models/Muse-Glimmer-1.5-30B-GGUF, revision 916bf4e6737f6e99751310a7d4c569f21da516aa) by a
 * range request on 2026-12-30: 39 of 39 metadata keys read, 731 tensors, every matrix Q4_K and
 * every vector F32. Every value below is the artifact's own; only the tokenizer arrays are left
 * out.
 */
public final class MuseGlimmerTestHeaders {

  /** The artifact's block count, which the declared pattern matches in length. */
  public static final int LAYERS = 52;

  private MuseGlimmerTestHeaders() {}

  /**
   * @param withPattern declare {@code attention.sliding_window_pattern}; the artifact does, so
   *     false is the shape of an absent key and exercises the architecture's default stride
   */
  public static GgufMetadata metadata(boolean withPattern) {
    String a = "muse-glimmer.";
    Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
    entries.put("general.architecture", new GgufMetadataValue.StringValue("muse-glimmer"));
    entries.put(a + "block_count", new GgufMetadataValue.Uint32Value(LAYERS));
    entries.put(a + "embedding_length", new GgufMetadataValue.Uint32Value(6656));
    entries.put(a + "feed_forward_length", new GgufMetadataValue.Uint32Value(19968));
    entries.put(a + "attention.head_count", new GgufMetadataValue.Uint32Value(32));
    entries.put(a + "attention.head_count_kv", new GgufMetadataValue.Uint32Value(2));
    entries.put(a + "rope.freq_base", new GgufMetadataValue.Float32Value(500000.0f));
    entries.put(a + "rope.freq_base_swa", new GgufMetadataValue.Float32Value(500000.0f));
    entries.put(
        a + "attention.layer_norm_rms_epsilon",
        new GgufMetadataValue.Float32Value(9.999999747378752e-06f));
    entries.put(a + "attention.key_length", new GgufMetadataValue.Uint32Value(128));
    entries.put(a + "attention.value_length", new GgufMetadataValue.Uint32Value(128));
    entries.put(a + "final_logit_softcapping", new GgufMetadataValue.Float32Value(20.0f));
    entries.put(a + "logit_scale", new GgufMetadataValue.Float32Value(0.1961161345243454f));
    entries.put(a + "attention.sliding_window", new GgufMetadataValue.Uint32Value(2048));
    if (withPattern) {
      List<GgufMetadataValue> pattern = new ArrayList<>();
      for (int layer = 0; layer < LAYERS; layer++) {
        pattern.add(new GgufMetadataValue.BoolValue(isLocal(layer)));
      }
      entries.put(
          a + "attention.sliding_window_pattern",
          new GgufMetadataValue.ArrayValue(GgufValueType.BOOL, pattern));
    }
    entries.put(a + "rope.dimension_count", new GgufMetadataValue.Uint32Value(128));
    entries.put(a + "vocab_size", new GgufMetadataValue.Uint32Value(202048));
    entries.put(a + "context_length", new GgufMetadataValue.Uint32Value(1048576));
    return new GgufMetadata(entries);
  }

  /** Three local layers then one global, thirteen times over: the artifact's declared pattern. */
  public static boolean isLocal(int layer) {
    return layer % 4 != 3;
  }
}
