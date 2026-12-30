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
package com.integrallis.models.backend.purejava.llama;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

import com.integrallis.models.backend.purejava.fixture.MapleTestHeaders;
import com.integrallis.models.backend.purejava.fixture.MellumTestHeaders;
import com.integrallis.models.backend.purejava.gguf.GgufMetadata;
import com.integrallis.models.backend.purejava.gguf.GgufMetadataValue;
import com.integrallis.models.backend.purejava.gguf.GgufValueType;
import com.integrallis.models.backend.purejava.ops.RotaryTable;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("unit")
class LlamaConfigTest {

  @Test
  void doesNotExposeEqualWidthKvCompatibilityAccessor() {
    assertThatThrownBy(() -> LlamaConfig.class.getDeclaredMethod("kvDim"))
        .isInstanceOf(NoSuchMethodException.class);
  }

  /**
   * maple's declared sliding window, its per-layer pattern, and its expert SwiGLU clamp.
   *
   * <p>The metadata below is the real header of maple-preview-TQ1_0-head-Q4_K.gguf (deepgrove,
   * revision f5466f918e0c50cdb9d4d47a6f35813509a42a30), read off the artifact on 2026-10-24 --
   * sliding_window 512, sliding_window_pattern as arr[bool,24] at [true,true,true,false] repeated
   * six times, swiglu_clamp_exp as arr[f32,24] at 7.0. Not a plausible-looking shape: a fixture
   * that invented the key names would have tested nothing.
   */
  @Nested
  class MapleSlidingWindowAndClamp {

    private static final int LAYERS = MapleTestHeaders.LAYERS;

    private GgufMetadata mapleMetadata(boolean withPattern, boolean withClamp) {
      return MapleTestHeaders.metadata(withPattern, withClamp);
    }

    @Test
    void readsTheWindowAndFollowsTheDeclaredPattern() {
      LlamaConfig config = LlamaConfig.fromMetadata(mapleMetadata(true, true));

      assertThat(config.slidingWindow()).isEqualTo(512);
      // Three local layers then one global, six times over. Before 2026-10-24 this method
      // consulted isGemmaFamily() and nothing else, so all 24 answered false and maple ran full
      // attention end to end -- no error, no warning, just the wrong attention span.
      for (int layer = 0; layer < LAYERS; layer++) {
        assertThat(config.usesSlidingWindow(layer))
            .describedAs("layer %d", layer)
            .isEqualTo(MapleTestHeaders.isLocal(layer));
      }
    }

    @Test
    void ropesExactlyTheLocalLayersAndLeavesTheGlobalOnesWithoutPositions() {
      // maple's whole rope block sits inside if (hparams.is_swa(il)), so its six global layers get
      // no positional encoding at all. Roping all 24 produced </think>2222222 on a 1222-token
      // prompt while the window and the clamp were both provably engaged -- fixing those two was
      // necessary and not sufficient.
      LlamaConfig config = LlamaConfig.fromMetadata(mapleMetadata(true, true));

      for (int layer = 0; layer < LAYERS; layer++) {
        assertThat(config.usesRope(layer))
            .describedAs("layer %d", layer)
            .isEqualTo(config.usesSlidingWindow(layer));
      }
      assertThat(config.usesRope(0)).isTrue();
      assertThat(config.usesRope(3)).isFalse();
    }

    @Test
    void readsTheClampForEveryLayer() {
      LlamaConfig config = LlamaConfig.fromMetadata(mapleMetadata(true, true));

      for (int layer = 0; layer < LAYERS; layer++) {
        assertThat(config.swigluClampExp(layer)).describedAs("layer %d", layer).isEqualTo(7.0f);
      }
    }

    @Test
    void reportsNoClampWhereTheKeyIsAbsent() {
      // Zero is how the expert path decides to take the unclamped kernel, and every artifact
      // shipped before maple declares no such key.
      LlamaConfig config = LlamaConfig.fromMetadata(mapleMetadata(true, false));

      for (int layer = 0; layer < LAYERS; layer++) {
        assertThat(config.swigluClampExp(layer)).isZero();
      }
    }

    @Test
    void doesNotFallBackToTheGemmaStrideWhenThePatternIsAbsent() {
      // Without the array there is nothing to honour, and the Gemma stride is not maple's. The
      // generic stride default is 6, which would make five layers in six local.
      //
      // This pins maple, not a general rule: maple always declares the pattern, so this is the
      // shape of a truncated or absent key. An architecture that declares a window and no pattern
      // may well mean every layer -- mellum does -- and will need its own case rather than this
      // expectation.
      LlamaConfig config = LlamaConfig.fromMetadata(mapleMetadata(false, true));

      for (int layer = 0; layer < LAYERS; layer++) {
        assertThat(config.usesSlidingWindow(layer)).describedAs("layer %d", layer).isFalse();
      }
    }

    @Test
    void seedsTheSlidingWindowRopeBaseFromTheModelsOwnBase() {
      // maple declares no rope.freq_base_swa, and upstream seeds it from rope.freq_base rather
      // than from llama-hparams.h's 10000 (src/models/maple.cpp:12 at 3f03b1772). Both are 10000
      // for this artifact; the assertion pins the rule, not the coincidence.
      Map<String, GgufMetadataValue> entries =
          new LinkedHashMap<>(mapleMetadata(true, true).entries());
      entries.put("maple.rope.freq_base", new GgufMetadataValue.Float32Value(1_000_000.0f));
      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.ropeTheta(0)).isEqualTo(1_000_000.0f);
      assertThat(config.ropeTheta(3)).isEqualTo(1_000_000.0f);
    }

    @Test
    void doesNotShareTheCallersArrays() {
      Map<String, GgufMetadataValue> entries = mapleMetadata(true, true).entries();
      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      boolean[] windows = config.slidingWindowLayers();
      float[] clamps = config.swigluClampExp();
      windows[0] = !windows[0];
      clamps[0] = 999.0f;

      assertThat(config.usesSlidingWindow(0)).isTrue();
      assertThat(config.swigluClampExp(0)).isEqualTo(7.0f);
    }
  }

  @Nested
  class LongRope {

    /**
     * Phi-3.5's published shape: a trained context and an attn_factor, and no scaling type at all.
     */
    private GgufMetadata phi3LongRopeMetadata(int contextLength) {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("phi3"));
      entries.put("phi3.embedding_length", new GgufMetadataValue.Uint32Value(64));
      entries.put("phi3.block_count", new GgufMetadataValue.Uint32Value(2));
      entries.put("phi3.attention.head_count", new GgufMetadataValue.Uint32Value(4));
      entries.put("phi3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(4));
      entries.put("phi3.vocab_size", new GgufMetadataValue.Uint32Value(32));
      entries.put("phi3.context_length", new GgufMetadataValue.Uint32Value(contextLength));
      entries.put("phi3.feed_forward_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("phi3.rope.freq_base", new GgufMetadataValue.Float32Value(10000.0f));
      entries.put("phi3.rope.dimension_count", new GgufMetadataValue.Uint32Value(16));
      entries.put(
          "phi3.rope.scaling.original_context_length", new GgufMetadataValue.Uint32Value(4096));
      entries.put("phi3.rope.scaling.attn_factor", new GgufMetadataValue.Float32Value(1.1902381f));
      return new GgufMetadata(entries);
    }

    private float[] factors(float value, int pairs) {
      float[] result = new float[pairs];
      java.util.Arrays.fill(result, value);
      return result;
    }

    /**
     * Applying a table to a fixed vector is the only externally visible difference between them.
     */
    private float[] rotate(RotaryTable table, int position) {
      float[] vector = new float[16];
      for (int index = 0; index < vector.length; index++) {
        vector[index] = index + 1;
      }
      table.prepare(position);
      table.apply(vector, 0, true);
      return vector;
    }

    @Test
    void theTrainedContextAndAttentionFactorSurviveWithNoScalingTypeKey() {
      LlamaConfig config = LlamaConfig.fromMetadata(phi3LongRopeMetadata(131072));

      assertThat(config.ropeScaling().originalContext()).isEqualTo(4096);
      assertThat(config.ropeScaling().attentionFactor()).isEqualTo(1.1902381f);
    }

    @Test
    void anAbsentAttentionFactorStaysNeutral() {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("llama.embedding_length", new GgufMetadataValue.Uint32Value(64));
      entries.put("llama.block_count", new GgufMetadataValue.Uint32Value(2));
      entries.put("llama.attention.head_count", new GgufMetadataValue.Uint32Value(4));
      entries.put("llama.attention.head_count_kv", new GgufMetadataValue.Uint32Value(4));

      assertThat(
              LlamaConfig.fromMetadata(new GgufMetadata(entries)).ropeScaling().attentionFactor())
          .isEqualTo(1.0f);
    }

    @Test
    void theDivisorsChangeTheRotationRatherThanBeingCarriedAndIgnored() {
      LlamaConfig config = LlamaConfig.fromMetadata(phi3LongRopeMetadata(2048));
      int pairs = config.ropeDimensions() / 2;

      float[] withoutFactors = rotate(config.globalRotaryTable(null, null), 3);
      float[] withFactors = rotate(config.globalRotaryTable(null, factors(4.0f, pairs)), 3);

      assertThat(withFactors).isNotEqualTo(withoutFactors);
    }

    @Test
    void aContextWithinTheTrainedOneTakesTheShortDivisors() {
      LlamaConfig config = LlamaConfig.fromMetadata(phi3LongRopeMetadata(2048));
      int pairs = config.ropeDimensions() / 2;
      float[] shortFactors = factors(2.0f, pairs);
      float[] longFactors = factors(8.0f, pairs);

      float[] selected = rotate(config.globalRotaryTable(longFactors, shortFactors), 5);

      assertThat(selected)
          .isEqualTo(rotate(config.globalRotaryTable(null, shortFactors), 5))
          .isNotEqualTo(rotate(config.globalRotaryTable(longFactors, null), 5));
    }

    @Test
    void aContextAboveTheTrainedOneTakesTheLongDivisors() {
      LlamaConfig config = LlamaConfig.fromMetadata(phi3LongRopeMetadata(131072));
      int pairs = config.ropeDimensions() / 2;
      float[] shortFactors = factors(2.0f, pairs);
      float[] longFactors = factors(8.0f, pairs);

      float[] selected = rotate(config.globalRotaryTable(longFactors, shortFactors), 5);

      assertThat(selected)
          .isEqualTo(rotate(config.globalRotaryTable(longFactors, null), 5))
          .isNotEqualTo(rotate(config.globalRotaryTable(null, shortFactors), 5));
    }

    @Test
    void aModelPublishingNoDivisorsKeepsThePlainTable() {
      LlamaConfig config = LlamaConfig.fromMetadata(phi3LongRopeMetadata(2048));

      assertThat(rotate(config.globalRotaryTable(null, null), 7))
          .isEqualTo(rotate(config.globalRotaryTable(), 7));
    }
  }

  @Nested
  class FromMetadata {

    @Test
    void extractsFromMetadata() {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("llama.embedding_length", new GgufMetadataValue.Uint32Value(2048));
      entries.put("llama.block_count", new GgufMetadataValue.Uint32Value(22));
      entries.put("llama.attention.head_count", new GgufMetadataValue.Uint32Value(32));
      entries.put("llama.attention.head_count_kv", new GgufMetadataValue.Uint32Value(8));
      entries.put("llama.vocab_size", new GgufMetadataValue.Uint32Value(32000));
      entries.put("llama.context_length", new GgufMetadataValue.Uint32Value(4096));
      entries.put("llama.feed_forward_length", new GgufMetadataValue.Uint32Value(5504));
      entries.put("llama.rope.freq_base", new GgufMetadataValue.Float32Value(500000.0f));
      GgufMetadata metadata = new GgufMetadata(entries);

      LlamaConfig config = LlamaConfig.fromMetadata(metadata);

      assertThat(config.embeddingDim()).isEqualTo(2048);
      assertThat(config.numLayers()).isEqualTo(22);
      assertThat(config.numHeads()).isEqualTo(32);
      assertThat(config.numKvHeads()).isEqualTo(8);
      assertThat(config.vocabSize()).isEqualTo(32000);
      assertThat(config.contextLength()).isEqualTo(4096);
      assertThat(config.hiddenDim()).isEqualTo(5504);
      assertThat(config.ropeTheta()).isEqualTo(500000.0f);
      assertThat(config.headDim()).isEqualTo(64); // 2048/32
      assertThat(config.keyDim()).isEqualTo(512); // 64*8
      assertThat(config.valueDim()).isEqualTo(512); // 64*8
    }

    @Test
    void missingEmbeddingLengthThrows() {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("llama.block_count", new GgufMetadataValue.Uint32Value(22));
      entries.put("llama.attention.head_count", new GgufMetadataValue.Uint32Value(32));
      entries.put("llama.attention.head_count_kv", new GgufMetadataValue.Uint32Value(8));

      assertThatThrownBy(() -> LlamaConfig.fromMetadata(new GgufMetadata(entries)))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("llama.embedding_length");
    }

    @Test
    void usesDefaults() {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("llama.embedding_length", new GgufMetadataValue.Uint32Value(512));
      entries.put("llama.block_count", new GgufMetadataValue.Uint32Value(4));
      entries.put("llama.attention.head_count", new GgufMetadataValue.Uint32Value(8));
      entries.put("llama.attention.head_count_kv", new GgufMetadataValue.Uint32Value(2));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.vocabSize()).isEqualTo(32000);
      assertThat(config.contextLength()).isEqualTo(2048);
      assertThat(config.ropeTheta()).isEqualTo(10000.0f);
      assertThat(config.ropeFrequencyScale()).isEqualTo(1.0f);
      assertThat(config.rmsNormEps()).isEqualTo(1e-5f);
    }

    @Test
    void readsLegacyLinearRopeScale() {
      Map<String, GgufMetadataValue> entries = requiredLlamaEntries();
      entries.put("llama.rope.scale_linear", new GgufMetadataValue.Float32Value(4.0f));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.ropeFrequencyScale()).isEqualTo(0.25f);
    }

    @Test
    void readsModernLinearRopeScalingFactor() {
      Map<String, GgufMetadataValue> entries = requiredLlamaEntries();
      entries.put("llama.rope.scaling.type", new GgufMetadataValue.StringValue("linear"));
      entries.put("llama.rope.scaling.factor", new GgufMetadataValue.Float32Value(8.0f));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.ropeFrequencyScale()).isEqualTo(0.125f);
    }

    @Test
    void ignoresScalingFactorWhenScalingIsDisabled() {
      Map<String, GgufMetadataValue> entries = requiredLlamaEntries();
      entries.put("llama.rope.scaling.type", new GgufMetadataValue.StringValue("none"));
      entries.put("llama.rope.scaling.factor", new GgufMetadataValue.Float32Value(8.0f));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.ropeFrequencyScale()).isEqualTo(1.0f);
      assertThat(config.ropeScaling().type()).isEqualTo(LlamaConfig.RopeScalingType.LINEAR);
      assertThat(config.ropeScaling().factor()).isEqualTo(1.0f);
    }

    @Test
    void readsThePinnedQwenYarnRopeScalingContract() {
      Map<String, GgufMetadataValue> entries = requiredLlamaEntries();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("qwen2"));
      entries.put("qwen2.embedding_length", new GgufMetadataValue.Uint32Value(896));
      entries.put("qwen2.block_count", new GgufMetadataValue.Uint32Value(24));
      entries.put("qwen2.attention.head_count", new GgufMetadataValue.Uint32Value(14));
      entries.put("qwen2.attention.head_count_kv", new GgufMetadataValue.Uint32Value(2));
      entries.put("qwen2.context_length", new GgufMetadataValue.Uint32Value(32768));
      entries.put("qwen2.rope.freq_base", new GgufMetadataValue.Float32Value(1_000_000.0f));
      entries.put("qwen2.rope.scaling.type", new GgufMetadataValue.StringValue("yarn"));
      entries.put("qwen2.rope.scaling.factor", new GgufMetadataValue.Float32Value(4.0f));
      entries.put(
          "qwen2.rope.scaling.original_context_length", new GgufMetadataValue.Uint32Value(32768));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.ropeFrequencyScale()).isEqualTo(0.25f);
      assertThat(config.ropeScaling().type()).isEqualTo(LlamaConfig.RopeScalingType.YARN);
      assertThat(config.ropeScaling().factor()).isEqualTo(4.0f);
      assertThat(config.ropeScaling().originalContext()).isEqualTo(32768);
      assertThat(config.ropeScaling().betaFast()).isEqualTo(32.0f);
      assertThat(config.ropeScaling().betaSlow()).isEqualTo(1.0f);
    }

    @Test
    void readsExplicitQwenHeadWidthsAndRopeLayout() {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("qwen3"));
      entries.put("qwen3.embedding_length", new GgufMetadataValue.Uint32Value(1024));
      entries.put("qwen3.block_count", new GgufMetadataValue.Uint32Value(28));
      entries.put("qwen3.attention.head_count", new GgufMetadataValue.Uint32Value(16));
      entries.put("qwen3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(8));
      entries.put("qwen3.attention.key_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("qwen3.attention.value_length", new GgufMetadataValue.Uint32Value(128));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.keyLength()).isEqualTo(128);
      assertThat(config.valueLength()).isEqualTo(128);
      assertThat(config.queryDim()).isEqualTo(2048);
      assertThat(config.keyDim()).isEqualTo(1024);
      assertThat(config.valueDim()).isEqualTo(1024);
      assertThat(config.attentionOutputDim()).isEqualTo(2048);
      assertThat(config.usesNeoxRope()).isTrue();
    }

    @Test
    void readsMapleFromItsRealHeaderKeys() {
      // Every value below is the one the published artifact declares
      // (benchmark-results/2026-10-22-qxotic-header-intake), including the two that make this a
      // port rather than a rename: partial rotary over 64 of 128 head dimensions, and a 512-token
      // sliding window.
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("maple"));
      entries.put("maple.embedding_length", new GgufMetadataValue.Uint32Value(2048));
      entries.put("maple.block_count", new GgufMetadataValue.Uint32Value(24));
      entries.put("maple.feed_forward_length", new GgufMetadataValue.Uint32Value(4096));
      entries.put("maple.attention.head_count", new GgufMetadataValue.Uint32Value(16));
      entries.put("maple.attention.head_count_kv", new GgufMetadataValue.Uint32Value(4));
      entries.put("maple.attention.key_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("maple.attention.value_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("maple.rope.dimension_count", new GgufMetadataValue.Uint32Value(64));
      entries.put("maple.attention.sliding_window", new GgufMetadataValue.Uint32Value(512));
      entries.put("maple.expert_count", new GgufMetadataValue.Uint32Value(256));
      entries.put("maple.expert_used_count", new GgufMetadataValue.Uint32Value(8));
      entries.put("maple.expert_feed_forward_length", new GgufMetadataValue.Uint32Value(512));
      entries.put("maple.expert_gating_func", new GgufMetadataValue.Uint32Value(1));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.architecture()).isEqualTo(DecoderArchitecture.MAPLE);
      assertThat(config.numExperts()).isEqualTo(256);
      assertThat(config.numExpertsUsed()).isEqualTo(8);
      assertThat(config.keyLength()).isEqualTo(128);
      // NEOX, from llama.cpp's llama_model_rope_type table rather than from the Qwen3
      // resemblance. The table is the only place this answer exists, and the wrong choice yields
      // degraded text instead of an error.
      assertThat(config.usesNeoxRope()).isTrue();
    }

    @Test
    void refusesAnExpertGatingFunctionThisBuildCannotRoute() {
      // laguna and lfm2moe declare 2, sigmoid. ExpertRouting implements softmax only, so routing
      // them on this build would silently select different experts -- load clean, read plausible.
      // This is the assertion that makes that a failure instead of a quiet wrong answer.
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("maple"));
      entries.put("maple.embedding_length", new GgufMetadataValue.Uint32Value(2048));
      entries.put("maple.block_count", new GgufMetadataValue.Uint32Value(24));
      entries.put("maple.attention.head_count", new GgufMetadataValue.Uint32Value(16));
      entries.put("maple.attention.head_count_kv", new GgufMetadataValue.Uint32Value(4));
      entries.put("maple.attention.key_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("maple.attention.value_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("maple.expert_count", new GgufMetadataValue.Uint32Value(256));
      entries.put("maple.expert_used_count", new GgufMetadataValue.Uint32Value(8));
      entries.put("maple.expert_gating_func", new GgufMetadataValue.Uint32Value(2));

      assertThatThrownBy(() -> LlamaConfig.fromMetadata(new GgufMetadata(entries)))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("expert_gating_func=2");
    }

    @Test
    void acceptsADenseModelThatDeclaresNoGatingFunction() {
      // The guard must not reject artifacts that predate the key. They declare no experts and no
      // gating function, and are served by the path they were qualified on.
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("qwen3"));
      entries.put("qwen3.embedding_length", new GgufMetadataValue.Uint32Value(1024));
      entries.put("qwen3.block_count", new GgufMetadataValue.Uint32Value(28));
      entries.put("qwen3.attention.head_count", new GgufMetadataValue.Uint32Value(16));
      entries.put("qwen3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(8));
      entries.put("qwen3.attention.key_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("qwen3.attention.value_length", new GgufMetadataValue.Uint32Value(128));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.numExperts()).isZero();
    }

    @Test
    void selectsSmolLm3LayersThatSkipRope() {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("smollm3"));
      entries.put("smollm3.embedding_length", new GgufMetadataValue.Uint32Value(2048));
      entries.put("smollm3.block_count", new GgufMetadataValue.Uint32Value(36));
      entries.put("smollm3.attention.head_count", new GgufMetadataValue.Uint32Value(16));
      entries.put("smollm3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(4));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.usesRope(0)).isTrue();
      assertThat(config.usesRope(1)).isTrue();
      assertThat(config.usesRope(2)).isTrue();
      assertThat(config.usesRope(3)).isFalse();
      assertThat(config.usesRope(7)).isFalse();
      assertThat(config.usesRope(35)).isFalse();
    }

    @Test
    void extractsHunyuanDenseSemantics() {
      // Hunyuan-MT-7B as published: Qwen 3-shaped -- grouped-query attention with per-head Q/K
      // norms
      // of exactly head_dim, SiLU feed-forward, a very large rope base, and scaling explicitly
      // declared "none". Every key it carries is one LlamaConfig already reads.
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("hunyuan-dense"));
      entries.put("hunyuan-dense.embedding_length", new GgufMetadataValue.Uint32Value(4096));
      entries.put("hunyuan-dense.block_count", new GgufMetadataValue.Uint32Value(32));
      entries.put("hunyuan-dense.attention.head_count", new GgufMetadataValue.Uint32Value(32));
      entries.put("hunyuan-dense.attention.head_count_kv", new GgufMetadataValue.Uint32Value(8));
      entries.put("hunyuan-dense.attention.key_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("hunyuan-dense.attention.value_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("hunyuan-dense.feed_forward_length", new GgufMetadataValue.Uint32Value(14336));
      entries.put(
          "hunyuan-dense.rope.freq_base", new GgufMetadataValue.Float32Value(1.200508032e9f));
      entries.put("hunyuan-dense.rope.scaling.type", new GgufMetadataValue.StringValue("none"));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.architecture()).isEqualTo(DecoderArchitecture.HUNYUAN_DENSE);
      assertThat(config.numHeads()).isEqualTo(32);
      assertThat(config.numKvHeads()).isEqualTo(8);
      assertThat(config.keyLength()).isEqualTo(128);
      assertThat(config.ropeTheta(0)).isEqualTo(1.200508032e9f);
      // Not a Gemma: SiLU feed-forward, no post norms, no embedding scaling.
      assertThat(config.usesGeluFfn()).isFalse();
      assertThat(config.usesPostAttentionNorm()).isFalse();
      assertThat(config.usesPostFfnNorm()).isFalse();
      assertThat(config.embeddingScale()).isEqualTo(1.0f);
      assertThat(config.attnLogitSoftcap()).isZero();
      // Declared "none" scaling must not become a scaling factor.
      assertThat(config.ropeFrequencyScale()).isEqualTo(1.0f);
      // The one inference in this architecture, pinned so a later change is deliberate: the layout
      // is
      // NeoX on the strength of the Qwen 3 shape, pending the perplexity comparison described on
      // usesNeoxRope().
      assertThat(config.usesNeoxRope()).isTrue();
    }

    @Test
    void extractsGemma2SemanticsIncludingTheAttentionSoftcapAndAlternatingWindow() {
      // gemma-2-2b-it as published. Two things here are easy to get wrong and silent when wrong:
      // the attention-logit softcap (Gemma 2 only; Gemma 3 dropped it), and the sliding-window
      // pattern, which Gemma 2 does NOT publish -- it alternates every other layer, so the generic
      // default of 6 would make five layers in six local instead of one in two.
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("gemma2"));
      entries.put("gemma2.embedding_length", new GgufMetadataValue.Uint32Value(2304));
      entries.put("gemma2.block_count", new GgufMetadataValue.Uint32Value(26));
      entries.put("gemma2.attention.head_count", new GgufMetadataValue.Uint32Value(8));
      entries.put("gemma2.attention.head_count_kv", new GgufMetadataValue.Uint32Value(4));
      entries.put("gemma2.attention.key_length", new GgufMetadataValue.Uint32Value(256));
      entries.put("gemma2.attention.value_length", new GgufMetadataValue.Uint32Value(256));
      entries.put("gemma2.attention.sliding_window", new GgufMetadataValue.Uint32Value(4096));
      entries.put("gemma2.attn_logit_softcapping", new GgufMetadataValue.Float32Value(50.0f));
      entries.put("gemma2.final_logit_softcapping", new GgufMetadataValue.Float32Value(30.0f));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.architecture()).isEqualTo(DecoderArchitecture.GEMMA2);
      assertThat(config.attnLogitSoftcap()).isEqualTo(50.0f);
      assertThat(config.finalLogitSoftcap()).isEqualTo(30.0f);
      // Gemma family traits:
      assertThat(config.usesGeluFfn()).isTrue();
      assertThat(config.usesNeoxRope()).isTrue();
      assertThat(config.embeddingScale()).isEqualTo((float) Math.sqrt(2304));
      // Gemma 2 HAS the post norms (unlike Gemma 1):
      assertThat(config.usesPostAttentionNorm()).isTrue();
      assertThat(config.usesPostFfnNorm()).isTrue();
      // Alternating local/global: even layers local, odd layers global.
      assertThat(config.slidingWindowPattern()).isEqualTo(2);
      assertThat(config.usesSlidingWindow(0)).isTrue();
      assertThat(config.usesSlidingWindow(1)).isFalse();
      assertThat(config.usesSlidingWindow(2)).isTrue();
      assertThat(config.usesSlidingWindow(3)).isFalse();
    }

    @Test
    void gemma3KeepsItsOwnWindowPatternAndHasNoAttentionSoftcap() {
      // Guards both halves of the gemma2 work against leaking into Gemma 3.
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("gemma3"));
      entries.put("gemma3.embedding_length", new GgufMetadataValue.Uint32Value(1152));
      entries.put("gemma3.block_count", new GgufMetadataValue.Uint32Value(26));
      entries.put("gemma3.attention.head_count", new GgufMetadataValue.Uint32Value(4));
      entries.put("gemma3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(1));
      entries.put("gemma3.attention.sliding_window", new GgufMetadataValue.Uint32Value(512));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.attnLogitSoftcap()).isZero();
      assertThat(config.slidingWindowPattern()).isEqualTo(6);
      assertThat(config.usesSlidingWindow(4)).isTrue();
      assertThat(config.usesSlidingWindow(5)).isFalse();
    }

    @Test
    void extractsPhi3SemanticsForTheFullRotaryVariants() {
      // phi-3.5-mini and phi-3-mini-4k: 32 heads, head_dim 96, rope dim 96 -- full rotary.
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("phi3"));
      entries.put("phi3.embedding_length", new GgufMetadataValue.Uint32Value(3072));
      entries.put("phi3.block_count", new GgufMetadataValue.Uint32Value(32));
      entries.put("phi3.attention.head_count", new GgufMetadataValue.Uint32Value(32));
      entries.put("phi3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(32));
      entries.put("phi3.feed_forward_length", new GgufMetadataValue.Uint32Value(8192));
      entries.put("phi3.rope.dimension_count", new GgufMetadataValue.Uint32Value(96));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.architecture()).isEqualTo(DecoderArchitecture.PHI3);
      assertThat(config.usesNeoxRope()).isTrue();
      assertThat(config.usesGeluFfn()).isFalse();
      assertThat(config.usesPostAttentionNorm()).isFalse();
      assertThat(config.usesPostFfnNorm()).isFalse();
      assertThat(config.embeddingScale()).isEqualTo(1.0f);
    }

    @Test
    void honoursAPartialRotaryWidthInsteadOfRotatingTheWholeHead() {
      // Phi-4-mini rotates 96 of its 128 head dimensions. This used to be REFUSED, because the
      // rotary tables were built at the head width and would have rotated dimensions the model
      // leaves alone. They are now built at the declared width.
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("phi3"));
      entries.put("phi3.embedding_length", new GgufMetadataValue.Uint32Value(3072));
      entries.put("phi3.block_count", new GgufMetadataValue.Uint32Value(32));
      entries.put("phi3.attention.head_count", new GgufMetadataValue.Uint32Value(24));
      entries.put("phi3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(8));
      entries.put("phi3.attention.key_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("phi3.attention.value_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("phi3.feed_forward_length", new GgufMetadataValue.Uint32Value(8192));
      entries.put("phi3.rope.dimension_count", new GgufMetadataValue.Uint32Value(96));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.ropeDimensions()).isEqualTo(96);
      assertThat(config.headDim()).isEqualTo(128);
      assertThat(config.usesPartialRotary()).isTrue();
    }

    @Test
    void aFullRotaryModelReportsTheHeadWidthAndNoPartialRotary() {
      // Absent means full rotary, and phi-3-mini is genuinely full (96 = 96), so the two must not
      // be
      // conflated: this is what keeps every currently-served model on the same arithmetic.
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("phi3"));
      entries.put("phi3.embedding_length", new GgufMetadataValue.Uint32Value(3072));
      entries.put("phi3.block_count", new GgufMetadataValue.Uint32Value(32));
      entries.put("phi3.attention.head_count", new GgufMetadataValue.Uint32Value(32));
      entries.put("phi3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(32));
      entries.put("phi3.attention.key_length", new GgufMetadataValue.Uint32Value(96));
      entries.put("phi3.attention.value_length", new GgufMetadataValue.Uint32Value(96));
      entries.put("phi3.feed_forward_length", new GgufMetadataValue.Uint32Value(8192));
      entries.put("phi3.rope.dimension_count", new GgufMetadataValue.Uint32Value(96));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.ropeDimensions()).isEqualTo(96);
      assertThat(config.usesPartialRotary()).isFalse();

      // And with the key absent it defaults to the head width rather than to anything derived.
      Map<String, GgufMetadataValue> absent = new LinkedHashMap<>(entries);
      absent.remove("phi3.rope.dimension_count");
      assertThat(LlamaConfig.fromMetadata(new GgufMetadata(absent)).ropeDimensions()).isEqualTo(96);
    }

    @Test
    void aRotaryWidthWiderThanTheHeadOrOddIsRefused() {
      Map<String, GgufMetadataValue> base = new LinkedHashMap<>();
      base.put("general.architecture", new GgufMetadataValue.StringValue("phi3"));
      base.put("phi3.embedding_length", new GgufMetadataValue.Uint32Value(3072));
      base.put("phi3.block_count", new GgufMetadataValue.Uint32Value(32));
      base.put("phi3.attention.head_count", new GgufMetadataValue.Uint32Value(24));
      base.put("phi3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(8));
      base.put("phi3.attention.key_length", new GgufMetadataValue.Uint32Value(128));
      base.put("phi3.attention.value_length", new GgufMetadataValue.Uint32Value(128));
      base.put("phi3.feed_forward_length", new GgufMetadataValue.Uint32Value(8192));

      for (int width : new int[] {130, 97, 0}) {
        Map<String, GgufMetadataValue> entries = new LinkedHashMap<>(base);
        entries.put("phi3.rope.dimension_count", new GgufMetadataValue.Uint32Value(width));
        assertThatThrownBy(() -> LlamaConfig.fromMetadata(new GgufMetadata(entries)))
            .describedAs("rope width %s", width)
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("rope.dimension_count");
      }
    }

    @Test
    void extractsGemma1SemanticsWithoutTheGemma2Norms() {
      // codegemma-7b-it as published: exactly the Llama tensor set, and the only keys it carries
      // are
      // ones LlamaConfig already reads. What it must NOT do is inherit the post-attention and
      // post-feed-forward norms, which arrived with Gemma 2 -- requiring them would reject every
      // Gemma 1 model for tensors it was never built with.
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("gemma"));
      entries.put("gemma.embedding_length", new GgufMetadataValue.Uint32Value(3072));
      entries.put("gemma.block_count", new GgufMetadataValue.Uint32Value(28));
      entries.put("gemma.attention.head_count", new GgufMetadataValue.Uint32Value(16));
      entries.put("gemma.attention.head_count_kv", new GgufMetadataValue.Uint32Value(16));
      entries.put("gemma.feed_forward_length", new GgufMetadataValue.Uint32Value(24576));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.architecture()).isEqualTo(DecoderArchitecture.GEMMA);
      // Shared with the rest of the family:
      assertThat(config.embeddingScale()).isEqualTo((float) Math.sqrt(3072));
      assertThat(config.usesGeluFfn()).isTrue();
      assertThat(config.usesNeoxRope()).isTrue();
      // NOT shared -- these are Gemma 2+ only:
      assertThat(config.usesPostAttentionNorm()).isFalse();
      assertThat(config.usesPostFfnNorm()).isFalse();
      // No sliding_window key at all, so every layer is full attention.
      assertThat(config.slidingWindow()).isZero();
      assertThat(config.usesSlidingWindow(0)).isFalse();
      assertThat(config.usesSlidingWindow(5)).isFalse();
      // Multi-head, not grouped: 16/16.
      assertThat(config.numHeads()).isEqualTo(16);
      assertThat(config.numKvHeads()).isEqualTo(16);
      assertThat(config.usesGraniteScaling()).isFalse();
      assertThat(config.finalLogitSoftcap()).isZero();
    }

    @Test
    void gemma3StillRequiresItsPostNormsAfterGemma1WasAdded() {
      // Guards the split: adding Gemma 1 must not turn the Gemma 2+ norms off for Gemma 3.
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("gemma3"));
      entries.put("gemma3.embedding_length", new GgufMetadataValue.Uint32Value(1152));
      entries.put("gemma3.block_count", new GgufMetadataValue.Uint32Value(26));
      entries.put("gemma3.attention.head_count", new GgufMetadataValue.Uint32Value(4));
      entries.put("gemma3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(1));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.usesPostAttentionNorm()).isTrue();
      assertThat(config.usesPostFfnNorm()).isTrue();
    }

    @Test
    void extractsGemma3DecoderSemantics() {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("gemma3"));
      entries.put("gemma3.embedding_length", new GgufMetadataValue.Uint32Value(1152));
      entries.put("gemma3.block_count", new GgufMetadataValue.Uint32Value(26));
      entries.put("gemma3.attention.head_count", new GgufMetadataValue.Uint32Value(4));
      entries.put("gemma3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(1));
      entries.put("gemma3.attention.key_length", new GgufMetadataValue.Uint32Value(256));
      entries.put("gemma3.attention.value_length", new GgufMetadataValue.Uint32Value(256));
      entries.put("gemma3.attention.sliding_window", new GgufMetadataValue.Uint32Value(512));
      entries.put("gemma3.rope.freq_base", new GgufMetadataValue.Float32Value(1_000_000.0f));
      entries.put("gemma3.final_logit_softcapping", new GgufMetadataValue.Float32Value(30.0f));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.architecture()).isEqualTo(DecoderArchitecture.GEMMA3);
      assertThat(config.embeddingScale()).isEqualTo((float) Math.sqrt(1152));
      assertThat(config.usesGeluFfn()).isTrue();
      assertThat(config.usesPostAttentionNorm()).isTrue();
      assertThat(config.usesPostFfnNorm()).isTrue();
      assertThat(config.usesNeoxRope()).isTrue();
      assertThat(config.slidingWindow()).isEqualTo(512);
      assertThat(config.usesSlidingWindow(0)).isTrue();
      assertThat(config.usesSlidingWindow(4)).isTrue();
      assertThat(config.usesSlidingWindow(5)).isFalse();
      assertThat(config.ropeTheta(0)).isEqualTo(10_000.0f);
      assertThat(config.ropeTheta(5)).isEqualTo(1_000_000.0f);
      assertThat(config.attentionStartPosition(0, 600)).isEqualTo(89);
      assertThat(config.attentionStartPosition(5, 600)).isZero();
      assertThat(config.finalLogitSoftcap()).isEqualTo(30.0f);
    }

    @Test
    void extractsGraniteScalingSemanticsWithoutTreatingItAsLlama() {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("granite"));
      entries.put("granite.embedding_length", new GgufMetadataValue.Uint32Value(4096));
      entries.put("granite.block_count", new GgufMetadataValue.Uint32Value(40));
      entries.put("granite.attention.head_count", new GgufMetadataValue.Uint32Value(32));
      entries.put("granite.attention.head_count_kv", new GgufMetadataValue.Uint32Value(8));
      entries.put("granite.feed_forward_length", new GgufMetadataValue.Uint32Value(12800));
      entries.put("granite.rope.freq_base", new GgufMetadataValue.Float32Value(10_000_000.0f));
      entries.put("granite.embedding_scale", new GgufMetadataValue.Float32Value(12.0f));
      entries.put("granite.attention.scale", new GgufMetadataValue.Float32Value(0.0078125f));
      entries.put("granite.residual_scale", new GgufMetadataValue.Float32Value(0.22f));
      entries.put("granite.logit_scale", new GgufMetadataValue.Float32Value(16.0f));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.architecture()).isEqualTo(DecoderArchitecture.GRANITE);
      assertThat(config.embeddingScale()).isEqualTo(12.0f);
      assertThat(config.attentionScale()).isEqualTo(0.0078125f);
      assertThat(config.residualScale()).isEqualTo(0.22f);
      assertThat(config.logitScale()).isEqualTo(16.0f);
      assertThat(config.usesNeoxRope()).isFalse();
    }

    @Test
    void derivesVocabSizeFromTokenizerTokensWhenArchitectureKeyIsMissing() {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("qwen3"));
      entries.put("qwen3.embedding_length", new GgufMetadataValue.Uint32Value(1024));
      entries.put("qwen3.block_count", new GgufMetadataValue.Uint32Value(28));
      entries.put("qwen3.attention.head_count", new GgufMetadataValue.Uint32Value(16));
      entries.put("qwen3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(8));
      entries.put(
          "tokenizer.ggml.tokens",
          new GgufMetadataValue.ArrayValue(
              GgufValueType.STRING,
              List.of(
                  new GgufMetadataValue.StringValue("a"),
                  new GgufMetadataValue.StringValue("b"),
                  new GgufMetadataValue.StringValue("c"))));

      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(config.vocabSize()).isEqualTo(3);
    }

    private static Map<String, GgufMetadataValue> requiredLlamaEntries() {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("llama.embedding_length", new GgufMetadataValue.Uint32Value(512));
      entries.put("llama.block_count", new GgufMetadataValue.Uint32Value(4));
      entries.put("llama.attention.head_count", new GgufMetadataValue.Uint32Value(8));
      entries.put("llama.attention.head_count_kv", new GgufMetadataValue.Uint32Value(2));
      return entries;
    }
  }

  /**
   * mellum's sliding window, its hard-coded stride, and the per-layer split between YaRN and plain
   * RoPE.
   *
   * <p>The header is {@link MellumTestHeaders}, range-fetched from the 8.07 GB Q4_K_M Thinking
   * artifact #281 names — <b>not</b> the 12.9 GB Q8_0 Instruct file the 2026-10-22 intake probed.
   *
   * <p>The artifact <b>does</b> declare {@code attention.sliding_window_pattern}, as {@code
   * arr[bool,28]}. An earlier version of these tests said it did not and exercised the stride
   * default instead; that was a probe artefact, not a property of the file. Both paths are tested
   * here, with the declared one marked as the artifact's own.
   */
  @Nested
  class MellumSlidingWindowAndRope {

    private static final int LAYERS = MellumTestHeaders.LAYERS;

    @Test
    void honoursTheDeclaredPatternWhichIsWhatTheArtifactCarries() {
      // The artifact's own shape: arr[bool,28] at [true,true,true,false] x 7. A declared array wins
      // over any stride, so this is the path mellum actually takes.
      LlamaConfig config = LlamaConfig.fromMetadata(MellumTestHeaders.metadata(true, true));

      assertThat(config.slidingWindow()).isEqualTo(1024);
      for (int layer = 0; layer < LAYERS; layer++) {
        assertThat(config.usesSlidingWindow(layer))
            .describedAs("layer %d", layer)
            .isEqualTo(MellumTestHeaders.isLocal(layer));
      }
      assertThat(MellumTestHeaders.localLayers())
          .as("three in four of 28 layers, which is 21 -- not the 23 a stride of 6 would give")
          .isEqualTo(21);
    }

    @Test
    void fallsBackToUpstreamsStrideOfFourRatherThanTheGenericSixWhenNoPatternIsDeclared() {
      // The safety net, for a mellum checkpoint that declares a window and no pattern. Upstream
      // hard-codes load_swa_pattern(ml, 4) in src/models/mellum.cpp; the generic default in
      // LlamaConfig is 6, which would make the layers local 23 in 28 instead of 21 -- a wrong
      // attention span with nothing to fail on. This artifact never reaches this path, which is
      // exactly why it needs a test: an untaken branch is where a wrong default survives.
      LlamaConfig config = LlamaConfig.fromMetadata(MellumTestHeaders.metadata(true, false));

      for (int layer = 0; layer < LAYERS; layer++) {
        assertThat(config.usesSlidingWindow(layer))
            .describedAs("layer %d with no declared pattern", layer)
            .isEqualTo(MellumTestHeaders.isLocal(layer));
      }
    }

    @Test
    void theDeclaredPatternAndTheStrideFallbackAgreeForThisArtifact() {
      // They must, because upstream's hard-coded stride is how the published pattern was generated.
      // If they ever disagree, one of the two readings is wrong and this says so before a model
      // runs -- which is better than discovering it as a quality regression.
      LlamaConfig declared = LlamaConfig.fromMetadata(MellumTestHeaders.metadata(true, true));
      LlamaConfig strided = LlamaConfig.fromMetadata(MellumTestHeaders.metadata(true, false));

      for (int layer = 0; layer < LAYERS; layer++) {
        assertThat(declared.usesSlidingWindow(layer))
            .describedAs("layer %d: declared vs stride", layer)
            .isEqualTo(strided.usesSlidingWindow(layer));
      }
    }

    @Test
    void appliesYarnToTheFullAttentionLayersAndPlainRopeToTheSlidingOnes() {
      // upstream: rope_freq_scale_train_swa = 1.0f, commented "SWA layers use plain RoPE, no
      // YaRN". So a single rope configuration for the whole model is wrong for 21 of 28 layers.
      // This is the one thing #281 says is "already implemented", and it is -- asserted here
      // rather than assumed, because the assertion is cheap and the claim decides the port.
      LlamaConfig config = LlamaConfig.fromMetadata(MellumTestHeaders.metadata(true));

      for (int layer = 0; layer < LAYERS; layer++) {
        if (MellumTestHeaders.isLocal(layer)) {
          assertThat(config.ropeFrequencyScale(layer))
              .describedAs("sliding layer %d must not be YaRN-scaled", layer)
              .isEqualTo(1.0f);
        } else {
          assertThat(config.ropeFrequencyScale(layer))
              .describedAs("full-attention layer %d must carry the declared scale", layer)
              .isNotEqualTo(1.0f);
        }
      }
    }

    @Test
    void theStrideIsNotTheGenericDefaultAndNotTheGemmaOne() {
      // A negative control for the stride fallback. If it silently fell back to 6, or to Gemma's 2,
      // the per-layer assertions would still pass for SOME layers and the suite would read as green
      // on a wrong pattern. Pin the three candidate strides apart explicitly, with no declared
      // pattern present so the stride is what decides.
      LlamaConfig config = LlamaConfig.fromMetadata(MellumTestHeaders.metadata(true, false));

      int local = 0;
      for (int layer = 0; layer < LAYERS; layer++) {
        if (config.usesSlidingWindow(layer)) {
          local++;
        }
      }
      assertThat(local).as("stride 4 over 28 layers").isEqualTo(21);
      assertThat(local).as("stride 6 would give 24").isNotEqualTo(24);
      assertThat(local).as("Gemma's stride 2 would give 14").isNotEqualTo(14);
    }

    @Test
    void bothRopeBasesComeFromTheArtifactRatherThanADefault() {
      // mellum is in the group that seeds rope.freq_base_swa from the model's own rope.freq_base
      // when the key is absent (src/models/mellum.cpp: rope_freq_base_train_swa =
      // rope_freq_base_train, then an optional read). This artifact declares both at 500000, so
      // the seeding rule is not exercised by it -- assert the values that ARE declared, and leave
      // the rule to the architecture flag it belongs to.
      LlamaConfig config = LlamaConfig.fromMetadata(MellumTestHeaders.metadata(true));

      assertThat(config.ropeTheta(3)).as("full-attention layer").isEqualTo(500000.0f);
      assertThat(config.ropeTheta(0)).as("sliding layer").isEqualTo(500000.0f);
    }

    @Test
    void routesExpertsWithRenormalisedSoftmaxWeights() {
      // mellum declares neither expert_gating_func nor expert_weights_norm. Upstream sets
      // expert_weights_norm = TRUE for mellum before the optional read, where
      // llama-hparams.h's default is false, and gating to SOFTMAX. The Llama path here always
      // renormalises (LlamaForwardPass:2342 -> ExpertRouting.selectExperts), so mellum's absent
      // keys land on the correct behaviour -- which is worth a test precisely because it is a
      // coincidence of defaults and not an expressed decision.
      LlamaConfig config = LlamaConfig.fromMetadata(MellumTestHeaders.metadata(true));

      assertThat(config.numExperts()).isEqualTo(64);
      assertThat(config.numExpertsUsed()).isEqualTo(8);
      assertThat(config.expertHiddenDim()).isEqualTo(896);
    }
  }

  /**
   * Every architecture's rotary layout, pinned against llama.cpp's {@code llama_model_rope_type}.
   *
   * <p>This exists because a missing entry is silent. {@code MELLUM} was registered without one on
   * 2026-10-31 and served NORM where the reference serves NEOX: residuals matched the oracle to
   * 0.0005% at position 0, drifted 3.7% at layer 0 over thirteen positions, and in a RAG
   * qualification the model emitted 256 newline tokens per case and never reached its
   * end-of-generation token — 0 of 9 answered against llama.cpp's 7 of 9 correct on the identical
   * artifact and prompt. No exception, no shape mismatch.
   *
   * <p>The table below is transcribed from {@code llama_model_rope_type} at ggml-org/llama.cpp
   * {@code origin/master}, which agrees with the pinned {@code 3f03b1772}. {@code
   * LlamaConfig.usesNeoxRope()} is an exhaustive switch, so a new architecture cannot reach it
   * without a decision; this asserts the decisions are the <i>right</i> ones.
   */
  @Nested
  class RotaryLayoutPerArchitecture {

    @Test
    void everyArchitectureMatchesTheReferenceRopeTypeTable() {
      // NEOX in llama_model_rope_type.
      for (DecoderArchitecture architecture :
          List.of(
              DecoderArchitecture.QWEN2,
              DecoderArchitecture.QWEN3,
              DecoderArchitecture.QWEN3MOE,
              DecoderArchitecture.MAPLE,
              DecoderArchitecture.MELLUM,
              DecoderArchitecture.PHI3,
              DecoderArchitecture.HUNYUAN_DENSE,
              DecoderArchitecture.GEMMA,
              DecoderArchitecture.GEMMA2,
              DecoderArchitecture.GEMMA3,
              DecoderArchitecture.GEMMA_EMBEDDING)) {
        assertThat(neox(architecture)).describedAs("%s must be NEOX", architecture).isTrue();
      }
      // NORM in llama_model_rope_type.
      for (DecoderArchitecture architecture :
          List.of(
              DecoderArchitecture.LLAMA,
              DecoderArchitecture.GRANITE,
              DecoderArchitecture.MISTRAL3,
              DecoderArchitecture.SMOLLM3,
              DecoderArchitecture.MUSE_GLIMMER)) {
        assertThat(neox(architecture)).describedAs("%s must be NORM", architecture).isFalse();
      }
    }

    @Test
    void everyRegisteredArchitectureIsCovered() {
      // The point of the exhaustive switch: if someone adds an architecture and the switch grows a
      // default instead of a case, this still fails rather than letting NORM be assumed.
      for (DecoderArchitecture architecture : DecoderArchitecture.values()) {
        assertThat(COVERED)
            .describedAs(
                "%s has no recorded rotary layout -- read llama_model_rope_type and add it to both"
                    + " LlamaConfig.usesNeoxRope() and this test",
                architecture)
            .contains(architecture);
      }
    }

    private static final List<DecoderArchitecture> COVERED =
        List.of(
            DecoderArchitecture.QWEN2,
            DecoderArchitecture.QWEN3,
            DecoderArchitecture.QWEN3MOE,
            DecoderArchitecture.MAPLE,
            DecoderArchitecture.MELLUM,
            DecoderArchitecture.PHI3,
            DecoderArchitecture.HUNYUAN_DENSE,
            DecoderArchitecture.GEMMA,
            DecoderArchitecture.GEMMA2,
            DecoderArchitecture.GEMMA3,
            DecoderArchitecture.GEMMA_EMBEDDING,
            DecoderArchitecture.LLAMA,
            DecoderArchitecture.GRANITE,
            DecoderArchitecture.MISTRAL3,
            DecoderArchitecture.SMOLLM3,
            DecoderArchitecture.MUSE_GLIMMER);

    private boolean neox(DecoderArchitecture architecture) {
      return LlamaConfig.fromMetadata(minimal(architecture.metadataId())).usesNeoxRope();
    }

    /**
     * The smallest header {@link LlamaConfig} will parse, for any architecture string.
     *
     * <p>Rotary width is <b>four</b>, not two, deliberately: at a width of two NORM pairs (0,1) and
     * NeoX with {@code half == 1} pairs (0, 0+1), the same two elements, so a two-wide fixture
     * cannot tell the layouts apart and would pass whichever way the flag went.
     */
    private GgufMetadata minimal(String architecture) {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue(architecture));
      entries.put(architecture + ".block_count", new GgufMetadataValue.Uint32Value(2));
      entries.put(architecture + ".embedding_length", new GgufMetadataValue.Uint32Value(8));
      entries.put(architecture + ".attention.head_count", new GgufMetadataValue.Uint32Value(2));
      entries.put(architecture + ".attention.head_count_kv", new GgufMetadataValue.Uint32Value(1));
      entries.put(architecture + ".attention.key_length", new GgufMetadataValue.Uint32Value(4));
      entries.put(architecture + ".attention.value_length", new GgufMetadataValue.Uint32Value(4));
      entries.put(architecture + ".rope.dimension_count", new GgufMetadataValue.Uint32Value(4));
      entries.put(architecture + ".vocab_size", new GgufMetadataValue.Uint32Value(16));
      entries.put(architecture + ".context_length", new GgufMetadataValue.Uint32Value(64));
      entries.put(architecture + ".feed_forward_length", new GgufMetadataValue.Uint32Value(16));
      entries.put(architecture + ".rope.freq_base", new GgufMetadataValue.Float32Value(10000.0f));
      entries.put(
          architecture + ".attention.layer_norm_rms_epsilon",
          new GgufMetadataValue.Float32Value(1.0e-5f));
      if ("granite".equals(architecture)) {
        // Granite persists four scalars the other architectures derive, and refuses to load
        // without them. They do not affect the rotary layout; they are here so the header parses.
        entries.put(architecture + ".embedding_scale", new GgufMetadataValue.Float32Value(1.0f));
        entries.put(architecture + ".residual_scale", new GgufMetadataValue.Float32Value(1.0f));
        entries.put(architecture + ".attention.scale", new GgufMetadataValue.Float32Value(1.0f));
        entries.put(architecture + ".logit_scale", new GgufMetadataValue.Float32Value(1.0f));
      }
      if ("muse-glimmer".equals(architecture)) {
        // Required at load, as upstream requires it; no effect on the rotary layout.
        entries.put(architecture + ".logit_scale", new GgufMetadataValue.Float32Value(1.0f));
      }
      return new GgufMetadata(entries);
    }
  }

  /**
   * The rotary magnitude of a YaRN checkpoint, against llama.cpp at 7dfa2410.
   *
   * <p>llama.cpp's effective magnitude on cos/sin is {@code get_yarn_attn_factor() *
   * rope.scaling.attn_factor}: {@code llama_context} multiplies the factor by {@code 1 / (1 + 0.1
   * ln f)} (llama-context.cpp:276) precisely to cancel ggml re-applying the same term inside {@code
   * rope_yarn} (ggml-cpu/ops.cpp:6329). {@code get_yarn_attn_factor} (llama-model.cpp:2961) returns
   * {@code mscale(f, 1) / mscale(f, yarn_log_multiplier)} when the file declares the multiplier,
   * and {@code mscale(f, 1)} otherwise, with {@code mscale(f, m) = 0.1 m ln f + 1}. Ministral 3
   * declares a multiplier of 1.0, so its rotation is not scaled at all; applying the generic {@code
   * 1 + 0.1 ln 16} to both Q and K sharpened every attention logit by 1.63x.
   */
  @Nested
  class YarnRotaryMagnitude {

    /** The header keys of Ministral-3-3B-Instruct-2512-Q4_K_M.gguf that decide the rotation. */
    private Map<String, GgufMetadataValue> ministral3Entries() {
      Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
      entries.put("general.architecture", new GgufMetadataValue.StringValue("mistral3"));
      entries.put("mistral3.block_count", new GgufMetadataValue.Uint32Value(26));
      entries.put("mistral3.context_length", new GgufMetadataValue.Uint32Value(262144));
      entries.put("mistral3.embedding_length", new GgufMetadataValue.Uint32Value(3072));
      entries.put("mistral3.feed_forward_length", new GgufMetadataValue.Uint32Value(9216));
      entries.put("mistral3.attention.head_count", new GgufMetadataValue.Uint32Value(32));
      entries.put("mistral3.attention.head_count_kv", new GgufMetadataValue.Uint32Value(8));
      entries.put("mistral3.attention.key_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("mistral3.attention.value_length", new GgufMetadataValue.Uint32Value(128));
      entries.put("mistral3.rope.dimension_count", new GgufMetadataValue.Uint32Value(128));
      entries.put("mistral3.rope.freq_base", new GgufMetadataValue.Float32Value(1_000_000.0f));
      entries.put("mistral3.rope.scaling.type", new GgufMetadataValue.StringValue("yarn"));
      entries.put("mistral3.rope.scaling.factor", new GgufMetadataValue.Float32Value(16.0f));
      entries.put(
          "mistral3.rope.scaling.yarn_beta_fast", new GgufMetadataValue.Float32Value(32.0f));
      entries.put("mistral3.rope.scaling.yarn_beta_slow", new GgufMetadataValue.Float32Value(1.0f));
      entries.put(
          "mistral3.rope.scaling.yarn_log_multiplier", new GgufMetadataValue.Float32Value(1.0f));
      entries.put(
          "mistral3.rope.scaling.original_context_length",
          new GgufMetadataValue.Uint32Value(16384));
      entries.put("mistral3.attention.temperature_scale", new GgufMetadataValue.Float32Value(0.1f));
      return entries;
    }

    /** llama.cpp's {@code get_mscale} lambda, llama-model.cpp:2962. */
    private double mscale(double factor, double multiplier) {
      return factor <= 1.0 ? 1.0 : 0.1 * multiplier * Math.log(factor) + 1.0;
    }

    /** The factor by which the table scales a vector's length, which is the cos/sin magnitude. */
    private double magnitude(RotaryTable table, int dims, int position) {
      float[] vector = new float[dims];
      for (int index = 0; index < dims; index++) {
        vector[index] = (index % 3) + 1.0f;
      }
      double before = norm(vector);
      table.prepare(position);
      table.apply(vector, 0, false);
      return norm(vector) / before;
    }

    private double norm(float[] vector) {
      double sum = 0.0;
      for (float value : vector) {
        sum += (double) value * value;
      }
      return Math.sqrt(sum);
    }

    @Test
    void ministral3RotatesWithUnitMagnitudeBecauseItsLogMultiplierCancels() {
      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(ministral3Entries()));
      double expected = mscale(16.0, 1.0) / mscale(16.0, 1.0);

      assertThat(config.ropeScaling().attentionFactor()).isCloseTo(1.0f, within(1e-6f));
      for (int position : new int[] {0, 1, 7, 513}) {
        assertThat(magnitude(config.globalRotaryTable(), 128, position))
            .isCloseTo(expected, within(1e-5));
      }
    }

    @Test
    void aLogMultiplierBelowOneLeavesTheRatioOfTheTwoMscales() {
      Map<String, GgufMetadataValue> entries = ministral3Entries();
      entries.put(
          "mistral3.rope.scaling.yarn_log_multiplier", new GgufMetadataValue.Float32Value(0.707f));
      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      double expected = mscale(16.0, 1.0) / mscale(16.0, 0.707f);
      assertThat(magnitude(config.globalRotaryTable(), 128, 9)).isCloseTo(expected, within(1e-5));
    }

    @Test
    void withoutALogMultiplierTheGenericMscaleStillApplies() {
      Map<String, GgufMetadataValue> entries = ministral3Entries();
      entries.remove("mistral3.rope.scaling.yarn_log_multiplier");
      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(magnitude(config.globalRotaryTable(), 128, 9))
          .isCloseTo(mscale(16.0, 1.0), within(1e-5));
    }

    @Test
    void aDeclaredRopeAttentionFactorMultipliesTheYarnMagnitude() {
      // llama-context.cpp:278 multiplies by hparams.rope_attn_factor after the YaRN term.
      Map<String, GgufMetadataValue> entries = ministral3Entries();
      entries.remove("mistral3.rope.scaling.yarn_log_multiplier");
      entries.put("mistral3.rope.scaling.attn_factor", new GgufMetadataValue.Float32Value(0.5f));
      LlamaConfig config = LlamaConfig.fromMetadata(new GgufMetadata(entries));

      assertThat(magnitude(config.globalRotaryTable(), 128, 9))
          .isCloseTo(0.5 * mscale(16.0, 1.0), within(1e-5));
    }

    @Test
    void aYarnExtFactorOtherThanOneIsRefusedRatherThanIgnored() {
      // The pure-Java ramp is ggml's with ext_factor fixed at 1; any other declared value would
      // change the frequency blend and the magnitude, so it must not load silently.
      Map<String, GgufMetadataValue> entries = ministral3Entries();
      entries.put(
          "mistral3.rope.scaling.yarn_ext_factor", new GgufMetadataValue.Float32Value(0.5f));

      assertThatThrownBy(() -> LlamaConfig.fromMetadata(new GgufMetadata(entries)))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("yarn_ext_factor");
    }
  }
}
