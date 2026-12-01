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
package com.integrallis.models.backend.purejava.qwen35;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.backend.purejava.gguf.GgufMetadata;
import com.integrallis.models.backend.purejava.gguf.GgufMetadataValue;
import com.integrallis.models.backend.purejava.gguf.GgufValueType;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("unit")
class Qwen35ConfigTest {

  @Test
  void parsesThePinnedDense08BShape() {
    Qwen35Config config = Qwen35Config.fromMetadata(metadata());

    assertThat(config.embeddingDim()).isEqualTo(1_024);
    assertThat(config.numLayers()).isEqualTo(24);
    assertThat(config.numHeads()).isEqualTo(8);
    assertThat(config.numKvHeads()).isEqualTo(2);
    assertThat(config.attentionHeadDim()).isEqualTo(256);
    assertThat(config.hiddenDim()).isEqualTo(3_584);
    assertThat(config.vocabSize()).isEqualTo(248_320);
    assertThat(config.contextLength()).isEqualTo(262_144);
    assertThat(config.gdnKeyHeads()).isEqualTo(16);
    assertThat(config.gdnValueHeads()).isEqualTo(16);
    assertThat(config.gdnHeadDim()).isEqualTo(128);
    assertThat(config.gdnKeyDim()).isEqualTo(2_048);
    assertThat(config.gdnValueDim()).isEqualTo(2_048);
    assertThat(config.gdnConvDim()).isEqualTo(6_144);
    assertThat(config.gdnConvKernel()).isEqualTo(4);
    assertThat(config.ropeDimension()).isEqualTo(64);
    assertThat(config.fullAttentionLayers()).containsExactly(3, 7, 11, 15, 19, 23);
  }

  @Test
  void rejectsIncompatibleGdnHeadWidths() {
    Map<String, GgufMetadataValue> entries = entries();
    entries.put("qwen35.ssm.inner_size", uint(4_096));

    assertThatThrownBy(() -> Qwen35Config.fromMetadata(new GgufMetadata(entries)))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("Gated DeltaNet key and value head dimensions");
  }

  @Test
  void acceptsTheGroupedGdnHeadLayoutUsedByDenseFourAndNineBillionParameterModels() {
    Map<String, GgufMetadataValue> entries = entries();
    entries.put("qwen35.ssm.time_step_rank", uint(32));
    entries.put("qwen35.ssm.inner_size", uint(4_096));

    Qwen35Config config = Qwen35Config.fromMetadata(new GgufMetadata(entries));

    assertThat(config.gdnKeyHeads()).isEqualTo(16);
    assertThat(config.gdnValueHeads()).isEqualTo(32);
    assertThat(config.gdnKeyDim()).isEqualTo(2_048);
    assertThat(config.gdnValueDim()).isEqualTo(4_096);
  }

  @Test
  void rejectsAnArchitectureThatOnlyLooksSimilar() {
    Map<String, GgufMetadataValue> entries = entries();
    entries.put("general.architecture", new GgufMetadataValue.StringValue("qwen3"));

    assertThatThrownBy(() -> Qwen35Config.fromMetadata(new GgufMetadata(entries)))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("general.architecture")
        .hasMessageContaining("qwen35")
        .hasMessageContaining("found qwen3");
  }

  @Test
  void parsesTheRoutedVariantUnderItsOwnPrefix() {
    // qwen35moe is the same hybrid: the Kwaipilot KAT-Coder-V2.5-Dev header carries the full ssm.*
    // set, full_attention_interval and the attention keys exactly as qwen35 does, under its own
    // prefix, plus the expert keys. Only the feed-forward half differs.
    Qwen35Config config = Qwen35Config.fromMetadata(new GgufMetadata(moeEntries()));

    assertThat(config.usesMixtureOfExperts()).isTrue();
    assertThat(config.numExperts()).isEqualTo(256);
    assertThat(config.numExpertsUsed()).isEqualTo(8);
    assertThat(config.expertHiddenDim()).isEqualTo(512);
    assertThat(config.sharedExpertHiddenDim()).isEqualTo(512);
    // The hybrid half is read identically.
    assertThat(config.numLayers()).isEqualTo(40);
    // The real numbers also satisfy the existing hybrid validators: inner 4096 / 32 value heads =
    // 128 = the state size, and 32 value heads divides by 16 key heads.
    assertThat(config.gdnInnerDim()).isEqualTo(4_096);
    assertThat(config.fullAttentionInterval()).isEqualTo(4);
    assertThat(config.attentionHeadDim()).isEqualTo(256);
  }

  @Test
  void aFullyRoutedModelMayPublishNoDenseFeedForwardWidth() {
    // The real file carries no feed_forward_length at all, because every layer is routed. Requiring
    // it rejected the whole variant.
    Map<String, GgufMetadataValue> entries = moeEntries();
    assertThat(entries).doesNotContainKey("qwen35moe.feed_forward_length");

    Qwen35Config config = Qwen35Config.fromMetadata(new GgufMetadata(entries));

    assertThat(config.hiddenDim()).isZero();
    // And the dense variant still requires it, so the relaxation is scoped to routed models.
    Map<String, GgufMetadataValue> dense = entries();
    dense.remove("qwen35.feed_forward_length");
    assertThatThrownBy(() -> Qwen35Config.fromMetadata(new GgufMetadata(dense)))
        .isInstanceOf(IllegalArgumentException.class);
  }

  @Test
  void theDenseVariantReportsNoExpertsAndIsUnchanged() {
    Qwen35Config config = Qwen35Config.fromMetadata(metadata());

    assertThat(config.usesMixtureOfExperts()).isFalse();
    assertThat(config.numExperts()).isZero();
    assertThat(config.hiddenDim()).isEqualTo(3_584);
  }

  @Test
  void halfDeclaredExpertMetadataIsRefused() {
    // Treating a half-declared mixture as dense would skip the routed feed-forward silently, and
    // that
    // is where nearly all of the model's capacity lives.
    Map<String, GgufMetadataValue> entries = moeEntries();
    entries.remove("qwen35moe.expert_shared_feed_forward_length");

    assertThatThrownBy(() -> Qwen35Config.fromMetadata(new GgufMetadata(entries)))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("sharedExpertHiddenDim");
  }

  @Test
  void anUnrelatedArchitectureIsStillRefused() {
    Map<String, GgufMetadataValue> entries = entries();
    entries.put("general.architecture", new GgufMetadataValue.StringValue("qwen3"));

    assertThatThrownBy(() -> Qwen35Config.fromMetadata(new GgufMetadata(entries)))
        .isInstanceOf(IllegalArgumentException.class)
        // Every accepted name, so a reader of the failure knows what this decoder does serve.
        .hasMessageContaining("qwen35")
        .hasMessageContaining("qwen35moe")
        .hasMessageContaining("qwen3next");
  }

  /**
   * Qwen3.5-35B-A3B declares {@code block_count} 41 with {@code nextn_predict_layers} 1: block 40
   * is the multi-token-prediction head, with {@code nextn.*} tensors and no attention projection.
   * Counting it as a decoder layer made the load look for {@code blk.40.attn_qkv.weight} (parity
   * run, 2026-12-01).
   */
  @Test
  void multiTokenPredictionBlocksAreNotDecoderLayers() {
    Map<String, GgufMetadataValue> entries = moeEntries();
    entries.put("qwen35moe.block_count", uint(41));
    entries.put("qwen35moe.nextn_predict_layers", uint(1));

    assertThat(Qwen35Config.fromMetadata(new GgufMetadata(entries)).numLayers()).isEqualTo(40);
  }

  /**
   * The published Qwen3-Next-80B-A3B GGUF (unsloth, Q4_0) has no {@code full_attention_interval};
   * llama.cpp then uses 4 (src/models/qwen3next.cpp:18 at 7dfa2410). Models required the key and
   * refused the file (parity run, 2026-12-01).
   */
  @Test
  void aMissingFullAttentionIntervalDefaultsToFour() {
    Map<String, GgufMetadataValue> entries = moeEntries();
    entries.remove("qwen35moe.full_attention_interval");

    assertThat(Qwen35Config.fromMetadata(new GgufMetadata(entries)).fullAttentionInterval())
        .isEqualTo(4);
  }

  @Test
  void recurrentLayersThatDisagreeWithTheIntervalAreRefused() {
    Map<String, GgufMetadataValue> entries = moeEntries();
    List<GgufMetadataValue> layers = new java.util.ArrayList<>();
    for (int layer = 0; layer < 40; layer++) {
      // Every third block full attention, against an interval of 4.
      layers.add(new GgufMetadataValue.BoolValue((layer + 1) % 3 != 0));
    }
    entries.put(
        "qwen35moe.attention.recurrent_layers",
        new GgufMetadataValue.ArrayValue(GgufValueType.BOOL, layers));

    assertThatThrownBy(() -> Qwen35Config.fromMetadata(new GgufMetadata(entries)))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("recurrent_layers disagrees");
  }

  @Test
  void nextnCoveringEveryBlockIsRefused() {
    Map<String, GgufMetadataValue> entries = moeEntries();
    entries.put("qwen35moe.nextn_predict_layers", uint(40));

    assertThatThrownBy(() -> Qwen35Config.fromMetadata(new GgufMetadata(entries)))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("nextn_predict_layers");
  }

  /** The routed variant, keyed as the real Kwaipilot header is. */
  private static Map<String, GgufMetadataValue> moeEntries() {
    Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
    entries.put("general.architecture", new GgufMetadataValue.StringValue("qwen35moe"));
    entries.put("qwen35moe.block_count", uint(40));
    entries.put("qwen35moe.context_length", uint(262_144));
    entries.put("qwen35moe.embedding_length", uint(2_048));
    entries.put("qwen35moe.attention.head_count", uint(16));
    entries.put("qwen35moe.attention.head_count_kv", uint(2));
    entries.put("qwen35moe.attention.key_length", uint(256));
    entries.put("qwen35moe.attention.value_length", uint(256));
    entries.put("qwen35moe.attention.layer_norm_rms_epsilon", f32(1.0e-6f));
    entries.put("qwen35moe.rope.freq_base", f32(10_000_000.0f));
    entries.put("qwen35moe.rope.dimension_count", uint(64));
    entries.put("qwen35moe.ssm.conv_kernel", uint(4));
    entries.put("qwen35moe.ssm.state_size", uint(128));
    entries.put("qwen35moe.ssm.group_count", uint(16));
    entries.put("qwen35moe.ssm.time_step_rank", uint(32));
    entries.put("qwen35moe.ssm.inner_size", uint(4_096));
    entries.put("qwen35moe.full_attention_interval", uint(4));
    entries.put("qwen35moe.vocab_size", uint(151_936));
    entries.put("qwen35moe.expert_count", uint(256));
    entries.put("qwen35moe.expert_used_count", uint(8));
    entries.put("qwen35moe.expert_feed_forward_length", uint(512));
    entries.put("qwen35moe.expert_shared_feed_forward_length", uint(512));
    return entries;
  }

  private static GgufMetadata metadata() {
    return new GgufMetadata(entries());
  }

  private static Map<String, GgufMetadataValue> entries() {
    Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
    entries.put("general.architecture", new GgufMetadataValue.StringValue("qwen35"));
    entries.put("qwen35.block_count", uint(24));
    entries.put("qwen35.context_length", uint(262_144));
    entries.put("qwen35.embedding_length", uint(1_024));
    entries.put("qwen35.feed_forward_length", uint(3_584));
    entries.put("qwen35.attention.head_count", uint(8));
    entries.put("qwen35.attention.head_count_kv", uint(2));
    entries.put("qwen35.attention.key_length", uint(256));
    entries.put("qwen35.attention.value_length", uint(256));
    entries.put("qwen35.attention.layer_norm_rms_epsilon", f32(1.0e-6f));
    entries.put("qwen35.rope.freq_base", f32(10_000_000.0f));
    entries.put("qwen35.rope.dimension_count", uint(64));
    entries.put("qwen35.ssm.conv_kernel", uint(4));
    entries.put("qwen35.ssm.state_size", uint(128));
    entries.put("qwen35.ssm.group_count", uint(16));
    entries.put("qwen35.ssm.time_step_rank", uint(16));
    entries.put("qwen35.ssm.inner_size", uint(2_048));
    entries.put("qwen35.full_attention_interval", uint(4));
    entries.put("qwen35.vocab_size", uint(248_320));
    return entries;
  }

  private static GgufMetadataValue.Uint32Value uint(int value) {
    return new GgufMetadataValue.Uint32Value(value);
  }

  private static GgufMetadataValue.Float32Value f32(float value) {
    return new GgufMetadataValue.Float32Value(value);
  }
}
