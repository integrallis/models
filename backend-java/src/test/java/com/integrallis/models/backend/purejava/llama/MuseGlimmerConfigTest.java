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

import com.integrallis.models.backend.purejava.fixture.MuseGlimmerTestHeaders;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * The muse-glimmer graph decisions, read from the artifact's own header keys.
 *
 * <p>Every expectation is the reference's, cited from ggml-org/llama.cpp
 * 627e27c65c9c6aa9f737683cecba7d93dff4b99b: {@code src/models/muse-glimmer.cpp} for the graph and
 * {@code src/llama-model.cpp} {@code llama_model_rope_type} for the rotary layout.
 */
@Tag("unit")
class MuseGlimmerConfigTest {

  private static final int LAYERS = MuseGlimmerTestHeaders.LAYERS;

  @Test
  void resolvesTheArchitectureFromTheHeader() {
    LlamaConfig config = LlamaConfig.fromMetadata(MuseGlimmerTestHeaders.metadata(true));
    assertThat(config.architecture()).isEqualTo(DecoderArchitecture.MUSE_GLIMMER);
    assertThat(config.numLayers()).isEqualTo(LAYERS);
    assertThat(config.queryDim()).isEqualTo(4096);
    assertThat(config.keyDim()).isEqualTo(256);
    assertThat(config.attentionScale()).isEqualTo((float) (1.0 / Math.sqrt(128)));
  }

  @Test
  void ropesWithInterleavedPairs() {
    // llama_model_rope_type lists LLM_ARCH_MUSE_GLIMMER under LLAMA_ROPE_TYPE_NORM.
    assertThat(LlamaConfig.fromMetadata(MuseGlimmerTestHeaders.metadata(true)).usesNeoxRope())
        .isFalse();
  }

  @Test
  void slidesTheWindowOnTheDeclaredLayersOnly() {
    LlamaConfig config = LlamaConfig.fromMetadata(MuseGlimmerTestHeaders.metadata(true));
    for (int layer = 0; layer < LAYERS; layer++) {
      assertThat(config.usesSlidingWindow(layer))
          .as("layer %d", layer)
          .isEqualTo(MuseGlimmerTestHeaders.isLocal(layer));
    }
    assertThat(config.slidingWindow()).isEqualTo(2048);
  }

  @Test
  void ropesExactlyTheLocalLayers() {
    // hparams.rope_pattern = hparams.is_swa_impl: the global layers carry no position at all.
    LlamaConfig config = LlamaConfig.fromMetadata(MuseGlimmerTestHeaders.metadata(true));
    for (int layer = 0; layer < LAYERS; layer++) {
      assertThat(config.usesRope(layer))
          .as("layer %d", layer)
          .isEqualTo(MuseGlimmerTestHeaders.isLocal(layer));
    }
  }

  @Test
  void withoutADeclaredPatternFallsBackToUpstreamsStrideOfFour() {
    // load_swa_pattern(ml, 4) in muse-glimmer.cpp: the stride when the key is absent.
    LlamaConfig config = LlamaConfig.fromMetadata(MuseGlimmerTestHeaders.metadata(false));
    for (int layer = 0; layer < LAYERS; layer++) {
      assertThat(config.usesSlidingWindow(layer)).as("layer %d", layer).isEqualTo(layer % 4 != 3);
    }
  }

  @Test
  void slidingWindowRopeBaseIsTheDeclaredOne() {
    LlamaConfig config = LlamaConfig.fromMetadata(MuseGlimmerTestHeaders.metadata(true));
    assertThat(config.ropeTheta(0)).isEqualTo(500000.0f);
    assertThat(config.ropeFrequencyScale(0)).isEqualTo(1.0f);
  }

  @Test
  void normalisesTheEmbeddingGatesAttentionAndSandwichesBothSublayers() {
    LlamaConfig config = LlamaConfig.fromMetadata(MuseGlimmerTestHeaders.metadata(true));
    assertThat(config.usesEmbeddingNorm()).isTrue();
    assertThat(config.usesAttentionOutputGate()).isTrue();
    assertThat(config.usesPostAttentionNorm()).isTrue();
    assertThat(config.usesPostFfnNorm()).isTrue();
    assertThat(config.usesGeluFfn()).isFalse();
    assertThat(config.embeddingScale()).isEqualTo(1.0f);
  }

  @Test
  void postNormsUseTheirOwnEpsilon() {
    // `const float post_norm_eps = 1e-8f;` in the graph; config.json post_norm_eps 1e-08.
    LlamaConfig config = LlamaConfig.fromMetadata(MuseGlimmerTestHeaders.metadata(true));
    assertThat(config.postNormEps()).isEqualTo(1e-8f);
    assertThat(config.rmsNormEps()).isEqualTo(9.999999747378752e-06f);
  }

  @Test
  void multipliesLogitsByTheDeclaredScaleThenSoftcaps() {
    // `cur = ggml_scale(ctx0, cur, hparams.f_logit_scale)`: a multiplier, where Granite divides.
    LlamaConfig config = LlamaConfig.fromMetadata(MuseGlimmerTestHeaders.metadata(true));
    assertThat(config.logitMultiplier()).isEqualTo(0.1961161345243454f);
    assertThat(config.logitScale()).isEqualTo(1.0f);
    assertThat(config.finalLogitSoftcap()).isEqualTo(20.0f);
  }

  @Test
  void otherArchitecturesKeepTheirArithmetic() {
    LlamaConfig llama =
        new LlamaConfig(
            DecoderArchitecture.LLAMA,
            16,
            2,
            2,
            1,
            8,
            8,
            32,
            64,
            32,
            10000f,
            1f,
            10000f,
            1e-5f,
            0,
            6,
            0f);
    assertThat(llama.usesEmbeddingNorm()).isFalse();
    assertThat(llama.usesAttentionOutputGate()).isFalse();
    assertThat(llama.postNormEps()).isEqualTo(1e-5f);
    assertThat(llama.logitMultiplier()).isEqualTo(1.0f);
  }

  @Test
  void refusesTheLlamaOnlyLayerShortcuts() {
    assertThat(DecoderArchitecture.MUSE_GLIMMER.usesStandardLlamaLayerSemantics()).isFalse();
  }
}
