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

import java.util.Locale;

/**
 * Transformer semantics implemented by the Java graph.
 *
 * <p>Listing an architecture here asserts that its semantics are implemented end to end. An entry
 * added ahead of its implementation is worse than no entry at all: the backend would accept the
 * model and emit activations computed by the wrong graph, with nothing anywhere to fail on.
 *
 * <p>Most entries are causal decoders. {@link #GEMMA_EMBEDDING} is not — it is an encoder and runs
 * a separate pass; {@link LlamaConfig#usesBidirectionalAttention()} is what tells them apart.
 */
public enum DecoderArchitecture {
  LLAMA("llama"),
  GEMMA("gemma"),
  GEMMA2("gemma2"),
  HUNYUAN_DENSE("hunyuan-dense"),
  PHI3("phi3"),
  // Structurally plain Llama: standard tensor set, interleaved-pair rope (llama.cpp classifies
  // MISTRAL3 as LLAMA_ROPE_TYPE_NORM, so it stays out of usesNeoxRope). What it adds is
  // position-dependent attention temperature scaling (see LlamaConfig.attentionTemperatureScale)
  // and a YaRN log multiplier that cancels the rotary magnitude (see LlamaConfig.yarnMagnitude).
  MISTRAL3("mistral3"),
  QWEN2("qwen2"),
  QWEN3("qwen3"),
  QWEN3MOE("qwen3moe"),
  // Structurally a routed Qwen3: the real header declares the identical tensor set --
  // attn_{q,k,v,output,norm}, attn_{q,k}_norm, ffn_gate_inp and fused ffn_{gate,up,down}_exps --
  // with 256 experts of 8 used, QK-norm, sliding window 512 and partial rotary over 64 of 128
  // head dimensions. Read from the artifact in benchmark-results/2026-10-22-qxotic-header-intake,
  // not inferred from the family name.
  MAPLE("maple"),
  // Structurally a routed Qwen3 as well, and byte-identical to maple's tensor set -- but it is NOT
  // config-free. Read off Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf on 2026-10-31: 28 blocks, 2304
  // dim, 64 experts of 8 used, QK-norm, sliding window 1024 and YaRN x16 over an 8192 trained
  // context. The two keys that decide the graph are the ones it does NOT declare --
  // attention.sliding_window_pattern and expert_weights_norm -- so both come from defaults, and
  // upstream's mellum defaults are not the generic ones. See slidingWindowPatternDefault().
  MELLUM("mellum"),
  GRANITE("granite"),
  SMOLLM3("smollm3"),
  GEMMA3("gemma3"),
  GEMMA_EMBEDDING("gemma-embedding"),
  // Muse Glimmer 1.5 30B, read off the published Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf on
  // 2026-12-30 and transcribed from src/models/muse-glimmer.cpp at ggml-org/llama.cpp 627e27c65:
  // a dense Llama-shaped block plus an unweighted RMS norm on the embedding, a sigmoid output gate
  // (attn_gate) on attention before o_proj, QK-norm, Gemma-style post-norms at their own 1e-8
  // epsilon, three local (window 2048, roped) layers to one global (unroped) layer, and a logit
  // multiplier before a tanh softcap. Text only: the vision projector is a separate file.
  MUSE_GLIMMER("muse-glimmer");

  private final String metadataId;

  DecoderArchitecture(String metadataId) {
    this.metadataId = metadataId;
  }

  /** Stable GGUF {@code general.architecture} value. */
  public String metadataId() {
    return metadataId;
  }

  /**
   * Whether an undeclared SWA RoPE base falls back to this checkpoint's own {@code rope.freq_base}
   * rather than to the 10000 in llama-hparams.h.
   *
   * <p>Upstream splits on this per architecture and the groups disagree, so it cannot be one
   * default. {@code gemma2} and {@code maple} seed from the model's base; {@code gemma3} and {@code
   * gemma-embedding} do not, and keep 10000 even where their own base is 1e6. Checked against
   * ggml-org/llama.cpp 3f03b1772: {@code src/models/gemma2.cpp}, {@code maple.cpp} reset it before
   * the optional read, {@code gemma3.cpp} and {@code gemma-embedding.cpp} do not.
   *
   * <p>Every architecture that declares no sliding window answers false and never reads it.
   */
  boolean seedsSlidingWindowRopeFromBase() {
    // muse-glimmer.cpp sets rope_freq_base_train_swa = rope_freq_base_train before the optional
    // read of rope.freq_base_swa, at 627e27c65.
    return this == GEMMA2 || this == MAPLE || this == MELLUM || this == MUSE_GLIMMER;
  }

  /**
   * The sliding-window stride to assume when a checkpoint declares a window but no pattern.
   *
   * <p>Upstream decides this per architecture and the values disagree, so a single generic default
   * is wrong for someone. {@code llama_model_base::load_swa_pattern(ml, n_pattern)} takes the
   * stride as an argument and only overrides it from a key when the file carries one; mellum passes
   * <b>4</b> ({@code src/models/mellum.cpp}, unchanged between ggml-org/llama.cpp 3f03b1772 and
   * origin/master), Gemma 2 alternates every other layer, and the generic fallback here is 6.
   *
   * <p>This matters because the stride is only reached when the key is <b>absent</b>, which is
   * exactly when nothing can fail. mellum at the generic 6 would attend locally on 23 of 28 layers
   * instead of 21, load cleanly and generate plausible text -- the same defect maple had when its
   * declared pattern was ignored, arrived at from the other direction.
   */
  int slidingWindowPatternDefault() {
    return switch (this) {
      case GEMMA2 -> 2;
      case MELLUM -> 4;
      // load_swa_pattern(ml, 4) in src/models/muse-glimmer.cpp at 627e27c65.
      case MUSE_GLIMMER -> 4;
      default -> 6;
    };
  }

  /**
   * Whether the Llama-only staged and pruned layer implementations preserve this architecture.
   *
   * <p>They do not for the Gemma family (scaled embeddings, GELU-gated feed-forward, extra norms)
   * or for Granite (residual and logit scaling). This is the one list: {@link
   * LlamaConfig#usesStandardLlamaLayerSemantics()} and the execution planner's topology both read
   * it. When they kept separate lists the planner selected the staged quantized FFN for Gemma 1,
   * which the decoder then refused at load.
   */
  public boolean usesStandardLlamaLayerSemantics() {
    return switch (this) {
      // muse-glimmer gates attention, normalizes the embedding and post-norms both sublayers; the
      // staged and pruned shortcuts implement none of that.
      case GEMMA, GEMMA2, GEMMA3, GEMMA_EMBEDDING, GRANITE, MUSE_GLIMMER -> false;
      default -> true;
    };
  }

  /** The architecture with this {@code general.architecture} value, if the Java graph has one. */
  public static java.util.Optional<DecoderArchitecture> find(String value) {
    if (value == null) {
      return java.util.Optional.empty();
    }
    String normalized = value.trim().toLowerCase(Locale.ROOT);
    for (DecoderArchitecture architecture : values()) {
      if (architecture.metadataId.equals(normalized)) {
        return java.util.Optional.of(architecture);
      }
    }
    return java.util.Optional.empty();
  }

  /** Resolves only architectures whose complete semantics are implemented. */
  public static DecoderArchitecture parse(String value) {
    String normalized = value == null ? LLAMA.metadataId : value.trim().toLowerCase(Locale.ROOT);
    for (DecoderArchitecture architecture : values()) {
      if (architecture.metadataId.equals(normalized)) {
        return architecture;
      }
    }
    StringBuilder supported = new StringBuilder();
    for (DecoderArchitecture architecture : values()) {
      supported.append(supported.isEmpty() ? "" : ", ").append(architecture.metadataId);
    }
    throw new IllegalArgumentException(
        "Unsupported GGUF architecture: "
            + normalized
            + "; supported architectures are "
            + supported);
  }
}
