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

import com.integrallis.models.backend.purejava.gguf.GgufMetadata;
import com.integrallis.models.backend.purejava.ops.RotaryTable;
import java.util.Objects;

/** Configuration for a Llama-family model, extracted from GGUF metadata. */
public record LlamaConfig(
    DecoderArchitecture architecture,
    int embeddingDim,
    int numLayers,
    int numHeads,
    int numKvHeads,
    int keyLength,
    int valueLength,
    int vocabSize,
    int contextLength,
    int hiddenDim,
    float ropeTheta,
    float ropeFrequencyScale,
    float slidingWindowRopeTheta,
    float rmsNormEps,
    int slidingWindow,
    int slidingWindowPattern,
    float finalLogitSoftcap,
    float attnLogitSoftcap,
    float attnTempScale,
    int ropeDimensions,
    int numExperts,
    int numExpertsUsed,
    int expertHiddenDim,
    RopeScaling ropeScaling,
    GraniteScalars graniteScalars,
    // Per-layer, and null where the artifact declares nothing -- which keeps "absent" distinct
    // from "declared as all-false" or "declared as zero".
    boolean[] slidingWindowLayers,
    float[] swigluClampExp,
    // Multiplies the vocabulary projection before any softcap. 1 for every architecture except
    // muse-glimmer, whose graph does ggml_scale(cur, f_logit_scale) -- the opposite operation to
    // Granite's divisor of the same key name, which GraniteScalars keeps.
    float logitMultiplier) {

  public LlamaConfig {
    // Arrays on a record: copy on the way in. Order is irrelevant for both, so clone() is right
    // and the Map.copyOf hazard that cost a digest earlier does not apply.
    slidingWindowLayers = slidingWindowLayers == null ? null : slidingWindowLayers.clone();
    swigluClampExp = swigluClampExp == null ? null : swigluClampExp.clone();
    if (architecture == null) throw new IllegalArgumentException("architecture must not be null");
    if (embeddingDim <= 0) throw new IllegalArgumentException("embeddingDim must be > 0");
    if (numLayers <= 0) throw new IllegalArgumentException("numLayers must be > 0");
    if (numHeads <= 0) throw new IllegalArgumentException("numHeads must be > 0");
    if (numKvHeads <= 0) throw new IllegalArgumentException("numKvHeads must be > 0");
    if (numHeads % numKvHeads != 0) {
      throw new IllegalArgumentException("numHeads must be divisible by numKvHeads");
    }
    if (keyLength <= 0) throw new IllegalArgumentException("keyLength must be > 0");
    if (valueLength <= 0) throw new IllegalArgumentException("valueLength must be > 0");
    if (vocabSize <= 0) throw new IllegalArgumentException("vocabSize must be > 0");
    // All three expert fields or none: a half-declared mixture of experts is a malformed model, and
    // treating it as dense would silently skip the routed feed-forward and produce wrong output.
    if (!(numExperts == 0 && numExpertsUsed == 0 && expertHiddenDim == 0)) {
      if (numExperts <= 0) throw new IllegalArgumentException("numExperts must be > 0");
      if (numExpertsUsed <= 0) throw new IllegalArgumentException("numExpertsUsed must be > 0");
      if (expertHiddenDim <= 0) throw new IllegalArgumentException("expertHiddenDim must be > 0");
      if (numExpertsUsed > numExperts) {
        throw new IllegalArgumentException(
            "numExpertsUsed must not exceed numExperts: " + numExpertsUsed + " > " + numExperts);
      }
    }
    if (attnTempScale != 0.0f && !Float.isFinite(attnTempScale)) {
      throw new IllegalArgumentException("attnTempScale must be finite: " + attnTempScale);
    }
    if (!(ropeFrequencyScale > 0.0f) || !Float.isFinite(ropeFrequencyScale)) {
      throw new IllegalArgumentException(
          "ropeFrequencyScale must be finite and > 0: " + ropeFrequencyScale);
    }
    if (!(slidingWindowRopeTheta > 0.0f) || !Float.isFinite(slidingWindowRopeTheta)) {
      throw new IllegalArgumentException(
          "slidingWindowRopeTheta must be finite and > 0: " + slidingWindowRopeTheta);
    }
    if (slidingWindow < 0) {
      throw new IllegalArgumentException("slidingWindow must be >= 0");
    }
    if (slidingWindowPattern <= 0) {
      throw new IllegalArgumentException("slidingWindowPattern must be > 0");
    }
    if (finalLogitSoftcap < 0.0f || !Float.isFinite(finalLogitSoftcap)) {
      throw new IllegalArgumentException(
          "finalLogitSoftcap must be finite and >= 0: " + finalLogitSoftcap);
    }
    if (!(logitMultiplier > 0.0f) || !Float.isFinite(logitMultiplier)) {
      throw new IllegalArgumentException(
          "logitMultiplier must be finite and > 0: " + logitMultiplier);
    }
    ropeScaling = Objects.requireNonNull(ropeScaling, "ropeScaling");
    graniteScalars = Objects.requireNonNull(graniteScalars, "graniteScalars");
    // The structured scaling contract is authoritative. Canonicalizing the legacy scalar also
    // avoids reciprocal float round-trip differences and correctly handles GGUF files that retain
    // an unused factor while explicitly declaring scaling type "none".
    ropeFrequencyScale = ropeScaling.frequencyScale();
  }

  /** Every component except the logit multiplier, which is 1: the shape before muse-glimmer. */
  public LlamaConfig(
      DecoderArchitecture architecture,
      int embeddingDim,
      int numLayers,
      int numHeads,
      int numKvHeads,
      int keyLength,
      int valueLength,
      int vocabSize,
      int contextLength,
      int hiddenDim,
      float ropeTheta,
      float ropeFrequencyScale,
      float slidingWindowRopeTheta,
      float rmsNormEps,
      int slidingWindow,
      int slidingWindowPattern,
      float finalLogitSoftcap,
      float attnLogitSoftcap,
      float attnTempScale,
      int ropeDimensions,
      int numExperts,
      int numExpertsUsed,
      int expertHiddenDim,
      RopeScaling ropeScaling,
      GraniteScalars graniteScalars,
      boolean[] slidingWindowLayers,
      float[] swigluClampExp) {
    this(
        architecture,
        embeddingDim,
        numLayers,
        numHeads,
        numKvHeads,
        keyLength,
        valueLength,
        vocabSize,
        contextLength,
        hiddenDim,
        ropeTheta,
        ropeFrequencyScale,
        slidingWindowRopeTheta,
        rmsNormEps,
        slidingWindow,
        slidingWindowPattern,
        finalLogitSoftcap,
        attnLogitSoftcap,
        attnTempScale,
        ropeDimensions,
        numExperts,
        numExpertsUsed,
        expertHiddenDim,
        ropeScaling,
        graniteScalars,
        slidingWindowLayers,
        swigluClampExp,
        1.0f);
  }

  /** Compatibility constructor for ordinary or linearly scaled checkpoints. */
  public LlamaConfig(
      DecoderArchitecture architecture,
      int embeddingDim,
      int numLayers,
      int numHeads,
      int numKvHeads,
      int keyLength,
      int valueLength,
      int vocabSize,
      int contextLength,
      int hiddenDim,
      float ropeTheta,
      float ropeFrequencyScale,
      float slidingWindowRopeTheta,
      float rmsNormEps,
      int slidingWindow,
      int slidingWindowPattern,
      float finalLogitSoftcap) {
    this(
        architecture,
        embeddingDim,
        numLayers,
        numHeads,
        numKvHeads,
        keyLength,
        valueLength,
        vocabSize,
        contextLength,
        hiddenDim,
        ropeTheta,
        ropeFrequencyScale,
        slidingWindowRopeTheta,
        rmsNormEps,
        slidingWindow,
        slidingWindowPattern,
        finalLogitSoftcap,
        // No attention-logit softcap: only Gemma 2 has one, and it is built through fromMetadata.
        0.0f,
        // No attention temperature scaling: only Mistral 3 has it, built through fromMetadata.
        0.0f,
        // Full rotary: the rotary width equals the head width unless fromMetadata says otherwise.
        keyLength,
        // Dense: mixture-of-experts models are built through fromMetadata.
        0,
        0,
        0,
        RopeScaling.linear(ropeFrequencyScale),
        GraniteScalars.none(),
        null,
        null);
  }

  /** GGUF rotary-scaling algorithms implemented by the pure-Java graph. */
  public enum RopeScalingType {
    LINEAR,
    YARN
  }

  /** Complete long-context scaling contract retained from GGUF metadata. */
  public record RopeScaling(
      RopeScalingType type,
      float factor,
      int originalContext,
      float betaFast,
      float betaSlow,
      float attentionFactor) {

    public RopeScaling {
      type = Objects.requireNonNull(type, "type");
      if (!(factor > 0.0f) || !Float.isFinite(factor)) {
        throw new IllegalArgumentException("RoPE scaling factor must be finite and > 0: " + factor);
      }
      if (type == RopeScalingType.YARN && originalContext <= 0) {
        throw new IllegalArgumentException(
            "YaRN originalContext must be positive: " + originalContext);
      }
      if (!(betaFast > 0.0f) || !Float.isFinite(betaFast)) {
        throw new IllegalArgumentException("YaRN betaFast must be finite and > 0: " + betaFast);
      }
      if (!(betaSlow > 0.0f) || !Float.isFinite(betaSlow)) {
        throw new IllegalArgumentException("YaRN betaSlow must be finite and > 0: " + betaSlow);
      }
      if (!(attentionFactor > 0.0f) || !Float.isFinite(attentionFactor)) {
        throw new IllegalArgumentException(
            "RoPE attentionFactor must be finite and > 0: " + attentionFactor);
      }
    }

    static RopeScaling linear(float frequencyScale) {
      if (!(frequencyScale > 0.0f) || !Float.isFinite(frequencyScale)) {
        throw new IllegalArgumentException(
            "RoPE frequency scale must be finite and > 0: " + frequencyScale);
      }
      return new RopeScaling(RopeScalingType.LINEAR, 1.0f / frequencyScale, 0, 32.0f, 1.0f, 1.0f);
    }

    static RopeScaling yarn(float factor, int originalContext, float betaFast, float betaSlow) {
      return new RopeScaling(
          RopeScalingType.YARN, factor, originalContext, betaFast, betaSlow, 1.0f);
    }

    RopeScaling withAttentionFactor(float attentionFactor) {
      return new RopeScaling(type, factor, originalContext, betaFast, betaSlow, attentionFactor);
    }

    float frequencyScale() {
      return 1.0f / factor;
    }
  }

  /** Numerical scales that distinguish Granite's decoder graph from a Llama graph. */
  public record GraniteScalars(float embedding, float attention, float residual, float logits) {

    public GraniteScalars {
      requireFinitePositive("Granite embedding scale", embedding);
      requireFinitePositive("Granite attention scale", attention);
      requireFinitePositive("Granite residual scale", residual);
      requireFinitePositive("Granite logit scale", logits);
    }

    static GraniteScalars none() {
      return new GraniteScalars(1.0f, 1.0f, 1.0f, 1.0f);
    }
  }

  /** Query/key dimensions per attention head. */
  public int headDim() {
    return keyLength;
  }

  /** Whether rotary embedding covers only part of each head. */
  public boolean usesPartialRotary() {
    return ropeDimensions < keyLength;
  }

  /** Total query projection dimension. */
  public int queryDim() {
    return keyLength * numHeads;
  }

  /** Total key-cache dimension per layer and position. */
  public int keyDim() {
    return keyLength * numKvHeads;
  }

  /** Total value-cache dimension per layer and position. */
  public int valueDim() {
    return valueLength * numKvHeads;
  }

  /** Concatenated attention value dimension before the output projection. */
  public int attentionOutputDim() {
    return valueLength * numHeads;
  }

  /**
   * Whether this architecture shares the Gemma 3 block layout.
   *
   * <p>EmbeddingGemma is Gemma 3's block repeated 24 times: same scaled embeddings, same GELU-gated
   * feed-forward, same pair of post-norms, same interleaved sliding window. It differs only in how
   * attention is masked and in what happens after the stack, so every structural flag below is
   * shared rather than duplicated per architecture.
   */
  private boolean isGemmaFamily() {
    return architecture == DecoderArchitecture.GEMMA
        || architecture == DecoderArchitecture.GEMMA2
        || architecture == DecoderArchitecture.GEMMA3
        || architecture == DecoderArchitecture.GEMMA_EMBEDDING;
  }

  /**
   * Whether this is Gemma 1, which shares the family's scaling and activation but not its extra
   * norms.
   *
   * <p>Gemma 1 carries exactly the Llama tensor set -- verified against {@code codegemma-7b-it},
   * whose blocks hold only {@code attn_{q,k,v,output,norm}} and {@code ffn_{gate,up,down,norm}}.
   * The post-attention and post-feed-forward norms arrived with Gemma 2, so requiring them here
   * would reject every Gemma 1 model for a tensor it was never built with.
   */
  private boolean isGemma1() {
    return architecture == DecoderArchitecture.GEMMA;
  }

  /**
   * Whether every position attends to the whole sequence rather than only to what precedes it.
   *
   * <p>True for encoders. This is not a tunable: a bidirectional model run causally produces a
   * vector that looks entirely reasonable and is wrong, so the two passes are kept separate and
   * this predicate is what routes between them.
   */
  public boolean usesBidirectionalAttention() {
    return architecture == DecoderArchitecture.GEMMA_EMBEDDING;
  }

  /** Whether the feed-forward network is a mixture of experts rather than a single dense one. */
  public boolean usesMixtureOfExperts() {
    return numExperts > 0;
  }

  /** Whether this model scales query magnitudes by a position-dependent attention temperature. */
  public boolean usesAttentionTemperatureScaling() {
    return attnTempScale != 0.0f;
  }

  /**
   * The factor the query vector is multiplied by at one position, before attention and after rope.
   *
   * <p>Transcribed from llama.cpp's {@code llm_graph_input_attn_temp::set_input}:
   *
   * <pre>{@code log(floor((pos + offset) / floorScale) + 1) * scale + 1}</pre>
   *
   * <p>The offset is zero for Mistral 3, which sets it explicitly, and the floor is the original
   * pre-extension context length ({@code n_ctx_orig_yarn}). Mistral 3 3B declares a scale of 0.1
   * against a 16384-token original context inside a 262144-token window.
   *
   * <p><b>This is exactly 1.0 for every position below the floor</b>, because {@code floor(pos /
   * floorScale)} is then 0 and {@code log(1)} is 0. That is the intended behaviour -- the tuning
   * exists to temper attention only once a sequence runs past the length the model was trained for
   * -- but it means any test written at ordinary positions passes without exercising anything.
   *
   * @param position the zero-based token position
   * @return the query scale, 1.0 when temperature scaling is absent or the position is below the
   *     floor
   */
  public float attentionTemperatureScale(int position) {
    if (attnTempScale == 0.0f) {
      return 1.0f;
    }
    if (position < 0) {
      throw new IllegalArgumentException("position must be >= 0: " + position);
    }
    // llama.cpp's floor is n_ctx_orig_yarn, which it defaults to n_ctx_train when the file declares
    // no original context length. Requiring the explicit key instead would refuse a Mistral 3 that
    // used linear or no rope scaling, because RopeScaling.linear records originalContext as zero --
    // stricter than the reference, and a rejection rather than a wrong number, but still wrong.
    int floorScale =
        ropeScaling.originalContext() > 0 ? ropeScaling.originalContext() : contextLength;
    double steps = Math.floor((double) position / floorScale);
    return (float) (Math.log(steps + 1.0) * attnTempScale + 1.0);
  }

  /**
   * Whether rotary embeddings use the NeoX half-split layout rather than the interleaved-pair one.
   *
   * <p>Confirmed against the reference implementation's architecture table rather than inferred: it
   * classifies LLAMA as the interleaved-pair layout and GEMMA, GEMMA2, GEMMA3, GEMMA_EMBEDDING,
   * PHI3, QWEN2, QWEN3, QWEN3MOE and HUNYUAN_DENSE as the half-split one. That is exactly the set
   * below, which also independently confirms the Gemma 1, Gemma 2, Phi-3 and Hunyuan entries added
   * here rather than leaving them resting on shape resemblance. QWEN3MOE shares one fall-through
   * with QWEN2 and QWEN3 in that table, and was missing from the set below until the table was
   * re-read -- an omission that would have given every routed Qwen a silently wrong rotary layout.
   * Nothing in a GGUF distinguishes the two layouts -- which one a file needs was fixed when its Q
   * and K rows were written -- so the table is the only place the answer exists, and a wrong choice
   * yields fluent but degraded text, never an error.
   *
   * <p>MAPLE was added from that same table rather than from its resemblance to Qwen3: at
   * ggml-org/llama.cpp 3f03b17724ad8b69040825f45c43c59b092a0244, {@code LLM_ARCH_MAPLE} falls
   * through to {@code LLAMA_ROPE_TYPE_NEOX} alongside QWEN3MOE, MELLUM and LAGUNA in {@code
   * llama_model_rope_type}. Reading the table is the whole point: the QWEN3MOE omission recorded
   * above is what this costs when it is skipped.
   *
   * <p>The algorithm was read and translated, not depended on: this stack is Java plus Rust shims,
   * and llama.cpp and Ollama serve as benchmark arms that our generated tokens are compared
   * against.
   */
  public boolean usesNeoxRope() {
    // EXHAUSTIVE on purpose, with no default. A boolean chain silently answers NORM for an
    // architecture nobody listed, and NORM-for-NEOX rotates the right angles onto the wrong element
    // pairs: output is exact at position 0, where there is no rotation, and degrades towards
    // garbage
    // as positions grow, without failing one shape assertion.
    //
    // MEASURED 2026-10-31. MELLUM was registered in DecoderArchitecture and left out of the chain
    // this replaces, even though the javadoc above already named it as NEOX in llama.cpp's table.
    // It served NORM. Its per-layer residuals matched the oracle to 0.0005% at position 0 and
    // diverged 3.7% at layer 0 over thirteen positions -- and in a RAG qualification it emitted 256
    // newline tokens per case and never reached its end-of-generation token, answering 0 of 9 where
    // llama.cpp on the identical artifact and prompt answered 7 of 9 correctly. Nothing threw.
    //
    // So the switch is exhaustive and adding an architecture is a compile error until its rotary
    // layout is read from llama_model_rope_type and written down here. That is cheaper than this
    // was to find.
    return switch (architecture) {
      case QWEN2, QWEN3, QWEN3MOE, MAPLE, MELLUM, PHI3, HUNYUAN_DENSE -> true;
      case GEMMA, GEMMA2, GEMMA3, GEMMA_EMBEDDING -> true;
      case LLAMA, GRANITE, MISTRAL3, SMOLLM3 -> false;
      // llama_model_rope_type lists LLM_ARCH_MUSE_GLIMMER under LLAMA_ROPE_TYPE_NORM, beside
      // DEEPSEEK2 and MUSE_SPARK (src/llama-model.cpp at 627e27c65).
      case MUSE_GLIMMER -> false;
    };
  }

  /**
   * Whether the zero-based transformer layer applies rotary position embeddings.
   *
   * <p>maple ties this to the window: it ropes a layer exactly when that layer is local, so its six
   * global layers carry no positional encoding at all. From {@code src/models/maple.cpp} at
   * ggml-org/llama.cpp 3f03b1772, where the whole rope block is inside {@code if
   * (hparams.is_swa(il))}:
   *
   * <pre>
   *   if (hparams.is_swa(il)) {
   *       Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, n_rot_l, ...);
   *       Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, n_rot_l, ...);
   *   }
   * </pre>
   *
   * <p>MEASURED 2026-10-24: we roped all 24 layers, and on a 1222-token prompt maple answered
   * {@code </think>2222222} where the oracle continued the prompt's own pattern. Fixing the window
   * and the clamp was not enough on its own -- both engaged, provably, and the output was still
   * degenerate, because six layers were receiving positions the architecture does not give them.
   *
   * <p>The layer indices coincide with SmolLM3's NoPE stride for this checkpoint, and that is a
   * coincidence of maple's 3-local-1-global pattern rather than a shared rule. maple's answer comes
   * from the declared pattern, so a checkpoint that declares a different one gets a different set.
   */
  public boolean usesRope(int layer) {
    if (layer < 0 || layer >= numLayers) {
      throw new IllegalArgumentException("layer out of range: " + layer);
    }
    // muse-glimmer as well: `hparams.rope_pattern = hparams.is_swa_impl` in
    // src/models/muse-glimmer.cpp at 627e27c65, so build_rope is a no-op (n_rot 0) on its global
    // layers. The base config publishes the same thing as layer_rope_theta 0 on every
    // full_attention layer.
    if (architecture == DecoderArchitecture.MAPLE
        || architecture == DecoderArchitecture.MUSE_GLIMMER) {
      return usesSlidingWindow(layer);
    }
    return architecture != DecoderArchitecture.SMOLLM3 || (layer + 1) % 4 != 0;
  }

  /** Model-specific token embedding multiplier. */
  public float embeddingScale() {
    if (architecture == DecoderArchitecture.GRANITE) return graniteScalars.embedding();
    return isGemmaFamily() ? (float) Math.sqrt(embeddingDim) : 1.0f;
  }

  /** Scale applied to QK attention scores; Granite persists this rather than deriving it. */
  public float attentionScale() {
    return architecture == DecoderArchitecture.GRANITE
        ? graniteScalars.attention()
        : (float) (1.0 / Math.sqrt(keyLength));
  }

  /** Scale applied to Granite's attention and feed-forward residual updates. */
  public float residualScale() {
    return architecture == DecoderArchitecture.GRANITE ? graniteScalars.residual() : 1.0f;
  }

  /** Divisor applied to Granite logits after the vocabulary projection. */
  public float logitScale() {
    return architecture == DecoderArchitecture.GRANITE ? graniteScalars.logits() : 1.0f;
  }

  /**
   * Whether this graph has Granite-specific arithmetic that generic Llama shortcuts must not use.
   */
  public boolean usesGraniteScaling() {
    return architecture == DecoderArchitecture.GRANITE;
  }

  /** Whether this architecture uses GELU-gated rather than SiLU-gated feed-forward layers. */
  public boolean usesGeluFfn() {
    return isGemmaFamily();
  }

  /** Whether attention output is normalized before its residual addition. */
  public boolean usesPostAttentionNorm() {
    return (isGemmaFamily() && !isGemma1()) || architecture == DecoderArchitecture.MUSE_GLIMMER;
  }

  /** Whether feed-forward output is normalized before its residual addition. */
  public boolean usesPostFfnNorm() {
    return (isGemmaFamily() && !isGemma1()) || architecture == DecoderArchitecture.MUSE_GLIMMER;
  }

  /**
   * The epsilon of the post-attention and post-feed-forward norms.
   *
   * <p>The model's {@code rms_norm_eps} everywhere except muse-glimmer, whose graph declares {@code
   * const float post_norm_eps = 1e-8f} and applies it to both post-norms
   * (src/models/muse-glimmer.cpp at 627e27c65; the base config's {@code post_norm_eps} is 1e-08).
   * The GGUF carries no key for it, so it is a property of the architecture. At 1e-5 instead, a
   * sublayer output whose mean square is near 1e-5 is shrunk by about 30% before it reaches the
   * residual.
   */
  public float postNormEps() {
    return architecture == DecoderArchitecture.MUSE_GLIMMER ? 1e-8f : rmsNormEps;
  }

  /**
   * Whether the token embedding passes through an unweighted RMS norm before the first layer.
   *
   * <p>muse-glimmer only: {@code inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1)}
   * immediately after {@code build_inp_embd}, at the model's own {@code rms_norm_eps}.
   */
  public boolean usesEmbeddingNorm() {
    return architecture == DecoderArchitecture.MUSE_GLIMMER;
  }

  /**
   * Whether attention output is multiplied elementwise by {@code sigmoid(attn_gate @ x)} before the
   * output projection, where {@code x} is the attention norm's output.
   *
   * <p>muse-glimmer only, from a separate {@code attn_gate.weight} of the query projection's width
   * (src/models/muse-glimmer.cpp at 627e27c65, the afmoe form). Qwen3-Next and Qwen3.5 fuse their
   * gate into the query projection and run on their own decoder.
   */
  public boolean usesAttentionOutputGate() {
    return architecture == DecoderArchitecture.MUSE_GLIMMER;
  }

  /**
   * The declared per-layer sliding-window pattern, or null where the checkpoint declares none.
   *
   * <p>Cloned on the way out as well as on the way in. The compact constructor alone leaves the
   * record handing every caller a reference to the live array, which a test caught doing exactly
   * that; the forward pass reads the field through {@link #usesSlidingWindow(int)} and never
   * through here, so the copy costs nothing that runs per token.
   */
  public boolean[] slidingWindowLayers() {
    return slidingWindowLayers == null ? null : slidingWindowLayers.clone();
  }

  /** The declared per-layer expert SwiGLU clamps, or null where none are declared. */
  public float[] swigluClampExp() {
    return swigluClampExp == null ? null : swigluClampExp.clone();
  }

  /** Whether this layer uses bounded sliding-window attention. */
  public boolean usesSlidingWindow(int layer) {
    requireLayer(layer);
    if (slidingWindow <= 0) {
      return false;
    }
    // A declared per-layer pattern decides it, whatever the architecture.
    //
    // MEASURED 2026-10-24: maple declares attention.sliding_window=512 and
    // attention.sliding_window_pattern as arr[bool,24] -- [true,true,true,false,...] -- and this
    // method returned false for all 24 layers, because the only thing it consulted besides the
    // window was isGemmaFamily(). maple ran full attention on every layer. The defect is invisible
    // at short prompts: a 512-token window and full attention are the same thing at four tokens,
    // which is why a load probe reported finite logits and proved nothing.
    //
    // Gemma keeps the stride: its configs read the pattern array themselves, so the models that
    // ship today reach this method with slidingWindowLayers unset and must not change behaviour.
    //
    // NOT A GENERAL RULE, and the next port must not read it as one. Upstream decides this per
    // architecture, and the stride it uses when a file declares no pattern is an argument to
    // load_swa_pattern rather than a constant -- see
    // DecoderArchitecture.slidingWindowPatternDefault().
    //
    // CORRECTION 2026-10-31 (#281), twice over. An earlier version of this comment said mellum
    // "declares a window and NO pattern, and makes every layer local on that basis", citing
    // src/models/mellum.cpp:13-14. BOTH halves are wrong.
    //
    // The second half: lines 13-14 are `if (hparams.n_swa > 0) { hparams.swa_type =
    // LLAMA_SWA_TYPE_STANDARD;`, and line 16 -- two lines further on, at the pinned 3f03b1772 and
    // unchanged on origin/master -- is `load_swa_pattern(ml, 4)`. So upstream makes mellum three
    // layers in four local, not all of them. That reading stopped two lines early.
    //
    // The first half: the published artifact DOES declare the pattern, as arr[bool,28] at
    // [true,true,true,false] x 7, so mellum reaches the branch below rather than the stride at all.
    // The "no pattern" claim was a probe artefact: inspectGguf skips every array-typed key not
    // named in retainMetadataArrays and that option defaults to empty, so the first read of the
    // header surfaced no arrays and the key looked absent. Re-probed with arrays retained and the
    // surfaced key count reconciled against kv_count (43 of 43), it is there.
    //
    // The stride is kept per-architecture anyway, because it is what upstream uses for a file that
    // declares no pattern, and 4 is not the generic 6.
    if (slidingWindowLayers != null) {
      return slidingWindowLayers[layer];
    }
    // Upstream's set_swa_pattern(n, dense_first = false) is is_swa[il] = il % n < (n - 1)
    // (src/llama-hparams.cpp:14-16), which is this expression. Architectures that reach here with
    // no declared pattern are the ones whose stride is a default rather than a key.
    return (isGemmaFamily()
            || architecture == DecoderArchitecture.MELLUM
            || architecture == DecoderArchitecture.MUSE_GLIMMER)
        && layer % slidingWindowPattern < slidingWindowPattern - 1;
  }

  /**
   * The SwiGLU clamp for this layer's expert FFN, or zero where none is declared.
   *
   * <p>maple declares swiglu_clamp_exp as arr[f32,24] at 7.0. Unimplemented until 2026-10-24, so
   * every expert output ran unclamped. The reference applies it only above a 1e-6 epsilon, and
   * clamps the two halves differently -- see {@code TensorOps.swiGluClamped}.
   */
  public float swigluClampExp(int layer) {
    requireLayer(layer);
    return swigluClampExp == null ? 0.0f : swigluClampExp[layer];
  }

  /** RoPE base for the selected layer. */
  public float ropeTheta(int layer) {
    return usesSlidingWindow(layer) ? slidingWindowRopeTheta : ropeTheta;
  }

  /** RoPE frequency scale for the selected layer. */
  public float ropeFrequencyScale(int layer) {
    requireLayer(layer);
    return usesSlidingWindow(layer) ? 1.0f : ropeFrequencyScale;
  }

  /** Builds the global RoPE table with the checkpoint's declared scaling algorithm. */
  RotaryTable globalRotaryTable() {
    if (ropeScaling.type() == RopeScalingType.YARN) {
      return RotaryTable.yarnWithAttentionFactor(
          ropeDimensions,
          ropeTheta,
          ropeScaling.factor(),
          ropeScaling.betaFast(),
          ropeScaling.betaSlow(),
          ropeScaling.originalContext(),
          true,
          ropeScaling.attentionFactor());
    }
    return new RotaryTable(ropeDimensions, ropeTheta, ropeFrequencyScale);
  }

  /**
   * The global table, using published LongRoPE divisors when the model carries them.
   *
   * <p>Selection mirrors {@code llama_model::get_rope_factors}: the long divisors apply only when
   * the requested context exceeds {@code rope.scaling.original_context_length}, and the short ones
   * otherwise. Phi-3.5 and Phi-4 publish no {@code rope.scaling.type}, so the presence of the
   * tensors is what identifies the layout -- not a metadata string.
   *
   * @param ropeFactorsLong divisors for a context above the trained one, or null
   * @param ropeFactorsShort divisors for a context within the trained one, or null
   * @return the table
   */
  RotaryTable globalRotaryTable(float[] ropeFactorsLong, float[] ropeFactorsShort) {
    int trainedContext = ropeScaling.originalContext();
    float[] selected =
        trainedContext > 0 && contextLength > trainedContext ? ropeFactorsLong : ropeFactorsShort;
    if (selected == null) {
      return globalRotaryTable();
    }
    return RotaryTable.longRope(
        ropeDimensions, ropeTheta, ropeFrequencyScale, selected, ropeScaling.attentionFactor());
  }

  /** Builds the unscaled table used by architectures with alternating sliding-window RoPE. */
  RotaryTable slidingWindowRotaryTable() {
    return new RotaryTable(ropeDimensions, slidingWindowRopeTheta, 1.0f);
  }

  /**
   * First cache position visible to the selected attention layer.
   *
   * <p>The two window shapes are not the same width. A causal window of {@code n_swa} spans the
   * {@code n_swa} positions ending at the query. A bidirectional one is centred on the query and
   * reaches {@code n_swa / 2} in each direction — llama.cpp's {@code LLAMA_SWA_TYPE_SYMMETRIC},
   * which masks a key exactly when {@code |p1 - p0| > n_swa / 2}. Reading the causal bound as the
   * symmetric one would silently widen the backward reach to twice its size.
   */
  public int attentionStartPosition(int layer, int position) {
    requireLayer(layer);
    if (position < 0) {
      throw new IllegalArgumentException("position must be >= 0");
    }
    if (!usesSlidingWindow(layer)) {
      return 0;
    }
    return usesBidirectionalAttention()
        ? Math.max(0, position - slidingWindow / 2)
        : Math.max(0, position - slidingWindow + 1);
  }

  /**
   * Last position visible to the selected attention layer, bounded by the sequence.
   *
   * <p>Always the query position itself under causal attention: nothing later exists yet.
   *
   * @param layer zero-based transformer layer
   * @param position the querying position
   * @param lastPosition the final position of the sequence being encoded
   * @return the highest key position this query may attend to
   */
  public int attentionEndPosition(int layer, int position, int lastPosition) {
    requireLayer(layer);
    if (position < 0) {
      throw new IllegalArgumentException("position must be >= 0");
    }
    if (lastPosition < position) {
      throw new IllegalArgumentException("lastPosition must be >= position");
    }
    if (!usesBidirectionalAttention()) {
      return position;
    }
    return usesSlidingWindow(layer)
        ? Math.min(lastPosition, position + slidingWindow / 2)
        : lastPosition;
  }

  /** Whether Llama-only staged/pruned layer implementations preserve this architecture. */
  public boolean usesStandardLlamaLayerSemantics() {
    return architecture.usesStandardLlamaLayerSemantics();
  }

  private void requireLayer(int layer) {
    if (layer < 0 || layer >= numLayers) {
      throw new IllegalArgumentException("layer out of range: " + layer);
    }
  }

  /**
   * Extracts a LlamaConfig from GGUF metadata. Supports Llama-family architectures including models
   * that declare themselves as "qwen2", "qwen3", or "llama" — they all use the same structural
   * layout.
   */
  public static LlamaConfig fromMetadata(GgufMetadata metadata) {
    // Determine the architecture prefix from general.architecture (e.g., "llama", "qwen2",
    // "qwen3")
    String arch = metadata.getString("general.architecture").orElse("llama");
    DecoderArchitecture architecture = DecoderArchitecture.parse(arch);

    int embeddingDim =
        getArchKey(metadata, arch, "embedding_length")
            .orElseThrow(
                () -> new IllegalArgumentException("Missing " + arch + ".embedding_length"));
    int numLayers =
        getArchKey(metadata, arch, "block_count")
            .orElseThrow(() -> new IllegalArgumentException("Missing " + arch + ".block_count"));
    int numHeads =
        getArchKey(metadata, arch, "attention.head_count")
            .orElseThrow(
                () -> new IllegalArgumentException("Missing " + arch + ".attention.head_count"));
    int numKvHeads =
        getArchKey(metadata, arch, "attention.head_count_kv")
            .orElseThrow(
                () -> new IllegalArgumentException("Missing " + arch + ".attention.head_count_kv"));
    int defaultHeadLength = embeddingDim / numHeads;
    int keyLength = getArchKey(metadata, arch, "attention.key_length").orElse(defaultHeadLength);
    int valueLength =
        getArchKey(metadata, arch, "attention.value_length").orElse(defaultHeadLength);
    int vocabSize =
        getArchKey(metadata, arch, "vocab_size")
            .or(() -> metadata.getArraySize("tokenizer.ggml.tokens"))
            .orElse(32000);
    int contextLength = getArchKey(metadata, arch, "context_length").orElse(2048);
    int hiddenDim = getArchKey(metadata, arch, "feed_forward_length").orElse(embeddingDim * 4);
    float ropeTheta = getArchFloatKey(metadata, arch, "rope.freq_base").orElse(10000.0f);
    float ropeFrequencyScale = ropeFrequencyScale(metadata, arch);
    RopeScaling ropeScaling = ropeScaling(metadata, arch, contextLength, ropeFrequencyScale);
    // Where a checkpoint declares no rope.freq_base_swa, the fallback is architecture-specific
    // upstream, and the two groups disagree. gemma2, maple, mellum, laguna and cohere2 seed it
    // from the model's own rope.freq_base; gemma3, gemma3n and gemma-embedding leave it at
    // llama-hparams.h's 10000 even when the model's own base is 1e6. Collapsing that into one
    // default would be wrong for one group or the other, so the split is reproduced here --
    // ggml-org/llama.cpp 3f03b1772, src/models/*.cpp against src/llama-hparams.h:164.
    //
    // Both groups agree for every artifact measured so far, because their bases are already
    // 10000, so this changes no number we have on disk. It is still the rule rather than the
    // coincidence, and maple is the first arch to reach it from outside the Gemma family.
    float slidingWindowRopeTheta =
        getArchFloatKey(metadata, arch, "rope.freq_base_swa")
            .orElse(architecture.seedsSlidingWindowRopeFromBase() ? ropeTheta : 10_000.0f);
    float rmsNormEps =
        getArchFloatKey(metadata, arch, "attention.layer_norm_rms_epsilon").orElse(1e-5f);
    int slidingWindow = getArchKey(metadata, arch, "attention.sliding_window").orElse(0);
    // The stride to use when a model declares a window but no pattern, which is the case where
    // nothing can fail. Gemma 2 alternates every other layer and publishes no
    // sliding_window_pattern key, so the generic default of 6 would make five layers in six local
    // instead of one in two -- wrong attention spans on 26 of 26 layers, with no error. Gemma 3
    // publishes the key or uses the 6 default. mellum publishes no key either and upstream
    // hard-codes 4. The per-architecture values live on the enum; see
    // DecoderArchitecture.slidingWindowPatternDefault().
    int defaultSlidingWindowPattern = architecture.slidingWindowPatternDefault();
    int slidingWindowPattern =
        getArchKey(metadata, arch, "attention.sliding_window_pattern")
            .orElse(defaultSlidingWindowPattern);
    float finalLogitSoftcap =
        getArchFloatKey(metadata, arch, "final_logit_softcapping").orElse(0.0f);
    // Gemma 2 softcaps ATTENTION logits as well as final logits; Gemma 3 dropped the attention one.
    // Zero means no cap, matching the final-logit convention above.
    float attnLogitSoftcap = getArchFloatKey(metadata, arch, "attn_logit_softcapping").orElse(0.0f);
    float attnTempScale =
        getArchFloatKey(metadata, arch, "attention.temperature_scale").orElse(0.0f);

    // Mixture-of-experts feed-forward. Absent means dense, which is every architecture here except
    // qwen3moe: the three keys arrive together or not at all, and the validator enforces that.
    int numExperts = getArchKey(metadata, arch, "expert_count").orElse(0);
    int numExpertsUsed = getArchKey(metadata, arch, "expert_used_count").orElse(0);
    int expertHiddenDim = getArchKey(metadata, arch, "expert_feed_forward_length").orElse(0);

    // The router's gating function, asserted rather than assumed.
    //
    // ExpertRouting implements softmax gating only. llama.cpp numbers the choices NONE 0,
    // SOFTMAX 1, SIGMOID 2, SOFTMAX_WEIGHT 3, SQRT_SOFTPLUS 4 (llama-hparams.h at
    // 3f03b17724ad8b69040825f45c43c59b092a0244), and a model declaring any of the others would
    // route differently while loading cleanly and producing plausible text -- the same failure
    // mode as a wrong rotary layout, and invisible for the same reason.
    //
    // Checked only when the key is present: artifacts that predate it declare nothing and are
    // served by the softmax path they were qualified on, so enforcing a value there would reject
    // models that ship today. maple declares 1, which is why it needs no new routing primitive;
    // laguna and lfm2moe declare 2 and are blocked on sigmoid gating for exactly this reason.
    int gatingFunction = getArchKey(metadata, arch, "expert_gating_func").orElse(0);
    if (numExperts > 0 && gatingFunction != 0 && gatingFunction != 1) {
      throw new IllegalArgumentException(
          "this build routes experts with softmax gating only, but "
              + arch
              + " declares expert_gating_func="
              + gatingFunction
              + " (1 is softmax; 2 is sigmoid, 3 softmax-over-weights, 4 sqrt-softplus)");
    }

    // Partial rotary: rope.dimension_count below the head dimension means only the leading dims are
    // rotated. RotaryTable rotates the whole head and takes no dimension count, so a model needing
    // partial rotary would load and generate plausible but wrong text. Refused for Phi-3 rather
    // than
    // served incorrectly. Scoped to this architecture on purpose: the field is ignored for every
    // architecture already supported, and newly enforcing it there would reject models that ship
    // today. phi-3.5-mini and phi-3-mini-4k are full rotary (head_dim 96 = rope dim 96) and load;
    // phi-4-mini is 128 vs 96 and is refused until RotaryTable takes a rotary width.
    // The declared rotary width, which may be NARROWER than the head: Phi-4-mini rotates 96 of 128
    // dimensions and leaves the rest untouched. The rotary tables are built at this width, and both
    // rope layouts pair strictly inside it -- NeoX pairs i with i + width/2 and the interleaved
    // form
    // pairs 2i with 2i+1 -- so the dimensions above it are never written. The frequency denominator
    // is this width too, matching ggml, which raises freq_base to -2*i/n_dims with n_dims = n_rot.
    int ropeDimensions = getArchKey(metadata, arch, "rope.dimension_count").orElse(keyLength);
    if (ropeDimensions <= 0 || ropeDimensions > keyLength || (ropeDimensions & 1) != 0) {
      throw new IllegalArgumentException(
          "rope.dimension_count must be positive, even and at most the head dimension "
              + keyLength
              + ", but was "
              + ropeDimensions);
    }

    // A per-layer sliding-window pattern, where the artifact declares one. maple does, as
    // arr[bool,24]; mellum and laguna declare a window and should be re-checked for a pattern.
    boolean[] slidingWindowLayers =
        metadata
            .getBoolArray(arch + ".attention.sliding_window_pattern")
            .filter(pattern -> pattern.size() == numLayers)
            .map(
                pattern -> {
                  boolean[] layers = new boolean[numLayers];
                  for (int layer = 0; layer < numLayers; layer++) {
                    layers[layer] = pattern.get(layer);
                  }
                  return layers;
                })
            .orElse(null);

    // Per-layer SwiGLU clamp for the expert FFN. Absent for every artifact that shipped before
    // maple, which is why it stays null rather than defaulting to zero-means-none.
    float[] swigluClampExp =
        metadata
            .getFloat32Array(arch + ".swiglu_clamp_exp")
            .filter(clamps -> clamps.size() == numLayers)
            .map(
                clamps -> {
                  float[] limits = new float[numLayers];
                  for (int layer = 0; layer < numLayers; layer++) {
                    limits[layer] = clamps.get(layer);
                  }
                  return limits;
                })
            .orElse(null);

    GraniteScalars graniteScalars =
        architecture == DecoderArchitecture.GRANITE
            ? new GraniteScalars(
                requiredGraniteScale(metadata, arch, "embedding_scale"),
                requiredGraniteScale(metadata, arch, "attention.scale"),
                requiredGraniteScale(metadata, arch, "residual_scale"),
                requiredGraniteScale(metadata, arch, "logit_scale"))
            : GraniteScalars.none();
    // muse-glimmer.cpp asserts n_embd_head_v == n_embd_head_k, and this graph relies on it: the
    // output gate is loaded at the query width and multiplied at the attention-output width.
    if (architecture == DecoderArchitecture.MUSE_GLIMMER && keyLength != valueLength) {
      throw new IllegalArgumentException(
          arch
              + " requires attention.key_length == attention.value_length, but declares "
              + keyLength
              + " and "
              + valueLength);
    }
    // Required for muse-glimmer: upstream reads it with get_key(LLM_KV_LOGIT_SCALE, ...) and no
    // default, so a file without it is refused there too.
    float logitMultiplier =
        architecture == DecoderArchitecture.MUSE_GLIMMER
            ? getArchFloatKey(metadata, arch, "logit_scale")
                .orElseThrow(() -> new IllegalArgumentException("Missing " + arch + ".logit_scale"))
            : 1.0f;

    return new LlamaConfig(
        architecture,
        embeddingDim,
        numLayers,
        numHeads,
        numKvHeads,
        keyLength,
        valueLength,
        vocabSize,
        contextLength,
        hiddenDim,
        ropeTheta,
        ropeFrequencyScale,
        slidingWindowRopeTheta,
        rmsNormEps,
        slidingWindow,
        slidingWindowPattern,
        finalLogitSoftcap,
        attnLogitSoftcap,
        attnTempScale,
        ropeDimensions,
        numExperts,
        numExpertsUsed,
        expertHiddenDim,
        ropeScaling,
        graniteScalars,
        slidingWindowLayers,
        swigluClampExp,
        logitMultiplier);
  }

  private static float requiredGraniteScale(GgufMetadata metadata, String arch, String suffix) {
    return getArchFloatKey(metadata, arch, suffix)
        .orElseThrow(() -> new IllegalArgumentException("Missing " + arch + "." + suffix));
  }

  private static void requireFinitePositive(String name, float value) {
    if (!(value > 0.0f) || !Float.isFinite(value)) {
      throw new IllegalArgumentException(name + " must be finite and > 0: " + value);
    }
  }

  private static RopeScaling ropeScaling(
      GgufMetadata metadata, String arch, int contextLength, float frequencyScale) {
    String type =
        metadata
            .getString(arch + ".rope.scaling.type")
            .or(() -> metadata.getString("llama.rope.scaling.type"))
            .orElse("linear");
    float attentionFactor =
        getArchFloatKey(metadata, arch, "rope.scaling.attn_factor").orElse(1.0f);
    if ("none".equals(type) || "linear".equals(type)) {
      // Phi-3.5 and Phi-4 publish no scaling type at all, only attn_factor and
      // original_context_length, and carry the divisors as rope_factors_long/short tensors. So the
      // trained context has to be retained on this branch too, or the long/short choice at a
      // context
      // above the trained one is not even representable.
      int trainedContext =
          getArchKey(metadata, arch, "rope.scaling.original_context_length").orElse(0);
      return new RopeScaling(
          RopeScalingType.LINEAR,
          "none".equals(type) ? 1.0f : 1.0f / frequencyScale,
          trainedContext,
          32.0f,
          1.0f,
          attentionFactor);
    }
    if (!"yarn".equals(type)) {
      throw new IllegalArgumentException("Unsupported RoPE scaling type: " + type);
    }
    float factor = 1.0f / frequencyScale;
    int originalContext =
        getArchKey(metadata, arch, "rope.scaling.original_context_length").orElse(contextLength);
    float betaFast = getArchFloatKey(metadata, arch, "rope.scaling.yarn_beta_fast").orElse(32.0f);
    float betaSlow = getArchFloatKey(metadata, arch, "rope.scaling.yarn_beta_slow").orElse(1.0f);
    // The frequency ramp in RotaryTable.yarn is ggml's rope_yarn with ext_factor fixed at 1, which
    // is what llama.cpp chooses when the file is silent (llama-context.cpp:267). A declared
    // different value would change both the blend and the magnitude; refuse it rather than ignore.
    float extFactor = getArchFloatKey(metadata, arch, "rope.scaling.yarn_ext_factor").orElse(1.0f);
    if (extFactor != 1.0f) {
      throw new IllegalArgumentException(
          "Unsupported rope.scaling.yarn_ext_factor " + extFactor + "; only 1.0 is implemented");
    }
    float logMultiplier =
        getArchFloatKey(metadata, arch, "rope.scaling.yarn_log_multiplier").orElse(0.0f);
    return RopeScaling.yarn(factor, originalContext, betaFast, betaSlow)
        .withAttentionFactor(yarnMagnitude(factor, logMultiplier) * attentionFactor);
  }

  /**
   * The cos/sin magnitude llama.cpp ends up applying for a YaRN rotation, before {@code
   * rope.scaling.attn_factor}.
   *
   * <p>{@code llama_model::get_yarn_attn_factor} (llama-model.cpp:2961 at 7dfa2410) returns {@code
   * mscale(f, 1) / mscale(f, yarn_log_multiplier)} when the file declares the multiplier and {@code
   * mscale(f, 1)} otherwise. {@code llama_context} then divides by {@code 1 + 0.1 ln f}
   * (llama-context.cpp:276) and ggml's {@code rope_yarn} multiplies the same term back in
   * (ggml-cpu/ops.cpp:6329), so the two cancel and this value is what reaches cos and sin.
   * Ministral 3 declares a multiplier of 1.0, which makes the magnitude exactly 1.
   */
  static float yarnMagnitude(float factor, float logMultiplier) {
    float generic = yarnMscale(factor, 1.0f);
    return logMultiplier != 0.0f ? generic / yarnMscale(factor, logMultiplier) : generic;
  }

  private static float yarnMscale(float factor, float multiplier) {
    return factor <= 1.0f ? 1.0f : 0.1f * multiplier * (float) Math.log(factor) + 1.0f;
  }

  private static float ropeFrequencyScale(GgufMetadata metadata, String arch) {
    float factor =
        getArchFloatKey(metadata, arch, "rope.scaling.factor")
            .or(() -> getArchFloatKey(metadata, arch, "rope.scale_linear"))
            .orElse(1.0f);
    if (!(factor > 0.0f) || !Float.isFinite(factor)) {
      throw new IllegalArgumentException("RoPE scaling factor must be finite and > 0: " + factor);
    }
    return 1.0f / factor;
  }

  /**
   * Looks up an integer metadata key with architecture prefix, falling back to "llama." prefix if
   * the arch-specific key is not found.
   */
  private static java.util.Optional<Integer> getArchKey(
      GgufMetadata metadata, String arch, String key) {
    return metadata.getUint32(arch + "." + key).or(() -> metadata.getUint32("llama." + key));
  }

  /**
   * Looks up a float metadata key with architecture prefix, falling back to "llama." prefix if the
   * arch-specific key is not found.
   */
  private static java.util.Optional<Float> getArchFloatKey(
      GgufMetadata metadata, String arch, String key) {
    return metadata.getFloat32(arch + "." + key).or(() -> metadata.getFloat32("llama." + key));
  }
}
