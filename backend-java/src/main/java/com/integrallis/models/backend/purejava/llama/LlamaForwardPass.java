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

import com.integrallis.models.api.ActivatedAdapterMetadata;
import com.integrallis.models.api.LogitBatch;
import com.integrallis.models.backend.purejava.cache.KvCache;
import com.integrallis.models.backend.purejava.cache.KvCache.AttentionView;
import com.integrallis.models.backend.purejava.cache.SequenceGrowth;
import com.integrallis.models.backend.purejava.diagnostics.PerformanceCliff;
import com.integrallis.models.backend.purejava.diagnostics.PerformanceCliffs;
import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.lora.ActivatedLoraAdapter;
import com.integrallis.models.backend.purejava.lora.ActivatedLoraAdapter.Projection;
import com.integrallis.models.backend.purejava.ops.ExpertRouting;
import com.integrallis.models.backend.purejava.ops.GroupedQueryAttentionKernel;
import com.integrallis.models.backend.purejava.ops.RotaryTable;
import com.integrallis.models.backend.purejava.ops.TensorOps;
import com.integrallis.models.backend.purejava.plan.ExecutionPlanner;
import com.integrallis.models.backend.purejava.plan.ModelTopology;
import com.integrallis.models.backend.purejava.plan.PureJavaExecutionPlan;
import com.integrallis.models.backend.purejava.plan.PureJavaPlanConfiguration;
import com.integrallis.models.backend.purejava.plan.RuntimeFingerprint;
import com.integrallis.models.backend.purejava.spi.BatchedCausalAttentionKernel;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel.FloatArrayView;
import com.integrallis.vectors.core.GgufQ4Kernel;
import com.integrallis.vectors.core.GgufQ6BatchedKernel;
import com.integrallis.vectors.core.GgufQ8BlockMajorKernel;
import com.integrallis.vectors.core.GgufStagePlan;
import com.integrallis.vectors.core.VectorUtil;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;

/**
 * Single-token forward pass for Llama-family models. Implements the full transformer decoder
 * pipeline: embed, (RMSNorm → QKV → RoPE → GQA attention → residual → RMSNorm → SwiGLU FFN →
 * residual) per layer, final RMSNorm → output logits.
 */
public final class LlamaForwardPass {

  @FunctionalInterface
  interface LayerObserver {
    void onLayerComplete(int layer, int position, float[] state, int offset, int length);
  }

  /** Mutable sequence state sharing this forward pass's immutable model and execution plan. */
  public static final class Session {
    private final LlamaForwardPass owner;
    private final KvCache cache;
    private boolean adapterActive;
    private int adapterActivationPosition;
    private int adapterInvocationIndex;
    private int nextPosition;

    private Session(LlamaForwardPass owner, KvCache cache) {
      this(owner, cache, 0, false);
    }

    private Session(
        LlamaForwardPass owner, KvCache cache, int nextPosition, boolean adapterActive) {
      this.owner = owner;
      this.cache = cache;
      this.nextPosition = nextPosition;
      this.adapterActive = adapterActive;
      this.adapterActivationPosition = adapterActive ? nextPosition : -1;
    }

    /** Returns the next sequence position. */
    public int checkpoint() {
      return nextPosition;
    }

    /**
     * Returns all KV-cache bytes reachable by this sequence branch.
     *
     * <p>Including the attention kernel's own retained state. A kernel that keeps K and V itself
     * holds the copy decode reads, and reporting only {@link KvCache} left that out -- roughly half
     * the truth on the native route, which is the route the product takes for an MHA model.
     */
    public long allocatedStateBytes() {
      return Math.addExact(
          cache.allocatedBytes(), owner.batchedAttentionKernel.allocatedStateBytes());
    }

    KvCache cache() {
      return cache;
    }
  }

  /** Immutable, physically shared sequence prefix from which divergent sessions can be forked. */
  public static final class SessionPrefix {
    private final LlamaForwardPass owner;
    private final KvCache.SharedPrefix cachePrefix;

    private SessionPrefix(LlamaForwardPass owner, KvCache.SharedPrefix cachePrefix) {
      this.owner = owner;
      this.cachePrefix = cachePrefix;
    }

    /** Opens an independent sequence branch without copying this prefix's KV storage. */
    public Session fork() {
      return new Session(owner, cachePrefix.fork(), cachePrefix.length(), false);
    }

    /** Opens a tool-specialist branch with the forward pass's activated adapter enabled. */
    public Session forkActivated() {
      if (owner.activatedAdapter == null) {
        throw new IllegalStateException("forward pass has no activated LoRA adapter");
      }
      return new Session(owner, cachePrefix.fork(), cachePrefix.length(), true);
    }

    /** Returns the immutable prefix length in tokens. */
    public int length() {
      return cachePrefix.length();
    }

    /** Returns the key/value and occupancy bytes physically shared by every fork. */
    public long sharedBytes() {
      return cachePrefix.allocatedBytes();
    }

    public SessionPrefix truncate(int tokenCount) {
      return new SessionPrefix(owner, cachePrefix.truncate(tokenCount));
    }

    public void writeTo(java.io.DataOutput output, int tokenCount) throws java.io.IOException {
      cachePrefix.writeTo(output, tokenCount);
    }

    public void writeBlockTo(java.io.DataOutput output, int startToken, int endToken)
        throws java.io.IOException {
      cachePrefix.writeBlockTo(output, startToken, endToken);
    }
  }

  /** Vocabulary logits and the normalized hidden state that produced them. */
  public record StepOutput(float[] logits, float[] hiddenState) {
    public StepOutput {
      Objects.requireNonNull(logits, "logits");
      Objects.requireNonNull(hiddenState, "hiddenState");
    }
  }

  private final LlamaConfig config;
  private final LlamaWeights weights;
  private final KvCache cache;
  private final ActivatedLoraAdapter activatedAdapter;
  private final RotaryTable globalRopeTable;
  private final RotaryTable slidingWindowRopeTable;
  private final LayerObserver layerObserver;
  private final boolean groupedProjections;
  private final boolean mixedKProjections;
  private final GgufQ4Kernel q4Kernel;
  private final GgufQ6BatchedKernel q6BatchedKernel;
  private final boolean batchedPrefill;

  /**
   * Counts hidden-state prefills that reached the batched path. Exposed so a test can prove the
   * branch was taken instead of inferring it from how long the call took.
   */
  private int batchedHiddenStatePrefills;

  /** Counts session image prefills that reached the batched path, for the same reason. */
  private int batchedSessionEmbeddingPrefills;

  private final boolean groupedBatchedPrefill;
  private final boolean batchedSessionOutputProjection;
  private final boolean finalLayerPrefillPruning;
  private final boolean finalLayerKvOnlyPrefill;
  private final boolean batchedAttentionScores;
  private final boolean batchedAttentionValues;
  private final boolean stagedQuantizedFfn;
  private final boolean stagedQuantizedLayer;
  private final boolean blockMajorQ8Activations;
  private final GgufQ8BlockMajorKernel q8BlockMajorKernel;
  private final boolean parallelQ8FfnPreparation;
  private final GgufBatchedMatrixKernel batchedMatrixKernel;
  private final BatchedCausalAttentionKernel batchedAttentionKernel;

  // Attention work is partitioned over the shared GGUF worker publication: single-token decode over
  // query heads, batched prefill over batch rows. Each work item writes a disjoint output slice and
  // scores its own thread-local buffer, so the arithmetic and its order are those of the serial
  // loops; only the wall clock changes. The "active" fields carry the call context to the stages.
  /**
   * Below this many attended positions a single query row's heads stay on the calling thread.
   * Measured on Granite 4.1 3B, AWS c7a.4xlarge, ~300-position RAG turns: partitioning heads cost
   * 15% of decode throughput while partitioning prefill rows gained 58%.
   */
  private static final int PARALLEL_HEAD_ATTENTION_MIN_POSITIONS = 1_024;

  private final GgufStagePlan headAttentionPlan;
  private final GgufStagePlan rowAttentionPlan;
  private final GgufStagePlan sessionRowAttentionPlan;
  private final ThreadLocal<AttentionScratch> attentionScratch;

  /**
   * One worker's attention score rows, grown with the sequence rather than fixed at the ceiling.
   *
   * <p>Sized {@code groupSize} rows of {@link #stride}, indexed by absolute position within a row.
   * A declared context of 1,024,000 made this 32 MB per pool thread before a token had been read,
   * which is #357's defect in a different buffer. Thread-local and consumed entirely within one
   * attention call, so each worker grows its own rows and no stride is shared between threads --
   * which is what makes this safe without a barrier or a volatile.
   */
  private static final class AttentionScratch {
    private float[] scores = new float[0];
    private int stride;
  }

  private final boolean nativeGroupedAttention;
  private final boolean referenceDecoderArithmetic;

  private final boolean attentionTemperatureScaling;

  /**
   * Whether attention runs through the fused {@link GroupedQueryAttentionKernel} (grouped score
   * pass, vector softmax, paired-head value pass). The fused kernel is qualified for Granite only:
   * its lane reductions and vector exponential differ from the head-by-head path in the last bits,
   * enough to flip a near-tie greedy token in another architecture's pinned llama.cpp oracle (Qwen3
   * 0.6B on the Rust arm, measured 2026-09-16). Every other architecture keeps the head-by-head
   * path its oracles were recorded on.
   */
  private final boolean fusedGroupedAttention;

  private float[] nativeAttentionScores;
  private float[] activeHeadQuery;
  private int activeHeadQueryOffset;
  private float[] activeHeadOutput;
  private int activeHeadOutputOffset;
  private int activeHeadLayer;
  private int activeHeadPosition;
  private KvCache activeHeadCache;
  private LlamaWeights.LayerWeights activeRowLayerWeights;
  private int activeRowLayer;
  private int activeRowStartPosition;
  private int activeRowBatchSize;
  private Session[] activeSessionRows;
  private int[] activeSessionPositions;
  private int activeSessionLayer;
  private int activeSessionBatchSize;
  private final QuantizedBatchedLayerPlan stagedQuantizedPlan;
  private final int prefillBatchCapacity;

  // Scratch buffers
  private final float[] x;
  private final float[] xNorm;
  private final float[] q;
  private final float[] k;
  private final float[] v;
  private final float[] attnOut;
  // sigmoid gate operands for architectures with an attention output gate; zero-length otherwise.
  private final float[] attnGate;
  private final float[] batchAttnGate;
  // All ones: the weight of muse-glimmer's unweighted embedding norm, so the shared rmsNorm kernel
  // computes it exactly (x * 1.0f is x). Zero-length where no embedding norm exists.
  private final float[] embeddingNormWeight;
  private final float[] attnProjected;
  private final float[] ffnGate;
  private final FloatArrayView ffnGateView;
  private final float[] ffnUp;
  private final FloatArrayView ffnUpView;
  private final float[] ffnOut;
  private final FloatArrayView ffnOutView;
  private final float[] ffnProjected;
  private final float[] moeRouterLogits;
  private final float[] moeInput;
  private final float[] moeGate;
  private final FloatArrayView moeGateView;
  private final float[] moeUp;
  private final FloatArrayView moeUpView;
  private final float[] moeActivated;
  private final FloatArrayView moeActivatedView;
  private final float[] moeExpertOut;

  // Grouped expert dispatch scratch. Null on a dense model and when the kernel cannot group, which
  // is what routeExpertsGrouped checks before using any of it.
  private final float[][] moeGroupedGateUpOutputs;
  private final MemorySegment[] moeGroupedGateUpWeights;
  private final GgufTensorType[] moeGroupedGateUpTypes;
  private final int[] moeGroupedGateUpRows;
  private final float[][] moeGroupedActivations;
  private final float[][] moeGroupedDownOutputs;
  private final MemorySegment[] moeGroupedDownWeights;
  private final GgufTensorType[] moeGroupedDownTypes;
  private final int[] moeGroupedDownRows;
  private final int[] moeSelected;
  private final float[] moeRoutingWeights;
  private final float[] logits;
  private final Session[] singleSessionBatch = new Session[1];
  private final int[][] singleSessionTokens = new int[1][];
  private final byte[] quantizedActivation;
  private final float[] quantizedActivationScales;
  private final int[] quantizedActivationZeroPointCorrections;
  private final short[] quantizedActivationSums;
  private final float[] batchX;
  private final float[] batchXNorm;
  private final float[] batchQ;
  private final float[] batchK;
  private final float[] batchV;
  private final float[] batchAttnOut;
  private final float[] batchAttnProjected;
  private final float[] batchFfnGate;
  private final FloatArrayView batchFfnGateView;
  private final float[] batchFfnUp;
  private final FloatArrayView batchFfnUpView;
  private final float[] batchFfnOut;
  private final FloatArrayView batchFfnOutView;
  private final float[] batchFfnProjected;
  private final Session[] batchSessions;
  private final int[] batchTokens;
  private final int[] batchSessionIndexes;
  private final int[] batchPromptIndexes;
  private final int[] batchPositions;
  private final byte[] batchQuantizedActivation;
  private final float[] batchQuantizedActivationScales;
  private final int[] batchQuantizedActivationZeroPointCorrections;
  private final short[] batchQuantizedActivationSums;
  private final float[] batchQ4LaneScratch;
  private float[] verificationLogits = new float[0];
  private float[] sessionBatchLogits = new float[0];
  private int nextPosition;

  public LlamaForwardPass(LlamaConfig config, LlamaWeights weights, KvCache cache) {
    this(
        config,
        weights,
        cache,
        null,
        defaultPlan(config, weights),
        GgufBatchedMatrixKernel.none(),
        BatchedCausalAttentionKernel.none(),
        null);
  }

  /** Creates a forward pass capable of base and activated-adapter session branches. */
  public LlamaForwardPass(
      LlamaConfig config,
      LlamaWeights weights,
      KvCache cache,
      ActivatedLoraAdapter activatedAdapter) {
    this(
        config,
        weights,
        cache,
        null,
        defaultPlan(config, weights),
        GgufBatchedMatrixKernel.none(),
        BatchedCausalAttentionKernel.none(),
        Objects.requireNonNull(activatedAdapter, "activatedAdapter"));
  }

  public LlamaForwardPass(
      LlamaConfig config,
      LlamaWeights weights,
      KvCache cache,
      PureJavaExecutionPlan executionPlan) {
    this(
        config,
        weights,
        cache,
        null,
        executionPlan,
        GgufBatchedMatrixKernel.none(),
        BatchedCausalAttentionKernel.none(),
        null);
  }

  public LlamaForwardPass(
      LlamaConfig config,
      LlamaWeights weights,
      KvCache cache,
      PureJavaExecutionPlan executionPlan,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    this(
        config,
        weights,
        cache,
        null,
        executionPlan,
        batchedMatrixKernel,
        BatchedCausalAttentionKernel.none(),
        null);
  }

  public LlamaForwardPass(
      LlamaConfig config,
      LlamaWeights weights,
      KvCache cache,
      PureJavaExecutionPlan executionPlan,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      BatchedCausalAttentionKernel batchedAttentionKernel) {
    this(
        config,
        weights,
        cache,
        null,
        executionPlan,
        batchedMatrixKernel,
        batchedAttentionKernel,
        null);
  }

  /** Creates a planned forward pass capable of base and activated-adapter branches. */
  public LlamaForwardPass(
      LlamaConfig config,
      LlamaWeights weights,
      KvCache cache,
      PureJavaExecutionPlan executionPlan,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      BatchedCausalAttentionKernel batchedAttentionKernel,
      ActivatedLoraAdapter activatedAdapter) {
    this(
        config,
        weights,
        cache,
        null,
        executionPlan,
        batchedMatrixKernel,
        batchedAttentionKernel,
        Objects.requireNonNull(activatedAdapter, "activatedAdapter"));
  }

  LlamaForwardPass(
      LlamaConfig config, LlamaWeights weights, KvCache cache, LayerObserver layerObserver) {
    this(
        config,
        weights,
        cache,
        layerObserver,
        defaultPlan(config, weights),
        GgufBatchedMatrixKernel.none(),
        BatchedCausalAttentionKernel.none(),
        null);
  }

  LlamaForwardPass(
      LlamaConfig config,
      LlamaWeights weights,
      KvCache cache,
      LayerObserver layerObserver,
      PureJavaExecutionPlan executionPlan) {
    this(
        config,
        weights,
        cache,
        layerObserver,
        executionPlan,
        GgufBatchedMatrixKernel.none(),
        BatchedCausalAttentionKernel.none(),
        null);
  }

  LlamaForwardPass(
      LlamaConfig config,
      LlamaWeights weights,
      KvCache cache,
      LayerObserver layerObserver,
      PureJavaExecutionPlan executionPlan,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    this(
        config,
        weights,
        cache,
        layerObserver,
        executionPlan,
        batchedMatrixKernel,
        BatchedCausalAttentionKernel.none(),
        null);
  }

  LlamaForwardPass(
      LlamaConfig config,
      LlamaWeights weights,
      KvCache cache,
      LayerObserver layerObserver,
      PureJavaExecutionPlan executionPlan,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      BatchedCausalAttentionKernel batchedAttentionKernel,
      ActivatedLoraAdapter activatedAdapter) {
    this.config = config;
    this.weights = weights;
    this.cache = cache;
    this.activatedAdapter = activatedAdapter;
    this.layerObserver = layerObserver;
    if (config.usesBidirectionalAttention()) {
      // This pass is causal throughout: it walks one token at a time and reads keys from a cache of
      // positions already visited. Given encoder weights it would run to completion and return
      // activations that are wrong in a way nothing downstream can detect.
      throw new IllegalArgumentException(
          "architecture "
              + config.architecture()
              + " attends bidirectionally and cannot be run through the causal pass; use"
              + " EncoderForwardPass");
    }
    Objects.requireNonNull(executionPlan, "executionPlan");
    ModelTopology actualTopology =
        ModelTopology.from(executionPlan.topology().architecture(), config, weights);
    if (!executionPlan.topology().equals(actualTopology)) {
      throw new IllegalArgumentException("execution plan topology does not match loaded weights");
    }
    GgufBatchedMatrixKernel loadedMatrixKernel =
        Objects.requireNonNull(batchedMatrixKernel, "batchedMatrixKernel");
    if (executionPlan.injectedGroupedProjections()
        && !actualTopology.hasInjectedGroupedProjection(loadedMatrixKernel)) {
      throw new IllegalArgumentException(
          "execution plan grouped projections do not match the injected matrix kernel");
    }
    this.groupedProjections = executionPlan.groupedProjections();
    this.mixedKProjections = executionPlan.mixedKProjections();
    this.q4Kernel = executionPlan.q4Kernel();
    this.q6BatchedKernel = executionPlan.q6BatchedKernel();
    this.finalLayerPrefillPruning = executionPlan.finalLayerPrefillPruning();
    this.finalLayerKvOnlyPrefill = executionPlan.finalLayerKvOnlyPrefill();
    this.batchedAttentionScores = executionPlan.batchedAttentionScores();
    this.batchedAttentionValues = executionPlan.batchedAttentionValues();
    this.stagedQuantizedFfn = executionPlan.stagedQuantizedFfn();
    this.stagedQuantizedLayer = executionPlan.stagedQuantizedLayer();
    this.blockMajorQ8Activations = executionPlan.blockMajorQ8Activations();
    this.q8BlockMajorKernel = executionPlan.q8BlockMajorKernel();
    this.parallelQ8FfnPreparation = executionPlan.parallelQ8FfnPreparation();
    this.batchedMatrixKernel = loadedMatrixKernel;
    this.referenceDecoderArithmetic = loadedMatrixKernel.usesReferenceDecoderArithmetic();
    this.batchedAttentionKernel =
        Objects.requireNonNull(batchedAttentionKernel, "batchedAttentionKernel");
    if (!config.usesStandardLlamaLayerSemantics()
        && (finalLayerPrefillPruning
            || finalLayerKvOnlyPrefill
            || stagedQuantizedFfn
            || stagedQuantizedLayer)) {
      throw new IllegalArgumentException(
          "execution plan selected Llama-only layer shortcuts for " + config.architecture());
    }
    RotaryTable configuredRope =
        config.globalRotaryTable(weights.ropeFactorsLong(), weights.ropeFactorsShort());
    this.globalRopeTable =
        batchedAttentionKernel.usesFloatRotaryRecurrence()
            ? configuredRope.withFloatRecurrence(batchedAttentionKernel::rotaryFactors)
            : configuredRope;
    this.slidingWindowRopeTable =
        config.slidingWindow() > 0 ? config.slidingWindowRotaryTable() : globalRopeTable;

    int dim = config.embeddingDim();
    int hiddenDim = config.hiddenDim();
    int vocabSize = config.vocabSize();

    this.x = new float[dim];
    this.xNorm = new float[dim];
    this.q = new float[config.queryDim()];
    this.k = new float[config.keyDim()];
    this.v = new float[config.valueDim()];
    this.attnOut = new float[config.attentionOutputDim()];
    this.attnGate = new float[config.usesAttentionOutputGate() ? config.attentionOutputDim() : 0];
    this.embeddingNormWeight = new float[config.usesEmbeddingNorm() ? dim : 0];
    Arrays.fill(embeddingNormWeight, 1.0f);
    this.attnProjected = new float[dim];
    this.ffnGate = new float[hiddenDim];
    this.ffnGateView = prepareActivationArray(ffnGate);
    this.ffnUp = new float[hiddenDim];
    this.ffnUpView = prepareActivationArray(ffnUp);
    this.ffnOut = new float[hiddenDim];
    this.ffnOutView = prepareActivationArray(ffnOut);
    this.ffnProjected = new float[dim];
    // Zero-length on a dense model: numExperts, numExpertsUsed and expertHiddenDim are all zero
    // together or all set together, which LlamaConfig validates.
    int expertHiddenDim = config.expertHiddenDim();
    this.moeRouterLogits = new float[config.numExperts()];
    this.moeInput = new float[config.usesMixtureOfExperts() ? dim : 0];
    this.moeGate = new float[expertHiddenDim];
    this.moeGateView = prepareActivationArray(moeGate);
    this.moeUp = new float[expertHiddenDim];
    this.moeUpView = prepareActivationArray(moeUp);
    this.moeActivated = new float[expertHiddenDim];
    this.moeActivatedView = prepareActivationArray(moeActivated);
    this.moeExpertOut = new float[config.usesMixtureOfExperts() ? dim : 0];
    // One buffer per selected expert, allocated once rather than per token: a routed layer runs
    // this every token of every layer, so an allocation here is an allocation in the hot path.
    if (config.usesMixtureOfExperts()) {
      int used = config.numExpertsUsed();
      int hidden = config.expertHiddenDim();
      this.moeGroupedGateUpOutputs = new float[2 * used][hidden];
      this.moeGroupedGateUpWeights = new MemorySegment[2 * used];
      this.moeGroupedGateUpTypes = new GgufTensorType[2 * used];
      this.moeGroupedGateUpRows = new int[2 * used];
      this.moeGroupedActivations = new float[used][hidden];
      this.moeGroupedDownOutputs = new float[used][dim];
      this.moeGroupedDownWeights = new MemorySegment[used];
      this.moeGroupedDownTypes = new GgufTensorType[used];
      this.moeGroupedDownRows = new int[used];
    } else {
      this.moeGroupedGateUpOutputs = null;
      this.moeGroupedGateUpWeights = null;
      this.moeGroupedGateUpTypes = null;
      this.moeGroupedGateUpRows = null;
      this.moeGroupedActivations = null;
      this.moeGroupedDownOutputs = null;
      this.moeGroupedDownWeights = null;
      this.moeGroupedDownTypes = null;
      this.moeGroupedDownRows = null;
    }
    this.moeSelected = new int[config.numExpertsUsed()];
    this.moeRoutingWeights = new float[config.numExpertsUsed()];
    this.logits = new float[vocabSize];
    // The expert hidden width is the column count of the routed down projection, so it sizes the
    // quantized-activation scratch alongside the dense widths. It is not bounded by hiddenDim: a
    // routed model declares both, and Qwen3-30B-A3B declares 768 experts-wide against 6144 dense.
    int maxProjectionInput =
        Math.max(Math.max(Math.max(dim, hiddenDim), config.attentionOutputDim()), expertHiddenDim);
    this.quantizedActivation = new byte[maxProjectionInput];
    this.quantizedActivationScales = new float[(maxProjectionInput + 31) / 32];
    this.quantizedActivationZeroPointCorrections = new int[(maxProjectionInput + 3) / 4];
    this.quantizedActivationSums = new short[(maxProjectionInput + 15) / 16];

    int requestedBatchSize = executionPlan.prefillBatchSize();
    int capacity = Math.min(requestedBatchSize, cache.maxSeqLen());
    this.batchedPrefill = capacity > 1;
    this.groupedBatchedPrefill =
        batchedPrefill
            && groupedProjections
            && usesGroupedBatchedProjection(config, weights, mixedKProjections);
    this.batchedSessionOutputProjection =
        batchedPrefill && TensorOps.supportsBatchedMatmul(weights.outputType());
    this.prefillBatchCapacity = batchedPrefill ? capacity : 0;
    this.batchX = batchBuffer(prefillBatchCapacity, dim);
    this.batchXNorm = batchBuffer(prefillBatchCapacity, dim);
    this.batchQ = batchBuffer(prefillBatchCapacity, config.queryDim());
    this.batchK = batchBuffer(prefillBatchCapacity, config.keyDim());
    this.batchV = batchBuffer(prefillBatchCapacity, config.valueDim());
    this.batchAttnOut = batchBuffer(prefillBatchCapacity, config.attentionOutputDim());
    this.batchAttnGate =
        config.usesAttentionOutputGate()
            ? batchBuffer(prefillBatchCapacity, config.attentionOutputDim())
            : new float[0];
    this.batchAttnProjected = batchBuffer(prefillBatchCapacity, dim);
    this.batchFfnGate = batchBuffer(prefillBatchCapacity, hiddenDim);
    this.batchFfnGateView = prepareActivationArray(batchFfnGate);
    this.batchFfnUp = batchBuffer(prefillBatchCapacity, hiddenDim);
    this.batchFfnUpView = prepareActivationArray(batchFfnUp);
    this.batchFfnOut = batchBuffer(prefillBatchCapacity, hiddenDim);
    this.batchFfnOutView = prepareActivationArray(batchFfnOut);
    this.batchFfnProjected = batchBuffer(prefillBatchCapacity, dim);
    this.batchSessions = new Session[prefillBatchCapacity];
    int attentionGroupSize = config.numHeads() / config.numKvHeads();
    this.attentionScratch = ThreadLocal.withInitial(AttentionScratch::new);
    // Native grouped attention is wired for Granite only: the Rust kernel's arithmetic differs
    // from the Java kernels in the last bits, and the pinned greedy expectations of other
    // architectures stay on the Java path they were recorded with.
    this.nativeGroupedAttention =
        config.usesGraniteScaling() && loadedMatrixKernel.supportsGroupedAttention();
    // Each architecture keeps the attention route its published records were measured on.
    //
    // Granite: native Rust grouped attention above, with the Java FUSED loop as its fallback for
    // the
    // cases the native kernel declines (more than two cache spans). That pairing is what Granite
    // was
    // qualified with, so the Granite term below is not redundant -- dropping it would silently move
    // Granite's fallback to head-by-head and change a published model.
    //
    // Everything else: head-by-head, which is what its records were measured on.
    //
    // The fused kernels were never Granite-specific -- they take group size, head stride and scale
    // as
    // arguments -- and they agree with head-by-head to 1.4e-6 relative on the attention output,
    // flat
    // from 64 to 4096 cached rows. But greedy decoding is a discrete argmax, so a perturbation that
    // small still flips tokens: swapping only the attention kernel under Granite changed 2 of 9 RAG
    // answers from identical prompts, at unchanged correctness. A qualification record is a claim
    // about bytes and cannot be retracted once published, so widening this is an epoch change --
    // every pinned oracle re-run and the tier band re-derived -- not a default flip.
    this.attentionTemperatureScaling = config.usesAttentionTemperatureScaling();
    // The plan decides, and it is now the only thing that decides. This used to read
    // `executionPlan.fusedGroupedAttention() || config.usesGraniteScaling()`, so Granite fused
    // while `fused-grouped-attention` reported DISABLED in the same report -- a diagnostic that
    // contradicted the route it was describing. The architecture gate lives in ExecutionPlanner
    // now, which is where it can be stated; this narrows it only by the thing the planner cannot
    // see, which is whether there is a group to fuse at all.
    this.fusedGroupedAttention = executionPlan.fusedGroupedAttention() && attentionGroupSize > 1;
    reportAttentionCliffs(config, loadedMatrixKernel, attentionGroupSize);
    reportBatchedPrefillCliff(config, actualTopology);
    this.headAttentionPlan =
        GgufStagePlan.of(GgufStagePlan.stage(config.numKvHeads(), this::attendKvHeadRange));
    this.rowAttentionPlan =
        prefillBatchCapacity > 1
            ? GgufStagePlan.of(GgufStagePlan.stage(prefillBatchCapacity, this::attendRowRange))
            : null;
    this.sessionRowAttentionPlan =
        prefillBatchCapacity > 1
            ? GgufStagePlan.of(
                GgufStagePlan.stage(prefillBatchCapacity, this::attendSessionRowRange))
            : null;
    this.batchTokens = new int[prefillBatchCapacity];
    this.batchSessionIndexes = new int[prefillBatchCapacity];
    this.batchPromptIndexes = new int[prefillBatchCapacity];
    this.batchPositions = new int[prefillBatchCapacity];
    this.batchQuantizedActivation =
        new byte[Math.multiplyExact(prefillBatchCapacity, maxProjectionInput)];
    this.batchQuantizedActivationScales =
        new float[Math.multiplyExact(prefillBatchCapacity, (maxProjectionInput + 31) / 32)];
    this.batchQuantizedActivationZeroPointCorrections =
        new int[Math.multiplyExact(prefillBatchCapacity, (maxProjectionInput + 3) / 4)];
    this.batchQuantizedActivationSums =
        new short[Math.multiplyExact(prefillBatchCapacity, (maxProjectionInput + 15) / 16)];
    int maxProjectionOutput =
        Math.max(
            Math.max(dim, hiddenDim),
            Math.max(config.queryDim(), Math.max(config.keyDim(), config.valueDim())));
    int q4LaneRows =
        groupedBatchedPrefill ? maxGroupedQ4ProjectionRows(config, weights) : maxProjectionOutput;
    if (weights.outputType() == GgufTensorType.Q4_0) {
      q4LaneRows = Math.max(q4LaneRows, vocabSize);
    }
    this.batchQ4LaneScratch =
        (weights.outputType() == GgufTensorType.Q4_0
                || usesProjectionType(config, weights, GgufTensorType.Q4_0))
            ? new float[Math.multiplyExact(Math.multiplyExact(prefillBatchCapacity, q4LaneRows), 8)]
            : new float[0];
    this.stagedQuantizedPlan =
        (stagedQuantizedFfn || stagedQuantizedLayer) && batchedPrefill
            ? new QuantizedBatchedLayerPlan(
                prefillBatchCapacity,
                dim,
                config.attentionOutputDim(),
                hiddenDim,
                config.rmsNormEps(),
                usesVectorizedSwiGlu(),
                q4Kernel,
                blockMajorQ8Activations,
                q8BlockMajorKernel,
                parallelQ8FfnPreparation,
                executionPlan.runtime().ggufThreads(),
                batchX,
                batchXNorm,
                batchAttnOut,
                batchAttnProjected,
                batchFfnGate,
                batchFfnUp,
                batchFfnOut,
                batchFfnProjected,
                batchQ4LaneScratch,
                this::prepareBatchedAttention,
                this::computeBatchedAttention,
                referenceDecoderArithmetic)
            : null;
  }

  /** Runs a single forward pass for the given token at the given position. Returns logits. */
  public float[] forward(int token, int position) {
    return forwardTransient(token, position).clone();
  }

  /**
   * Runs a forward pass and returns backend-owned logits valid until the next logits-producing
   * call.
   */
  public float[] forwardTransient(int token, int position) {
    return forwardInternal(token, position, Head.LOGITS);
  }

  /**
   * Consumes projected image rows in the default sequence; returns stable final logits. Rows are
   * already in decoder input space and are not token-embedding scaled.
   */
  public float[] prefillEmbeddings(float[] embeddings, int startPosition) {
    Objects.requireNonNull(embeddings, "embeddings");
    refuseExternalEmbeddings();
    int dim = config.embeddingDim();
    int rows = validateEmbeddingRows(embeddings, startPosition, dim);
    float[] result = null;
    int row = 0;
    while (row < rows) {
      int count = batchedPrefill ? Math.min(prefillBatchCapacity, rows - row) : 1;
      boolean last = row + count == rows;
      if (count > 1) {
        System.arraycopy(embeddings, row * dim, batchX, 0, count * dim);
        advancePrefillBatch(count, startPosition + row, last, null, 0);
        result = logits;
      } else {
        result =
            forwardSequenceInternal(
                0,
                startPosition + row,
                last ? Head.LOGITS : Head.NONE,
                cache,
                nextPosition,
                false,
                embeddings,
                row * dim);
      }
      nextPosition += count;
      row += count;
    }
    return result.clone();
  }

  /**
   * Consumes projected image rows into one session; returns stable final logits.
   *
   * <p>Rows are stored in the session's own KV cache, so the result can be frozen, forked and made
   * portable like any token prefix (#425). When batched prefill is configured the rows take the
   * session's ragged batch path, the one {@link #prefill(Session, int[], int)} uses for tokens:
   * each row's key/value state is stored before any row of the same chunk attends, so the causal
   * boundary is the row-by-row one and only the matrix products are batched (#492). An image row
   * therefore produces exactly what a token whose embedding equals that row produces on the same
   * path. Otherwise rows go one per position through the per-row step. Neither path is claimed
   * bit-identical to the default sequence's image prefill. A session with an activated adapter is
   * refused, because an adapter invocation is defined over tokens.
   */
  public float[] prefillEmbeddings(Session session, float[] embeddings, int startPosition) {
    requireSession(session);
    Objects.requireNonNull(embeddings, "embeddings");
    refuseExternalEmbeddings();
    if (session.adapterActive) {
      throw new IllegalStateException("image rows cannot enter an activated-adapter session");
    }
    int dim = config.embeddingDim();
    if (embeddings.length == 0 || embeddings.length % dim != 0) {
      throw new IllegalArgumentException("embeddings must contain complete nonempty rows");
    }
    int rows = embeddings.length / dim;
    if (startPosition != session.nextPosition || rows > session.cache.maxSeqLen() - startPosition) {
      throw new IllegalArgumentException("image positions must be contiguous and fit the context");
    }
    for (float value : embeddings) {
      if (!Float.isFinite(value)) throw new IllegalArgumentException("nonfinite embedding");
    }
    if (batchedPrefill && rows > 1) {
      batchedSessionEmbeddingPrefills++;
      return prefillSessionEmbeddingsBatched(session, embeddings, rows, dim).clone();
    }
    float[] result = null;
    for (int row = 0; row < rows; row++) {
      boolean last = row == rows - 1;
      result =
          forwardSequenceInternal(
              0,
              startPosition + row,
              last ? Head.LOGITS : Head.NONE,
              session.cache,
              session.nextPosition,
              false,
              embeddings,
              row * dim);
      session.nextPosition++;
    }
    return result.clone();
  }

  /**
   * Runs validated image rows for one session through the ragged session-batch layers, in chunks of
   * the prefill capacity, and projects logits for the final row only.
   */
  private float[] prefillSessionEmbeddingsBatched(
      Session session, float[] embeddings, int rows, int dim) {
    session.cache.reserveSequenceCapacity(Math.addExact(session.nextPosition, rows));
    float[] finalState = new float[dim];
    try {
      int row = 0;
      while (row < rows) {
        int count = Math.min(prefillBatchCapacity, rows - row);
        for (int batch = 0; batch < count; batch++) {
          batchSessions[batch] = session;
          batchPositions[batch] = session.nextPosition + batch;
        }
        prepareRopePositions(batchPositions, count);
        System.arraycopy(embeddings, row * dim, batchX, 0, count * dim);
        advanceIndependentSessionLayers(batchSessions, count);
        if (row + count == rows) {
          System.arraycopy(batchX, (count - 1) * dim, finalState, 0, dim);
        }
        session.nextPosition += count;
        row += count;
      }
    } finally {
      // As in runSessionPrefillRows: scratch must not keep the caller's KV cache alive.
      Arrays.fill(batchSessions, null);
    }
    int vocabSize = config.vocabSize();
    System.arraycopy(finalState, 0, batchX, 0, dim);
    projectIndependentSessionLogits(1, dim, vocabSize);
    System.arraycopy(sessionBatchLogits, 0, logits, 0, vocabSize);
    return logits;
  }

  private int validateEmbeddingRows(float[] embeddings, int startPosition, int dim) {
    if (embeddings.length == 0 || embeddings.length % dim != 0) {
      throw new IllegalArgumentException("embeddings must contain complete nonempty rows");
    }
    int rows = embeddings.length / dim;
    if (startPosition != nextPosition || rows > cache.maxSeqLen() - startPosition) {
      throw new IllegalArgumentException("image positions must be contiguous and fit the context");
    }
    for (float value : embeddings) {
      if (!Float.isFinite(value)) throw new IllegalArgumentException("nonfinite embedding");
    }
    return rows;
  }

  /**
   * Runs one decode step and returns stable copies of both its logits and normalized hidden state.
   *
   * <p>This avoids executing the transformer twice for consumers, such as acoustic language models,
   * that sample from the vocabulary projection and decode the corresponding hidden frame.
   */
  public StepOutput forwardWithHidden(int token, int position) {
    StepOutput output = forwardWithHiddenTransient(token, position);
    return new StepOutput(output.logits().clone(), output.hiddenState().clone());
  }

  /**
   * Runs one decode step and returns backend-owned output buffers valid until the next forward
   * call.
   */
  public StepOutput forwardWithHiddenTransient(int token, int position) {
    float[] stepLogits = forwardInternal(token, position, Head.LOGITS);
    return new StepOutput(stepLogits, xNorm);
  }

  /**
   * The resolved configuration this graph runs, so a caller can report what it actually decided
   * rather than what the metadata appears to say.
   */
  public LlamaConfig config() {
    return config;
  }

  /** Processes prompt tokens while computing the vocabulary projection only for the final token. */
  public float[] prefill(int[] tokens, int startPosition) {
    Objects.requireNonNull(tokens, "tokens");
    if (tokens.length == 0) {
      throw new IllegalArgumentException("tokens must not be empty");
    }
    if (startPosition < 0) {
      throw new IllegalArgumentException("startPosition must be >= 0");
    }

    if (batchedPrefill && tokens.length > 1) {
      return prefillBatched(tokens, startPosition);
    }

    int finalIndex = tokens.length - 1;
    for (int index = 0; index < finalIndex; index++) {
      forwardInternal(tokens[index], Math.addExact(startPosition, index), Head.NONE);
    }
    return forwardInternal(
        tokens[finalIndex], Math.addExact(startPosition, finalIndex), Head.LOGITS);
  }

  /** Processes a prompt once and returns stable final-position logits and hidden state. */
  public StepOutput prefillWithHidden(int[] tokens, int startPosition) {
    StepOutput output = prefillWithHiddenTransient(tokens, startPosition);
    return new StepOutput(output.logits().clone(), output.hiddenState().clone());
  }

  /**
   * Processes a prompt once and returns backend-owned final-position outputs valid until the next
   * forward call.
   */
  public StepOutput prefillWithHiddenTransient(int[] tokens, int startPosition) {
    float[] promptLogits = prefill(tokens, startPosition);
    return new StepOutput(promptLogits, xNorm);
  }

  /**
   * Runs one step and returns the final normalized hidden state rather than logits.
   *
   * <p>This is the activation the vocabulary projection would consume. Omitting that projection is
   * the entire saving — it is the widest matmul in the pass — which makes embedding strictly
   * cheaper per token than generation on the same model.
   *
   * <p>The returned array is backend-owned scratch, valid until the next call. Copy it to keep it.
   */
  public float[] hiddenState(int token, int position) {
    return forwardInternal(token, position, Head.HIDDEN);
  }

  /**
   * Prefills a sequence and returns the hidden state of its final position.
   *
   * <p>Suits last-token pooling, which is what Qwen3-Embedding and most decoder-only embedding
   * models use. Mean pooling is a caller-side loop over {@link #hiddenState(int, int)}: pooling is
   * a property of the embedding model, not of the forward pass.
   *
   * <p>Deliberately walks tokens one at a time rather than using batched prefill, whose fast path
   * is built around producing logits for the final token only.
   */
  public float[] prefillHiddenState(int[] tokens, int startPosition) {
    Objects.requireNonNull(tokens, "tokens");
    if (tokens.length == 0) {
      throw new IllegalArgumentException("tokens must not be empty");
    }
    if (startPosition < 0) {
      throw new IllegalArgumentException("startPosition must be >= 0");
    }
    int finalIndex = tokens.length - 1;
    if (batchedPrefill && finalIndex > 1) {
      // Advance every position but the last through the batched path, then take one ordinary step
      // for the final token so it yields a hidden state rather than a vocabulary projection. The
      // batched call's logits are discarded; its purpose here is the key/value cache it leaves.
      batchedHiddenStatePrefills++;
      prefill(Arrays.copyOf(tokens, finalIndex), startPosition);
    } else {
      for (int index = 0; index < finalIndex; index++) {
        forwardInternal(tokens[index], Math.addExact(startPosition, index), Head.NONE);
      }
    }
    return forwardInternal(
        tokens[finalIndex], Math.addExact(startPosition, finalIndex), Head.HIDDEN);
  }

  /** Opens independent sequence state backed by the same loaded weights and execution plan. */
  public Session openSession() {
    return new Session(
        this,
        new KvCache(config.numLayers(), cache.maxSeqLen(), config.keyDim(), config.valueDim()));
  }

  /**
   * Freezes a fully-prefilled session into immutable storage that can be shared by divergent
   * branches. The source session cannot be used after this call.
   */
  public SessionPrefix freezePrefix(Session session) {
    requireSession(session);
    if (session.adapterActive) {
      throw new IllegalStateException(
          "cannot freeze adapter-tainted KV storage as a shared base prefix");
    }
    if (session.nextPosition == 0) {
      throw new IllegalArgumentException("cannot freeze an empty session prefix");
    }
    return new SessionPrefix(this, session.cache.freezePrefix(session.nextPosition));
  }

  public String portablePrefixConfiguration() {
    return com.integrallis.models.backend.purejava.cache.PrefixFingerprint.configuration(config)
        + ";rotaryFloat="
        + batchedAttentionKernel.usesFloatRotaryRecurrence();
  }

  public long portablePrefixBytes(int tokenCount) {
    if (tokenCount <= 0 || tokenCount > cache.maxSeqLen())
      throw new IllegalArgumentException("invalid prefix length");
    return Math.addExact(
        20L,
        Math.multiplyExact(
            4L * config.numLayers() * tokenCount,
            Math.addExact((long) config.keyDim(), config.valueDim())));
  }

  public SessionPrefix readPrefix(java.io.DataInput input, int tokenCount, long maxBytes)
      throws java.io.IOException {
    return new SessionPrefix(
        this,
        KvCache.readPrefix(
            input,
            config.numLayers(),
            cache.maxSeqLen(),
            config.keyDim(),
            config.valueDim(),
            tokenCount,
            maxBytes));
  }

  /** Returns whether two sessions reference the same immutable KV-cache prefix storage. */
  public boolean sharesPrefixStorage(Session first, Session second) {
    requireSession(first);
    requireSession(second);
    return first.cache.sharesPrefixStorageWith(second.cache);
  }

  /** Returns whether activated-adapter branches are available on this loaded forward pass. */
  public boolean supportsActivatedBranch() {
    return activatedAdapter != null;
  }

  /** Arms an independently base-prefilled session at the exact adapter invocation boundary. */
  public void activateAdapter(Session session) {
    requireSession(session);
    if (activatedAdapter == null) {
      throw new IllegalStateException("forward pass has no activated LoRA adapter");
    }
    if (session.adapterActive) {
      throw new IllegalStateException("session adapter is already activated");
    }
    session.adapterActive = true;
    session.adapterActivationPosition = session.nextPosition;
    session.adapterInvocationIndex = 0;
  }

  /** Returns the exact activated-adapter provenance and invocation contract, when configured. */
  public Optional<ActivatedAdapterMetadata> activatedAdapterMetadata() {
    if (activatedAdapter == null) {
      return Optional.empty();
    }
    return Optional.of(
        new ActivatedAdapterMetadata(
            activatedAdapter.baseModel(),
            activatedAdapter.baseRevision(),
            activatedAdapter.baseArtifactSha256(),
            activatedAdapter.tokenizerFileSha256(),
            activatedAdapter.adapterSha256(),
            activatedAdapter.rank(),
            activatedAdapter.alpha(),
            activatedAdapter.invocationText(),
            java.util.Arrays.stream(activatedAdapter.invocationTokens()).boxed().toList(),
            activatedAdapter.provenance()));
  }

  /** Returns the largest independent-session batch supported by this execution plan. */
  public int maxSessionBatchSize() {
    return batchedPrefill ? prefillBatchCapacity : 1;
  }

  /** Runs one independent session step and returns stable logits. */
  public float[] forward(Session session, int token, int position) {
    return forwardTransient(session, token, position).clone();
  }

  /** Runs one independent session step using reusable logits storage. */
  public float[] forwardTransient(Session session, int token, int position) {
    requireSession(session);
    return forwardSessionInternal(session, token, position, Head.LOGITS);
  }

  /** Runs one independent session step and returns a stable final normalized hidden state. */
  public float[] hiddenState(Session session, int token, int position) {
    return hiddenStateTransient(session, token, position).clone();
  }

  /** Runs one independent session step using reusable hidden-state storage. */
  public float[] hiddenStateTransient(Session session, int token, int position) {
    requireSession(session);
    return forwardSessionInternal(session, token, position, Head.HIDDEN);
  }

  /** Prefills one independent session without changing the default sequence. */
  public float[] prefill(Session session, int[] tokens, int startPosition) {
    requireSession(session);
    Objects.requireNonNull(tokens, "tokens");
    if (tokens.length == 0) {
      throw new IllegalArgumentException("tokens must not be empty");
    }
    if (startPosition != session.nextPosition) {
      throw new IllegalArgumentException(
          "position must be sequential: expected "
              + session.nextPosition
              + ", got "
              + startPosition);
    }
    if (tokens.length > session.cache.maxSeqLen() - startPosition) {
      throw new IllegalArgumentException(
          "prompt exceeds context length: " + (startPosition + (long) tokens.length));
    }

    if (batchedPrefill && tokens.length > 1) {
      return prefillSessionBatched(session, tokens);
    }

    int finalIndex = tokens.length - 1;
    for (int index = 0; index < finalIndex; index++) {
      forwardSessionInternal(
          session, tokens[index], Math.addExact(startPosition, index), Head.NONE);
    }
    return forwardSessionInternal(
        session, tokens[finalIndex], Math.addExact(startPosition, finalIndex), Head.LOGITS);
  }

  /**
   * Prefills one session through the ragged session-batch path so consecutive prompt positions
   * share physical projection batches. Each row's key/value state is stored before any row of the
   * same chunk attends, so the causal boundary and the activated-adapter rows are exactly those of
   * the token-by-token path; only the matrix products are batched.
   */
  private float[] prefillSessionBatched(Session session, int[] tokens) {
    singleSessionBatch[0] = session;
    singleSessionTokens[0] = tokens;
    try {
      prefillBatchTransient(singleSessionBatch, singleSessionTokens);
    } finally {
      singleSessionBatch[0] = null;
      singleSessionTokens[0] = null;
    }
    int vocabSize = config.vocabSize();
    System.arraycopy(sessionBatchLogits, 0, logits, 0, vocabSize);
    return logits;
  }

  /** Prefills one independent session and returns its final normalized hidden state. */
  public float[] prefillHiddenState(Session session, int[] tokens, int startPosition) {
    requireSession(session);
    Objects.requireNonNull(tokens, "tokens");
    if (tokens.length == 0) {
      throw new IllegalArgumentException("tokens must not be empty");
    }
    if (startPosition != session.nextPosition) {
      throw new IllegalArgumentException(
          "position must be sequential: expected "
              + session.nextPosition
              + ", got "
              + startPosition);
    }
    if (tokens.length > session.cache.maxSeqLen() - startPosition) {
      throw new IllegalArgumentException(
          "prompt exceeds context length: " + (startPosition + (long) tokens.length));
    }

    int finalIndex = tokens.length - 1;
    if (batchedPrefill && finalIndex > 1) {
      batchedHiddenStatePrefills++;
      prefillSessionBatched(session, Arrays.copyOf(tokens, finalIndex));
    } else {
      for (int index = 0; index < finalIndex; index++) {
        forwardSessionInternal(
            session, tokens[index], Math.addExact(startPosition, index), Head.NONE);
      }
    }
    return forwardSessionInternal(
            session, tokens[finalIndex], Math.addExact(startPosition, finalIndex), Head.HIDDEN)
        .clone();
  }

  /**
   * Prefills different-length prompts for independent sessions and returns stable final logits for
   * each session.
   */
  public LogitBatch prefillBatch(Session[] sessions, int[][] tokenBatches) {
    return prefillBatchTransient(sessions, tokenBatches).snapshot();
  }

  /**
   * Prefills different-length prompts for independent sessions. Returned storage may be reused by
   * the next logits-producing call.
   */
  public LogitBatch prefillBatchTransient(Session[] sessions, int[][] tokenBatches) {
    validateSessionPrefillBatch(sessions, tokenBatches);
    int sessionCount = sessions.length;
    int vocabSize = config.vocabSize();
    if (sessionCount == 1 && (!batchedPrefill || tokenBatches[0].length == 1)) {
      ensureSessionBatchLogits(vocabSize);
      float[] row = prefill(sessions[0], tokenBatches[0], sessions[0].nextPosition);
      System.arraycopy(row, 0, sessionBatchLogits, 0, vocabSize);
      return new LogitBatch(1, vocabSize, sessionBatchLogits);
    }

    int dim = config.embeddingDim();
    float[] finalStates = runSessionPrefillRows(sessions, tokenBatches, dim);
    System.arraycopy(finalStates, 0, batchX, 0, finalStates.length);
    projectIndependentSessionLogits(sessionCount, dim, vocabSize);
    return new LogitBatch(sessionCount, vocabSize, sessionBatchLogits);
  }

  /**
   * Runs the ragged prefill for independent sessions and returns each session's final pre-norm
   * state, one row of {@code dim} per session.
   *
   * <p>Shared by the logits and hidden-state entry points so the two cannot drift apart: a batching
   * bug that appeared in only one of them would be invisible to the other's tests.
   */
  private float[] runSessionPrefillRows(Session[] sessions, int[][] tokenBatches, int dim) {
    int sessionCount = sessions.length;
    float[] finalStates = new float[Math.multiplyExact(sessionCount, dim)];
    int[] consumed = new int[sessionCount];
    int[] chunkCounts = new int[sessionCount];
    int remaining = 0;
    for (int[] tokens : tokenBatches) {
      remaining = Math.addExact(remaining, tokens.length);
    }

    try {
      // Validation already established that every complete prompt fits its session context.
      // Reserve once instead of repeatedly copying all layers as individual rows arrive.
      for (int index = 0; index < sessionCount; index++) {
        sessions[index].cache.reserveSequenceCapacity(
            Math.addExact(sessions[index].nextPosition, tokenBatches[index].length));
      }
      while (remaining > 0) {
        Arrays.fill(chunkCounts, 0);
        int batchSize = 0;
        boolean admitted = true;
        while (batchSize < prefillBatchCapacity && admitted) {
          admitted = false;
          for (int sessionIndex = 0;
              sessionIndex < sessionCount && batchSize < prefillBatchCapacity;
              sessionIndex++) {
            int promptIndex = consumed[sessionIndex];
            if (promptIndex >= tokenBatches[sessionIndex].length) {
              continue;
            }
            batchSessions[batchSize] = sessions[sessionIndex];
            batchTokens[batchSize] = tokenBatches[sessionIndex][promptIndex];
            batchSessionIndexes[batchSize] = sessionIndex;
            batchPromptIndexes[batchSize] = promptIndex;
            batchPositions[batchSize] =
                sessions[sessionIndex].nextPosition + chunkCounts[sessionIndex];
            consumed[sessionIndex]++;
            chunkCounts[sessionIndex]++;
            batchSize++;
            remaining--;
            admitted = true;
          }
        }

        advanceIndependentSessionRows(batchSessions, batchTokens, batchSize);
        for (int row = 0; row < batchSize; row++) {
          int sessionIndex = batchSessionIndexes[row];
          if (batchPromptIndexes[row] + 1 == tokenBatches[sessionIndex].length) {
            System.arraycopy(batchX, row * dim, finalStates, sessionIndex * dim, dim);
          }
        }
        for (int sessionIndex = 0; sessionIndex < sessionCount; sessionIndex++) {
          sessions[sessionIndex].nextPosition += chunkCounts[sessionIndex];
          advanceActivatedInvocation(sessions[sessionIndex], chunkCounts[sessionIndex]);
        }
      }

    } finally {
      // The caller owns these sessions. Scratch storage must not keep their KV caches alive
      // after a request, including stale tail slots and exceptional exits.
      Arrays.fill(batchSessions, null);
    }

    return finalStates;
  }

  /**
   * Prefills different-length prompts for independent sessions and returns each session's final
   * normalized hidden state, one row per session.
   *
   * <p>This exists because a decision head reads the hidden state and never the vocabulary. Going
   * through {@link #prefillBatchTransient} would compute a full vocabulary projection per session
   * and discard it, which on a narrow model costs about as much as a transformer layer.
   *
   * <p>The rows are freshly allocated, because a caller holding several sessions' states at once is
   * the entire point and shared scratch would alias them together.
   */
  public float[][] prefillBatchHiddenStates(Session[] sessions, int[][] tokenBatches) {
    validateSessionPrefillBatch(sessions, tokenBatches);
    int sessionCount = sessions.length;
    int dim = config.embeddingDim();

    if (sessionCount == 1 && (!batchedPrefill || tokenBatches[0].length == 1)) {
      // One session cannot be batched against anything, so take the path that is already tuned.
      return new float[][] {
        prefillHiddenState(sessions[0], tokenBatches[0], sessions[0].nextPosition)
      };
    }

    float[] finalStates = runSessionPrefillRows(sessions, tokenBatches, dim);
    System.arraycopy(finalStates, 0, batchX, 0, finalStates.length);
    normalizeIndependentSessionBatch(
        batchXNorm, batchX, sessionCount, dim, weights.outputNormWeight());

    float[][] states = new float[sessionCount][dim];
    for (int session = 0; session < sessionCount; session++) {
      System.arraycopy(batchXNorm, session * dim, states[session], 0, dim);
    }
    return states;
  }

  /** Runs one decode token for each independent session and returns stable logits. */
  public LogitBatch forwardBatch(Session[] sessions, int[] tokens) {
    return forwardBatchTransient(sessions, tokens).snapshot();
  }

  /**
   * Runs one decode token for each independent session. Returned storage may be reused by the next
   * logits-producing call.
   */
  public LogitBatch forwardBatchTransient(Session[] sessions, int[] tokens) {
    validateSessionBatch(sessions, tokens);
    if (sessions.length == 1) {
      ensureSessionBatchLogits(config.vocabSize());
      float[] row =
          forwardSessionInternal(sessions[0], tokens[0], sessions[0].nextPosition, Head.LOGITS);
      System.arraycopy(row, 0, sessionBatchLogits, 0, config.vocabSize());
      return new LogitBatch(1, config.vocabSize(), sessionBatchLogits);
    }
    return forwardIndependentSessionBatch(sessions, tokens);
  }

  /** Discards session state at and after {@code checkpoint}. */
  public void rewind(Session session, int checkpoint) {
    requireSession(session);
    int earliestCheckpoint = session.adapterActive ? session.adapterActivationPosition : 0;
    if (checkpoint < earliestCheckpoint || checkpoint > session.nextPosition) {
      String lowerBound =
          session.adapterActive ? "activation boundary " + session.adapterActivationPosition : "0";
      throw new IllegalArgumentException(
          "checkpoint must be between "
              + lowerBound
              + " and "
              + session.nextPosition
              + ": "
              + checkpoint);
    }
    session.cache.discardFrom(checkpoint);
    session.nextPosition = checkpoint;
    if (session.adapterActive) {
      session.adapterInvocationIndex =
          Math.min(
              activatedAdapter.invocationTokens().length,
              checkpoint - session.adapterActivationPosition);
    }
  }

  /** Clears one independent session without changing any other sequence. */
  public void reset(Session session) {
    requireSession(session);
    if (session.adapterActive) {
      session.cache.discardFrom(session.adapterActivationPosition);
      session.nextPosition = session.adapterActivationPosition;
    } else {
      session.cache.clear();
      session.nextPosition = session.cache.sharedPrefixLength();
    }
    session.adapterInvocationIndex = 0;
  }

  private float[] prefillBatched(int[] tokens, int startPosition) {
    if (startPosition != nextPosition) {
      throw new IllegalArgumentException(
          "position must be sequential: expected " + nextPosition + ", got " + startPosition);
    }
    if (tokens.length > cache.maxSeqLen() - startPosition) {
      throw new IllegalArgumentException(
          "prompt exceeds context length: " + (startPosition + (long) tokens.length));
    }

    int tokenOffset = 0;
    while (tokenOffset < tokens.length) {
      int batchSize = Math.min(prefillBatchCapacity, tokens.length - tokenOffset);
      boolean finalBatch = tokenOffset + batchSize == tokens.length;
      if (batchSize == 1) {
        return forwardInternal(tokens[tokenOffset], startPosition + tokenOffset, Head.LOGITS);
      }
      prefillBatch(
          tokens, tokenOffset, batchSize, startPosition + tokenOffset, finalBatch, null, 0);
      nextPosition += batchSize;
      tokenOffset += batchSize;
    }
    return logits;
  }

  private void prefillBatch(
      int[] tokens,
      int tokenOffset,
      int batchSize,
      int startPosition,
      boolean computeFinalLogits,
      float[] batchLogits,
      int batchLogitsOffset) {
    int dim = config.embeddingDim();
    for (int batch = 0; batch < batchSize; batch++) {
      weights.embedToken(tokens[tokenOffset + batch], x);
      prepareTokenEmbedding(x, dim);
      System.arraycopy(x, 0, batchX, batch * dim, dim);
    }
    advancePrefillBatch(
        batchSize, startPosition, computeFinalLogits, batchLogits, batchLogitsOffset);
  }

  private void advancePrefillBatch(
      int batchSize,
      int startPosition,
      boolean computeFinalLogits,
      float[] batchLogits,
      int batchLogitsOffset) {
    prepareRopeBatch(startPosition, batchSize);
    for (int layer = 0; layer < config.numLayers(); layer++) {
      if (advancePrefillLayer(
          layer, batchSize, startPosition, computeFinalLogits, batchLogits != null)) {
        break;
      }
    }
    projectPrefillOutput(batchSize, computeFinalLogits, batchLogits, batchLogitsOffset);
  }

  /** Returns true when a final-layer shortcut has completed the batch. */
  private boolean advancePrefillLayer(
      int layer, int batchSize, int startPosition, boolean computeFinalLogits, boolean allLogits) {
    int dim = config.embeddingDim();
    LlamaWeights.LayerWeights lw = weights.layer(layer);
    for (int batch = 0; batch < batchSize; batch++) {
      int xOffset = batch * dim;
      rmsNorm(batchXNorm, xOffset, batchX, xOffset, lw.attentionNorm(), dim, config.rmsNormEps());
    }
    boolean canPrune = canDiscardFinalLayer(layer, allLogits);
    boolean canPruneQuery =
        !computeFinalLogits
            || (batchedMatrixKernel.preservesPrunedBatchRow(lw.wqType(), batchSize, batchSize - 1)
                && batchedMatrixKernel.preservesPrunedBatchRow(
                    lw.woType(), batchSize, batchSize - 1));
    if (finalLayerKvOnlyPrefill && canPrune && canPruneQuery) {
      finishFinalLayerKvOnlyBatch(lw, layer, batchSize, startPosition, computeFinalLogits);
      return true;
    }
    projectPrefillQkv(lw, batchSize);
    boolean pruneFinalLayer = finalLayerPrefillPruning && canPrune;
    boolean useStagedQuantizedLayer =
        !pruneFinalLayer
            && stagedQuantizedLayer
            && stagedQuantizedPlan != null
            && stagedQuantizedPlan.supportsLayer(lw);
    if (useStagedQuantizedLayer) {
      cache.reserveSequenceCapacity(startPosition + batchSize);
      stagedQuantizedPlan.executeLayer(lw, layer, startPosition, batchSize);
    } else {
      executePrefillAttention(lw, layer, batchSize, startPosition);
      if (pruneFinalLayer) {
        if (computeFinalLogits) {
          finishFinalLayerFfnRow(lw, (batchSize - 1) * dim, dim, config.hiddenDim());
        }
        return true;
      }
      executePrefillFfn(lw, layer, batchSize);
    }
    normalizeProjectionBatch(batchFfnProjected, batchSize, dim, lw.ffnPostNorm());
    addScaledActiveInPlace(batchX, batchFfnProjected, batchSize * dim, config.residualScale());
    notifyPrefillLayer(layer, startPosition, batchSize);
    return false;
  }

  private void notifyPrefillLayer(int layer, int startPosition, int batchSize) {
    int dim = config.embeddingDim();
    if (layerObserver != null) {
      for (int batch = 0; batch < batchSize; batch++) {
        layerObserver.onLayerComplete(layer, startPosition + batch, batchX, batch * dim, dim);
      }
    }
  }

  private boolean canDiscardFinalLayer(int layer, boolean outputNeeded) {
    return !outputNeeded && layerObserver == null && layer == config.numLayers() - 1;
  }

  private void projectPrefillQkv(LlamaWeights.LayerWeights lw, int batchSize) {
    int dim = config.embeddingDim();
    int queryDim = config.queryDim();
    int keyDim = config.keyDim();
    int valueDim = config.valueDim();
    if (groupedBatchedPrefill) {
      tripleBatchedMatmulDispatch(
          batchQ,
          lw.wq(),
          lw.wqType(),
          queryDim,
          batchK,
          lw.wk(),
          lw.wkType(),
          keyDim,
          batchV,
          lw.wv(),
          lw.wvType(),
          valueDim,
          batchXNorm,
          batchSize,
          dim);
    } else {
      batchedMatmulDispatch(batchQ, batchXNorm, batchSize, lw.wq(), lw.wqType(), queryDim, dim);
      batchedMatmulDispatch(batchK, batchXNorm, batchSize, lw.wk(), lw.wkType(), keyDim, dim);
      batchedMatmulDispatch(batchV, batchXNorm, batchSize, lw.wv(), lw.wvType(), valueDim, dim);
    }
  }

  private void executePrefillAttention(
      LlamaWeights.LayerWeights lw, int layer, int batchSize, int startPosition) {
    int dim = config.embeddingDim();
    int attentionOutputDim = config.attentionOutputDim();
    prepareBatchedAttention(lw, layer, startPosition, 0, batchSize);
    computeBatchedAttentionRows(lw, layer, startPosition, batchSize);
    gateAttentionOutputBatch(lw, batchSize);
    batchedMatmulDispatch(
        batchAttnProjected, batchAttnOut, batchSize, lw.wo(), lw.woType(), dim, attentionOutputDim);
    normalizeProjectionBatch(batchAttnProjected, batchSize, dim, lw.attentionPostNorm());
    addScaledActiveInPlace(batchX, batchAttnProjected, batchSize * dim, config.residualScale());
  }

  private void executePrefillFfn(LlamaWeights.LayerWeights lw, int layer, int batchSize) {
    int dim = config.embeddingDim();
    for (int batch = 0; batch < batchSize; batch++) {
      int xOffset = batch * dim;
      rmsNorm(batchXNorm, xOffset, batchX, xOffset, lw.ffnNorm(), dim, config.rmsNormEps());
    }
    if (lw.moe() != null) {
      for (int batch = 0; batch < batchSize; batch++) {
        routedFfn(batchFfnProjected, batch * dim, batchXNorm, batch * dim, lw.moe(), layer);
      }
    } else if (stagedQuantizedFfn
        && stagedQuantizedPlan != null
        && stagedQuantizedPlan.supportsFfn(lw)) {
      stagedQuantizedPlan.executeFfn(lw, batchSize);
    } else {
      executeDensePrefillFfn(lw, batchSize);
    }
  }

  private void executeDensePrefillFfn(LlamaWeights.LayerWeights lw, int batchSize) {
    int dim = config.embeddingDim();
    int hiddenDim = config.hiddenDim();
    if (groupedBatchedPrefill) {
      dualBatchedMatmulDispatch(
          batchFfnGate,
          lw.ffnGate(),
          lw.ffnGateType(),
          hiddenDim,
          batchFfnUp,
          lw.ffnUp(),
          lw.ffnUpType(),
          hiddenDim,
          batchXNorm,
          batchSize,
          dim);
    } else {
      batchedMatmulDispatch(
          batchFfnGate, batchXNorm, batchSize, lw.ffnGate(), lw.ffnGateType(), hiddenDim, dim);
      batchedMatmulDispatch(
          batchFfnUp, batchXNorm, batchSize, lw.ffnUp(), lw.ffnUpType(), hiddenDim, dim);
    }
    // Activation is elementwise: one dispatch over the batch preserves each lane's
    // arithmetic and avoids a worker-pool round trip for every image patch.
    activateFfn(
        batchFfnOut,
        0,
        batchFfnGate,
        0,
        batchFfnUp,
        0,
        Math.multiplyExact(batchSize, hiddenDim),
        batchFfnOutView,
        batchFfnGateView,
        batchFfnUpView);
    batchedMatmulDispatch(
        batchFfnProjected, batchFfnOut, batchSize, lw.ffnDown(), lw.ffnDownType(), dim, hiddenDim);
  }

  private void projectPrefillOutput(
      int batchSize, boolean computeFinalLogits, float[] batchLogits, int batchLogitsOffset) {
    int dim = config.embeddingDim();
    if (batchLogits != null) {
      int vocabSize = config.vocabSize();
      for (int batch = 0; batch < batchSize; batch++) {
        int stateOffset = batch * dim;
        projectPrefillLogits(stateOffset);
        System.arraycopy(logits, 0, batchLogits, batchLogitsOffset + batch * vocabSize, vocabSize);
      }
    } else if (computeFinalLogits) {
      int finalOffset = (batchSize - 1) * dim;
      projectPrefillLogits(finalOffset);
    }
  }

  private void projectPrefillLogits(int stateOffset) {
    int dim = config.embeddingDim();
    int vocabSize = config.vocabSize();
    rmsNorm(xNorm, 0, batchX, stateOffset, weights.outputNormWeight(), dim, config.rmsNormEps());
    matmulDispatch(logits, xNorm, weights.outputSegment(), weights.outputType(), vocabSize, dim);
    scaleLogits(logits, 0, vocabSize);
    softcapLogits(logits);
  }

  private LogitBatch forwardIndependentSessionBatch(Session[] sessions, int[] tokens) {
    int batchSize = sessions.length;
    int dim = config.embeddingDim();
    int vocabSize = config.vocabSize();

    advanceIndependentSessionBatch(sessions, tokens, batchSize);
    projectIndependentSessionLogits(batchSize, dim, vocabSize);
    return new LogitBatch(batchSize, vocabSize, sessionBatchLogits);
  }

  private void advanceIndependentSessionBatch(Session[] sessions, int[] tokens, int batchSize) {
    int dim = config.embeddingDim();
    prepareIndependentSessionInputs(sessions, tokens, batchSize, dim);
    advanceIndependentSessionLayers(sessions, batchSize);
    for (int index = 0; index < batchSize; index++) {
      sessions[index].nextPosition++;
      advanceActivatedInvocation(sessions[index], 1);
    }
  }

  private void advanceIndependentSessionRows(Session[] sessions, int[] tokens, int batchSize) {
    int dim = config.embeddingDim();
    prepareIndependentSessionInputs(tokens, batchSize, dim);
    advanceIndependentSessionLayers(sessions, batchSize);
  }

  private void advanceIndependentSessionLayers(Session[] sessions, int batchSize) {
    for (int layer = 0; layer < config.numLayers(); layer++) {
      executeIndependentSessionLayer(sessions, batchSize, layer);
    }
  }

  private void prepareIndependentSessionInputs(
      Session[] sessions, int[] tokens, int batchSize, int dim) {
    for (int batch = 0; batch < batchSize; batch++) {
      batchPositions[batch] = sessions[batch].nextPosition;
    }
    prepareIndependentSessionInputs(tokens, batchSize, dim);
  }

  private void prepareIndependentSessionInputs(int[] tokens, int batchSize, int dim) {
    prepareRopePositions(batchPositions, batchSize);

    for (int batch = 0; batch < batchSize; batch++) {
      weights.embedToken(tokens[batch], x);
      prepareTokenEmbedding(x, dim);
      System.arraycopy(x, 0, batchX, batch * dim, dim);
    }
  }

  private void executeIndependentSessionLayer(Session[] sessions, int batchSize, int layer) {
    int dim = config.embeddingDim();
    int attentionOutputDim = config.attentionOutputDim();
    LlamaWeights.LayerWeights lw = weights.layer(layer);

    normalizeIndependentSessionBatch(batchXNorm, batchX, batchSize, dim, lw.attentionNorm());
    projectIndependentSessionQkv(sessions, lw, batchSize, layer, dim);
    attendIndependentSessions(sessions, batchSize, layer, lw);
    gateAttentionOutputBatch(lw, batchSize);

    batchedMatmulDispatch(
        batchAttnProjected, batchAttnOut, batchSize, lw.wo(), lw.woType(), dim, attentionOutputDim);
    addActivatedAdapters(
        sessions,
        batchSize,
        layer,
        Projection.ATTENTION_OUTPUT,
        batchAttnProjected,
        dim,
        batchAttnOut,
        attentionOutputDim);
    normalizeProjectionBatch(batchAttnProjected, batchSize, dim, lw.attentionPostNorm());
    addScaledActiveInPlace(batchX, batchAttnProjected, batchSize * dim, config.residualScale());

    executeIndependentSessionFfn(sessions, lw, batchSize, layer, dim);
    observeIndependentSessionLayer(sessions, batchSize, layer, dim);
  }

  private void normalizeIndependentSessionBatch(
      float[] target, float[] source, int batchSize, int dim, float[] norm) {
    for (int batch = 0; batch < batchSize; batch++) {
      int stateOffset = batch * dim;
      rmsNorm(target, stateOffset, source, stateOffset, norm, dim, config.rmsNormEps());
    }
  }

  private void projectIndependentSessionQkv(
      Session[] sessions, LlamaWeights.LayerWeights lw, int batchSize, int layer, int dim) {
    int queryDim = config.queryDim();
    int keyDim = config.keyDim();
    int valueDim = config.valueDim();
    if (groupedBatchedPrefill) {
      tripleBatchedMatmulDispatch(
          batchQ,
          lw.wq(),
          lw.wqType(),
          queryDim,
          batchK,
          lw.wk(),
          lw.wkType(),
          keyDim,
          batchV,
          lw.wv(),
          lw.wvType(),
          valueDim,
          batchXNorm,
          batchSize,
          dim);
    } else {
      batchedMatmulDispatch(batchQ, batchXNorm, batchSize, lw.wq(), lw.wqType(), queryDim, dim);
      batchedMatmulDispatch(batchK, batchXNorm, batchSize, lw.wk(), lw.wkType(), keyDim, dim);
      batchedMatmulDispatch(batchV, batchXNorm, batchSize, lw.wv(), lw.wvType(), valueDim, dim);
    }
    addActivatedAdapters(
        sessions, batchSize, layer, Projection.QUERY, batchQ, queryDim, batchXNorm, dim);
    addActivatedAdapters(
        sessions, batchSize, layer, Projection.KEY, batchK, keyDim, batchXNorm, dim);
    addActivatedAdapters(
        sessions, batchSize, layer, Projection.VALUE, batchV, valueDim, batchXNorm, dim);
  }

  private void attendIndependentSessions(
      Session[] sessions, int batchSize, int layer, LlamaWeights.LayerWeights lw) {
    int queryDim = config.queryDim();
    int keyDim = config.keyDim();
    int valueDim = config.valueDim();
    boolean usesRope = config.usesRope(layer);
    for (int batch = 0; batch < batchSize; batch++) {
      int queryOffset = batch * queryDim;
      int keyOffset = batch * keyDim;
      int valueOffset = batch * valueDim;
      addOptionalBias(batchQ, queryOffset, lw.qBias());
      addOptionalBias(batchK, keyOffset, lw.kBias());
      addOptionalBias(batchV, valueOffset, lw.vBias());
      for (int head = 0; head < config.numHeads(); head++) {
        int offset = queryOffset + head * config.keyLength();
        normalizeHead(batchQ, offset, lw.qNorm(), config.keyLength());
        if (usesRope) {
          applyRopeBatch(batchQ, offset, batch, layer);
        }
      }
      // Independent sessions sit at different positions, so the scale is per row, not per batch.
      scaleQueryTemperature(batchQ, queryOffset, batchPositions[batch]);
      for (int head = 0; head < config.numKvHeads(); head++) {
        int offset = keyOffset + head * config.keyLength();
        normalizeHead(batchK, offset, lw.kNorm(), config.keyLength());
        if (usesRope) {
          applyRopeBatch(batchK, offset, batch, layer);
        }
      }

      Session session = sessions[batch];
      int position = batchPositions[batch];
      session.cache.store(layer, position, batchK, keyOffset, batchV, valueOffset);
    }
    attendSessionRows(sessions, batchPositions, layer, batchSize);
  }

  private void executeIndependentSessionFfn(
      Session[] sessions, LlamaWeights.LayerWeights lw, int batchSize, int layer, int dim) {
    int hiddenDim = config.hiddenDim();
    normalizeIndependentSessionBatch(batchXNorm, batchX, batchSize, dim, lw.ffnNorm());
    if (lw.moe() != null) {
      for (int batch = 0; batch < batchSize; batch++) {
        refuseFfnAdapter(layer, sessions[batch].adapterActive);
        routedFfn(batchFfnProjected, batch * dim, batchXNorm, batch * dim, lw.moe(), layer);
      }
    } else if (batchSize > 1
        && !hasActivatedAdapter(sessions, batchSize)
        && stagedQuantizedFfn
        && stagedQuantizedPlan != null
        && stagedQuantizedPlan.supportsFfn(lw)) {
      stagedQuantizedPlan.executeFfn(lw, batchSize);
    } else {
      projectIndependentSessionGateUp(sessions, lw, batchSize, layer, dim, hiddenDim);
      batchedMatmulDispatch(
          batchFfnProjected,
          batchFfnOut,
          batchSize,
          lw.ffnDown(),
          lw.ffnDownType(),
          dim,
          hiddenDim);
      addActivatedAdapters(
          sessions,
          batchSize,
          layer,
          Projection.FFN_DOWN,
          batchFfnProjected,
          dim,
          batchFfnOut,
          hiddenDim);
    }
    normalizeProjectionBatch(batchFfnProjected, batchSize, dim, lw.ffnPostNorm());
    addScaledActiveInPlace(batchX, batchFfnProjected, batchSize * dim, config.residualScale());
  }

  private void projectIndependentSessionGateUp(
      Session[] sessions,
      LlamaWeights.LayerWeights lw,
      int batchSize,
      int layer,
      int dim,
      int hiddenDim) {
    if (groupedBatchedPrefill) {
      dualBatchedMatmulDispatch(
          batchFfnGate,
          lw.ffnGate(),
          lw.ffnGateType(),
          hiddenDim,
          batchFfnUp,
          lw.ffnUp(),
          lw.ffnUpType(),
          hiddenDim,
          batchXNorm,
          batchSize,
          dim);
    } else {
      batchedMatmulDispatch(
          batchFfnGate, batchXNorm, batchSize, lw.ffnGate(), lw.ffnGateType(), hiddenDim, dim);
      batchedMatmulDispatch(
          batchFfnUp, batchXNorm, batchSize, lw.ffnUp(), lw.ffnUpType(), hiddenDim, dim);
    }
    addActivatedAdapters(
        sessions, batchSize, layer, Projection.FFN_GATE, batchFfnGate, hiddenDim, batchXNorm, dim);
    addActivatedAdapters(
        sessions, batchSize, layer, Projection.FFN_UP, batchFfnUp, hiddenDim, batchXNorm, dim);
    // Activation is elementwise: one dispatch over the batch preserves each lane's
    // arithmetic and avoids a worker-pool round trip for every image patch.
    activateFfn(
        batchFfnOut,
        0,
        batchFfnGate,
        0,
        batchFfnUp,
        0,
        Math.multiplyExact(batchSize, hiddenDim),
        batchFfnOutView,
        batchFfnGateView,
        batchFfnUpView);
  }

  private void observeIndependentSessionLayer(
      Session[] sessions, int batchSize, int layer, int dim) {
    if (layerObserver == null) {
      return;
    }
    for (int batch = 0; batch < batchSize; batch++) {
      layerObserver.onLayerComplete(layer, batchPositions[batch], batchX, batch * dim, dim);
    }
  }

  private void projectIndependentSessionLogits(int batchSize, int dim, int vocabSize) {
    ensureSessionBatchLogits(Math.multiplyExact(batchSize, vocabSize));
    if (usesBatchedSessionOutputProjection(batchSize)) {
      normalizeIndependentSessionBatch(
          batchXNorm, batchX, batchSize, dim, weights.outputNormWeight());
      batchedMatmulDispatch(
          sessionBatchLogits,
          batchXNorm,
          batchSize,
          weights.outputSegment(),
          weights.outputType(),
          vocabSize,
          dim);
      for (int batch = 0; batch < batchSize; batch++) {
        scaleLogits(sessionBatchLogits, batch * vocabSize, vocabSize);
        softcapLogits(sessionBatchLogits, batch * vocabSize, vocabSize);
      }
      return;
    }
    for (int batch = 0; batch < batchSize; batch++) {
      int stateOffset = batch * dim;
      rmsNorm(xNorm, 0, batchX, stateOffset, weights.outputNormWeight(), dim, config.rmsNormEps());
      matmulDispatch(logits, xNorm, weights.outputSegment(), weights.outputType(), vocabSize, dim);
      scaleLogits(logits, 0, vocabSize);
      softcapLogits(logits);
      System.arraycopy(logits, 0, sessionBatchLogits, batch * vocabSize, vocabSize);
    }
  }

  private void validateSessionBatch(Session[] sessions, int[] tokens) {
    Objects.requireNonNull(sessions, "sessions");
    Objects.requireNonNull(tokens, "tokens");
    if (sessions.length == 0) {
      throw new IllegalArgumentException("sessions must not be empty");
    }
    if (tokens.length != sessions.length) {
      throw new IllegalArgumentException(
          "tokens.length must equal sessions.length: " + tokens.length + " != " + sessions.length);
    }
    int maxBatchSize = maxSessionBatchSize();
    if (sessions.length > maxBatchSize) {
      throw new IllegalArgumentException(
          "session batch exceeds capacity " + maxBatchSize + ": " + sessions.length);
    }
    for (int index = 0; index < sessions.length; index++) {
      Session session = requireSession(sessions[index]);
      validateActivatedInvocation(session, tokens[index]);
      if (session.nextPosition >= session.cache.maxSeqLen()) {
        throw new IllegalArgumentException(
            "session " + index + " has reached context length " + session.cache.maxSeqLen());
      }
      for (int prior = 0; prior < index; prior++) {
        if (sessions[prior] == session) {
          throw new IllegalArgumentException("sessions must be distinct");
        }
      }
    }
  }

  private void validateSessionPrefillBatch(Session[] sessions, int[][] tokenBatches) {
    Objects.requireNonNull(sessions, "sessions");
    Objects.requireNonNull(tokenBatches, "tokenBatches");
    if (sessions.length == 0) {
      throw new IllegalArgumentException("sessions must not be empty");
    }
    if (tokenBatches.length != sessions.length) {
      throw new IllegalArgumentException(
          "tokenBatches.length must equal sessions.length: "
              + tokenBatches.length
              + " != "
              + sessions.length);
    }
    int maxBatchSize = maxSessionBatchSize();
    if (sessions.length > maxBatchSize) {
      throw new IllegalArgumentException(
          "session batch exceeds capacity " + maxBatchSize + ": " + sessions.length);
    }
    for (int index = 0; index < sessions.length; index++) {
      Session session = requireSession(sessions[index]);
      int[] tokens = Objects.requireNonNull(tokenBatches[index], "tokenBatches[" + index + "]");
      if (tokens.length == 0) {
        throw new IllegalArgumentException("tokenBatches[" + index + "] must not be empty");
      }
      if (tokens.length > session.cache.maxSeqLen() - session.nextPosition) {
        throw new IllegalArgumentException(
            "prompt for session "
                + index
                + " exceeds context length: "
                + (session.nextPosition + (long) tokens.length));
      }
      validateActivatedInvocation(session, tokens);
      for (int prior = 0; prior < index; prior++) {
        if (sessions[prior] == session) {
          throw new IllegalArgumentException("sessions must be distinct");
        }
      }
    }
  }

  private Session requireSession(Session session) {
    Objects.requireNonNull(session, "session");
    if (session.owner != this) {
      throw new IllegalArgumentException("session belongs to a different forward pass");
    }
    return session;
  }

  private void ensureSessionBatchLogits(int requiredLength) {
    if (sessionBatchLogits.length < requiredLength) {
      sessionBatchLogits = new float[requiredLength];
    }
  }

  /**
   * What a forward step should produce.
   *
   * <p>This was a {@code boolean computeLogits}, which conflated two independent decisions: whether
   * to project to the vocabulary, and whether the final layer's activation is needed at all. Prompt
   * prefill discards that activation, which is why it can skip most of the last layer; embedding
   * needs precisely that activation while skipping the projection. Three states, not two.
   */
  private enum Head {
    /** Project to the vocabulary and return logits. */
    LOGITS,
    /** Discard the activation; only key/value state must reach the cache. */
    NONE,
    /** Return the final normalized hidden state without the vocabulary projection. */
    HIDDEN
  }

  private float[] forwardInternal(int token, int position, Head head) {
    float[] result = forwardSequenceInternal(token, position, head, cache, nextPosition, false);
    nextPosition++;
    return result;
  }

  private float[] forwardSessionInternal(Session session, int token, int position, Head head) {
    boolean advancesInvocation = validateActivatedInvocation(session, token);
    float[] result =
        forwardSequenceInternal(
            token, position, head, session.cache, session.nextPosition, session.adapterActive);
    session.nextPosition++;
    if (advancesInvocation) advanceActivatedInvocation(session, 1);
    return result;
  }

  private boolean validateActivatedInvocation(Session session, int token) {
    if (!session.adapterActive) return false;
    int[] invocation = activatedAdapter.invocationTokens();
    if (session.adapterInvocationIndex >= invocation.length) return false;
    int expected = invocation[session.adapterInvocationIndex];
    if (token != expected) {
      throw new IllegalArgumentException(
          "activated adapter invocation token "
              + session.adapterInvocationIndex
              + " must be "
              + expected
              + "; got "
              + token);
    }
    return true;
  }

  private void validateActivatedInvocation(Session session, int[] tokens) {
    if (!session.adapterActive) return;
    int[] invocation = activatedAdapter.invocationTokens();
    int remaining = invocation.length - session.adapterInvocationIndex;
    int checked = Math.min(remaining, tokens.length);
    for (int index = 0; index < checked; index++) {
      int expected = invocation[session.adapterInvocationIndex + index];
      if (tokens[index] != expected) {
        throw new IllegalArgumentException(
            "activated adapter invocation token "
                + (session.adapterInvocationIndex + index)
                + " must be "
                + expected
                + "; got "
                + tokens[index]);
      }
    }
  }

  private void advanceActivatedInvocation(Session session, int consumedTokens) {
    if (!session.adapterActive || consumedTokens == 0) return;
    int invocationLength = activatedAdapter.invocationTokens().length;
    session.adapterInvocationIndex =
        Math.min(invocationLength, session.adapterInvocationIndex + consumedTokens);
  }

  private float[] forwardSequenceInternal(
      int token,
      int position,
      Head head,
      KvCache sequenceCache,
      int expectedPosition,
      boolean adapterActive) {
    return forwardSequenceInternal(
        token, position, head, sequenceCache, expectedPosition, adapterActive, null, 0);
  }

  private float[] forwardSequenceInternal(
      int token,
      int position,
      Head head,
      KvCache sequenceCache,
      int expectedPosition,
      boolean adapterActive,
      float[] embeddings,
      int embeddingOffset) {
    if (position != expectedPosition) {
      throw new IllegalArgumentException(
          "position must be sequential: expected " + expectedPosition + ", got " + position);
    }
    if (position >= sequenceCache.maxSeqLen()) {
      throw new IllegalArgumentException("position out of range: " + position);
    }

    int dim = config.embeddingDim();
    int keyLength = config.keyLength();
    int numKvHeads = config.numKvHeads();
    prepareRope(position);

    if (embeddings == null) {
      weights.embedToken(token, x);
      prepareTokenEmbedding(x, dim);
    } else {
      System.arraycopy(embeddings, embeddingOffset, x, 0, dim);
    }

    // Process each transformer layer
    for (int layer = 0; layer < config.numLayers(); layer++) {
      LlamaWeights.LayerWeights lw = weights.layer(layer);

      // Attention norm
      rmsNorm(xNorm, x, lw.attentionNorm(), dim, config.rmsNormEps());

      // Only safe when the activation is genuinely discarded; HIDDEN needs the full final layer.
      if (finalLayerKvOnlyPrefill && canDiscardFinalLayer(layer, head != Head.NONE)) {
        finishFinalLayerKvOnlyToken(
            lw, layer, position, keyLength, numKvHeads, sequenceCache, adapterActive);
        return null;
      }

      projectTokenQkv(lw, layer, adapterActive);
      executeTokenAttention(lw, layer, position, sequenceCache);
      gateAttentionOutput(lw);
      // Output projection
      matmulDispatch(
          attnProjected, attnOut, lw.wo(), lw.woType(), dim, config.attentionOutputDim());
      addActivatedAdapter(
          layer, Projection.ATTENTION_OUTPUT, attnProjected, attnOut, adapterActive);
      normalizeProjection(attnProjected, lw.attentionPostNorm(), dim);

      // Residual connection
      addScaledActiveInPlace(x, attnProjected, dim, config.residualScale());

      // Second pruning shortcut: the last layer's FFN cannot change a discarded activation.
      // HIDDEN consumes that activation, so it must run the FFN.
      if (finalLayerPrefillPruning && canDiscardFinalLayer(layer, head != Head.NONE)) {
        return null;
      }

      executeTokenFfn(lw, layer, adapterActive);
      normalizeProjection(ffnProjected, lw.ffnPostNorm(), dim);

      // Residual connection
      addScaledActiveInPlace(x, ffnProjected, dim, config.residualScale());
      if (layerObserver != null) {
        layerObserver.onLayerComplete(layer, position, x, 0, dim);
      }
    }

    return projectTokenOutput(head);
  }

  private void projectTokenQkv(LlamaWeights.LayerWeights lw, int layer, boolean adapterActive) {
    int dim = config.embeddingDim();
    // QKV projections
    if (groupedProjections) {
      tripleMatmulDispatch(
          q,
          lw.wq(),
          lw.wqType(),
          config.queryDim(),
          k,
          lw.wk(),
          lw.wkType(),
          config.keyDim(),
          v,
          lw.wv(),
          lw.wvType(),
          config.valueDim(),
          xNorm,
          dim);
    } else {
      matmulDispatch(q, xNorm, lw.wq(), lw.wqType(), config.queryDim(), dim);
      matmulDispatch(k, xNorm, lw.wk(), lw.wkType(), config.keyDim(), dim);
      matmulDispatch(v, xNorm, lw.wv(), lw.wvType(), config.valueDim(), dim);
    }
    addActivatedAdapter(layer, Projection.QUERY, q, xNorm, adapterActive);
    addActivatedAdapter(layer, Projection.KEY, k, xNorm, adapterActive);
    addActivatedAdapter(layer, Projection.VALUE, v, xNorm, adapterActive);
    addOptionalBias(q, lw.qBias());
    addOptionalBias(k, lw.kBias());
    addOptionalBias(v, lw.vBias());
  }

  private void executeTokenAttention(
      LlamaWeights.LayerWeights lw, int layer, int position, KvCache sequenceCache) {
    int keyLength = config.keyLength();
    int numHeads = config.numHeads();
    int numKvHeads = config.numKvHeads();
    // RoPE for each head
    for (int h = 0; h < numHeads; h++) {
      int offset = h * keyLength;
      normalizeHead(q, offset, lw.qNorm(), keyLength);
      if (config.usesRope(layer)) {
        applyRope(q, offset, layer);
      }
    }
    scaleQueryTemperature(q, 0, position);
    for (int h = 0; h < numKvHeads; h++) {
      int offset = h * keyLength;
      normalizeHead(k, offset, lw.kNorm(), keyLength);
      if (config.usesRope(layer)) {
        applyRope(k, offset, layer);
      }
    }

    // Store K,V in cache
    sequenceCache.store(layer, position, k, v);
    // Grouped-query attention, partitioned over heads
    if (sequenceCache == cache && batchedAttentionKernelEligible(layer, position, 1)) {
      int window = config.usesSlidingWindow(layer) ? config.slidingWindow() : 0;
      batchedAttentionKernel.attend(
          attnOut,
          q,
          k,
          v,
          layer,
          position,
          1,
          config.numHeads(),
          config.numKvHeads(),
          config.keyLength(),
          config.valueLength(),
          cache.maxSeqLen(),
          window);
    } else {
      attendHeads(q, 0, attnOut, 0, layer, position, sequenceCache);
    }
  }

  private void executeTokenFfn(LlamaWeights.LayerWeights lw, int layer, boolean adapterActive) {
    int dim = config.embeddingDim();
    // FFN norm
    rmsNorm(xNorm, x, lw.ffnNorm(), dim, config.rmsNormEps());

    // FFN: routed for a mixture-of-experts layer, dense SwiGLU otherwise
    if (lw.moe() != null) {
      refuseFfnAdapter(layer, adapterActive);
      routedFfn(ffnProjected, 0, xNorm, 0, lw.moe(), layer);
    } else {
      executeDenseTokenFfn(lw, layer, adapterActive);
    }
  }

  private void executeDenseTokenFfn(
      LlamaWeights.LayerWeights lw, int layer, boolean adapterActive) {
    int dim = config.embeddingDim();
    if (groupedProjections) {
      dualMatmulDispatch(
          ffnGate,
          lw.ffnGate(),
          lw.ffnGateType(),
          config.hiddenDim(),
          ffnUp,
          lw.ffnUp(),
          lw.ffnUpType(),
          config.hiddenDim(),
          xNorm,
          dim);
    } else {
      matmulDispatch(ffnGate, xNorm, lw.ffnGate(), lw.ffnGateType(), config.hiddenDim(), dim);
      matmulDispatch(ffnUp, xNorm, lw.ffnUp(), lw.ffnUpType(), config.hiddenDim(), dim);
    }
    addActivatedAdapter(layer, Projection.FFN_GATE, ffnGate, xNorm, adapterActive);
    addActivatedAdapter(layer, Projection.FFN_UP, ffnUp, xNorm, adapterActive);
    activateFfn(
        ffnOut, 0, ffnGate, 0, ffnUp, 0, config.hiddenDim(), ffnOutView, ffnGateView, ffnUpView);

    // Down projection
    matmulDispatch(ffnProjected, ffnOut, lw.ffnDown(), lw.ffnDownType(), dim, config.hiddenDim());
    addActivatedAdapter(layer, Projection.FFN_DOWN, ffnProjected, ffnOut, adapterActive);
  }

  private float[] projectTokenOutput(Head head) {
    int dim = config.embeddingDim();
    if (head == Head.NONE) {
      return null;
    }
    rmsNorm(xNorm, x, weights.outputNormWeight(), dim, config.rmsNormEps());
    if (head == Head.HIDDEN) {
      // The normalized activation the vocabulary projection would consume. Skipping that matmul
      // is the entire saving: it is the widest one in the pass.
      return xNorm;
    }
    matmulDispatch(
        logits, xNorm, weights.outputSegment(), weights.outputType(), config.vocabSize(), dim);
    scaleLogits(logits, 0, config.vocabSize());
    softcapLogits(logits);
    return logits;
  }

  /** Verifies a contiguous speculative continuation and returns logits for every consumed token. */
  public LogitBatch verify(int[] tokens, int startPosition) {
    return verifyTransient(tokens, startPosition).snapshot();
  }

  /**
   * Verifies a contiguous speculative continuation using logits storage reused by the next call.
   */
  public LogitBatch verifyTransient(int[] tokens, int startPosition) {
    Objects.requireNonNull(tokens, "tokens");
    if (tokens.length == 0) {
      throw new IllegalArgumentException("tokens must not be empty");
    }
    if (startPosition != nextPosition) {
      throw new IllegalArgumentException(
          "position must be sequential: expected " + nextPosition + ", got " + startPosition);
    }
    if (tokens.length > cache.maxSeqLen() - startPosition) {
      throw new IllegalArgumentException(
          "tokens exceed context length: " + (startPosition + (long) tokens.length));
    }

    int vocabSize = config.vocabSize();
    int resultLength = Math.multiplyExact(tokens.length, vocabSize);
    if (verificationLogits.length < resultLength) {
      verificationLogits = new float[resultLength];
    }
    int tokenOffset = 0;
    while (tokenOffset < tokens.length) {
      int batchSize =
          batchedPrefill ? Math.min(prefillBatchCapacity, tokens.length - tokenOffset) : 1;
      if (batchSize == 1) {
        float[] row =
            forwardInternal(
                tokens[tokenOffset], Math.addExact(startPosition, tokenOffset), Head.LOGITS);
        System.arraycopy(row, 0, verificationLogits, tokenOffset * vocabSize, vocabSize);
      } else {
        prefillBatch(
            tokens,
            tokenOffset,
            batchSize,
            Math.addExact(startPosition, tokenOffset),
            false,
            verificationLogits,
            tokenOffset * vocabSize);
        nextPosition += batchSize;
      }
      tokenOffset += batchSize;
    }
    return new LogitBatch(tokens.length, vocabSize, verificationLogits);
  }

  /** Returns the next sequence position for speculative rollback. */
  public int checkpoint() {
    return nextPosition;
  }

  /** Discards speculative cache entries at and after {@code checkpoint}. */
  public void rewind(int checkpoint) {
    if (checkpoint < 0 || checkpoint > nextPosition) {
      throw new IllegalArgumentException(
          "checkpoint must be between 0 and " + nextPosition + ": " + checkpoint);
    }
    cache.discardFrom(checkpoint);
    batchedAttentionKernel.rewind(checkpoint);
    nextPosition = checkpoint;
  }

  /** Clears the autoregressive key-value cache before processing a new sequence. */
  public void reset() {
    cache.clear();
    batchedAttentionKernel.reset();
    nextPosition = 0;
  }

  /** Returns how many session image prefills have reached the batched path. */
  int batchedSessionEmbeddingPrefills() {
    return batchedSessionEmbeddingPrefills;
  }

  /** Returns how many hidden-state prefills have reached the batched path. */
  int batchedHiddenStatePrefills() {
    return batchedHiddenStatePrefills;
  }

  boolean usesBatchedPrefill() {
    return batchedPrefill;
  }

  boolean usesGroupedBatchedPrefill() {
    return groupedBatchedPrefill;
  }

  boolean usesFinalLayerPrefillPruning() {
    return finalLayerPrefillPruning;
  }

  boolean usesFinalLayerKvOnlyPrefill() {
    return finalLayerKvOnlyPrefill;
  }

  GgufQ6BatchedKernel q6BatchedKernel() {
    return q6BatchedKernel;
  }

  boolean usesBatchedAttentionValues() {
    return batchedAttentionValues;
  }

  boolean usesBatchedAttentionScores() {
    return batchedAttentionScores;
  }

  boolean usesStagedQuantizedFfn() {
    return stagedQuantizedFfn && stagedQuantizedPlan != null;
  }

  boolean usesStagedQuantizedLayer() {
    return stagedQuantizedLayer && stagedQuantizedPlan != null;
  }

  boolean usesBlockMajorQ8Activations() {
    return blockMajorQ8Activations && stagedQuantizedPlan != null;
  }

  boolean usesParallelQ8FfnPreparation() {
    return parallelQ8FfnPreparation && stagedQuantizedPlan != null;
  }

  boolean usesBatchedSessionOutputProjection() {
    return batchedSessionOutputProjection;
  }

  private boolean usesBatchedSessionOutputProjection(int batchSize) {
    return batchedSessionOutputProjection
        || batchedMatrixKernel.isEligible(
            weights.outputType(), batchSize, config.vocabSize(), config.embeddingDim());
  }

  int stagedQuantizedLayerStageCount() {
    return usesStagedQuantizedLayer() ? stagedQuantizedPlan.layerStageCount() : 0;
  }

  private void finishFinalLayerKvOnlyBatch(
      LlamaWeights.LayerWeights layer,
      int layerIndex,
      int batchSize,
      int startPosition,
      boolean computeFinalLogits) {
    int dim = config.embeddingDim();
    int queryDim = config.queryDim();
    int keyDim = config.keyDim();
    int valueDim = config.valueDim();
    int keyLength = config.keyLength();
    int numHeads = config.numHeads();
    int numKvHeads = config.numKvHeads();

    if (groupedBatchedPrefill) {
      dualBatchedMatmulDispatch(
          batchK,
          layer.wk(),
          layer.wkType(),
          keyDim,
          batchV,
          layer.wv(),
          layer.wvType(),
          valueDim,
          batchXNorm,
          batchSize,
          dim);
    } else {
      batchedMatmulDispatch(batchK, batchXNorm, batchSize, layer.wk(), layer.wkType(), keyDim, dim);
      batchedMatmulDispatch(
          batchV, batchXNorm, batchSize, layer.wv(), layer.wvType(), valueDim, dim);
    }

    for (int batch = 0; batch < batchSize; batch++) {
      int keyOffset = batch * keyDim;
      int valueOffset = batch * valueDim;
      addOptionalBias(batchK, keyOffset, layer.kBias());
      addOptionalBias(batchV, valueOffset, layer.vBias());
      for (int head = 0; head < numKvHeads; head++) {
        int offset = keyOffset + head * keyLength;
        normalizeHead(batchK, offset, layer.kNorm(), keyLength);
        if (config.usesRope(layerIndex)) {
          applyRopeBatch(batchK, offset, batch, layerIndex);
        }
      }
      cache.store(layerIndex, startPosition + batch, batchK, keyOffset, batchV, valueOffset);
    }

    int prefixRows = computeFinalLogits ? batchSize - 1 : batchSize;
    boolean retainedPrefix =
        appendAttentionPrefix(batchK, batchV, layerIndex, startPosition, prefixRows);

    if (!computeFinalLogits) {
      return;
    }

    int finalBatch = batchSize - 1;
    int stateOffset = finalBatch * dim;
    System.arraycopy(batchXNorm, stateOffset, xNorm, 0, dim);
    matmulDispatch(q, xNorm, layer.wq(), layer.wqType(), queryDim, dim);
    addOptionalBias(q, layer.qBias());
    for (int head = 0; head < numHeads; head++) {
      int offset = head * keyLength;
      normalizeHead(q, offset, layer.qNorm(), keyLength);
      if (config.usesRope(layerIndex)) {
        applyRopeBatch(q, offset, finalBatch, layerIndex);
      }
    }
    scaleQueryTemperature(q, 0, startPosition + finalBatch);

    if (retainedPrefix
        && batchedAttentionKernelEligible(layerIndex, startPosition + finalBatch, 1)) {
      System.arraycopy(batchK, finalBatch * keyDim, k, 0, keyDim);
      System.arraycopy(batchV, finalBatch * valueDim, v, 0, valueDim);
      batchedAttentionKernel.attendFinalPrefill(
          attnOut,
          q,
          k,
          v,
          layerIndex,
          startPosition + finalBatch,
          batchSize,
          numHeads,
          numKvHeads,
          keyLength,
          config.valueLength(),
          cache.maxSeqLen(),
          config.usesSlidingWindow(layerIndex) ? config.slidingWindow() : 0);
    } else {
      attendHeads(q, 0, attnOut, 0, layerIndex, startPosition + finalBatch, cache);
    }
    matmulDispatch(
        attnProjected, attnOut, layer.wo(), layer.woType(), dim, config.attentionOutputDim());
    normalizeProjection(attnProjected, layer.attentionPostNorm(), dim);
    for (int index = 0; index < dim; index++) {
      batchX[stateOffset + index] += attnProjected[index];
    }
    finishFinalLayerFfnRow(layer, stateOffset, dim, config.hiddenDim());
  }

  private void finishFinalLayerKvOnlyToken(
      LlamaWeights.LayerWeights layer,
      int layerIndex,
      int position,
      int keyLength,
      int numKvHeads,
      KvCache sequenceCache,
      boolean adapterActive) {
    if (groupedProjections) {
      dualMatmulDispatch(
          k,
          layer.wk(),
          layer.wkType(),
          config.keyDim(),
          v,
          layer.wv(),
          layer.wvType(),
          config.valueDim(),
          xNorm,
          config.embeddingDim());
    } else {
      matmulDispatch(k, xNorm, layer.wk(), layer.wkType(), config.keyDim(), config.embeddingDim());
      matmulDispatch(
          v, xNorm, layer.wv(), layer.wvType(), config.valueDim(), config.embeddingDim());
    }
    addActivatedAdapter(layerIndex, Projection.KEY, k, xNorm, adapterActive);
    addActivatedAdapter(layerIndex, Projection.VALUE, v, xNorm, adapterActive);
    addOptionalBias(k, layer.kBias());
    addOptionalBias(v, layer.vBias());
    for (int head = 0; head < numKvHeads; head++) {
      int offset = head * keyLength;
      normalizeHead(k, offset, layer.kNorm(), keyLength);
      if (config.usesRope(layerIndex)) {
        applyRope(k, offset, layerIndex);
      }
    }
    sequenceCache.store(layerIndex, position, k, v);
    if (sequenceCache == cache) {
      appendAttentionPrefix(k, v, layerIndex, position, 1);
    }
  }

  private boolean appendAttentionPrefix(
      float[] keys, float[] values, int layer, int start, int count) {
    if (config.usesGraniteScaling()) return false;
    if (count == 0) return batchedAttentionKernelEligible(layer, start, 1);
    return batchedAttentionKernel.append(
        keys,
        values,
        layer,
        start,
        count,
        config.numHeads(),
        config.numKvHeads(),
        config.keyLength(),
        config.valueLength(),
        cache.maxSeqLen(),
        config.usesSlidingWindow(layer) ? config.slidingWindow() : 0);
  }

  private void finishFinalLayerFfnRow(
      LlamaWeights.LayerWeights layer, int stateOffset, int dim, int hiddenDim) {
    rmsNorm(xNorm, 0, batchX, stateOffset, layer.ffnNorm(), dim, config.rmsNormEps());
    if (layer.moe() != null) {
      // finishFinalLayerFfnRow is, by name and contract, the last layer, so its index is not
      // ambiguous -- but it is passed explicitly rather than defaulted, because a clamp read from
      // the wrong layer is exactly the silent-wrong-answer class this change exists to close.
      routedFfn(ffnProjected, 0, xNorm, 0, layer.moe(), config.numLayers() - 1);
    } else {
      if (groupedProjections) {
        dualMatmulDispatch(
            ffnGate,
            layer.ffnGate(),
            layer.ffnGateType(),
            hiddenDim,
            ffnUp,
            layer.ffnUp(),
            layer.ffnUpType(),
            hiddenDim,
            xNorm,
            dim);
      } else {
        matmulDispatch(ffnGate, xNorm, layer.ffnGate(), layer.ffnGateType(), hiddenDim, dim);
        matmulDispatch(ffnUp, xNorm, layer.ffnUp(), layer.ffnUpType(), hiddenDim, dim);
      }
      activateFfn(ffnOut, 0, ffnGate, 0, ffnUp, 0, hiddenDim, ffnOutView, ffnGateView, ffnUpView);
      matmulDispatch(ffnProjected, ffnOut, layer.ffnDown(), layer.ffnDownType(), dim, hiddenDim);
    }
    normalizeProjection(ffnProjected, layer.ffnPostNorm(), dim);
    for (int index = 0; index < dim; index++) {
      batchX[stateOffset + index] += config.residualScale() * ffnProjected[index];
    }
  }

  /**
   * The routed feed-forward of one row: the mixture-of-experts substitute for the dense SwiGLU.
   *
   * <p>Only {@code numExpertsUsed} of {@code numExperts} experts run, so the cost is set by how
   * many experts a token selects and not by how many the model holds. That is also why this is
   * per-row rather than a batched matmul: two rows of one batch route to different experts, so
   * there is no shared weight matrix to multiply them both by. Grouping a batch's rows by expert
   * would recover the batching and is the obvious optimization, but it is an optimization, and this
   * has to be right before it is fast.
   *
   * <p>The routing follows the reference including one detail that is easy to get wrong. Qwen3
   * softmaxes over all experts, takes the top {@code k}, then renormalizes those {@code k} to sum
   * to one -- {@code norm_topk_prob = true}, read from the published config rather than assumed.
   * Softmaxing over only the selected logits is algebraically identical, because the full-width
   * denominator is a constant that cancels in the renormalization, so that is what this does: one
   * softmax over eight values instead of one over 128 and a division. Omitting the renormalization
   * would instead leave the weights summing to whatever probability mass those eight experts
   * happened to hold, which is a silent per-token scale error on the whole feed-forward.
   *
   * @param destination receives the routed output, which is <b>overwritten</b>, not accumulated
   *     into
   * @param destinationOffset first index of the row in {@code destination}
   * @param normalized the post-norm activation to route
   * @param normalizedOffset first index of the row in {@code normalized}
   * @param moe the layer's routed weights
   */
  private void routedFfn(
      float[] destination,
      int destinationOffset,
      float[] normalized,
      int normalizedOffset,
      LlamaWeights.MoeWeights moe,
      int layer) {
    int dim = config.embeddingDim();
    int hidden = config.expertHiddenDim();
    int used = config.numExpertsUsed();

    // matmulDispatch reads its input from index zero, so a row of a batch is copied in rather than
    // addressed in place. One 8KB copy against six 2048x768 matmuls is not worth an offset-taking
    // overload of every kernel in the dispatch chain.
    System.arraycopy(normalized, normalizedOffset, moeInput, 0, dim);
    matmulDispatch(
        moeRouterLogits, moeInput, moe.router(), moe.routerType(), config.numExperts(), dim);
    selectExperts(moeRouterLogits, config.numExperts(), used, moeSelected, moeRoutingWeights);

    java.util.Arrays.fill(destination, destinationOffset, destinationOffset + dim, 0.0f);
    if (routeExpertsGrouped(destination, destinationOffset, moe, layer, dim, hidden, used)) {
      return;
    }
    for (int slot = 0; slot < used; slot++) {
      int expert = moeSelected[slot];
      float weight = moeRoutingWeights[slot];
      matmulDispatch(moeGate, moeInput, moe.gate()[expert], moe.gateType(), hidden, dim);
      matmulDispatch(moeUp, moeInput, moe.up()[expert], moe.upType(), hidden, dim);
      activateExpert(moeActivated, moeGate, moeUp, hidden, layer);
      matmulDispatch(moeExpertOut, moeActivated, moe.down()[expert], moe.downType(), dim, hidden);
      for (int index = 0; index < dim; index++) {
        destination[destinationOffset + index] += weight * moeExpertOut[index];
      }
    }
  }

  /**
   * The expert feed-forward activation, shared by the grouped and per-expert routes.
   *
   * <p>The same activation policy as the dense path, so a routed model honours {@code usesGeluFfn}
   * and the Granite sigmoid rather than hardcoding SwiGLU. {@code swiglu_clamp_exp} applies to the
   * EXPERT feed-forward only -- the reference keeps a separate {@code swiglu_clamp_shexp} for
   * shared experts -- so the clamp is applied here and not in the dense path. Above the reference's
   * 1e-6 epsilon it takes the scalar clamped route, because the vectorized SwiGLU kernels do not
   * clamp and silently returning their unclamped result is the failure that fixed.
   *
   * <p>Shared rather than copied: two routes that activate differently would qualify a model on
   * arithmetic the other route does not reproduce, and which route runs depends on whether a kernel
   * happens to accept a group.
   */
  private void activateExpert(float[] activated, float[] gate, float[] up, int hidden, int layer) {
    float clampLimit = config.swigluClampExp(layer);
    if (clampLimit > 1.0e-6f) {
      TensorOps.swiGluClamped(activated, 0, gate, 0, up, 0, hidden, clampLimit);
      return;
    }
    if (activated == moeActivated && gate == moeGate && up == moeUp) {
      activateFfn(activated, 0, gate, 0, up, 0, hidden, moeActivatedView, moeGateView, moeUpView);
      return;
    }
    activateFfn(activated, 0, gate, 0, up, 0, hidden, null, null, null);
  }

  /**
   * Runs the selected experts in two native dispatches instead of {@code 3 * used}.
   *
   * <p><b>Why this exists.</b> The per-expert loop below calls {@code matmulDispatch} once per
   * projection per expert — twenty-four batch-1 dispatches per routed layer per token at {@code
   * expert_used_count = 8} — where ggml issues one {@code mul_mat_id} over the selected rows. The
   * catalog's 80 qualified entries contain exactly one MoE model and it has its own decoder. The
   * expert projections were reaching the kernel — all four quantisations report eligible at batch 1
   * for these shapes — so the cost was dispatch count, not a silent fallback.
   *
   * <p><b>What is measured.</b> The ratios first quoted here (maple 0.2085, mellum 0.3771, lfm2moe
   * 0.1410) were withdrawn: they were computed by hand from two reports whose comparator arm
   * carried no artifact SHA-256, which the policy excludes, so no gate had admitted any of them.
   * The one admitted comparison, lfm2moe against ollama on 2026-11-01 at warmups 1 and iterations
   * 3, is {@code decodeThroughputRatio} 0.3974 and {@code endToEndLatencyRatio} 2.8670 --
   * FAILED_RELATIVE_GATE, with its contribution gate passing at 0.4444 and 1.0000. Prefill is the
   * worse half at 0.1833, and this grouping does not address prefill: it batches the experts
   * selected for one token, while prefill walks tokens one at a time.
   *
   * <p><b>Why this shape.</b> {@code flint} already does exactly this and is qualified ({@code
   * FlintForwardPass:425-470}): the gate and up projections share one input, so they go through
   * {@code multiplyGrouped}; the down projections each take their own activated vector, so they go
   * through {@code multiplyIndependent}. Copying a qualified arrangement is worth more than
   * inventing one.
   *
   * <p>Returns false when the kernel declines either group, leaving the per-expert loop to run. The
   * activation policy is the loop's, not a second copy: {@link #activateExpert} is shared, so
   * {@code usesGeluFfn}, the Granite sigmoid and {@code swiglu_clamp_exp} behave identically either
   * way.
   */
  private boolean routeExpertsGrouped(
      float[] destination,
      int destinationOffset,
      LlamaWeights.MoeWeights moe,
      int layer,
      int dim,
      int hidden,
      int used) {
    if (moeGroupedGateUpOutputs == null) {
      return false;
    }
    for (int slot = 0; slot < used; slot++) {
      int expert = moeSelected[slot];
      moeGroupedGateUpWeights[2 * slot] = moe.gate()[expert];
      moeGroupedGateUpWeights[2 * slot + 1] = moe.up()[expert];
      moeGroupedGateUpTypes[2 * slot] = moe.gateType();
      moeGroupedGateUpTypes[2 * slot + 1] = moe.upType();
      moeGroupedGateUpRows[2 * slot] = hidden;
      moeGroupedGateUpRows[2 * slot + 1] = hidden;
      moeGroupedDownWeights[slot] = moe.down()[expert];
      moeGroupedDownTypes[slot] = moe.downType();
      moeGroupedDownRows[slot] = dim;
    }
    // The two groups are decided SEPARATELY. Requiring both cost mellum half its layers: its
    // ffn_down_exps is Q5_0 on 14 of 28 layers and Q8_0 on the rest, and Q5_0 is the one
    // quantisation the kernel groups neither way (measured: Q4_K, Q4_0, Q6_K and Q8_0 all group,
    // Q5_0 does not). Those 14 layers were falling back wholesale and losing the gate and up
    // grouping as well, even though both are Q4_K on every layer and eligible on every layer.
    if (!batchedMatrixKernel.isGroupedEligible(
        moeGroupedGateUpTypes, moeGroupedGateUpRows, 2 * used, 1, dim)) {
      return false;
    }
    boolean groupDown =
        batchedMatrixKernel.isIndependentEligible(
            moeGroupedDownTypes, moeGroupedDownRows, used, 1, hidden);
    batchedMatrixKernel.multiplyGrouped(
        moeGroupedGateUpOutputs,
        moeGroupedGateUpWeights,
        moeGroupedGateUpTypes,
        moeGroupedGateUpRows,
        2 * used,
        moeInput,
        1,
        dim);
    for (int slot = 0; slot < used; slot++) {
      activateExpert(
          moeGroupedActivations[slot],
          moeGroupedGateUpOutputs[2 * slot],
          moeGroupedGateUpOutputs[2 * slot + 1],
          hidden,
          layer);
    }
    if (groupDown) {
      batchedMatrixKernel.multiplyIndependent(
          moeGroupedDownOutputs,
          moeGroupedDownWeights,
          moeGroupedDownTypes,
          moeGroupedDownRows,
          used,
          moeGroupedActivations,
          1,
          hidden);
    } else {
      // One dispatch each, which is what the per-expert loop would have done -- but the gate and up
      // projections above were still grouped, which is the half this recovers.
      for (int slot = 0; slot < used; slot++) {
        matmulDispatch(
            moeGroupedDownOutputs[slot],
            moeGroupedActivations[slot],
            moeGroupedDownWeights[slot],
            moeGroupedDownTypes[slot],
            dim,
            hidden);
      }
    }
    for (int slot = 0; slot < used; slot++) {
      float weight = moeRoutingWeights[slot];
      float[] contribution = moeGroupedDownOutputs[slot];
      for (int index = 0; index < dim; index++) {
        destination[destinationOffset + index] += weight * contribution[index];
      }
    }
    return true;
  }

  /**
   * Refuses an activated feed-forward adapter on a routed layer instead of ignoring it.
   *
   * <p>An FFN adapter names one gate, up or down matrix. A routed layer has {@code numExperts} of
   * each and picks eight per token, so there is no matrix the update belongs to and no defensible
   * choice of which experts to apply it to. Applying it to the routed result would change the
   * arithmetic the adapter was trained against; skipping it would answer as though no adapter were
   * loaded. Attention adapters are unaffected and keep working, so this refuses only what it must.
   */
  private void refuseFfnAdapter(int layer, boolean adapterActive) {
    if (!adapterActive || activatedAdapter == null) {
      return;
    }
    for (Projection projection :
        new Projection[] {Projection.FFN_GATE, Projection.FFN_UP, Projection.FFN_DOWN}) {
      if (activatedAdapter.has(layer, projection)) {
        throw new UnsupportedOperationException(
            "activated LoRA targets "
                + projection
                + " on layer "
                + layer
                + ", which is a routed mixture-of-experts feed-forward with "
                + config.numExperts()
                + " experts: there is no single projection for the update to apply to");
      }
    }
  }

  /**
   * Picks the highest-scoring experts and turns their logits into routing weights summing to one.
   *
   * <p>Insertion into a descending list of {@code used} entries, not a sort of all {@code experts}:
   * eight of 128 costs at most 1,024 comparisons, and it yields the same descending order as the
   * reference's {@code topk} without touching the other 120.
   *
   * <p>Ties keep the lower expert index, matching {@code torch.topk}. Exact ties between float
   * router logits do not arise in practice, but the tie-break has to be decided somewhere, and
   * leaving it to whichever comparison happened to be written would make a routed model's output
   * unreproducible for the one input that hits it.
   *
   * <p>Static and free of the forward pass's state so that the routing can be tested for what it
   * claims -- top-k order, the tie-break, and weights that sum to one -- without a model.
   *
   * @param routerLogits one logit per expert
   * @param experts how many experts the layer holds
   * @param used how many of them a token selects; must not exceed {@code experts}
   * @param selected receives the chosen expert indices, highest-scoring first
   * @param routingWeights receives their weights, summing to one
   */
  static void selectExperts(
      float[] routerLogits, int experts, int used, int[] selected, float[] routingWeights) {
    ExpertRouting.selectExperts(routerLogits, experts, used, selected, routingWeights);
  }

  private void prepareBatchedAttention(
      LlamaWeights.LayerWeights layer,
      int layerIndex,
      int startPosition,
      int fromBatch,
      int toBatch) {
    int queryDim = config.queryDim();
    int keyDim = config.keyDim();
    int valueDim = config.valueDim();
    int keyLength = config.keyLength();
    for (int batch = fromBatch; batch < toBatch; batch++) {
      int qBase = batch * queryDim;
      int kBase = batch * keyDim;
      int vBase = batch * valueDim;
      addOptionalBias(batchQ, qBase, layer.qBias());
      addOptionalBias(batchK, kBase, layer.kBias());
      addOptionalBias(batchV, vBase, layer.vBias());

      for (int head = 0; head < config.numHeads(); head++) {
        int offset = qBase + head * keyLength;
        normalizeHead(batchQ, offset, layer.qNorm(), keyLength);
        if (config.usesRope(layerIndex)) {
          applyRopeBatch(batchQ, offset, batch, layerIndex);
        }
      }
      scaleQueryTemperature(batchQ, qBase, startPosition + batch);
      for (int head = 0; head < config.numKvHeads(); head++) {
        int offset = kBase + head * keyLength;
        normalizeHead(batchK, offset, layer.kNorm(), keyLength);
        if (config.usesRope(layerIndex)) {
          applyRopeBatch(batchK, offset, batch, layerIndex);
        }
      }
      cache.store(layerIndex, startPosition + batch, batchK, kBase, batchV, vBase);
    }
  }

  private void computeBatchedAttention(
      LlamaWeights.LayerWeights ignoredLayer,
      int layerIndex,
      int startPosition,
      int fromBatch,
      int toBatch) {
    int batchSize = toBatch - fromBatch;
    int chunkStartPosition = startPosition + fromBatch;
    int slidingWindow = config.usesSlidingWindow(layerIndex) ? config.slidingWindow() : 0;
    if (!config.usesGraniteScaling()
        && fromBatch == 0
        && batchedAttentionKernel.isEligible(
            layerIndex,
            chunkStartPosition,
            batchSize,
            config.numHeads(),
            config.numKvHeads(),
            config.keyLength(),
            config.valueLength(),
            cache.maxSeqLen(),
            slidingWindow)) {
      batchedAttentionKernel.attend(
          batchAttnOut,
          batchQ,
          batchK,
          batchV,
          layerIndex,
          chunkStartPosition,
          batchSize,
          config.numHeads(),
          config.numKvHeads(),
          config.keyLength(),
          config.valueLength(),
          cache.maxSeqLen(),
          slidingWindow);
      return;
    }
    for (int batch = fromBatch; batch < toBatch; batch++) {
      groupedQueryAttention(
          batchQ,
          batch * config.queryDim(),
          batchAttnOut,
          batch * config.attentionOutputDim(),
          layerIndex,
          startPosition + batch,
          cache);
    }
  }

  /** Runs grouped-query attention for one query row with the heads partitioned over workers. */
  private void attendHeads(
      float[] query,
      int queryOffset,
      float[] output,
      int outputOffset,
      int layer,
      int position,
      KvCache sequenceCache) {
    int firstPosition = config.attentionStartPosition(layer, position);
    if (nativeGroupedAttention
        && attendNatively(
            query,
            queryOffset,
            output,
            outputOffset,
            layer,
            firstPosition,
            position,
            sequenceCache)) {
      return;
    }
    if (position - firstPosition + 1 < PARALLEL_HEAD_ATTENTION_MIN_POSITIONS) {
      // Short contexts: one stage publication per layer costs more than the head loop it splits.
      groupedQueryAttention(
          query, queryOffset, output, outputOffset, layer, position, sequenceCache);
      return;
    }
    java.util.Arrays.fill(output, outputOffset, outputOffset + config.attentionOutputDim(), 0.0f);
    activeHeadQuery = query;
    activeHeadQueryOffset = queryOffset;
    activeHeadOutput = output;
    activeHeadOutputOffset = outputOffset;
    activeHeadLayer = layer;
    activeHeadPosition = position;
    activeHeadCache = sequenceCache;
    try {
      headAttentionPlan.execute();
    } finally {
      activeHeadQuery = null;
      activeHeadOutput = null;
      activeHeadCache = null;
    }
  }

  /**
   * One query row through the native grouped attention kernel when the cache view has at most two
   * spans (a shared prefix segment and the branch's own rows); returns false otherwise.
   */
  private boolean attendNatively(
      float[] query,
      int queryOffset,
      float[] output,
      int outputOffset,
      int layer,
      int firstPosition,
      int position,
      KvCache sequenceCache) {
    AttentionView view = sequenceCache.attentionView(layer, firstPosition, position + 1);
    if (view.spanCount() > 2) {
      PerformanceCliffs.report(
          PerformanceCliff.NATIVE_GROUPED_ATTENTION_SPAN_LIMIT,
          "architecture="
              + config.architecture().metadataId()
              + ", kernel="
              + batchedMatrixKernel.implementation()
              + ", spans="
              + view.spanCount());
      return false;
    }
    int positions = position - firstPosition + 1;
    int needed = config.numHeads() * positions;
    if (nativeAttentionScores == null || nativeAttentionScores.length < needed) {
      nativeAttentionScores = new float[Math.max(needed, config.numHeads() * 256)];
    }
    KvCache.AttentionSpan first = view.span(0);
    KvCache.AttentionSpan second = view.spanCount() > 1 ? view.span(1) : null;
    batchedMatrixKernel.groupedAttention(
        query,
        queryOffset,
        first.keyBuffer(),
        first.keyOffset(),
        first.valueBuffer(),
        first.valueOffset(),
        first.positionCount(),
        second == null ? null : second.keyBuffer(),
        second == null ? 0 : second.keyOffset(),
        second == null ? null : second.valueBuffer(),
        second == null ? 0 : second.valueOffset(),
        second == null ? 0 : second.positionCount(),
        output,
        outputOffset,
        nativeAttentionScores,
        sequenceCache.keyDim(),
        sequenceCache.valueDim(),
        config.keyLength(),
        config.valueLength(),
        config.numHeads(),
        config.numKvHeads(),
        config.attentionScale());
    return true;
  }

  private void attendKvHeadRange(int fromKvHead, int toKvHead) {
    int keyLength = config.keyLength();
    int valueLength = config.valueLength();
    int groupSize = config.numHeads() / config.numKvHeads();
    float scale = config.attentionScale();
    int layer = activeHeadLayer;
    int position = activeHeadPosition;
    KvCache sequenceCache = activeHeadCache;
    AttentionScratch scratch = attentionScratch(position + 1, groupSize);
    float[] scores = scratch.scores;
    int scoresHeadStride = scratch.stride;
    int firstPosition = config.attentionStartPosition(layer, position);
    AttentionView view = sequenceCache.attentionView(layer, firstPosition, position + 1);
    for (int kvHead = fromKvHead; kvHead < toKvHead; kvHead++) {
      attendGroup(
          view,
          sequenceCache,
          firstPosition,
          position,
          kvHead,
          groupSize,
          keyLength,
          valueLength,
          scale,
          activeHeadQuery,
          activeHeadQueryOffset,
          activeHeadOutput,
          activeHeadOutputOffset,
          scores,
          scoresHeadStride);
    }
  }

  /** Batched-prefill attention with the batch rows partitioned over workers. */
  private void computeBatchedAttentionRows(
      LlamaWeights.LayerWeights lw, int layerIndex, int startPosition, int batchSize) {
    if (rowAttentionPlan == null
        || batchSize < 2
        || batchedAttentionKernelEligible(layerIndex, startPosition, batchSize)) {
      computeBatchedAttention(lw, layerIndex, startPosition, 0, batchSize);
      return;
    }
    activeRowLayerWeights = lw;
    activeRowLayer = layerIndex;
    activeRowStartPosition = startPosition;
    activeRowBatchSize = batchSize;
    try {
      rowAttentionPlan.execute();
    } finally {
      activeRowLayerWeights = null;
      activeRowBatchSize = 0;
    }
  }

  private void attendRowRange(int fromBatch, int toBatch) {
    int to = Math.min(toBatch, activeRowBatchSize);
    if (fromBatch >= to) {
      return;
    }
    computeBatchedAttention(
        activeRowLayerWeights, activeRowLayer, activeRowStartPosition, fromBatch, to);
  }

  private boolean batchedAttentionKernelEligible(int layerIndex, int startPosition, int batchSize) {
    int slidingWindow = config.usesSlidingWindow(layerIndex) ? config.slidingWindow() : 0;
    return !config.usesGraniteScaling()
        && batchedAttentionKernel.isEligible(
            layerIndex,
            startPosition,
            batchSize,
            config.numHeads(),
            config.numKvHeads(),
            config.keyLength(),
            config.valueLength(),
            cache.maxSeqLen(),
            slidingWindow);
  }

  /** Independent-session attention with the session rows partitioned over workers. */
  private void attendSessionRows(
      Session[] sessions, int[] batchPositions, int layer, int batchSize) {
    if (sessionRowAttentionPlan == null || batchSize < 2) {
      attendSessionRowsSerially(sessions, batchPositions, layer, 0, batchSize);
      return;
    }
    activeSessionRows = sessions;
    activeSessionPositions = batchPositions;
    activeSessionLayer = layer;
    activeSessionBatchSize = batchSize;
    try {
      sessionRowAttentionPlan.execute();
    } finally {
      activeSessionRows = null;
      activeSessionPositions = null;
      activeSessionBatchSize = 0;
    }
  }

  private void attendSessionRowRange(int fromBatch, int toBatch) {
    int to = Math.min(toBatch, activeSessionBatchSize);
    if (fromBatch >= to) {
      return;
    }
    attendSessionRowsSerially(
        activeSessionRows, activeSessionPositions, activeSessionLayer, fromBatch, to);
  }

  private void attendSessionRowsSerially(
      Session[] sessions, int[] batchPositions, int layer, int fromBatch, int toBatch) {
    int queryDim = config.queryDim();
    int attentionOutputDim = config.attentionOutputDim();
    for (int batch = fromBatch; batch < toBatch; batch++) {
      Session session = sessions[batch];
      groupedQueryAttention(
          batchQ,
          batch * queryDim,
          batchAttnOut,
          batch * attentionOutputDim,
          layer,
          batchPositions[batch],
          session.cache);
    }
  }

  private void groupedQueryAttention(
      float[] query,
      int queryOffset,
      float[] output,
      int outputOffset,
      int layer,
      int position,
      KvCache sequenceCache) {
    int keyLength = config.keyLength();
    int valueLength = config.valueLength();
    int numKvHeads = config.numKvHeads();
    int groupSize = config.numHeads() / numKvHeads;
    float scale = config.attentionScale();
    AttentionScratch scratch = attentionScratch(position + 1, groupSize);
    float[] scores = scratch.scores;
    int scoresHeadStride = scratch.stride;
    java.util.Arrays.fill(output, outputOffset, outputOffset + config.attentionOutputDim(), 0.0f);
    int firstPosition = config.attentionStartPosition(layer, position);
    AttentionView view = sequenceCache.attentionView(layer, firstPosition, position + 1);
    for (int kvHead = 0; kvHead < numKvHeads; kvHead++) {
      attendGroup(
          view,
          sequenceCache,
          firstPosition,
          position,
          kvHead,
          groupSize,
          keyLength,
          valueLength,
          scale,
          query,
          queryOffset,
          output,
          outputOffset,
          scores,
          scoresHeadStride);
    }
  }

  /**
   * One grouped-query group. With {@link #fusedGroupedAttention}, scores for every head sharing
   * {@code kvHead} use one pass over the cached keys, vector softmax per head, then one pass over
   * the cached values. The K and V rows are read once instead of {@code groupSize} times. Automatic
   * selection enables this route for Granite; other architectures retain the head-by-head route on
   * which their numerical and model-output contracts were established.
   *
   * <p>When fused attention is disabled, each head computes its own scores, scalar softmax and
   * weighted values. This remains an active production route, including Qwen. Changing its
   * selection requires numerical and whole-model validation for the affected architecture.
   */
  private void attendGroup(
      AttentionView view,
      KvCache sequenceCache,
      int firstPosition,
      int position,
      int kvHead,
      int groupSize,
      int keyLength,
      int valueLength,
      float scale,
      float[] query,
      int queryOffset,
      float[] output,
      int outputOffset,
      float[] scores,
      int scoresHeadStride) {
    int firstHead = kvHead * groupSize;
    if (!fusedGroupedAttention) {
      attendGroupHeadByHead(
          view,
          sequenceCache,
          firstPosition,
          position,
          firstHead,
          kvHead,
          groupSize,
          keyLength,
          valueLength,
          scale,
          query,
          queryOffset,
          output,
          outputOffset,
          scores);
      return;
    }
    sequenceCache.writeGroupedAttentionScores(
        view,
        firstPosition,
        position + 1,
        kvHead * keyLength,
        query,
        queryOffset + firstHead * keyLength,
        keyLength,
        groupSize,
        keyLength,
        scale,
        scores,
        0,
        scoresHeadStride);
    int count = position - firstPosition + 1;
    for (int head = 0; head < groupSize; head++) {
      softcapAttentionScores(scores, head * scoresHeadStride + firstPosition, count);
      GroupedQueryAttentionKernel.softmax(scores, head * scoresHeadStride + firstPosition, count);
    }
    sequenceCache.addGroupedAttentionValues(
        view,
        firstPosition,
        position + 1,
        kvHead * valueLength,
        output,
        outputOffset + firstHead * valueLength,
        valueLength,
        groupSize,
        valueLength,
        scores,
        0,
        scoresHeadStride);
  }

  /**
   * This thread's score rows, widened to hold {@code positions} per head.
   *
   * <p>Doubling, never past the cache's ceiling, so a sequence that advances one token at a time
   * reallocates a logarithmic number of times rather than on every token. Rows are indexed by
   * absolute position, so the stride has to cover the whole attended span and not only its length.
   */
  private AttentionScratch attentionScratch(int positions, int groupSize) {
    AttentionScratch scratch = attentionScratch.get();
    if (scratch.stride >= positions) {
      return scratch;
    }
    int grown = SequenceGrowth.nextCapacity(scratch.stride, positions, cache.maxSeqLen());
    scratch.stride = grown;
    scratch.scores = new float[Math.multiplyExact(groupSize, grown)];
    return scratch;
  }

  /** The head-by-head attention loop: per-head scores, scalar softmax, per-head values. */
  private void attendGroupHeadByHead(
      AttentionView view,
      KvCache sequenceCache,
      int firstPosition,
      int position,
      int firstHead,
      int kvHead,
      int groupSize,
      int keyLength,
      int valueLength,
      float scale,
      float[] query,
      int queryOffset,
      float[] output,
      int outputOffset,
      float[] scores) {
    for (int head = firstHead; head < firstHead + groupSize; head++) {
      sequenceCache.writeAttentionScores(
          view,
          firstPosition,
          position + 1,
          kvHead * keyLength,
          query,
          queryOffset + head * keyLength,
          keyLength,
          scale,
          scores,
          0,
          batchedAttentionScores);
      softcapAttentionScores(scores, firstPosition, position - firstPosition + 1);
      TensorOps.softmax(scores, firstPosition, position - firstPosition + 1);
      sequenceCache.addAttentionValues(
          view,
          firstPosition,
          position + 1,
          kvHead * valueLength,
          output,
          outputOffset + head * valueLength,
          valueLength,
          scores,
          0,
          batchedAttentionValues);
    }
  }

  private void rmsNorm(float[] out, float[] input, float[] weight, int size, float epsilon) {
    rmsNorm(out, 0, input, 0, weight, size, epsilon);
  }

  private void rmsNorm(
      float[] out,
      int outOffset,
      float[] input,
      int inputOffset,
      float[] weight,
      int size,
      float epsilon) {
    TensorOps.rmsNorm(
        out, outOffset, input, inputOffset, weight, size, epsilon, referenceDecoderArithmetic);
  }

  private void normalizeHead(float[] vector, int offset, float[] weight, int headDim) {
    if (weight.length != 0) {
      rmsNorm(vector, offset, vector, offset, weight, headDim, config.rmsNormEps());
    }
  }

  private void prepareRope(int position) {
    globalRopeTable.prepare(position);
    if (slidingWindowRopeTable != globalRopeTable) {
      slidingWindowRopeTable.prepare(position);
    }
  }

  private void prepareRopeBatch(int startPosition, int batchSize) {
    globalRopeTable.prepareBatch(startPosition, batchSize);
    if (slidingWindowRopeTable != globalRopeTable) {
      slidingWindowRopeTable.prepareBatch(startPosition, batchSize);
    }
  }

  private void prepareRopePositions(int[] positions, int count) {
    globalRopeTable.preparePositions(positions, count);
    if (slidingWindowRopeTable != globalRopeTable) {
      slidingWindowRopeTable.preparePositions(positions, count);
    }
  }

  private RotaryTable ropeTable(int layer) {
    return config.usesSlidingWindow(layer) ? slidingWindowRopeTable : globalRopeTable;
  }

  private void applyRope(float[] vector, int offset, int layer) {
    ropeTable(layer).apply(vector, offset, config.usesNeoxRope());
  }

  private void applyRopeBatch(float[] vector, int offset, int batch, int layer) {
    ropeTable(layer).applyBatch(vector, offset, batch, config.usesNeoxRope());
  }

  /**
   * Scales one row of the query vector by the position's attention temperature.
   *
   * <p>Applied after rope and before attention, matching llama.cpp's Mistral 3 graph, which does
   * {@code Qcur = ggml_mul(Qcur, inp_attn_scale)} immediately after roping Q and K. The key is not
   * scaled -- only the query -- so the effect is a uniform multiplier on every logit of that row,
   * which is what tempering attention at long range means.
   *
   * <p>One scalar covers all heads, so this runs once per row rather than once per head.
   */
  private void scaleQueryTemperature(float[] query, int offset, int position) {
    if (!attentionTemperatureScaling) {
      return;
    }
    float scale = config.attentionTemperatureScale(position);
    int end = offset + config.queryDim();
    for (int index = offset; index < end; index++) {
      query[index] *= scale;
    }
  }

  private void normalizeProjection(float[] projection, float[] norm, int size) {
    if (norm.length != 0) {
      rmsNorm(projection, projection, norm, size, config.postNormEps());
    }
  }

  private void normalizeProjectionBatch(float[] projection, int batchSize, int size, float[] norm) {
    if (norm.length == 0) {
      return;
    }
    for (int batch = 0; batch < batchSize; batch++) {
      int offset = batch * size;
      rmsNorm(projection, offset, projection, offset, norm, size, config.postNormEps());
    }
  }

  private void activateFfn(
      float[] out,
      int outOffset,
      float[] gate,
      int gateOffset,
      float[] up,
      int upOffset,
      int size,
      FloatArrayView outView,
      FloatArrayView gateView,
      FloatArrayView upView) {
    if (config.usesGeluFfn()) {
      TensorOps.geluGlu(out, outOffset, gate, gateOffset, up, upOffset, size);
    } else if (config.usesGraniteScaling()) {
      // Granite retains its distinct sigmoid arithmetic; it does not use the Qwen activation.
      // Routing this branch through the optional Qwen kernel would change that contract.
      GroupedQueryAttentionKernel.swiGlu(out, outOffset, gate, gateOffset, up, upOffset, size);
    } else if (referenceDecoderArithmetic) {
      TensorOps.swiGluReference(out, outOffset, gate, gateOffset, up, upOffset, size);
    } else if (usesVectorizedSwiGlu()) {
      boolean accepted =
          outView != null && gateView != null && upView != null
              ? batchedMatrixKernel.trySwiGlu(
                  outView, outOffset, gateView, gateOffset, upView, upOffset, size)
              : batchedMatrixKernel.trySwiGlu(out, outOffset, gate, gateOffset, up, upOffset, size);
      if (!accepted) {
        VectorUtil.swiGlu(out, outOffset, gate, gateOffset, up, upOffset, size);
      }
    } else {
      TensorOps.swiGlu(out, outOffset, gate, gateOffset, up, upOffset, size);
    }
  }

  private FloatArrayView prepareActivationArray(float[] values) {
    return usesVectorizedSwiGlu() ? batchedMatrixKernel.prepareFloatArray(values) : null;
  }

  /**
   * Which architectures take the vectorised SwiGLU.
   *
   * <p>This is an <b>output-parity</b> whitelist, not a performance one. The vectorised form
   * evaluates {@code exp} by polynomial rather than by {@code Math.exp}, so an architecture moved
   * onto it stops reproducing the greedy outputs its published records were measured with. Every
   * architecture here therefore keeps the activation it was qualified on, and one is added only
   * when nothing published depends on its current arithmetic.
   *
   * <p>MELLUM is admitted on exactly that basis: the catalog carries no mellum entry -- checked
   * against all 80 qualified records, not assumed -- so there is no published output to preserve.
   * It is worth admitting because mellum routes 8 of 64 experts across 28 blocks, which is 224
   * SwiGLU calls per token over {@code expert_feed_forward_length} 896 each, every one of them a
   * scalar {@code Math.exp} per element. mellum declares no {@code swiglu_clamp_exp}, so {@link
   * #activateExpert} does not intercept it with the clamped scalar route first.
   */
  private boolean usesVectorizedSwiGlu() {
    return config.architecture() == DecoderArchitecture.QWEN2
        || config.architecture() == DecoderArchitecture.QWEN3
        || config.architecture() == DecoderArchitecture.MELLUM;
  }

  private static void scaleActive(float[] values, int offset, int length, float scale) {
    if (scale == 1.0f) {
      return;
    }
    for (int index = 0; index < length; index++) {
      values[offset + index] *= scale;
    }
  }

  /**
   * Softcaps attention scores in place, before the softmax that consumes them.
   *
   * <p>Gemma 2 caps attention logits at 50 as well as final logits at 30; Gemma 3 dropped the
   * attention cap. Same {@code cap * tanh(x / cap)} form as {@link #softcapLogits}. Zero means no
   * cap, so every other architecture pays one comparison.
   *
   * <p>Applied at BOTH softmax sites -- the head-by-head loop and the fused grouped path. Capping
   * one and not the other would make a model's output depend on which attention route it took,
   * which is the asymmetry that bit the Gemma 4 dense work.
   */
  private void softcapAttentionScores(float[] scores, int offset, int length) {
    float cap = config.attnLogitSoftcap();
    if (cap == 0.0f) {
      return;
    }
    int limit = Math.addExact(offset, length);
    for (int index = offset; index < limit; index++) {
      scores[index] = cap * (float) Math.tanh(scores[index] / cap);
    }
  }

  private void softcapLogits(float[] values) {
    softcapLogits(values, 0, values.length);
  }

  private void softcapLogits(float[] values, int offset, int length) {
    float softcap = config.finalLogitSoftcap();
    if (softcap == 0.0f) {
      return;
    }
    int limit = Math.addExact(offset, length);
    for (int index = offset; index < limit; index++) {
      values[index] = softcap * (float) Math.tanh(values[index] / softcap);
    }
  }

  private static void addOptionalBias(float[] vector, float[] bias) {
    if (bias.length != 0) {
      VectorUtil.addInPlace(vector, bias);
    }
  }

  private static void addOptionalBias(float[] vector, int offset, float[] bias) {
    for (int index = 0; index < bias.length; index++) {
      vector[offset + index] += bias[index];
    }
  }

  private static void addActiveInPlace(float[] target, float[] addend, int length) {
    for (int index = 0; index < length; index++) {
      target[index] += addend[index];
    }
  }

  private static void addScaledActiveInPlace(
      float[] target, float[] addend, int length, float scale) {
    if (scale == 1.0f) {
      addActiveInPlace(target, addend, length);
      return;
    }
    // Only Granite's residual multiplier reaches this branch; the vector FMA replaces a scalar
    // loop that was 13% of Java-side samples in the Granite 4.1 3B RAG profile.
    VectorUtil.addScaledInPlace(target, 0, addend, 0, length, scale);
  }

  private void scaleLogits(float[] values, int offset, int length) {
    scaleActive(values, offset, length, 1.0f / config.logitScale());
    scaleActive(values, offset, length, config.logitMultiplier());
  }

  /**
   * Scales a looked-up token embedding and, where the architecture has one, applies its unweighted
   * RMS norm at the model's own epsilon.
   *
   * <p>Every token-embedding site calls this, so the token, batched-prefill and session-batch
   * routes cannot disagree about the model's first operation.
   */
  private void prepareTokenEmbedding(float[] embedding, int dim) {
    scaleActive(embedding, 0, dim, config.embeddingScale());
    if (embeddingNormWeight.length != 0) {
      rmsNorm(embedding, 0, embedding, 0, embeddingNormWeight, dim, config.rmsNormEps());
    }
  }

  /**
   * {@code attnOut *= sigmoid(attn_gate @ xNorm)} for one token, before the output projection.
   *
   * <p>{@code xNorm} still holds the attention norm's output here: nothing between the QKV
   * projection and this call writes it, and the feed-forward norm overwrites it only afterwards.
   */
  private void gateAttentionOutput(LlamaWeights.LayerWeights lw) {
    if (attnGate.length == 0) {
      return;
    }
    int width = config.attentionOutputDim();
    matmulDispatch(
        attnGate, xNorm, lw.attentionGate(), lw.attentionGateType(), width, config.embeddingDim());
    applySigmoidGate(attnOut, attnGate, width);
  }

  /** The batched form of {@link #gateAttentionOutput}, over the rows of {@code batchXNorm}. */
  private void gateAttentionOutputBatch(LlamaWeights.LayerWeights lw, int batchSize) {
    if (batchAttnGate.length == 0) {
      return;
    }
    int width = config.attentionOutputDim();
    batchedMatmulDispatch(
        batchAttnGate,
        batchXNorm,
        batchSize,
        lw.attentionGate(),
        lw.attentionGateType(),
        width,
        config.embeddingDim());
    applySigmoidGate(batchAttnOut, batchAttnGate, Math.multiplyExact(batchSize, width));
  }

  /** ggml_sigmoid, 1 / (1 + exp(-x)), then the elementwise product ggml_mul. */
  private static void applySigmoidGate(float[] values, float[] gate, int length) {
    for (int index = 0; index < length; index++) {
      values[index] *= (float) (1.0 / (1.0 + Math.exp(-gate[index])));
    }
  }

  /**
   * Refuses caller-supplied embedding rows for an architecture that normalizes its embedding.
   *
   * <p>muse-glimmer's graph normalizes whatever reaches it after the embedding lookup, image rows
   * included. Those rows would arrive here unnormalized, and the vision path has no evidence behind
   * it, so it is refused by name rather than run.
   */
  private void refuseExternalEmbeddings() {
    if (config.usesEmbeddingNorm()) {
      throw new UnsupportedOperationException(
          config.architecture().metadataId()
              + " normalizes its input embeddings; caller-supplied embedding rows (the vision"
              + " path) are not supported for this architecture");
    }
  }

  private void addActivatedAdapter(
      int layer, Projection projection, float[] output, float[] input, boolean active) {
    if (active) {
      activatedAdapter.addTo(layer, projection, output, 0, input, 0);
    }
  }

  private void addActivatedAdapters(
      Session[] sessions,
      int batchSize,
      int layer,
      Projection projection,
      float[] output,
      int outputStride,
      float[] input,
      int inputStride) {
    if (activatedAdapter == null) return;
    for (int batch = 0; batch < batchSize; batch++) {
      if (sessions[batch].adapterActive) {
        activatedAdapter.addTo(
            layer, projection, output, batch * outputStride, input, batch * inputStride);
      }
    }
  }

  private static boolean hasActivatedAdapter(Session[] sessions, int batchSize) {
    for (int batch = 0; batch < batchSize; batch++) {
      if (sessions[batch].adapterActive) return true;
    }
    return false;
  }

  private void matmulDispatch(
      float[] out, float[] input, MemorySegment weight, GgufTensorType type, int rows, int cols) {
    if (batchedMatrixKernel.isEligible(type, 1, rows, cols)) {
      batchedMatrixKernel.multiply(out, input, weight, type, 1, rows, cols);
      return;
    }
    TensorOps.ggufMatmul(
        out,
        input,
        weight,
        type,
        rows,
        cols,
        quantizedActivation,
        quantizedActivationScales,
        quantizedActivationZeroPointCorrections,
        quantizedActivationSums,
        q4Kernel);
  }

  private void dualMatmulDispatch(
      float[] firstOut,
      MemorySegment firstWeight,
      GgufTensorType firstType,
      int firstRows,
      float[] secondOut,
      MemorySegment secondWeight,
      GgufTensorType secondType,
      int secondRows,
      float[] input,
      int cols) {
    if (batchedMatrixKernel.isDualEligible(firstType, firstRows, secondType, secondRows, 1, cols)) {
      batchedMatrixKernel.multiplyDual(
          firstOut,
          firstWeight,
          firstType,
          firstRows,
          secondOut,
          secondWeight,
          secondType,
          secondRows,
          input,
          1,
          cols);
      return;
    }
    TensorOps.ggufDualMatmul(
        firstOut,
        firstWeight,
        firstType,
        firstRows,
        secondOut,
        secondWeight,
        secondType,
        secondRows,
        input,
        cols,
        quantizedActivation,
        quantizedActivationScales,
        quantizedActivationZeroPointCorrections,
        quantizedActivationSums,
        q4Kernel);
  }

  private void tripleMatmulDispatch(
      float[] firstOut,
      MemorySegment firstWeight,
      GgufTensorType firstType,
      int firstRows,
      float[] secondOut,
      MemorySegment secondWeight,
      GgufTensorType secondType,
      int secondRows,
      float[] thirdOut,
      MemorySegment thirdWeight,
      GgufTensorType thirdType,
      int thirdRows,
      float[] input,
      int cols) {
    if (batchedMatrixKernel.isTripleEligible(
        firstType, firstRows, secondType, secondRows, thirdType, thirdRows, 1, cols)) {
      batchedMatrixKernel.multiplyTriple(
          firstOut,
          firstWeight,
          firstType,
          firstRows,
          secondOut,
          secondWeight,
          secondType,
          secondRows,
          thirdOut,
          thirdWeight,
          thirdType,
          thirdRows,
          input,
          1,
          cols);
      return;
    }
    TensorOps.ggufTripleMatmul(
        firstOut,
        firstWeight,
        firstType,
        firstRows,
        secondOut,
        secondWeight,
        secondType,
        secondRows,
        thirdOut,
        thirdWeight,
        thirdType,
        thirdRows,
        input,
        cols,
        quantizedActivation,
        quantizedActivationScales,
        quantizedActivationZeroPointCorrections,
        quantizedActivationSums,
        q4Kernel,
        mixedKProjections);
  }

  private void dualBatchedMatmulDispatch(
      float[] firstOut,
      MemorySegment firstWeight,
      GgufTensorType firstType,
      int firstRows,
      float[] secondOut,
      MemorySegment secondWeight,
      GgufTensorType secondType,
      int secondRows,
      float[] input,
      int batchSize,
      int cols) {
    if (batchedMatrixKernel.isDualEligible(
        firstType, firstRows, secondType, secondRows, batchSize, cols)) {
      batchedMatrixKernel.multiplyDual(
          firstOut,
          firstWeight,
          firstType,
          firstRows,
          secondOut,
          secondWeight,
          secondType,
          secondRows,
          input,
          batchSize,
          cols);
      return;
    }
    TensorOps.ggufDualBatchedMatmul(
        firstOut,
        firstWeight,
        firstType,
        firstRows,
        secondOut,
        secondWeight,
        secondType,
        secondRows,
        input,
        batchSize,
        cols,
        batchQuantizedActivation,
        batchQuantizedActivationScales,
        batchQuantizedActivationZeroPointCorrections,
        batchQuantizedActivationSums,
        batchQ4LaneScratch,
        q4Kernel);
  }

  private void tripleBatchedMatmulDispatch(
      float[] firstOut,
      MemorySegment firstWeight,
      GgufTensorType firstType,
      int firstRows,
      float[] secondOut,
      MemorySegment secondWeight,
      GgufTensorType secondType,
      int secondRows,
      float[] thirdOut,
      MemorySegment thirdWeight,
      GgufTensorType thirdType,
      int thirdRows,
      float[] input,
      int batchSize,
      int cols) {
    if (batchedMatrixKernel.isTripleEligible(
        firstType, firstRows, secondType, secondRows, thirdType, thirdRows, batchSize, cols)) {
      batchedMatrixKernel.multiplyTriple(
          firstOut,
          firstWeight,
          firstType,
          firstRows,
          secondOut,
          secondWeight,
          secondType,
          secondRows,
          thirdOut,
          thirdWeight,
          thirdType,
          thirdRows,
          input,
          batchSize,
          cols);
      return;
    }
    TensorOps.ggufTripleBatchedMatmul(
        firstOut,
        firstWeight,
        firstType,
        firstRows,
        secondOut,
        secondWeight,
        secondType,
        secondRows,
        thirdOut,
        thirdWeight,
        thirdType,
        thirdRows,
        input,
        batchSize,
        cols,
        batchQuantizedActivation,
        batchQuantizedActivationScales,
        batchQuantizedActivationZeroPointCorrections,
        batchQuantizedActivationSums,
        batchQ4LaneScratch,
        q4Kernel,
        q6BatchedKernel,
        mixedKProjections);
  }

  private void batchedMatmulDispatch(
      float[] out,
      float[] input,
      int batchSize,
      MemorySegment weight,
      GgufTensorType type,
      int rows,
      int cols) {
    if (batchedMatrixKernel.isEligible(type, batchSize, rows, cols)) {
      batchedMatrixKernel.multiply(out, input, weight, type, batchSize, rows, cols);
      return;
    }
    TensorOps.ggufBatchedMatmul(
        out,
        input,
        weight,
        type,
        batchSize,
        rows,
        cols,
        batchQuantizedActivation,
        batchQuantizedActivationScales,
        batchQuantizedActivationZeroPointCorrections,
        batchQuantizedActivationSums,
        batchQ4LaneScratch,
        q4Kernel,
        q6BatchedKernel);
  }

  private static boolean usesProjectionType(
      LlamaConfig config, LlamaWeights weights, GgufTensorType type) {
    for (int layer = 0; layer < config.numLayers(); layer++) {
      LlamaWeights.LayerWeights layerWeights = weights.layer(layer);
      if (layerWeights.wqType() == type
          || layerWeights.wkType() == type
          || layerWeights.wvType() == type
          || layerWeights.woType() == type
          || layerWeights.ffnGateType() == type
          || layerWeights.ffnUpType() == type
          || layerWeights.ffnDownType() == type) {
        return true;
      }
    }
    return false;
  }

  private static boolean usesGroupedBatchedProjection(
      LlamaConfig config, LlamaWeights weights, boolean mixedKProjections) {
    for (int layer = 0; layer < config.numLayers(); layer++) {
      LlamaWeights.LayerWeights layerWeights = weights.layer(layer);
      if (layerWeights.ffnGateType() == layerWeights.ffnUpType()
          && TensorOps.supportsGroupedBatchedMatmul(layerWeights.ffnGateType())) {
        return true;
      }
      if (mixedKProjections
          && layerWeights.wqType() == GgufTensorType.Q4_K
          && layerWeights.wkType() == GgufTensorType.Q4_K
          && layerWeights.wvType() == GgufTensorType.Q6_K) {
        return true;
      }
      if ((layerWeights.wqType() == layerWeights.wkType()
              && TensorOps.supportsGroupedBatchedMatmul(layerWeights.wqType()))
          || (layerWeights.wqType() == layerWeights.wvType()
              && TensorOps.supportsGroupedBatchedMatmul(layerWeights.wqType()))
          || (layerWeights.wkType() == layerWeights.wvType()
              && TensorOps.supportsGroupedBatchedMatmul(layerWeights.wkType()))) {
        return true;
      }
    }
    return false;
  }

  private static int maxGroupedQ4ProjectionRows(LlamaConfig config, LlamaWeights weights) {
    int maxRows = 0;
    for (int layer = 0; layer < config.numLayers(); layer++) {
      LlamaWeights.LayerWeights layerWeights = weights.layer(layer);
      int qkvRows = 0;
      if (layerWeights.wqType() == GgufTensorType.Q4_0) {
        qkvRows = Math.addExact(qkvRows, config.queryDim());
      }
      if (layerWeights.wkType() == GgufTensorType.Q4_0) {
        qkvRows = Math.addExact(qkvRows, config.keyDim());
      }
      if (layerWeights.wvType() == GgufTensorType.Q4_0) {
        qkvRows = Math.addExact(qkvRows, config.valueDim());
      }
      maxRows = Math.max(maxRows, qkvRows);

      int gateUpRows = 0;
      if (layerWeights.ffnGateType() == GgufTensorType.Q4_0) {
        gateUpRows = Math.addExact(gateUpRows, config.hiddenDim());
      }
      if (layerWeights.ffnUpType() == GgufTensorType.Q4_0) {
        gateUpRows = Math.addExact(gateUpRows, config.hiddenDim());
      }
      maxRows = Math.max(maxRows, gateUpRows);
      if (layerWeights.woType() == GgufTensorType.Q4_0
          || layerWeights.ffnDownType() == GgufTensorType.Q4_0) {
        maxRows = Math.max(maxRows, config.embeddingDim());
      }
    }
    return maxRows;
  }

  private static float[] batchBuffer(int batchCapacity, int width) {
    return new float[Math.multiplyExact(batchCapacity, width)];
  }

  private void reportAttentionCliffs(
      LlamaConfig config, GgufBatchedMatrixKernel loadedMatrixKernel, int attentionGroupSize) {
    if (attentionGroupSize > 1 && !fusedGroupedAttention) {
      PerformanceCliffs.report(
          PerformanceCliff.FUSED_GROUPED_ATTENTION_DISABLED,
          "architecture="
              + config.architecture().metadataId()
              + ", group-size="
              + attentionGroupSize);
    }
    if (config.usesGraniteScaling()
        && !nativeGroupedAttention
        && loadedMatrixKernel != GgufBatchedMatrixKernel.none()) {
      PerformanceCliffs.report(
          PerformanceCliff.NATIVE_GROUPED_ATTENTION_UNAVAILABLE,
          "architecture="
              + config.architecture().metadataId()
              + ", kernel="
              + loadedMatrixKernel.implementation());
    }
  }

  private static void reportBatchedPrefillCliff(LlamaConfig config, ModelTopology topology) {
    Set<GgufTensorType> unbatched = topology.unbatchedProjectionTypes();
    if (!unbatched.isEmpty()) {
      PerformanceCliffs.report(
          PerformanceCliff.BATCHED_PREFILL_UNSUPPORTED_TENSOR_TYPE,
          "architecture=" + config.architecture().metadataId() + ", tensor-types=" + unbatched);
    }
  }

  private static PureJavaExecutionPlan defaultPlan(LlamaConfig config, LlamaWeights weights) {
    return ExecutionPlanner.plan(
        RuntimeFingerprint.capture(),
        ModelTopology.from(config.architecture().metadataId(), config, weights),
        PureJavaPlanConfiguration.fromSystemProperties(Map.of()));
  }
}
