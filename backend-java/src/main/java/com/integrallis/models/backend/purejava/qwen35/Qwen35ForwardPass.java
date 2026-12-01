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

import com.integrallis.models.backend.purejava.cache.SequenceGrowth;
import com.integrallis.models.backend.purejava.diagnostics.PerformanceCliff;
import com.integrallis.models.backend.purejava.diagnostics.PerformanceCliffs;
import com.integrallis.models.backend.purejava.edgerock.EdgeRockMemory;
import com.integrallis.models.backend.purejava.edgerock.EdgeRockMemoryLayer;
import com.integrallis.models.backend.purejava.edgerock.MemoryBank;
import com.integrallis.models.backend.purejava.gguf.GgufFile;
import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.ops.ExpertRouting;
import com.integrallis.models.backend.purejava.ops.RotaryTable;
import com.integrallis.models.backend.purejava.ops.TensorOps;
import com.integrallis.models.backend.purejava.plan.ModelTopology;
import com.integrallis.models.backend.purejava.plan.PureJavaExecutionPlan;
import com.integrallis.models.backend.purejava.plan.PureJavaPlanConfiguration;
import com.integrallis.models.backend.purejava.qwen35.Qwen35Weights.FullAttention;
import com.integrallis.models.backend.purejava.qwen35.Qwen35Weights.GatedDeltaNet;
import com.integrallis.models.backend.purejava.qwen35.Qwen35Weights.Layer;
import com.integrallis.models.backend.purejava.qwen35.Qwen35Weights.Matrix;
import com.integrallis.models.backend.purejava.qwen35.Qwen35Weights.MoeFeedForward;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel.FloatArrayView;
import com.integrallis.vectors.core.GgufQ4Kernel;
import com.integrallis.vectors.core.GgufQ6BatchedKernel;
import com.integrallis.vectors.core.VectorUtil;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/** Stateful pure-Java hybrid graph for dense and mixture-of-experts Qwen3.5. */
public final class Qwen35ForwardPass {

  /** Independent Qwen3.5 sequence state. */
  public static final class Session {
    private final Qwen35ForwardPass owner;
    private final int capacity;
    private int[] tokenHistory;
    private SessionState state;
    private int checkpoint;
    private boolean consumed;

    private Session(Qwen35ForwardPass owner, int capacity) {
      if (capacity <= 0 || capacity > owner.config.contextLength()) {
        throw new IllegalArgumentException(
            "capacity must be between 1 and " + owner.config.contextLength() + ": " + capacity);
      }
      this.owner = owner;
      this.capacity = capacity;
      this.tokenHistory = new int[Math.min(capacity, 16)];
      this.state =
          new SessionState(
              owner.config,
              owner.weights,
              owner.memory,
              capacity,
              owner.prefillBatchSize,
              owner.batchedMatrixKernel);
    }

    /** Visible for testing: lets a test assert the scratch is reused rather than reallocated. */
    float[] decodeScratchIdentity() {
      return state.tokenScratch.state;
    }

    public int checkpoint() {
      return checkpoint;
    }

    /**
     * Bytes currently held by this session's key and value storage.
     *
     * <p>Exposed because growth is otherwise unobservable, and an unobservable allocation policy is
     * one no test can hold to account: #357 was a session quietly reserving its ceiling, and the
     * only way to assert it no longer does is to be able to read what it holds.
     */
    public long allocatedCacheBytes() {
      return owner.requireSession(this).state.allocatedCacheBytes();
    }

    /** The ceiling this session may grow to: the context it was opened for. */
    public int capacity() {
      return capacity;
    }

    /**
     * Widens the retained token prefix to hold {@code positions}, doubling, never past {@link
     * #capacity}.
     *
     * <p>Sized with the caches rather than at the ceiling for the same reason: a session opened for
     * a 262,144-token declared context should not reserve a megabyte of history to answer one short
     * question. {@code rewind} and prefix validation read only the positions below {@link
     * #checkpoint}, which is always within what has been grown.
     */
    private void retain(int position, int token) {
      if (position >= tokenHistory.length) {
        int grown = Math.max(tokenHistory.length, 1);
        while (grown <= position) {
          grown = grown <= capacity / 2 ? grown * 2 : capacity;
        }
        tokenHistory = Arrays.copyOf(tokenHistory, grown);
      }
      tokenHistory[position] = token;
    }
  }

  /** Complete immutable checkpoint at one retained boundary, owned by this graph. */
  public static final class SessionPrefix {
    private final Qwen35ForwardPass owner;
    private final Qwen35Checkpoint state;
    private final int capacity;

    private SessionPrefix(Qwen35ForwardPass owner, Qwen35Checkpoint state, int capacity) {
      this.owner = owner;
      this.state = state;
      this.capacity = capacity;
    }

    public int checkpoint() {
      return state.tokens.length;
    }

    public long sharedBytes() {
      return Qwen35Checkpoint.serializedBytes(owner.config, checkpoint())
          - 24L
          - owner.config.numLayers();
    }

    public SessionPrefix truncate(int count) {
      state.requireBoundary(count);
      return this;
    }

    public void validateTokens(int[] tokens) throws java.io.IOException {
      if (!Arrays.equals(state.tokens, tokens))
        throw new java.io.IOException("prompt tokens differ from hybrid checkpoint history");
    }

    public void writeTo(java.io.DataOutput output, int count) throws java.io.IOException {
      state.write(output, owner.config, count);
    }
  }

  /** Only standard dense Qwen3.5 state is covered by the complete checkpoint contract. */
  public boolean supportsSharedPrefixes() {
    return memory == null
        && config.architecture().equals("qwen35")
        && !config.usesMixtureOfExperts();
  }

  public String portablePrefixConfiguration() {
    return "qwen35-complete-f32-v1;"
        + com.integrallis.models.backend.purejava.cache.PrefixFingerprint.configuration(config)
        + ";prefillBatch="
        + prefillBatchSize;
  }

  public static Class<?>[] portablePrefixImplementations() {
    return new Class<?>[] {
      Qwen35ForwardPass.class,
      SessionState.class,
      Qwen35Checkpoint.class,
      Qwen35Weights.class,
      TensorOps.class,
      RotaryTable.class
    };
  }

  public long portablePrefixBytes(int count) {
    requirePortableState();
    return Qwen35Checkpoint.serializedBytes(config, count);
  }

  public SessionPrefix freezePrefix(Session source) {
    requirePortableState();
    Session checked = requireSession(source);
    if (checked.checkpoint == 0)
      throw new IllegalArgumentException("cannot freeze an empty session");
    SessionState state = checked.state;
    var captured =
        Qwen35Checkpoint.capture(
            config,
            checked.tokenHistory,
            checked.checkpoint,
            state.prefix,
            state.keys,
            state.values,
            state.convolutionHistory,
            state.recurrentState);
    checked.consumed = true;
    checked.state = null;
    checked.tokenHistory = null;
    return new SessionPrefix(this, captured, checked.capacity);
  }

  public SessionPrefix readPrefix(java.io.DataInput input, int count, long maxBytes, int capacity)
      throws java.io.IOException {
    requirePortableState();
    if (count <= 0 || count > capacity || capacity > config.contextLength())
      throw new java.io.IOException("checkpoint exceeds session capacity");
    return new SessionPrefix(this, Qwen35Checkpoint.read(input, config, count, maxBytes), capacity);
  }

  public Session fork(SessionPrefix prefix) {
    requirePortableState();
    if (Objects.requireNonNull(prefix).owner != this)
      throw new IllegalArgumentException("prefix belongs to a different Qwen3.5 graph");
    Session session = new Session(this, prefix.capacity);
    session.state.prefix = prefix.state;
    session.state.restorePrefix();
    session.tokenHistory = prefix.state.tokens.clone();
    session.checkpoint = prefix.checkpoint();
    return session;
  }

  public boolean sharesPrefixStorage(Session first, Session second) {
    var prefix = requireSession(first).state.prefix;
    return prefix != null && prefix.sharesAttention(requireSession(second).state.prefix);
  }

  private void requirePortableState() {
    if (!supportsSharedPrefixes())
      throw new UnsupportedOperationException(
          "complete portable checkpoints are unavailable for " + config.architecture());
  }

  /** Immutable copy of one session's convolution and recurrent state at a retained prefix. */
  public static final class LinearStateSnapshot {
    private final Session session;
    private final int checkpoint;
    private final int[] tokenPrefix;
    private final float[][] convolutionHistory;
    private final float[][] recurrentState;
    private final long bytes;

    private LinearStateSnapshot(Session session) {
      this.session = session;
      this.checkpoint = session.checkpoint;
      this.tokenPrefix = Arrays.copyOf(session.tokenHistory, checkpoint);
      this.convolutionHistory = copyLinearState(session.state.convolutionHistory);
      this.recurrentState = copyLinearState(session.state.recurrentState);
      this.bytes = linearStateBytes(convolutionHistory) + linearStateBytes(recurrentState);
    }

    int checkpoint() {
      return checkpoint;
    }

    long bytes() {
      return bytes;
    }
  }

  private final Qwen35Config config;
  private final Qwen35Weights weights;

  /** EdgeRock's per-layer memory modules, or null for the three memory-free architectures. */
  private final EdgeRockMemory memory;

  private final RotaryTable rotary;
  private final int prefillBatchSize;
  private final GgufQ4Kernel q4Kernel;
  private final GgufQ6BatchedKernel q6BatchedKernel;
  private final GgufBatchedMatrixKernel batchedMatrixKernel;
  private final ActivationWeightViews[] activationWeightViews;

  private record ActivationWeightViews(
      FloatArrayView convolution, FloatArrayView bias, FloatArrayView scale) {}

  private Qwen35ForwardPass(
      Qwen35Config config,
      Qwen35Weights weights,
      EdgeRockMemory memory,
      int prefillBatchSize,
      GgufQ4Kernel q4Kernel,
      GgufQ6BatchedKernel q6BatchedKernel,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    this.config = config;
    this.weights = weights;
    // All or nothing, in both directions. EdgeRock's memory module adds to the residual of every
    // full-attention layer, so a model that declares anchors and is served without them runs to
    // completion and returns fluent, wrong logits -- the failure that is expensive precisely
    // because nothing throws. The reverse pairing is equally a wiring bug, so it is refused too.
    if (config.usesMemoryAnchors() == (memory == null)) {
      throw new IllegalArgumentException(
          config.usesMemoryAnchors()
              ? "architecture " + config.architecture() + " requires its memory anchors"
              : "memory anchors supplied for " + config.architecture() + ", which declares none");
    }
    this.memory = memory;
    this.rotary = new RotaryTable(config.ropeDimension(), config.ropeTheta(), 1.0f);
    if (prefillBatchSize < 1) {
      throw new IllegalArgumentException("prefillBatchSize must be >= 1: " + prefillBatchSize);
    }
    // A routed layer holds no dense ffn_gate/ffn_up/ffn_down for the batched paths to project,
    // and expert selection is per token, so a batch of rows does not share one weight matrix.
    // Rather than give the batched kernels a per-row gather, a mixture-of-experts model runs a
    // token at a time: prefill() sends batchSize == 1 straight to forwardToken, so clamping here
    // is what keeps every routed token on the one path that implements routing. Clamping rather
    // than rejecting because callers pass a default batch size they did not choose per model.
    this.prefillBatchSize =
        config.usesMixtureOfExperts() ? 1 : Math.min(prefillBatchSize, config.contextLength());
    this.q4Kernel = Objects.requireNonNull(q4Kernel, "q4Kernel");
    this.q6BatchedKernel = Objects.requireNonNull(q6BatchedKernel, "q6BatchedKernel");
    this.batchedMatrixKernel = Objects.requireNonNull(batchedMatrixKernel, "batchedMatrixKernel");
    activationWeightViews =
        batchedMatrixKernel.supportsRecurrentActivations()
            ? new ActivationWeightViews[config.numLayers()]
            : null;
    for (int layer = 0; layer < config.numLayers(); layer++) {
      GatedDeltaNet gdn = weights.layer(layer).gatedDeltaNet();
      if (gdn != null && activationWeightViews != null) {
        activationWeightViews[layer] =
            new ActivationWeightViews(
                batchedMatrixKernel.prepareFloatArray(gdn.convolution()),
                batchedMatrixKernel.prepareFloatArray(gdn.timeStepBias()),
                batchedMatrixKernel.prepareFloatArray(gdn.decay()));
      }
    }
  }

  public static Qwen35ForwardPass fromGgufFile(GgufFile file) {
    return fromGgufFile(
        file, PureJavaPlanConfiguration.DEFAULT_PREFILL_BATCH_SIZE, GgufBatchedMatrixKernel.none());
  }

  static Qwen35ForwardPass fromGgufFile(GgufFile file, int prefillBatchSize) {
    return fromGgufFile(file, prefillBatchSize, GgufBatchedMatrixKernel.none());
  }

  /** Loads a graph that routes eligible projections through the injected matrix kernel. */
  public static Qwen35ForwardPass fromGgufFile(
      GgufFile file, GgufBatchedMatrixKernel batchedMatrixKernel) {
    return fromGgufFile(
        file, PureJavaPlanConfiguration.DEFAULT_PREFILL_BATCH_SIZE, batchedMatrixKernel);
  }

  static Qwen35ForwardPass fromGgufFile(
      GgufFile file, int prefillBatchSize, GgufBatchedMatrixKernel batchedMatrixKernel) {
    Objects.requireNonNull(file, "file");
    Qwen35Config config = Qwen35Config.fromMetadata(file.metadata());
    return new Qwen35ForwardPass(
        config,
        Qwen35Weights.fromGgufFile(file, config),
        config.usesMemoryAnchors() ? EdgeRockMemory.load(file, batchedMatrixKernel) : null,
        prefillBatchSize,
        GgufQ4Kernel.WIDENED,
        GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
        batchedMatrixKernel);
  }

  /** Returns a graph sharing the same mapped weights with the requested prefill batch size. */
  public Qwen35ForwardPass withPrefillBatchSize(int batchSize) {
    return new Qwen35ForwardPass(
        config, weights, memory, batchSize, q4Kernel, q6BatchedKernel, batchedMatrixKernel);
  }

  /** Returns a graph sharing the same weights and honoring the selected execution plan. */
  public Qwen35ForwardPass withExecutionPlan(PureJavaExecutionPlan plan) {
    Objects.requireNonNull(plan, "plan");
    Set<GgufTensorType> unbatched = plan.topology().unbatchedProjectionTypes();
    if (!unbatched.isEmpty()) {
      PerformanceCliffs.report(
          PerformanceCliff.BATCHED_PREFILL_UNSUPPORTED_TENSOR_TYPE,
          "architecture=" + plan.topology().architecture() + ", tensor-types=" + unbatched);
    }
    return new Qwen35ForwardPass(
        config,
        weights,
        memory,
        plan.prefillBatchSize(),
        plan.q4Kernel(),
        plan.q6BatchedKernel(),
        batchedMatrixKernel);
  }

  /** Returns the projection topology loaded from this graph's actual GGUF tensors. */
  public ModelTopology topology() {
    List<ModelTopology.LayerTopology> layers = new ArrayList<>(config.numLayers());
    for (int layerIndex = 0; layerIndex < config.numLayers(); layerIndex++) {
      Layer layer = weights.layer(layerIndex);
      // On a routed layer the dense triple is null and the expert stacks carry the types instead.
      // Reporting expert 0 is exact rather than representative: the three stacked tensors each hold
      // every expert, so all experts within a stack share one type by construction.
      GgufTensorType gateType =
          layer.moe() == null ? layer.ffnGate().type() : layer.moe().gate()[0].type();
      GgufTensorType upType =
          layer.moe() == null ? layer.ffnUp().type() : layer.moe().up()[0].type();
      GgufTensorType downType =
          layer.moe() == null ? layer.ffnDown().type() : layer.moe().down()[0].type();
      if (layer.fullAttention() != null) {
        FullAttention attention = layer.fullAttention();
        layers.add(
            new ModelTopology.LayerTopology(
                attention.queryGate().type(),
                attention.key().type(),
                attention.value().type(),
                attention.output().type(),
                gateType,
                upType,
                downType));
      } else {
        GatedDeltaNet gdn = layer.gatedDeltaNet();
        layers.add(
            new ModelTopology.LayerTopology(
                gdn.queryKeyValue().type(),
                gdn.queryKeyValue().type(),
                gdn.queryKeyValue().type(),
                gdn.output().type(),
                gateType,
                upType,
                downType,
                gdn.betaAlpha() != null
                    ? List.of(gdn.outputGate().type(), gdn.betaAlpha().type())
                    : List.of(gdn.outputGate().type(), gdn.beta().type(), gdn.alpha().type())));
      }
    }
    return new ModelTopology(
        // The name the file declared, not one inferred from the feed-forward shape: Qwen3-Next is
        // routed too, and inferring would report it as a Qwen3.5-MoE.
        config.architecture(),
        config.attentionQueryDim(),
        config.attentionKeyDim(),
        config.attentionKeyDim(),
        layers,
        weights.hasThreadShareableProjectionWeights());
  }

  /** Runs one token from empty full-attention, convolution, and recurrent state. */
  float[] forwardFresh(int token) {
    return forward(new int[] {token});
  }

  /** Runs a non-empty prompt from empty state and returns logits after its final token. */
  float[] forward(int[] tokens) {
    Objects.requireNonNull(tokens, "tokens");
    if (tokens.length == 0) {
      throw new IllegalArgumentException("tokens must not be empty");
    }
    if (tokens.length > config.contextLength()) {
      throw new IllegalArgumentException(
          "tokens exceed context length " + config.contextLength() + ": " + tokens.length);
    }

    Session session = openSession(tokens.length);
    return prefill(session, tokens, 0);
  }

  /** Opens independent sequence state with a bounded KV cache. */
  public Session openSession(int capacity) {
    return new Session(this, capacity);
  }

  /** Advances one sequence position and returns newly allocated vocabulary logits. */
  public float[] forward(Session session, int token, int position) {
    Session checked = requireSession(session);
    requireSequentialPosition(checked, position);
    return advance(checked, token, true);
  }

  /** Advances a non-empty token sequence and returns logits after its final position. */
  public float[] prefill(Session session, int[] tokens, int startPosition) {
    Objects.requireNonNull(tokens, "tokens");
    if (tokens.length == 0) {
      throw new IllegalArgumentException("tokens must not be empty");
    }
    Session checked = requireSession(session);
    requireSequentialPosition(checked, startPosition);
    if (tokens.length > checked.capacity - checked.checkpoint) {
      throw new IllegalArgumentException(
          "tokens exceed remaining session capacity: "
              + tokens.length
              + " > "
              + (checked.capacity - checked.checkpoint));
    }
    int tokenOffset = 0;
    while (tokenOffset < tokens.length) {
      int batchSize = Math.min(prefillBatchSize, tokens.length - tokenOffset);
      boolean finalBatch = tokenOffset + batchSize == tokens.length;
      if (batchSize == 1) {
        float[] logits = advance(checked, tokens[tokenOffset], finalBatch);
        tokenOffset++;
        if (finalBatch) {
          return logits;
        }
        continue;
      }
      executePrefillBatch(checked, tokens, tokenOffset, batchSize);
      tokenOffset += batchSize;
      if (finalBatch) {
        return projectFinalBatchLogits(
            checked.state.batchScratch, batchSize, checked.state.scratch);
      }
    }
    throw new AssertionError("non-empty prefill produced no logits");
  }

  /** Reconstructs sequence state at an earlier checkpoint from its retained token prefix. */
  public void rewind(Session session, int checkpoint) {
    Session checked = requireSession(session);
    int base = checked.state.prefixLength();
    if (checkpoint < base || checkpoint > checked.checkpoint) {
      throw new IllegalArgumentException(
          "checkpoint must be between " + base + " and " + checked.checkpoint + ": " + checkpoint);
    }
    int[] retained = Arrays.copyOfRange(checked.tokenHistory, base, checkpoint);
    checked.state.clear();
    checked.checkpoint = base;
    if (checkpoint == base) {
      return;
    }
    // Replay through the batched prefill path, not one token at a time. A Gated DeltaNet state
    // cannot be truncated the way a KV cache can, so rewinding has to re-run the retained prefix
    // -- and re-running it at decode rate cost more than prefilling the whole prompt outright,
    // which made a cached prefix the slowest way to answer. Measured on a 171-token RAG prompt
    // with a 150-token reusable prefix: p95 TTFT 6371 ms token-by-token.
    prefill(checked, retained, base);
  }

  /** Clears all sequence state. */
  public void reset(Session session) {
    Session checked = requireSession(session);
    checked.state.clear();
    checked.checkpoint = checked.state.prefixLength();
  }

  /** Captures the Gated DeltaNet state needed to resume this session's retained token prefix. */
  public LinearStateSnapshot captureLinearState(Session session) {
    // The snapshot carries the convolution and recurrent state only. Restoring one on a model with
    // memory anchors would rewind the recurrence while leaving the bank holding anchors written
    // past the restore point, and the first commit afterwards would merge against a bank the
    // prefix never built -- wrong, and silent. rewind() stays available because it clears the
    // banks and replays the prefix through the path that rebuilds them.
    //
    // Snapshotting the banks instead is the fix; it is not free, which is why this refuses rather
    // than pretending. EdgeRock-4B carries 8 banks of 4 groups x 1024 slots x 256 lanes of keys
    // and values, so a snapshot is on the order of 64 MB. The cost of refusing is the prompt-cache
    // resumption, and therefore TTFT, on EdgeRock only.
    if (memory != null) {
      throw new UnsupportedOperationException(
          "linear state snapshots do not carry memory anchors; "
              + config.architecture()
              + " must rewind and replay instead");
    }
    return new LinearStateSnapshot(requireSession(session));
  }

  /** Restores a snapshot without replaying its retained prefix. */
  public void restoreLinearState(Session session, LinearStateSnapshot snapshot) {
    Session checked = requireSession(session);
    Objects.requireNonNull(snapshot, "snapshot");
    if (snapshot.session != checked) {
      throw new IllegalArgumentException(
          "linear state snapshot must be restored to the same session");
    }
    if (checked.checkpoint < snapshot.checkpoint
        || !prefixMatches(checked.tokenHistory, snapshot.tokenPrefix)) {
      throw new IllegalStateException(
          "session token prefix no longer matches the linear state snapshot");
    }
    copyLinearState(snapshot.convolutionHistory, checked.state.convolutionHistory);
    copyLinearState(snapshot.recurrentState, checked.state.recurrentState);
    checked.checkpoint = snapshot.checkpoint;
  }

  public Qwen35Config config() {
    return config;
  }

  public int prefillBatchSize() {
    return prefillBatchSize;
  }

  private float[] advance(Session session, int token, boolean projectLogits) {
    if (session.checkpoint >= session.capacity) {
      throw new IllegalStateException("session context capacity exhausted: " + session.capacity);
    }
    int position = session.checkpoint;
    session.state.ensureCapacity(position + 1);
    float[] hidden = forwardToken(token, position, session.state);
    session.retain(position, token);
    session.checkpoint++;
    return projectLogits ? projectLogits(hidden, session.state.scratch) : null;
  }

  private float[] projectLogits(float[] hidden, ProjectionScratch scratch) {
    float[] normalized = new float[config.embeddingDim()];
    TensorOps.rmsNorm(
        normalized, hidden, weights.outputNorm(), config.embeddingDim(), config.rmsNormEpsilon());
    float[] logits = new float[config.vocabSize()];
    project(logits, normalized, weights.output(), scratch);
    return logits;
  }

  private float[] projectFinalBatchLogits(
      BatchScratch batch, int batchSize, ProjectionScratch scratch) {
    int dimension = config.embeddingDim();
    int offset = (batchSize - 1) * dimension;
    float[] normalized = new float[dimension];
    TensorOps.rmsNorm(
        normalized,
        0,
        batch.state,
        offset,
        weights.outputNorm(),
        dimension,
        config.rmsNormEpsilon());
    float[] logits = new float[config.vocabSize()];
    project(logits, normalized, weights.output(), scratch);
    return logits;
  }

  /**
   * Answers a group of questions against the evidence this session is positioned at.
   *
   * <p>The per-branch state is sized from the questions themselves, so callers outside this package
   * never handle it.
   *
   * @param session a session positioned at the end of the shared evidence
   * @param suffixes each question's tokens, the criterion and its rendered options
   * @return final-position logits per question, in the order given
   */
  public float[][] decideGrouped(Session session, int[][] suffixes) {
    Session checked = requireSession(session);
    Objects.requireNonNull(suffixes, "suffixes");
    // The grouped path keeps per-branch attention and recurrence but has no per-branch memory
    // bank, so every branch would read anchors the others wrote and the answers would be wrong
    // in a way that still looks like an answer. Refused until the bank is branch-scoped.
    if (memory != null) {
      throw new UnsupportedOperationException(
          "grouped decisions are not implemented for "
              + config.architecture()
              + ": memory anchors are not branch-scoped");
    }
    if (suffixes.length == 0) {
      throw new IllegalArgumentException("suffixes must not be empty");
    }
    int longest = 0;
    for (int[] suffix : suffixes) {
      longest = Math.max(longest, suffix.length);
    }
    return decideGrouped(
        checked,
        suffixes,
        new Qwen35GroupedDecision(config, suffixes.length, checked.checkpoint, longest));
  }

  /**
   * Answers a group of questions about one piece of evidence, reading the weights once per step.
   *
   * <p>The session must be positioned at the end of the evidence. Each question is forked from that
   * state, and the group then walks forward in lockstep: at each step one token from every
   * unfinished question forms a batch of rows, and every projection runs over that batch.
   *
   * <p>MEASURED 2026-09-24 on a Hetzner CCX33: this is worth about 4% over asking the questions one
   * at a time, and it loses below roughly ten questions. Batched prefill on this box is compute
   * bound at 18.5 ms per token and saturates at four threads, so the group's arithmetic is the same
   * arithmetic either way. What grouping actually saves is the bandwidth-bound single-token step
   * that ends each question -- one per group instead of one per question. See {@link
   * Qwen35GroupedDecision} for the numbers.
   *
   * <p>Attention and the Gated DeltaNet recurrence stay per branch, because those carry sequence
   * identity: a shared recurrent state would let one question answer having read another.
   *
   * @param session a session positioned at the end of the shared evidence
   * @param suffixes each question's tokens, the criterion and its rendered options
   * @param group per-branch state, which must hold at least as many branches as there are questions
   * @return final-position logits for each question, in the order given
   */
  float[][] decideGrouped(Session session, int[][] suffixes, Qwen35GroupedDecision group) {
    if (config.usesMixtureOfExperts()) {
      // Grouping exists to run one projection over many rows at once, which a routed layer cannot
      // do: each row selects its own experts. Refusing outright rather than silently falling back
      // to per-question decoding, because the caller chose this entry point for its throughput and
      // a quiet fallback would report that throughput while not delivering it.
      throw new UnsupportedOperationException(
          "grouped decision is not implemented for mixture-of-experts Qwen3.5; ask the questions"
              + " one at a time");
    }
    if (config.gdnValueHeadsGrouped()) {
      // Each branch steps its recurrence through its own state slot with the tiled key-head
      // mapping, and that path has no grouped-order expansion: answering here would pair half the
      // value heads with the wrong key head.
      throw new UnsupportedOperationException(
          "grouped decision is not implemented for "
              + config.architecture()
              + ", whose Gated DeltaNet value heads are in grouped order; ask the questions one at"
              + " a time");
    }
    Session checked = requireSession(session);
    Objects.requireNonNull(suffixes, "suffixes");
    Objects.requireNonNull(group, "group");
    int count = suffixes.length;
    if (count == 0) {
      throw new IllegalArgumentException("suffixes must not be empty");
    }
    if (count > group.groupSize()) {
      throw new IllegalArgumentException(
          "group holds " + group.groupSize() + " branches, asked for " + count);
    }
    int prefixLength = checked.checkpoint;
    int dimension = config.embeddingDim();
    SessionState state = checked.state;
    BatchScratch batch = state.batchScratch;
    int longest = 0;
    for (int[] suffix : suffixes) {
      if (suffix.length == 0) {
        throw new IllegalArgumentException("every question must carry at least one token");
      }
      longest = Math.max(longest, suffix.length);
    }
    if (longest > group.suffixCapacity()) {
      throw new IllegalArgumentException(
          "question of " + longest + " tokens exceeds group capacity " + group.suffixCapacity());
    }

    // Only the shared prefix: each question's own positions are written into its branch's
    // storage, which the group sized from the questions themselves.
    state.ensureCapacity(prefixLength);
    for (int index = 0; index < count; index++) {
      group.forkBranch(
          index,
          state.recurrentState,
          state.convolutionHistory,
          state.keys,
          state.values,
          prefixLength,
          config.attentionKeyDim(),
          state.prefix);
    }

    float[][] logits = new float[count][];
    int[] active = new int[count];
    for (int step = 0; step < longest; step++) {
      int rows = 0;
      for (int index = 0; index < count; index++) {
        if (suffixes[index].length > step) {
          active[rows++] = index;
        }
      }
      for (int row = 0; row < rows; row++) {
        weights.embedToken(suffixes[active[row]][step], batch.rowState);
        System.arraycopy(batch.rowState, 0, batch.state, row * dimension, dimension);
      }
      int position = prefixLength + step;

      for (int layerIndex = 0; layerIndex < config.numLayers(); layerIndex++) {
        Layer layer = weights.layer(layerIndex);
        normalizeBatch(batch.normalized, batch.state, rows, dimension, layer.attentionNorm());
        if (config.usesFullAttention(layerIndex)) {
          groupedAttention(
              batch.projected,
              batch.normalized,
              layer.fullAttention(),
              layerIndex,
              position,
              rows,
              active,
              group,
              state,
              batch);
        } else {
          groupedDeltaNet(
              batch.projected,
              batch.normalized,
              layer.gatedDeltaNet(),
              layerIndex,
              rows,
              active,
              group,
              state,
              batch);
        }
        addBatch(batch.state, batch.projected, rows * dimension);

        normalizeBatch(batch.normalized, batch.state, rows, dimension, layer.postAttentionNorm());
        dualProjectBatched(
            batch.ffnGate,
            layer.ffnGate(),
            batch.ffnUp,
            layer.ffnUp(),
            batch.normalized,
            rows,
            state.scratch,
            batch.projectionScratch);
        for (int row = 0; row < rows; row++) {
          int offset = row * config.hiddenDim();
          swiGlu(
              batch.ffn,
              offset,
              batch.ffnGate,
              offset,
              batch.ffnUp,
              offset,
              config.hiddenDim(),
              batch.ffnView,
              batch.ffnGateView,
              batch.ffnUpView);
        }
        projectBatched(
            batch.projected,
            batch.ffn,
            layer.ffnDown(),
            rows,
            state.scratch,
            batch.projectionScratch);
        addBatch(batch.state, batch.projected, rows * dimension);
      }

      for (int row = 0; row < rows; row++) {
        int index = active[row];
        if (suffixes[index].length == step + 1) {
          logits[index] = projectRowLogits(batch, row, state.scratch);
        }
      }
    }
    return logits;
  }

  /** Logits for one row of a grouped step, which is that question's final position. */
  private float[] projectRowLogits(BatchScratch batch, int row, ProjectionScratch scratch) {
    int dimension = config.embeddingDim();
    float[] normalized = new float[dimension];
    TensorOps.rmsNorm(
        normalized,
        0,
        batch.state,
        row * dimension,
        weights.outputNorm(),
        dimension,
        config.rmsNormEpsilon());
    float[] logits = new float[config.vocabSize()];
    project(logits, normalized, weights.output(), scratch);
    return logits;
  }

  /**
   * Attention for a grouped step: one projection over every branch, then each branch attends over
   * its own key and value cache, which already holds the evidence it was forked from.
   */
  private void groupedAttention(
      float[] output,
      float[] input,
      FullAttention weights,
      int layer,
      int position,
      int rows,
      int[] active,
      Qwen35GroupedDecision group,
      SessionState state,
      BatchScratch batch) {
    int headDimension = config.attentionHeadDim();
    int queryHeads = config.numHeads();
    int kvHeads = config.numKvHeads();
    int queryDimension = config.attentionQueryDim();
    int keyDimension = config.attentionKeyDim();
    tripleProjectBatched(
        batch.queryGate,
        weights.queryGate(),
        batch.key,
        weights.key(),
        batch.value,
        weights.value(),
        input,
        rows,
        state.scratch,
        batch.projectionScratch);

    // Every branch sits at the same position, so one rotary slot serves the whole group.
    rotary.prepareBatch(position, 1);
    for (int row = 0; row < rows; row++) {
      int queryGateBase = row * 2 * queryDimension;
      int queryBase = row * queryDimension;
      int keyBase = row * keyDimension;
      for (int head = 0; head < queryHeads; head++) {
        int source = queryGateBase + head * 2 * headDimension;
        int destination = queryBase + head * headDimension;
        System.arraycopy(batch.queryGate, source, batch.query, destination, headDimension);
        TensorOps.rmsNorm(
            batch.query,
            destination,
            batch.query,
            destination,
            weights.queryNorm(),
            headDimension,
            config.rmsNormEpsilon());
        rotary.applyBatch(batch.query, destination, 0, true);
      }
      for (int head = 0; head < kvHeads; head++) {
        int offset = keyBase + head * headDimension;
        TensorOps.rmsNorm(
            batch.key,
            offset,
            batch.key,
            offset,
            weights.keyNorm(),
            headDimension,
            config.rmsNormEpsilon());
        rotary.applyBatch(batch.key, offset, 0, true);
      }
      Qwen35GroupedDecision.Branch branch = group.branch(active[row]);
      System.arraycopy(
          batch.key, keyBase, branch.suffixKeys(layer), position * keyDimension, keyDimension);
      System.arraycopy(
          batch.value, keyBase, branch.suffixValues(layer), position * keyDimension, keyDimension);
    }

    int queriesPerKvHead = queryHeads / kvHeads;
    float scale = (float) (1.0 / Math.sqrt(headDimension));
    for (int row = 0; row < rows; row++) {
      Qwen35GroupedDecision.Branch branch = group.branch(active[row]);
      int queryBase = row * queryDimension;
      int queryGateBase = row * 2 * queryDimension;
      for (int head = 0; head < queryHeads; head++) {
        int kvHead = head / queriesPerKvHead;
        int queryOffset = queryBase + head * headDimension;
        int gate = queryGateBase + head * 2 * headDimension + headDimension;
        attendHead(
            batch.attended,
            queryOffset,
            batch.query,
            queryOffset,
            branch.suffixKeys(layer),
            kvHead * headDimension,
            keyDimension,
            branch.suffixValues(layer),
            kvHead * headDimension,
            keyDimension,
            batch.queryGate,
            gate,
            batch.attentionScores,
            position + 1,
            headDimension,
            scale);
      }
    }
    projectBatched(
        output, batch.attended, weights.output(), rows, state.scratch, batch.projectionScratch);
  }

  /**
   * Gated DeltaNet for a grouped step: one projection over every branch, then each branch advances
   * its own recurrent state by a single token.
   */
  private void groupedDeltaNet(
      float[] output,
      float[] input,
      GatedDeltaNet weights,
      int layer,
      int rows,
      int[] active,
      Qwen35GroupedDecision group,
      SessionState state,
      BatchScratch batch) {
    int convDimension = config.gdnConvDim();
    int keyDimension = config.gdnKeyDim();
    int valueDimension = config.gdnValueDim();
    int valueHeads = config.gdnValueHeads();
    int headDimension = config.gdnHeadDim();
    projectBatched(
        batch.mixed, input, weights.queryKeyValue(), rows, state.scratch, batch.projectionScratch);
    projectBatched(
        batch.outputGate,
        input,
        weights.outputGate(),
        rows,
        state.scratch,
        batch.projectionScratch);
    dualProjectBatched(
        batch.beta,
        requireSeparateBetaAlpha(weights).beta(),
        batch.alpha,
        weights.alpha(),
        input,
        rows,
        state.scratch,
        batch.projectionScratch);

    int kernel = config.gdnConvKernel();
    for (int row = 0; row < rows; row++) {
      Qwen35GroupedDecision.Branch branch = group.branch(active[row]);
      int mixedBase = row * convDimension;
      causalDepthwiseConv1dSilu(
          batch.mixed,
          mixedBase,
          branch.convolutionHistory(layer),
          0,
          weights.convolution(),
          0,
          convDimension,
          kernel,
          batch.mixedView,
          branch.convolutionHistoryView(layer, batchedMatrixKernel),
          activationWeightViews == null ? null : activationWeightViews[layer].convolution());
      System.arraycopy(batch.mixed, mixedBase, batch.gdnQuery, row * keyDimension, keyDimension);
      System.arraycopy(
          batch.mixed, mixedBase + keyDimension, batch.gdnKey, row * keyDimension, keyDimension);
      System.arraycopy(
          batch.mixed,
          mixedBase + 2 * keyDimension,
          batch.gdnValue,
          row * valueDimension,
          valueDimension);
      int gateBase = row * valueHeads;
      sigmoidAndScaledSoftplus(
          batch.beta,
          gateBase,
          batch.alpha,
          gateBase,
          weights.timeStepBias(),
          0,
          weights.decay(),
          0,
          batch.logDecay,
          gateBase,
          valueHeads,
          batch.betaView,
          batch.alphaView,
          activationWeightViews == null ? null : activationWeightViews[layer].bias(),
          activationWeightViews == null ? null : activationWeightViews[layer].scale(),
          batch.logDecayView);
    }

    // One token per branch, each against its own state. The recurrence is what makes a question's
    // answer its own, so it is the one thing the group does not share.
    groupedRecurrence(layer, rows, active, group, batch);

    for (int row = 0; row < rows; row++) {
      int valueBase = row * valueDimension;
      for (int head = 0; head < valueHeads; head++) {
        int offset = valueBase + head * headDimension;
        TensorOps.rmsNorm(
            batch.recurrent,
            offset,
            batch.recurrent,
            offset,
            weights.outputNorm(),
            headDimension,
            config.rmsNormEpsilon());
      }
      swiGlu(
          batch.recurrent,
          valueBase,
          batch.outputGate,
          valueBase,
          batch.recurrent,
          valueBase,
          valueDimension,
          batch.recurrentView,
          batch.outputGateView,
          batch.recurrentView);
    }
    projectBatched(
        output, batch.recurrent, weights.output(), rows, state.scratch, batch.projectionScratch);
  }

  /**
   * Advances every active branch's recurrent state by one token.
   *
   * <p>Issued as one call rather than one per branch. A kernel asked to advance a single sequence
   * by a single token has nothing to spread across its threads and deliberately stays on the
   * caller, so asking N times in a row answered N questions on one core while every projection
   * around it used the whole machine. MEASURED 2026-09-24 on a Hetzner CCX33: twenty questions cost
   * 12.39 s grouped that way, and 10.79 s once the whole group went in one call. Handed the whole
   * group, the kernel has rows x heads independent recurrences.
   *
   * <p>{@code active} is also the row-to-slot table: questions of unequal length drop out as they
   * finish, so the rows still advancing are a scattered subset of the group's state slots.
   */
  private void groupedRecurrence(
      int layer, int rows, int[] active, Qwen35GroupedDecision group, BatchScratch batch) {
    int keyDimension = config.gdnKeyDim();
    int valueDimension = config.gdnValueDim();
    int valueHeads = config.gdnValueHeads();
    int headDimension = config.gdnHeadDim();
    float[] groupState = group.recurrentState(layer);
    if (batchedMatrixKernel.supportsGroupedGatedDeltaNet()
        && batchedMatrixKernel.supportsGatedDeltaNet(headDimension, headDimension)) {
      batchedMatrixKernel.groupedGatedDeltaNet(
          batch.gdnQuery,
          batch.gdnKey,
          batch.gdnValue,
          batch.logDecay,
          batch.beta,
          groupState,
          batch.recurrent,
          active,
          rows,
          group.groupSize(),
          config.gdnKeyHeads(),
          valueHeads,
          headDimension,
          headDimension);
      return;
    }
    // No grouped kernel: step each row into its own slot of the same array the kernel would have
    // written, so both paths address state identically and the parity test covers both.
    int elements = group.recurrentStateElements();
    float[] rowOutput = batch.rowRecurrent;
    for (int row = 0; row < rows; row++) {
      GatedDeltaNetRecurrence.forwardSlotInPlace(
          slice(batch.gdnQuery, row * keyDimension, keyDimension),
          slice(batch.gdnKey, row * keyDimension, keyDimension),
          slice(batch.gdnValue, row * valueDimension, valueDimension),
          slice(batch.logDecay, row * valueHeads, valueHeads),
          slice(batch.beta, row * valueHeads, valueHeads),
          groupState,
          active[row] * elements,
          rowOutput,
          batch.normalizedQuery,
          batch.normalizedKey,
          batch.memory,
          batch.delta,
          config.gdnKeyHeads(),
          valueHeads,
          headDimension,
          headDimension);
      System.arraycopy(rowOutput, 0, batch.recurrent, row * valueDimension, valueDimension);
    }
  }

  /** A copy of one row, because the recurrence entry point takes whole arrays rather than spans. */
  private static float[] slice(float[] source, int offset, int length) {
    float[] copy = new float[length];
    System.arraycopy(source, offset, copy, 0, length);
    return copy;
  }

  private Session requireSession(Session session) {
    Objects.requireNonNull(session, "session");
    if (session.owner != this) {
      throw new IllegalArgumentException("session belongs to a different Qwen3.5 graph");
    }
    if (session.consumed) throw new IllegalStateException("session was consumed by freezePrefix");
    return session;
  }

  private static void requireSequentialPosition(Session session, int position) {
    if (position != session.checkpoint) {
      throw new IllegalArgumentException(
          "position must be sequential: expected " + session.checkpoint + ", got " + position);
    }
  }

  private static boolean prefixMatches(int[] tokens, int[] expectedPrefix) {
    for (int index = 0; index < expectedPrefix.length; index++) {
      if (tokens[index] != expectedPrefix[index]) {
        return false;
      }
    }
    return true;
  }

  private static float[][] copyLinearState(float[][] source) {
    float[][] copy = new float[source.length][];
    for (int layer = 0; layer < source.length; layer++) {
      copy[layer] = source[layer] == null ? null : source[layer].clone();
    }
    return copy;
  }

  private static void copyLinearState(float[][] source, float[][] destination) {
    for (int layer = 0; layer < source.length; layer++) {
      if (source[layer] != null) {
        System.arraycopy(source[layer], 0, destination[layer], 0, source[layer].length);
      }
    }
  }

  private static long linearStateBytes(float[][] state) {
    long bytes = 0L;
    for (float[] layer : state) {
      if (layer != null) {
        bytes = Math.addExact(bytes, Math.multiplyExact((long) layer.length, Float.BYTES));
      }
    }
    return bytes;
  }

  private float[] forwardToken(int token, int position, SessionState session) {
    int embeddingDimension = config.embeddingDim();
    TokenScratch scratch = session.tokenScratch;
    scratch.clear();
    float[] state = scratch.state;
    float[] normalized = scratch.normalized;
    float[] projected = scratch.projected;
    float[] memoryContribution = scratch.memoryContribution;
    float[] ffnGate = scratch.ffnGate;
    FloatArrayView ffnGateView = scratch.ffnGateView;
    float[] ffnUp = scratch.ffnUp;
    FloatArrayView ffnUpView = scratch.ffnUpView;
    float[] ffn = scratch.ffn;
    FloatArrayView ffnView = scratch.ffnView;
    MoeScratch moeScratch = scratch.moeScratch;
    weights.embedToken(token, state);

    for (int layerIndex = 0; layerIndex < config.numLayers(); layerIndex++) {
      Layer layer = weights.layer(layerIndex);
      TensorOps.rmsNorm(
          normalized, state, layer.attentionNorm(), embeddingDimension, config.rmsNormEpsilon());
      if (config.usesFullAttention(layerIndex)) {
        fullAttention(
            projected,
            normalized,
            layer.fullAttention(),
            position,
            session,
            layerIndex,
            session.scratch);
        if (memory != null) {
          // Two details the tensor names do not show, both taken from the reference decoder.
          // The memory module reads the *pre-norm* residual, not the block's normed input: it
          // owns a memory.input_norm and applies it itself, so feeding it `normalized` would
          // normalise twice. And its output joins the attention output before the residual add,
          // not after, so the two share one residual rather than stacking.
          rotary.prepare(position);
          memory
              .layer(layerIndex)
              .forward(
                  state,
                  position,
                  head -> rotary.apply(head, 0, true),
                  session.memoryBanks[layerIndex],
                  memoryContribution);
          add(projected, memoryContribution);
        }
      } else {
        gatedDeltaNet(projected, normalized, layer.gatedDeltaNet(), layerIndex, session);
      }
      add(state, projected);

      TensorOps.rmsNorm(
          normalized,
          state,
          layer.postAttentionNorm(),
          embeddingDimension,
          config.rmsNormEpsilon());
      if (layer.moe() != null) {
        routedFeedForward(projected, normalized, layer.moe(), moeScratch, session.scratch);
      } else {
        dualProject(ffnGate, layer.ffnGate(), ffnUp, layer.ffnUp(), normalized, session.scratch);
        swiGlu(ffn, 0, ffnGate, 0, ffnUp, 0, config.hiddenDim(), ffnView, ffnGateView, ffnUpView);
        project(projected, ffn, layer.ffnDown(), session.scratch);
      }
      add(state, projected);
    }

    return state;
  }

  /**
   * Routed feed-forward: the top-k experts this token selected, plus an always-on shared expert.
   *
   * <p>Follows llama.cpp's {@code build_moe_ffn} as this family configures it. Three choices there
   * are not visible from the tensor names and are worth stating, because each has a plausible wrong
   * reading:
   *
   * <ul>
   *   <li><b>No expert-weight scale.</b> The reference multiplies the routing weights by {@code
   *       expert_weights_scale} only under {@code if (w_scale != 0.0f && w_scale != 1.0f)}. This
   *       family leaves the key unset, so the default 0.0 means <i>no scaling</i> rather than
   *       multiplying everything by zero.
   *   <li><b>The selected weights are renormalised</b> ({@code norm_w}), which {@link
   *       ExpertRouting#selectExperts} does by softmaxing over the selected logits alone.
   *   <li><b>The shared expert's gate is one scalar per token.</b> {@code ffn_gate_inp_shexp} is a
   *       single row over the embedding, and its sigmoid scales the whole shared contribution --
   *       not a per-channel gate, which a vector-shaped reading of the name would produce.
   * </ul>
   */
  private void routedFeedForward(
      float[] output,
      float[] normalized,
      MoeFeedForward moe,
      MoeScratch moeScratch,
      ProjectionScratch scratch) {
    int dimension = config.embeddingDim();
    project(moeScratch.routerLogits, normalized, moe.router(), scratch);
    ExpertRouting.selectExperts(
        moeScratch.routerLogits,
        config.numExperts(),
        config.numExpertsUsed(),
        moeScratch.selected,
        moeScratch.routingWeights);

    Arrays.fill(output, 0, dimension, 0.0f);
    for (int slot = 0; slot < config.numExpertsUsed(); slot++) {
      int expert = moeScratch.selected[slot];
      dualProject(
          moeScratch.expertGate,
          moe.gate()[expert],
          moeScratch.expertUp,
          moe.up()[expert],
          normalized,
          scratch);
      swiGlu(
          moeScratch.expertActivated,
          0,
          moeScratch.expertGate,
          0,
          moeScratch.expertUp,
          0,
          config.expertHiddenDim(),
          moeScratch.expertActivatedView,
          moeScratch.expertGateView,
          moeScratch.expertUpView);
      project(moeScratch.contribution, moeScratch.expertActivated, moe.down()[expert], scratch);
      accumulateScaled(output, moeScratch.contribution, moeScratch.routingWeights[slot], dimension);
    }

    project(moeScratch.sharedScore, normalized, moe.sharedGate(), scratch);
    float sharedWeight = 1.0f / (1.0f + (float) Math.exp(-moeScratch.sharedScore[0]));
    dualProject(
        moeScratch.sharedGate,
        moe.sharedGateProjection(),
        moeScratch.sharedUp,
        moe.sharedUpProjection(),
        normalized,
        scratch);
    swiGlu(
        moeScratch.sharedActivated,
        0,
        moeScratch.sharedGate,
        0,
        moeScratch.sharedUp,
        0,
        config.sharedExpertHiddenDim(),
        moeScratch.sharedActivatedView,
        moeScratch.sharedGateView,
        moeScratch.sharedUpView);
    project(
        moeScratch.contribution, moeScratch.sharedActivated, moe.sharedDownProjection(), scratch);
    accumulateScaled(output, moeScratch.contribution, sharedWeight, dimension);
  }

  private static void accumulateScaled(float[] target, float[] source, float weight, int length) {
    for (int index = 0; index < length; index++) {
      target[index] += weight * source[index];
    }
  }

  /** Buffers for one routed feed-forward, allocated per token rather than per layer. */
  private static final class MoeScratch {
    private final float[] routerLogits;
    private final int[] selected;
    private final float[] routingWeights;
    private final float[] expertGate;
    private final FloatArrayView expertGateView;
    private final float[] expertUp;
    private final FloatArrayView expertUpView;
    private final float[] expertActivated;
    private final FloatArrayView expertActivatedView;
    private final float[] sharedScore;
    private final float[] sharedGate;
    private final FloatArrayView sharedGateView;
    private final float[] sharedUp;
    private final FloatArrayView sharedUpView;
    private final float[] sharedActivated;
    private final FloatArrayView sharedActivatedView;
    private final float[] contribution;

    private MoeScratch(Qwen35Config config, GgufBatchedMatrixKernel kernel) {
      routerLogits = new float[config.numExperts()];
      selected = new int[config.numExpertsUsed()];
      routingWeights = new float[config.numExpertsUsed()];
      expertGate = new float[config.expertHiddenDim()];
      expertGateView = kernel.prepareFloatArray(expertGate);
      expertUp = new float[config.expertHiddenDim()];
      expertUpView = kernel.prepareFloatArray(expertUp);
      expertActivated = new float[config.expertHiddenDim()];
      expertActivatedView = kernel.prepareFloatArray(expertActivated);
      sharedScore = new float[1];
      sharedGate = new float[config.sharedExpertHiddenDim()];
      sharedGateView = kernel.prepareFloatArray(sharedGate);
      sharedUp = new float[config.sharedExpertHiddenDim()];
      sharedUpView = kernel.prepareFloatArray(sharedUp);
      sharedActivated = new float[config.sharedExpertHiddenDim()];
      sharedActivatedView = kernel.prepareFloatArray(sharedActivated);
      contribution = new float[config.embeddingDim()];
    }
  }

  private void executePrefillBatch(Session session, int[] tokens, int tokenOffset, int batchSize) {
    SessionState sessionState = session.state;
    BatchScratch batch = sessionState.batchScratch;
    int dimension = config.embeddingDim();
    int startPosition = session.checkpoint;
    // Grown once for the whole batch: every row below writes its key and value at its own
    // position, and the batch attends across all of them.
    sessionState.ensureCapacity(Math.addExact(startPosition, batchSize));
    for (int index = 0; index < batchSize; index++) {
      weights.embedToken(tokens[tokenOffset + index], batch.rowState);
      System.arraycopy(batch.rowState, 0, batch.state, index * dimension, dimension);
    }

    for (int layerIndex = 0; layerIndex < config.numLayers(); layerIndex++) {
      Layer layer = weights.layer(layerIndex);
      normalizeBatch(batch.normalized, batch.state, batchSize, dimension, layer.attentionNorm());
      if (config.usesFullAttention(layerIndex)) {
        fullAttentionBatched(
            batch.projected,
            batch.normalized,
            layer.fullAttention(),
            layerIndex,
            startPosition,
            batchSize,
            sessionState,
            batch);
        if (memory != null) {
          memoryBatched(layerIndex, startPosition, batchSize, dimension, sessionState, batch);
        }
      } else {
        gatedDeltaNetBatched(
            batch.projected,
            batch.normalized,
            layer.gatedDeltaNet(),
            layerIndex,
            batchSize,
            sessionState,
            batch);
      }
      addBatch(batch.state, batch.projected, batchSize * dimension);

      normalizeBatch(
          batch.normalized, batch.state, batchSize, dimension, layer.postAttentionNorm());
      dualProjectBatched(
          batch.ffnGate,
          layer.ffnGate(),
          batch.ffnUp,
          layer.ffnUp(),
          batch.normalized,
          batchSize,
          sessionState.scratch,
          batch.projectionScratch);
      for (int index = 0; index < batchSize; index++) {
        int offset = index * config.hiddenDim();
        swiGlu(
            batch.ffn,
            offset,
            batch.ffnGate,
            offset,
            batch.ffnUp,
            offset,
            config.hiddenDim(),
            batch.ffnView,
            batch.ffnGateView,
            batch.ffnUpView);
      }
      projectBatched(
          batch.projected,
          batch.ffn,
          layer.ffnDown(),
          batchSize,
          sessionState.scratch,
          batch.projectionScratch);
      addBatch(batch.state, batch.projected, batchSize * dimension);
    }

    for (int index = 0; index < batchSize; index++) {
      session.retain(startPosition + index, tokens[tokenOffset + index]);
    }
    session.checkpoint += batchSize;
  }

  /**
   * Adds each row's memory contribution to the batch's attention output.
   *
   * <p>Row by row, and that is not a missed optimisation. Each token reads the bank before writing
   * to it, and a write can trigger the commit that changes what later tokens read, so the rows of
   * one batch are ordered with respect to each other. What batching buys here is the backbone: the
   * projections, the feed-forward and the recurrence all run over the whole batch, and only this
   * part stays sequential.
   *
   * <p>Reads {@code batch.state}, the pre-norm residual, not {@code batch.normalized}: the memory
   * module applies its own {@code memory.input_norm}. Adds into {@code batch.projected} so the
   * contribution shares the attention output's residual rather than stacking on top of it.
   */
  private void memoryBatched(
      int layerIndex,
      int startPosition,
      int batchSize,
      int dimension,
      SessionState session,
      BatchScratch batch) {
    EdgeRockMemoryLayer memoryLayer = memory.layer(layerIndex);
    MemoryBank bank = session.memoryBanks[layerIndex];
    for (int index = 0; index < batchSize; index++) {
      int position = startPosition + index;
      int offset = index * dimension;
      System.arraycopy(batch.state, offset, batch.memoryHidden, 0, dimension);
      rotary.prepare(position);
      memoryLayer.forward(
          batch.memoryHidden,
          position,
          head -> rotary.apply(head, 0, true),
          bank,
          batch.memoryContribution);
      for (int lane = 0; lane < dimension; lane++) {
        batch.projected[offset + lane] += batch.memoryContribution[lane];
      }
    }
  }

  private void fullAttentionBatched(
      float[] output,
      float[] input,
      FullAttention weights,
      int layer,
      int startPosition,
      int batchSize,
      SessionState session,
      BatchScratch batch) {
    int headDimension = config.attentionHeadDim();
    int queryHeads = config.numHeads();
    int kvHeads = config.numKvHeads();
    int queryDimension = config.attentionQueryDim();
    int keyDimension = config.attentionKeyDim();
    tripleProjectBatched(
        batch.queryGate,
        weights.queryGate(),
        batch.key,
        weights.key(),
        batch.value,
        weights.value(),
        input,
        batchSize,
        session.scratch,
        batch.projectionScratch);

    rotary.prepareBatch(startPosition, batchSize);
    for (int token = 0; token < batchSize; token++) {
      int queryGateBase = token * 2 * queryDimension;
      int queryBase = token * queryDimension;
      int keyBase = token * keyDimension;
      for (int head = 0; head < queryHeads; head++) {
        int source = queryGateBase + head * 2 * headDimension;
        int destination = queryBase + head * headDimension;
        System.arraycopy(batch.queryGate, source, batch.query, destination, headDimension);
        TensorOps.rmsNorm(
            batch.query,
            destination,
            batch.query,
            destination,
            weights.queryNorm(),
            headDimension,
            config.rmsNormEpsilon());
        rotary.applyBatch(batch.query, destination, token, true);
      }
      for (int head = 0; head < kvHeads; head++) {
        int offset = keyBase + head * headDimension;
        TensorOps.rmsNorm(
            batch.key,
            offset,
            batch.key,
            offset,
            weights.keyNorm(),
            headDimension,
            config.rmsNormEpsilon());
        rotary.applyBatch(batch.key, offset, token, true);
      }
      int position = startPosition + token;
      System.arraycopy(
          batch.key,
          keyBase,
          session.keys[layer],
          (position - session.prefixLength()) * keyDimension,
          keyDimension);
      System.arraycopy(
          batch.value,
          keyBase,
          session.values[layer],
          (position - session.prefixLength()) * keyDimension,
          keyDimension);
    }

    int queriesPerKvHead = queryHeads / kvHeads;
    float scale = (float) (1.0 / Math.sqrt(headDimension));
    for (int token = 0; token < batchSize; token++) {
      int position = startPosition + token;
      int queryBase = token * queryDimension;
      int queryGateBase = token * 2 * queryDimension;
      // Per row, because each row sits at its own position and so has its own window. Same
      // mechanism as the single-token path: the key cache is contiguous in position, so the
      // window is a shifted base offset and attendHead is unchanged.
      int firstVisible = firstVisiblePosition(position, config.attentionWindow());
      int visiblePositions = position - firstVisible + 1;
      for (int head = 0; head < queryHeads; head++) {
        int kvHead = head / queriesPerKvHead;
        int queryOffset = queryBase + head * headDimension;
        int gate = queryGateBase + head * 2 * headDimension + headDimension;
        attendSessionHead(
            batch.attended,
            queryOffset,
            batch.query,
            queryOffset,
            session,
            layer,
            kvHead * headDimension,
            firstVisible,
            batch.queryGate,
            gate,
            batch.attentionScores,
            visiblePositions,
            headDimension,
            scale);
      }
    }
    projectBatched(
        output,
        batch.attended,
        weights.output(),
        batchSize,
        session.scratch,
        batch.projectionScratch);
  }

  private void gatedDeltaNetBatched(
      float[] output,
      float[] input,
      GatedDeltaNet weights,
      int layer,
      int batchSize,
      SessionState session,
      BatchScratch batch) {
    int convDimension = config.gdnConvDim();
    int keyDimension = config.gdnKeyDim();
    int valueDimension = config.gdnValueDim();
    int valueHeads = config.gdnValueHeads();
    int headDimension = config.gdnHeadDim();
    projectBatched(
        batch.mixed,
        input,
        weights.queryKeyValue(),
        batchSize,
        session.scratch,
        batch.projectionScratch);
    projectBatched(
        batch.outputGate,
        input,
        weights.outputGate(),
        batchSize,
        session.scratch,
        batch.projectionScratch);
    dualProjectBatched(
        batch.beta,
        requireSeparateBetaAlpha(weights).beta(),
        batch.alpha,
        weights.alpha(),
        input,
        batchSize,
        session.scratch,
        batch.projectionScratch);

    int kernel = config.gdnConvKernel();
    float[] history = session.convolutionHistory[layer];
    for (int token = 0; token < batchSize; token++) {
      int mixedBase = token * convDimension;
      causalDepthwiseConv1dSilu(
          batch.mixed,
          mixedBase,
          history,
          0,
          weights.convolution(),
          0,
          convDimension,
          kernel,
          batch.mixedView,
          session.convolutionHistoryViews == null ? null : session.convolutionHistoryViews[layer],
          activationWeightViews == null ? null : activationWeightViews[layer].convolution());
      System.arraycopy(batch.mixed, mixedBase, batch.gdnQuery, token * keyDimension, keyDimension);
      System.arraycopy(
          batch.mixed, mixedBase + keyDimension, batch.gdnKey, token * keyDimension, keyDimension);
      System.arraycopy(
          batch.mixed,
          mixedBase + 2 * keyDimension,
          batch.gdnValue,
          token * valueDimension,
          valueDimension);
      int gateBase = token * valueHeads;
      sigmoidAndScaledSoftplus(
          batch.beta,
          gateBase,
          batch.alpha,
          gateBase,
          weights.timeStepBias(),
          0,
          weights.decay(),
          0,
          batch.logDecay,
          gateBase,
          valueHeads,
          batch.betaView,
          batch.alphaView,
          activationWeightViews == null ? null : activationWeightViews[layer].bias(),
          activationWeightViews == null ? null : activationWeightViews[layer].scale(),
          batch.logDecayView);
    }

    applyGatedDeltaNetRecurrence(
        batch.gdnQuery,
        batch.gdnKey,
        batch.gdnValue,
        batch.logDecay,
        batch.beta,
        session.recurrentState[layer],
        batch.recurrent,
        batch.normalizedQuery,
        batch.normalizedKey,
        batch.memory,
        batch.delta,
        batchSize,
        config.gdnKeyHeads(),
        valueHeads,
        headDimension,
        headDimension);
    for (int token = 0; token < batchSize; token++) {
      int valueBase = token * valueDimension;
      for (int head = 0; head < valueHeads; head++) {
        int offset = valueBase + head * headDimension;
        TensorOps.rmsNorm(
            batch.recurrent,
            offset,
            batch.recurrent,
            offset,
            weights.outputNorm(),
            headDimension,
            config.rmsNormEpsilon());
      }
      swiGlu(
          batch.recurrent,
          valueBase,
          batch.outputGate,
          valueBase,
          batch.recurrent,
          valueBase,
          valueDimension,
          batch.recurrentView,
          batch.outputGateView,
          batch.recurrentView);
    }
    projectBatched(
        output,
        batch.recurrent,
        weights.output(),
        batchSize,
        session.scratch,
        batch.projectionScratch);
  }

  private void fullAttention(
      float[] output,
      float[] input,
      FullAttention weights,
      int position,
      SessionState session,
      int layer,
      ProjectionScratch scratch) {
    int headDimension = config.attentionHeadDim();
    int queryHeads = config.numHeads();
    int kvHeads = config.numKvHeads();
    int queryDimension = config.attentionQueryDim();
    float[] queryGate = new float[2 * queryDimension];
    float[] query = new float[queryDimension];
    float[] key = new float[config.attentionKeyDim()];
    float[] value = new float[config.attentionKeyDim()];
    float[] attended = new float[queryDimension];
    tripleProject(
        queryGate, weights.queryGate(), key, weights.key(), value, weights.value(), input, scratch);

    for (int head = 0; head < queryHeads; head++) {
      int sourceOffset = head * 2 * headDimension;
      int queryOffset = head * headDimension;
      System.arraycopy(queryGate, sourceOffset, query, queryOffset, headDimension);
      TensorOps.rmsNorm(
          query,
          queryOffset,
          query,
          queryOffset,
          weights.queryNorm(),
          headDimension,
          config.rmsNormEpsilon());
    }
    for (int head = 0; head < kvHeads; head++) {
      int keyOffset = head * headDimension;
      TensorOps.rmsNorm(
          key,
          keyOffset,
          key,
          keyOffset,
          weights.keyNorm(),
          headDimension,
          config.rmsNormEpsilon());
    }

    rotary.prepare(position);
    for (int head = 0; head < queryHeads; head++) {
      rotary.apply(query, head * headDimension, true);
    }
    for (int head = 0; head < kvHeads; head++) {
      rotary.apply(key, head * headDimension, true);
    }
    System.arraycopy(
        key, 0, session.keys[layer], (position - session.prefixLength()) * key.length, key.length);
    System.arraycopy(
        value,
        0,
        session.values[layer],
        (position - session.prefixLength()) * value.length,
        value.length);

    int queriesPerKvHead = queryHeads / kvHeads;
    float scale = (float) (1.0 / Math.sqrt(headDimension));
    // A sliding window is a shifted base offset, not a new kernel: the cache is contiguous in
    // position with a fixed stride, so dropping the positions before the window means starting
    // the same walk further in. attendHead therefore needs no window of its own. A width of 0
    // means "attend to everything", which is what the three Qwen3.5 architectures publish.
    int firstVisible = firstVisiblePosition(position, config.attentionWindow());
    int visiblePositions = position - firstVisible + 1;
    float[] scores = new float[visiblePositions];
    for (int head = 0; head < queryHeads; head++) {
      int kvHead = head / queriesPerKvHead;
      int queryOffset = head * headDimension;
      int destination = head * headDimension;
      int gate = head * 2 * headDimension + headDimension;
      attendSessionHead(
          attended,
          destination,
          query,
          queryOffset,
          session,
          layer,
          kvHead * headDimension,
          firstVisible,
          queryGate,
          gate,
          scores,
          visiblePositions,
          headDimension,
          scale);
    }
    project(output, attended, weights.output(), scratch);
  }

  /**
   * The earliest position a query at {@code position} may attend to.
   *
   * <p>The span is inclusive of both ends, so a window of w ending at p starts at p - w + 1 and
   * covers exactly w positions once the sequence is longer than the window. A width of 0 means
   * unwindowed. Separated out and tested directly because the caller turns this into a base offset
   * into the key cache, where an off-by-one does not fail -- it attends to the wrong tokens.
   */
  static int firstVisiblePosition(int position, int window) {
    if (position < 0) {
      throw new IllegalArgumentException("position must be >= 0: " + position);
    }
    if (window < 0) {
      throw new IllegalArgumentException("window must be >= 0: " + window);
    }
    return window == 0 ? 0 : Math.max(0, position - window + 1);
  }

  static void attendHead(
      float[] output,
      int outputOffset,
      float[] query,
      int queryOffset,
      float[] keyCache,
      int firstKeyOffset,
      int keyStride,
      float[] valueCache,
      int firstValueOffset,
      int valueStride,
      float[] gate,
      int gateOffset,
      float[] scores,
      int visiblePositions,
      int headDimension,
      float scale) {
    attendHead(
        output,
        outputOffset,
        query,
        queryOffset,
        keyCache,
        firstKeyOffset,
        keyStride,
        valueCache,
        firstValueOffset,
        valueStride,
        gate,
        gateOffset,
        scores,
        visiblePositions,
        headDimension,
        scale,
        null,
        0,
        0,
        0,
        0);
  }

  private static void attendSessionHead(
      float[] output,
      int outputOffset,
      float[] query,
      int queryOffset,
      SessionState session,
      int layer,
      int headOffset,
      int firstVisible,
      float[] gate,
      int gateOffset,
      float[] scores,
      int visiblePositions,
      int headDimension,
      float scale) {
    int base = session.prefixLength();
    int sharedPositions = Math.min(visiblePositions, Math.max(0, base - firstVisible));
    int stride = session.config.attentionKeyDim();
    int suffixOffset = headOffset + Math.max(0, firstVisible - base) * stride;
    attendHead(
        output,
        outputOffset,
        query,
        queryOffset,
        session.keys[layer],
        suffixOffset,
        stride,
        session.values[layer],
        suffixOffset,
        stride,
        gate,
        gateOffset,
        scores,
        visiblePositions,
        headDimension,
        scale,
        session.prefix,
        layer,
        headOffset,
        firstVisible,
        sharedPositions);
  }

  private static void attendHead(
      float[] output,
      int outputOffset,
      float[] query,
      int queryOffset,
      float[] keyCache,
      int firstKeyOffset,
      int keyStride,
      float[] valueCache,
      int firstValueOffset,
      int valueStride,
      float[] gate,
      int gateOffset,
      float[] scores,
      int visiblePositions,
      int headDimension,
      float scale,
      Qwen35Checkpoint prefix,
      int layer,
      int headOffset,
      int firstVisible,
      int sharedPositions) {
    for (int position = 0; position < visiblePositions; position++) {
      int segment = position < sharedPositions ? prefix.segmentAt(firstVisible + position) : -1;
      scores[position] =
          VectorUtil.dotProduct(
                  query,
                  queryOffset,
                  segment >= 0 ? prefix.keys(segment, layer) : keyCache,
                  segment >= 0
                      ? headOffset
                          + (firstVisible + position - prefix.segmentStart(segment)) * keyStride
                      : firstKeyOffset + (position - sharedPositions) * keyStride,
                  headDimension)
              * scale;
    }
    TensorOps.softmax(scores, 0, visiblePositions);
    Arrays.fill(output, outputOffset, outputOffset + headDimension, 0.0f);
    for (int position = 0; position < visiblePositions; position++) {
      int segment = position < sharedPositions ? prefix.segmentAt(firstVisible + position) : -1;
      VectorUtil.addScaledInPlace(
          output,
          outputOffset,
          segment >= 0 ? prefix.values(segment, layer) : valueCache,
          segment >= 0
              ? headOffset + (firstVisible + position - prefix.segmentStart(segment)) * valueStride
              : firstValueOffset + (position - sharedPositions) * valueStride,
          headDimension,
          scores[position]);
    }
    for (int column = 0; column < headDimension; column++) {
      output[outputOffset + column] *= sigmoid(gate[gateOffset + column]);
    }
  }

  /**
   * The batched paths project one matrix over many rows and have no fused split.
   *
   * <p>Unreachable today -- every model that fuses beta and alpha is also routed, and a routed
   * model is clamped to the single-token path -- but a null {@code beta} would otherwise surface as
   * a NullPointerException from inside a kernel if that ever stopped being true.
   */
  private static GatedDeltaNet requireSeparateBetaAlpha(GatedDeltaNet weights) {
    if (weights.betaAlpha() != null) {
      throw new UnsupportedOperationException(
          "a fused ssm_ba Gated DeltaNet is implemented on the single-token path only");
    }
    return weights;
  }

  /**
   * Projects the fused {@code ssm_ba} and splits it into beta and alpha.
   *
   * <p>The packing is <b>interleaved by key-head group</b>, not two contiguous halves, and that is
   * the whole reason this is a method rather than two slices. The reference reshapes the {@code 2 *
   * n_value_heads} outputs to {@code [2 * group, n_key_heads]} -- where {@code group} is the number
   * of value heads per key head -- and then takes beta as the first {@code group} entries of each
   * column and alpha as the next {@code group}. So for 32 value heads over 16 key heads the 64 rows
   * read {@code [b, b, a, a]} sixteen times over, and reading the first 32 as beta would pair every
   * value head with the wrong parameter while still producing finite, plausible output.
   *
   * <p>Projected through the same quantized kernel as everything else and split afterwards, rather
   * than de-interleaved into two matrices at load time: a gather would have to dequantize the
   * K-quant rows to do it, which would silently move this one projection onto a different precision
   * path from the rest of the model.
   */
  private void projectFusedBetaAlpha(
      float[] beta,
      float[] alpha,
      Matrix betaAlpha,
      float[] input,
      GatedDeltaNetScratch workspace,
      ProjectionScratch scratch) {
    float[] fused = workspace.betaAlpha;
    project(fused, input, betaAlpha, scratch);
    int keyHeads = config.gdnKeyHeads();
    int group = config.gdnValueHeads() / keyHeads;
    for (int keyHead = 0; keyHead < keyHeads; keyHead++) {
      int source = keyHead * 2 * group;
      int destination = keyHead * group;
      for (int index = 0; index < group; index++) {
        beta[destination + index] = fused[source + index];
        alpha[destination + index] = fused[source + group + index];
      }
    }
  }

  private void gatedDeltaNet(
      float[] output, float[] input, GatedDeltaNet weights, int layer, SessionState session) {
    int convDimension = config.gdnConvDim();
    int keyDimension = config.gdnKeyDim();
    int valueDimension = config.gdnValueDim();
    int heads = config.gdnValueHeads();
    int headDimension = config.gdnHeadDim();
    GatedDeltaNetScratch workspace = session.gatedDeltaNetScratch;
    float[] mixed = workspace.mixed;
    float[] outputGate = workspace.outputGate;
    float[] beta = workspace.beta;
    float[] alpha = workspace.alpha;
    project(mixed, input, weights.queryKeyValue(), session.scratch);
    project(outputGate, input, weights.outputGate(), session.scratch);
    if (weights.betaAlpha() != null) {
      projectFusedBetaAlpha(beta, alpha, weights.betaAlpha(), input, workspace, session.scratch);
    } else {
      dualProject(beta, weights.beta(), alpha, weights.alpha(), input, session.scratch);
    }

    int kernel = config.gdnConvKernel();
    float[] history = session.convolutionHistory[layer];
    causalDepthwiseConv1dSilu(
        mixed,
        0,
        history,
        0,
        weights.convolution(),
        0,
        convDimension,
        kernel,
        workspace.mixedView,
        session.convolutionHistoryViews == null ? null : session.convolutionHistoryViews[layer],
        activationWeightViews == null ? null : activationWeightViews[layer].convolution());
    float[] query = workspace.query;
    float[] key = workspace.key;
    float[] value = workspace.value;
    System.arraycopy(mixed, 0, query, 0, keyDimension);
    System.arraycopy(mixed, keyDimension, key, 0, keyDimension);
    System.arraycopy(mixed, 2 * keyDimension, value, 0, valueDimension);
    float[] logDecay = workspace.logDecay;
    sigmoidAndScaledSoftplus(
        beta,
        0,
        alpha,
        0,
        weights.timeStepBias(),
        0,
        weights.decay(),
        0,
        logDecay,
        0,
        heads,
        workspace.betaView,
        workspace.alphaView,
        activationWeightViews == null ? null : activationWeightViews[layer].bias(),
        activationWeightViews == null ? null : activationWeightViews[layer].scale(),
        workspace.logDecayView);

    float[] recurrent = workspace.recurrent;
    applyGatedDeltaNetRecurrence(
        query,
        key,
        value,
        logDecay,
        beta,
        session.recurrentState[layer],
        recurrent,
        workspace.normalizedQuery,
        workspace.normalizedKey,
        workspace.memory,
        workspace.delta,
        1,
        config.gdnKeyHeads(),
        heads,
        headDimension,
        headDimension);
    for (int head = 0; head < heads; head++) {
      int offset = head * headDimension;
      TensorOps.rmsNorm(
          recurrent,
          offset,
          recurrent,
          offset,
          weights.outputNorm(),
          headDimension,
          config.rmsNormEpsilon());
    }
    swiGlu(
        recurrent,
        0,
        outputGate,
        0,
        recurrent,
        0,
        valueDimension,
        workspace.recurrentView,
        workspace.outputGateView,
        workspace.recurrentView);
    project(output, recurrent, weights.output(), session.scratch);
  }

  private void sigmoidAndScaledSoftplus(
      float[] sigmoid,
      int sigmoidAt,
      float[] softplus,
      int softplusAt,
      float[] bias,
      int biasAt,
      float[] scale,
      int scaleAt,
      float[] out,
      int outAt,
      int length,
      FloatArrayView sigmoidView,
      FloatArrayView softplusView,
      FloatArrayView biasView,
      FloatArrayView scaleView,
      FloatArrayView outView) {
    boolean accepted =
        sigmoidView != null
                && softplusView != null
                && biasView != null
                && scaleView != null
                && outView != null
            ? batchedMatrixKernel.trySigmoidAndScaledSoftplus(
                sigmoidView,
                sigmoidAt,
                softplusView,
                softplusAt,
                biasView,
                biasAt,
                scaleView,
                scaleAt,
                outView,
                outAt,
                length)
            : batchedMatrixKernel.trySigmoidAndScaledSoftplus(
                sigmoid,
                sigmoidAt,
                softplus,
                softplusAt,
                bias,
                biasAt,
                scale,
                scaleAt,
                out,
                outAt,
                length);
    if (!accepted) {
      VectorUtil.sigmoidAndScaledSoftplus(
          sigmoid,
          sigmoidAt,
          softplus,
          softplusAt,
          bias,
          biasAt,
          scale,
          scaleAt,
          out,
          outAt,
          length);
    }
  }

  private void causalDepthwiseConv1dSilu(
      float[] values,
      int valuesAt,
      float[] history,
      int historyAt,
      float[] weights,
      int weightsAt,
      int channels,
      int kernel,
      FloatArrayView valuesView,
      FloatArrayView historyView,
      FloatArrayView weightsView) {
    boolean accepted =
        valuesView != null && historyView != null && weightsView != null
            ? batchedMatrixKernel.tryCausalDepthwiseConv1dSilu(
                valuesView,
                valuesAt,
                historyView,
                historyAt,
                weightsView,
                weightsAt,
                channels,
                kernel)
            : batchedMatrixKernel.tryCausalDepthwiseConv1dSilu(
                values, valuesAt, history, historyAt, weights, weightsAt, channels, kernel);
    if (!accepted) {
      VectorUtil.causalDepthwiseConv1dSilu(
          values, valuesAt, history, historyAt, weights, weightsAt, channels, kernel);
    }
  }

  private void swiGlu(
      float[] out,
      int outAt,
      float[] gate,
      int gateAt,
      float[] up,
      int upAt,
      int length,
      FloatArrayView outView,
      FloatArrayView gateView,
      FloatArrayView upView) {
    boolean accepted =
        outView != null && gateView != null && upView != null
            ? batchedMatrixKernel.trySwiGlu(outView, outAt, gateView, gateAt, upView, upAt, length)
            : batchedMatrixKernel.trySwiGlu(out, outAt, gate, gateAt, up, upAt, length);
    if (!accepted) {
      VectorUtil.swiGlu(out, outAt, gate, gateAt, up, upAt, length);
    }
  }

  private void applyGatedDeltaNetRecurrence(
      float[] query,
      float[] key,
      float[] value,
      float[] logDecay,
      float[] beta,
      float[] state,
      float[] output,
      float[] normalizedQuery,
      float[] normalizedKey,
      float[] memory,
      float[] delta,
      int tokenCount,
      int keyHeadCount,
      int valueHeadCount,
      int keyDimension,
      int valueDimension) {
    int recurrenceKeyHeads = keyHeadCount;
    if (config.gdnValueHeadsGrouped() && keyHeadCount != valueHeadCount) {
      // Qwen3-Next: value head v reads key head v / group. Expand query and key to one head per
      // value head, as llama.cpp does, so every kernel below maps heads one to one rather than
      // applying the tiled v % keyHeads broadcast that Qwen3.5's converted order relies on.
      GatedDeltaNetRecurrence.repeatInterleaveKeyHeads(
          query, tokenCount, keyHeadCount, valueHeadCount, keyDimension);
      GatedDeltaNetRecurrence.repeatInterleaveKeyHeads(
          key, tokenCount, keyHeadCount, valueHeadCount, keyDimension);
      recurrenceKeyHeads = valueHeadCount;
    }
    if (batchedMatrixKernel.supportsGatedDeltaNet(keyDimension, valueDimension)) {
      batchedMatrixKernel.gatedDeltaNet(
          query,
          key,
          value,
          logDecay,
          beta,
          state,
          output,
          tokenCount,
          recurrenceKeyHeads,
          valueHeadCount,
          keyDimension,
          valueDimension);
      return;
    }
    if (batchedMatrixKernel != GgufBatchedMatrixKernel.none()) {
      PerformanceCliffs.report(
          PerformanceCliff.NATIVE_GATED_DELTA_NET_UNAVAILABLE,
          "architecture=qwen35, kernel=" + batchedMatrixKernel.implementation());
    }
    if (tokenCount == 1) {
      GatedDeltaNetRecurrence.forwardInPlace(
          query,
          key,
          value,
          logDecay,
          beta,
          state,
          output,
          normalizedQuery,
          normalizedKey,
          memory,
          delta,
          tokenCount,
          recurrenceKeyHeads,
          valueHeadCount,
          keyDimension,
          valueDimension);
      return;
    }
    GatedDeltaNetRecurrence.forwardPrefixInPlace(
        query,
        key,
        value,
        logDecay,
        beta,
        state,
        output,
        normalizedQuery,
        normalizedKey,
        memory,
        delta,
        tokenCount,
        recurrenceKeyHeads,
        valueHeadCount,
        keyDimension,
        valueDimension);
  }

  /** Per-token working buffers, held for the session rather than allocated on every call. */
  private static final class TokenScratch {
    private final float[] state;
    private final float[] normalized;
    private final float[] projected;
    private final float[] memoryContribution;
    private final float[] ffnGate;
    private final FloatArrayView ffnGateView;
    private final float[] ffnUp;
    private final FloatArrayView ffnUpView;
    private final float[] ffn;
    private final FloatArrayView ffnView;
    private final MoeScratch moeScratch;

    private TokenScratch(
        Qwen35Config config, EdgeRockMemory memory, GgufBatchedMatrixKernel kernel) {
      int embeddingDimension = config.embeddingDim();
      state = new float[embeddingDimension];
      normalized = new float[embeddingDimension];
      projected = new float[embeddingDimension];
      memoryContribution = memory == null ? null : new float[embeddingDimension];
      ffnGate = new float[config.hiddenDim()];
      ffnGateView = kernel.prepareFloatArray(ffnGate);
      ffnUp = new float[config.hiddenDim()];
      ffnUpView = kernel.prepareFloatArray(ffnUp);
      ffn = new float[config.hiddenDim()];
      ffnView = kernel.prepareFloatArray(ffn);
      moeScratch = config.usesMixtureOfExperts() ? new MoeScratch(config, kernel) : null;
    }

    /** {@code new float[]} zero-fills, so reuse clears to keep the arithmetic identical. */
    private void clear() {
      Arrays.fill(state, 0.0f);
      Arrays.fill(normalized, 0.0f);
      Arrays.fill(projected, 0.0f);
      if (memoryContribution != null) {
        Arrays.fill(memoryContribution, 0.0f);
      }
      Arrays.fill(ffnGate, 0.0f);
      Arrays.fill(ffnUp, 0.0f);
      Arrays.fill(ffn, 0.0f);
    }
  }

  private static final class SessionState {
    /**
     * Key and value storage grows rather than opening at the session's ceiling.
     *
     * <p>A session is sized for the model's declared context, which is the only honest ceiling: the
     * model states what it can attend to and a caller is entitled to all of it. Allocating that
     * ceiling at open is a separate decision, and it was the wrong one -- Qwen3.5 declares 262,144
     * positions, whose fp32 keys and values come to about 17 GB across the full-attention layers,
     * so {@code openRuntime} died of heap exhaustion before reading a token on a machine with ample
     * room for the weights.
     *
     * <p>The growth policy itself lives in {@link SequenceGrowth}, shared with every other cache
     * and score buffer here: this architecture routes through neither {@code KvCache} nor {@code
     * LayeredKvCache}, and that divergence is what let the defect survive here after both of those
     * had been made lazy.
     */
    private final Qwen35Config config;

    private final int maxCapacity;
    private int allocatedCapacity;
    private Qwen35Checkpoint prefix;
    private final float[][] keys;
    private final float[][] values;

    /** Per-layer memory banks, null on recurrent layers and on memory-free architectures. */
    private final MemoryBank[] memoryBanks;

    private final float[][] convolutionHistory;
    private final FloatArrayView[] convolutionHistoryViews;
    private final float[][] recurrentState;
    private final ProjectionScratch scratch;
    private final GatedDeltaNetScratch gatedDeltaNetScratch;
    private final BatchScratch batchScratch;
    private final TokenScratch tokenScratch;

    private SessionState(
        Qwen35Config config,
        Qwen35Weights weights,
        EdgeRockMemory memory,
        int capacity,
        int prefillBatchSize,
        GgufBatchedMatrixKernel kernel) {
      // One bank per layer per session: the bank is sequence state, so sharing it across sessions
      // would let one sequence read anchors another wrote.
      memoryBanks = memory == null ? null : memory.newBanks();
      this.config = config;
      this.maxCapacity = capacity;
      this.allocatedCapacity = 0;
      keys = new float[config.numLayers()][];
      values = new float[config.numLayers()][];
      convolutionHistory = new float[config.numLayers()][];
      convolutionHistoryViews =
          kernel.supportsRecurrentActivations() ? new FloatArrayView[config.numLayers()] : null;
      recurrentState = new float[config.numLayers()][];
      scratch = new ProjectionScratch(weights);
      gatedDeltaNetScratch = new GatedDeltaNetScratch(config, kernel);
      tokenScratch = new TokenScratch(config, memory, kernel);
      batchScratch =
          new BatchScratch(
              config,
              weights,
              Math.min(capacity, SequenceGrowth.INITIAL_CAPACITY),
              prefillBatchSize,
              kernel);
      // A full-attention layer's keys and values are left null here and allocated by
      // ensureCapacity at the first position it stores. Recurrent and convolution state is sized
      // by the architecture rather than by the sequence, so it is allocated once, up front.
      for (int layer = 0; layer < config.numLayers(); layer++) {
        if (!config.usesFullAttention(layer)) {
          convolutionHistory[layer] =
              new float[Math.multiplyExact(config.gdnConvDim(), config.gdnConvKernel() - 1)];
          if (convolutionHistoryViews != null) {
            convolutionHistoryViews[layer] = kernel.prepareFloatArray(convolutionHistory[layer]);
          }
          recurrentState[layer] =
              new float
                  [Math.multiplyExact(
                      Math.multiplyExact(config.gdnValueHeads(), config.gdnHeadDim()),
                      config.gdnHeadDim())];
        }
      }
    }

    /**
     * Grows key and value storage so every position below {@code positions} can be stored.
     *
     * <p>Doubling, never past {@link #maxCapacity}, which is the model's declared context. Growth
     * is one-way: {@link #clear()} keeps what a previous sequence reached, because a session that
     * answers repeatedly settles at its working size and reallocating on every reset is what once
     * made a repeated decision slower than the decision itself.
     */
    private long allocatedCacheBytes() {
      long shared = prefix == null ? 0 : prefix.attentionBytes();
      return Math.addExact(shared, Math.addExact(linearStateBytes(keys), linearStateBytes(values)));
    }

    private int prefixLength() {
      return prefix == null ? 0 : prefix.tokens.length;
    }

    private void restorePrefix() {
      if (prefix != null) {
        copyLinearState(prefix.convolution, convolutionHistory);
        copyLinearState(prefix.recurrent, recurrentState);
      }
    }

    private void ensureCapacity(int positions) {
      int suffixPositions = positions - prefixLength();
      if (suffixPositions <= allocatedCapacity) {
        batchScratch.ensureScores(positions);
        return;
      }
      if (positions > maxCapacity) {
        throw new IllegalArgumentException(
            "positions exceed session capacity " + maxCapacity + ": " + positions);
      }
      int grown =
          SequenceGrowth.nextCapacity(
              allocatedCapacity, suffixPositions, maxCapacity - prefixLength());
      int keyDimension = config.attentionKeyDim();
      for (int layer = 0; layer < config.numLayers(); layer++) {
        if (config.usesFullAttention(layer)) {
          keys[layer] = growRows(keys[layer], grown, keyDimension);
          values[layer] = growRows(values[layer], grown, keyDimension);
        }
      }
      batchScratch.ensureScores(prefixLength() + grown);
      allocatedCapacity = grown;
    }

    /**
     * Reallocates one cache at {@code capacity} rows, carrying the stored rows over.
     *
     * <p>The copy is what makes growth invisible to attention: rows are contiguous in position with
     * a fixed stride, so position {@code p} keeps the same offset in the larger array.
     */
    private static float[] growRows(float[] existing, int capacity, int dimension) {
      float[] grown = new float[Math.multiplyExact(capacity, dimension)];
      if (existing != null) {
        System.arraycopy(existing, 0, grown, 0, existing.length);
      }
      return grown;
    }

    /**
     * Returns this state to a fresh sequence without reallocating it. Only the recurrent and
     * convolution state carry history that a new sequence must not see; a key or value entry at or
     * beyond the new position is never read, because attention only attends to earlier positions.
     * Reallocating instead costs a full session's worth of arrays on every reset, which is what
     * made a repeated decision on one model slower than the decision itself.
     */
    private void clear() {
      for (float[] history : convolutionHistory) {
        if (history != null) {
          Arrays.fill(history, 0.0f);
        }
      }
      for (float[] state : recurrentState) {
        if (state != null) {
          Arrays.fill(state, 0.0f);
        }
      }
      // The bank carries the previous sequence's anchors, which a new sequence must not read.
      if (memoryBanks != null) {
        for (MemoryBank bank : memoryBanks) {
          if (bank != null) {
            bank.reset();
          }
        }
      }
      restorePrefix();
    }
  }

  private static final class BatchScratch {
    private final float[] rowState;

    /**
     * One row's pre-norm residual and one row's memory contribution.
     *
     * <p>Two embedding-wide buffers, allocated for every model rather than only for the ones with
     * anchors, because that is around 20 KB against a batch scratch already measured in megabytes.
     */
    private final float[] memoryHidden;

    private final float[] memoryContribution;
    private final float[] state;
    private final float[] normalized;
    private final float[] projected;
    private final float[] ffnGate;
    private final FloatArrayView ffnGateView;
    private final float[] ffnUp;
    private final FloatArrayView ffnUpView;
    private final float[] ffn;
    private final FloatArrayView ffnView;
    private final float[] queryGate;
    private final float[] query;
    private final float[] key;
    private final float[] value;
    private final float[] attended;
    private float[] attentionScores;
    private final float[] mixed;
    private final FloatArrayView mixedView;
    private final float[] outputGate;
    private final FloatArrayView outputGateView;
    private final float[] beta;
    private final FloatArrayView betaView;
    private final float[] alpha;
    private final FloatArrayView alphaView;
    private final float[] logDecay;
    private final FloatArrayView logDecayView;
    private final float[] gdnQuery;
    private final float[] gdnKey;
    private final float[] gdnValue;
    private final float[] recurrent;
    private final FloatArrayView recurrentView;
    private final float[] rowRecurrent;
    private final float[] normalizedQuery;
    private final float[] normalizedKey;
    private final float[] memory;
    private final float[] delta;
    private final BatchProjectionScratch projectionScratch;

    /** Widens the shared score row so a batch can attend to {@code positions} earlier positions. */
    private void ensureScores(int positions) {
      if (attentionScores.length < positions) {
        attentionScores = new float[positions];
      }
    }

    private BatchScratch(
        Qwen35Config config,
        Qwen35Weights weights,
        int capacity,
        int batchSize,
        GgufBatchedMatrixKernel kernel) {
      rowState = new float[config.embeddingDim()];
      memoryHidden = new float[config.embeddingDim()];
      memoryContribution = new float[config.embeddingDim()];
      state = batchBuffer(batchSize, config.embeddingDim());
      normalized = batchBuffer(batchSize, config.embeddingDim());
      projected = batchBuffer(batchSize, config.embeddingDim());
      ffnGate = batchBuffer(batchSize, config.hiddenDim());
      ffnGateView = kernel.prepareFloatArray(ffnGate);
      ffnUp = batchBuffer(batchSize, config.hiddenDim());
      ffnUpView = kernel.prepareFloatArray(ffnUp);
      ffn = batchBuffer(batchSize, config.hiddenDim());
      ffnView = kernel.prepareFloatArray(ffn);
      queryGate = batchBuffer(batchSize, 2 * config.attentionQueryDim());
      query = batchBuffer(batchSize, config.attentionQueryDim());
      key = batchBuffer(batchSize, config.attentionKeyDim());
      value = batchBuffer(batchSize, config.attentionKeyDim());
      attended = batchBuffer(batchSize, config.attentionQueryDim());
      attentionScores = new float[capacity];
      mixed = batchBuffer(batchSize, config.gdnConvDim());
      mixedView = kernel.supportsRecurrentActivations() ? kernel.prepareFloatArray(mixed) : null;
      outputGate = batchBuffer(batchSize, config.gdnValueDim());
      outputGateView = kernel.prepareFloatArray(outputGate);
      beta = batchBuffer(batchSize, config.gdnValueHeads());
      betaView = kernel.supportsRecurrentActivations() ? kernel.prepareFloatArray(beta) : null;
      alpha = batchBuffer(batchSize, config.gdnValueHeads());
      alphaView = kernel.supportsRecurrentActivations() ? kernel.prepareFloatArray(alpha) : null;
      logDecay = batchBuffer(batchSize, config.gdnValueHeads());
      logDecayView =
          kernel.supportsRecurrentActivations() ? kernel.prepareFloatArray(logDecay) : null;
      // Wide enough for query and key expanded to one head per value head in grouped order.
      gdnQuery = batchBuffer(batchSize, config.gdnRecurrenceKeyDim());
      gdnKey = batchBuffer(batchSize, config.gdnRecurrenceKeyDim());
      gdnValue = batchBuffer(batchSize, config.gdnValueDim());
      recurrent = batchBuffer(batchSize, config.gdnValueDim());
      recurrentView = kernel.prepareFloatArray(recurrent);
      rowRecurrent = new float[config.gdnValueDim()];
      normalizedQuery = new float[config.gdnHeadDim()];
      normalizedKey = new float[config.gdnHeadDim()];
      memory = new float[config.gdnHeadDim()];
      delta = new float[config.gdnHeadDim()];
      projectionScratch = new BatchProjectionScratch(config, weights, batchSize);
    }
  }

  private static final class BatchProjectionScratch {
    private final float[] transformedActivations;
    private final byte[] quantizedActivations;
    private final float[] quantizedActivationScales;
    private final int[] quantizedActivationZeroPointCorrections;
    private final short[] quantizedActivationSums;
    private final float[] q4LaneScratch;

    private BatchProjectionScratch(Qwen35Config config, Qwen35Weights weights, int batchSize) {
      int maximumInput = weights.widestProjectionInput();
      int maximumRows =
          Math.max(
              Math.max(2 * config.attentionQueryDim(), config.gdnConvDim()),
              Math.max(config.hiddenDim(), config.embeddingDim()));
      transformedActivations =
          weights.hadamard().hasProjections()
              ? new float[Math.multiplyExact(batchSize, maximumInput)]
              : new float[0];
      quantizedActivations = new byte[Math.multiplyExact(batchSize, maximumInput)];
      quantizedActivationScales =
          new float[Math.multiplyExact(batchSize, (maximumInput + 31) / 32)];
      quantizedActivationZeroPointCorrections =
          new int[Math.multiplyExact(batchSize, (maximumInput + 3) / 4)];
      quantizedActivationSums = new short[Math.multiplyExact(batchSize, (maximumInput + 15) / 16)];
      q4LaneScratch =
          weights.usesMatrixType(GgufTensorType.Q4_0)
              ? new float[Math.multiplyExact(Math.multiplyExact(batchSize, maximumRows), 8)]
              : new float[0];
    }
  }

  private static final class GatedDeltaNetScratch {
    private final float[] mixed;
    private final FloatArrayView mixedView;
    private final float[] outputGate;
    private final FloatArrayView outputGateView;
    private final float[] beta;
    private final FloatArrayView betaView;
    private final float[] alpha;
    private final FloatArrayView alphaView;
    private final float[] betaAlpha;
    private final float[] query;
    private final float[] key;
    private final float[] value;
    private final float[] logDecay;
    private final FloatArrayView logDecayView;
    private final float[] recurrent;
    private final FloatArrayView recurrentView;
    private final float[] normalizedQuery;
    private final float[] normalizedKey;
    private final float[] memory;
    private final float[] delta;

    private GatedDeltaNetScratch(Qwen35Config config, GgufBatchedMatrixKernel kernel) {
      mixed = new float[config.gdnConvDim()];
      mixedView = kernel.supportsRecurrentActivations() ? kernel.prepareFloatArray(mixed) : null;
      outputGate = new float[config.gdnValueDim()];
      outputGateView = kernel.prepareFloatArray(outputGate);
      beta = new float[config.gdnValueHeads()];
      betaView = kernel.supportsRecurrentActivations() ? kernel.prepareFloatArray(beta) : null;
      alpha = new float[config.gdnValueHeads()];
      alphaView = kernel.supportsRecurrentActivations() ? kernel.prepareFloatArray(alpha) : null;
      // Holds one fused ssm_ba projection before it is split; empty when the model has separate
      // beta and alpha tensors, which is every Qwen3.5 file.
      betaAlpha = new float[2 * config.gdnValueHeads()];
      // Wide enough for query and key expanded to one head per value head in grouped order.
      query = new float[config.gdnRecurrenceKeyDim()];
      key = new float[config.gdnRecurrenceKeyDim()];
      value = new float[config.gdnValueDim()];
      logDecay = new float[config.gdnValueHeads()];
      logDecayView =
          kernel.supportsRecurrentActivations() ? kernel.prepareFloatArray(logDecay) : null;
      recurrent = new float[config.gdnValueDim()];
      recurrentView = kernel.prepareFloatArray(recurrent);
      normalizedQuery = new float[config.gdnHeadDim()];
      normalizedKey = new float[config.gdnHeadDim()];
      memory = new float[config.gdnHeadDim()];
      delta = new float[config.gdnHeadDim()];
    }
  }

  private static final class ProjectionScratch {
    private final float[] transformedActivation;
    private final byte[] quantizedActivation;
    private final float[] quantizedActivationScales;
    private final int[] quantizedActivationZeroPointCorrections;
    private final short[] quantizedActivationSums;

    private ProjectionScratch(Qwen35Weights weights) {
      // Asked of the weights rather than assembled from the config's widths: see
      // Qwen35Weights.widestProjectionInput for why an enumeration here was the wrong shape.
      int maximumProjectionInput = weights.widestProjectionInput();
      transformedActivation = new float[maximumProjectionInput];
      quantizedActivation = new byte[maximumProjectionInput];
      quantizedActivationScales = new float[(maximumProjectionInput + 31) / 32];
      quantizedActivationZeroPointCorrections = new int[(maximumProjectionInput + 3) / 4];
      quantizedActivationSums = new short[(maximumProjectionInput + 15) / 16];
    }
  }

  private void project(float[] output, float[] input, Matrix weights, ProjectionScratch scratch) {
    PrismHadamard.Transform transform = this.weights.hadamard().projection(weights.name());
    if (transform != null) {
      transform.forward(input, scratch.transformedActivation);
      input = scratch.transformedActivation;
    }
    if (batchedMatrixKernel.isEligible(weights.type(), 1, weights.rows(), weights.columns())) {
      batchedMatrixKernel.multiply(
          output, input, weights.data(), weights.type(), 1, weights.rows(), weights.columns());
      return;
    }
    TensorOps.ggufMatmul(
        output,
        input,
        weights.data(),
        weights.type(),
        weights.rows(),
        weights.columns(),
        scratch.quantizedActivation,
        scratch.quantizedActivationScales,
        scratch.quantizedActivationZeroPointCorrections,
        scratch.quantizedActivationSums,
        q4Kernel);
  }

  private void dualProject(
      float[] firstOutput,
      Matrix firstWeights,
      float[] secondOutput,
      Matrix secondWeights,
      float[] input,
      ProjectionScratch scratch) {
    if (this.weights.hadamard().projection(firstWeights.name()) != null
        || this.weights.hadamard().projection(secondWeights.name()) != null) {
      project(firstOutput, input, firstWeights, scratch);
      project(secondOutput, input, secondWeights, scratch);
      return;
    }
    if (firstWeights.columns() != secondWeights.columns()) {
      throw new IllegalArgumentException("grouped projections must share their input width");
    }
    if (batchedMatrixKernel.isDualEligible(
        firstWeights.type(),
        firstWeights.rows(),
        secondWeights.type(),
        secondWeights.rows(),
        1,
        firstWeights.columns())) {
      batchedMatrixKernel.multiplyDual(
          firstOutput,
          firstWeights.data(),
          firstWeights.type(),
          firstWeights.rows(),
          secondOutput,
          secondWeights.data(),
          secondWeights.type(),
          secondWeights.rows(),
          input,
          1,
          firstWeights.columns());
      return;
    }
    // The BF16 provider serves individual projections, not the grouped quantized ABI.
    // Preserve the paired Java route for all other formats and unqualified BF16 shapes.
    if (eligibleBfloat16Pair(firstWeights, secondWeights, 1)) {
      project(firstOutput, input, firstWeights, scratch);
      project(secondOutput, input, secondWeights, scratch);
      return;
    }
    TensorOps.ggufDualMatmul(
        firstOutput,
        firstWeights.data(),
        firstWeights.type(),
        firstWeights.rows(),
        secondOutput,
        secondWeights.data(),
        secondWeights.type(),
        secondWeights.rows(),
        input,
        firstWeights.columns(),
        scratch.quantizedActivation,
        scratch.quantizedActivationScales,
        scratch.quantizedActivationZeroPointCorrections,
        scratch.quantizedActivationSums,
        q4Kernel);
  }

  private void tripleProject(
      float[] firstOutput,
      Matrix firstWeights,
      float[] secondOutput,
      Matrix secondWeights,
      float[] thirdOutput,
      Matrix thirdWeights,
      float[] input,
      ProjectionScratch scratch) {
    if (this.weights.hadamard().projection(firstWeights.name()) != null
        || this.weights.hadamard().projection(secondWeights.name()) != null
        || this.weights.hadamard().projection(thirdWeights.name()) != null) {
      project(firstOutput, input, firstWeights, scratch);
      project(secondOutput, input, secondWeights, scratch);
      project(thirdOutput, input, thirdWeights, scratch);
      return;
    }
    if (firstWeights.columns() != secondWeights.columns()
        || firstWeights.columns() != thirdWeights.columns()) {
      throw new IllegalArgumentException("grouped projections must share their input width");
    }
    if (batchedMatrixKernel.isTripleEligible(
        firstWeights.type(),
        firstWeights.rows(),
        secondWeights.type(),
        secondWeights.rows(),
        thirdWeights.type(),
        thirdWeights.rows(),
        1,
        firstWeights.columns())) {
      batchedMatrixKernel.multiplyTriple(
          firstOutput,
          firstWeights.data(),
          firstWeights.type(),
          firstWeights.rows(),
          secondOutput,
          secondWeights.data(),
          secondWeights.type(),
          secondWeights.rows(),
          thirdOutput,
          thirdWeights.data(),
          thirdWeights.type(),
          thirdWeights.rows(),
          input,
          1,
          firstWeights.columns());
      return;
    }
    TensorOps.ggufTripleMatmul(
        firstOutput,
        firstWeights.data(),
        firstWeights.type(),
        firstWeights.rows(),
        secondOutput,
        secondWeights.data(),
        secondWeights.type(),
        secondWeights.rows(),
        thirdOutput,
        thirdWeights.data(),
        thirdWeights.type(),
        thirdWeights.rows(),
        input,
        firstWeights.columns(),
        scratch.quantizedActivation,
        scratch.quantizedActivationScales,
        scratch.quantizedActivationZeroPointCorrections,
        scratch.quantizedActivationSums,
        q4Kernel);
  }

  private void projectBatched(
      float[] output,
      float[] input,
      Matrix weights,
      int batchSize,
      ProjectionScratch scalarScratch,
      BatchProjectionScratch batchScratch) {
    float[] originalInput = input;
    PrismHadamard.Transform transform = this.weights.hadamard().projection(weights.name());
    if (transform != null) {
      for (int batch = 0; batch < batchSize; batch++) {
        int offset = batch * weights.columns();
        transform.forward(input, offset, batchScratch.transformedActivations, offset);
      }
      input = batchScratch.transformedActivations;
    }
    if (batchedMatrixKernel.isEligible(
        weights.type(), batchSize, weights.rows(), weights.columns())) {
      batchedMatrixKernel.multiply(
          output,
          input,
          weights.data(),
          weights.type(),
          batchSize,
          weights.rows(),
          weights.columns());
      return;
    }
    if (!TensorOps.supportsBatchedMatmul(weights.type())) {
      PerformanceCliffs.report(
          PerformanceCliff.ROW_BY_ROW_PROJECTION,
          "architecture=qwen35, tensor-type="
              + weights.type()
              + ", kernel="
              + batchedMatrixKernel.implementation());
      float[] rowInput = new float[weights.columns()];
      float[] rowOutput = new float[weights.rows()];
      for (int batch = 0; batch < batchSize; batch++) {
        System.arraycopy(originalInput, batch * weights.columns(), rowInput, 0, weights.columns());
        project(rowOutput, rowInput, weights, scalarScratch);
        System.arraycopy(rowOutput, 0, output, batch * weights.rows(), weights.rows());
      }
      return;
    }
    TensorOps.ggufBatchedMatmul(
        output,
        input,
        weights.data(),
        weights.type(),
        batchSize,
        weights.rows(),
        weights.columns(),
        batchScratch.quantizedActivations,
        batchScratch.quantizedActivationScales,
        batchScratch.quantizedActivationZeroPointCorrections,
        batchScratch.quantizedActivationSums,
        batchScratch.q4LaneScratch,
        q4Kernel,
        q6BatchedKernel);
  }

  private void dualProjectBatched(
      float[] firstOutput,
      Matrix firstWeights,
      float[] secondOutput,
      Matrix secondWeights,
      float[] input,
      int batchSize,
      ProjectionScratch scalarScratch,
      BatchProjectionScratch batchScratch) {
    if (this.weights.hadamard().projection(firstWeights.name()) != null
        || this.weights.hadamard().projection(secondWeights.name()) != null) {
      projectBatched(firstOutput, input, firstWeights, batchSize, scalarScratch, batchScratch);
      projectBatched(secondOutput, input, secondWeights, batchSize, scalarScratch, batchScratch);
      return;
    }
    if (firstWeights.columns() != secondWeights.columns()) {
      throw new IllegalArgumentException("grouped projections must share their input width");
    }
    if (batchedMatrixKernel.isDualEligible(
        firstWeights.type(),
        firstWeights.rows(),
        secondWeights.type(),
        secondWeights.rows(),
        batchSize,
        firstWeights.columns())) {
      batchedMatrixKernel.multiplyDual(
          firstOutput,
          firstWeights.data(),
          firstWeights.type(),
          firstWeights.rows(),
          secondOutput,
          secondWeights.data(),
          secondWeights.type(),
          secondWeights.rows(),
          input,
          batchSize,
          firstWeights.columns());
      return;
    }
    if (eligibleBfloat16Pair(firstWeights, secondWeights, batchSize)) {
      projectBatched(firstOutput, input, firstWeights, batchSize, scalarScratch, batchScratch);
      projectBatched(secondOutput, input, secondWeights, batchSize, scalarScratch, batchScratch);
      return;
    }
    if (!TensorOps.supportsBatchedMatmul(firstWeights.type())
        || !TensorOps.supportsBatchedMatmul(secondWeights.type())) {
      projectBatched(firstOutput, input, firstWeights, batchSize, scalarScratch, batchScratch);
      projectBatched(secondOutput, input, secondWeights, batchSize, scalarScratch, batchScratch);
      return;
    }
    TensorOps.ggufDualBatchedMatmul(
        firstOutput,
        firstWeights.data(),
        firstWeights.type(),
        firstWeights.rows(),
        secondOutput,
        secondWeights.data(),
        secondWeights.type(),
        secondWeights.rows(),
        input,
        batchSize,
        firstWeights.columns(),
        batchScratch.quantizedActivations,
        batchScratch.quantizedActivationScales,
        batchScratch.quantizedActivationZeroPointCorrections,
        batchScratch.quantizedActivationSums,
        batchScratch.q4LaneScratch,
        q4Kernel,
        q6BatchedKernel);
  }

  private boolean eligibleBfloat16Pair(Matrix first, Matrix second, int batchSize) {
    return first.type() == GgufTensorType.BF16
        && second.type() == GgufTensorType.BF16
        && batchedMatrixKernel.isEligible(first.type(), batchSize, first.rows(), first.columns())
        && batchedMatrixKernel.isEligible(
            second.type(), batchSize, second.rows(), second.columns());
  }

  private void tripleProjectBatched(
      float[] firstOutput,
      Matrix firstWeights,
      float[] secondOutput,
      Matrix secondWeights,
      float[] thirdOutput,
      Matrix thirdWeights,
      float[] input,
      int batchSize,
      ProjectionScratch scalarScratch,
      BatchProjectionScratch batchScratch) {
    if (this.weights.hadamard().projection(firstWeights.name()) != null
        || this.weights.hadamard().projection(secondWeights.name()) != null
        || this.weights.hadamard().projection(thirdWeights.name()) != null) {
      projectBatched(firstOutput, input, firstWeights, batchSize, scalarScratch, batchScratch);
      projectBatched(secondOutput, input, secondWeights, batchSize, scalarScratch, batchScratch);
      projectBatched(thirdOutput, input, thirdWeights, batchSize, scalarScratch, batchScratch);
      return;
    }
    if (firstWeights.columns() != secondWeights.columns()
        || firstWeights.columns() != thirdWeights.columns()) {
      throw new IllegalArgumentException("grouped projections must share their input width");
    }
    if (batchedMatrixKernel.isTripleEligible(
        firstWeights.type(),
        firstWeights.rows(),
        secondWeights.type(),
        secondWeights.rows(),
        thirdWeights.type(),
        thirdWeights.rows(),
        batchSize,
        firstWeights.columns())) {
      batchedMatrixKernel.multiplyTriple(
          firstOutput,
          firstWeights.data(),
          firstWeights.type(),
          firstWeights.rows(),
          secondOutput,
          secondWeights.data(),
          secondWeights.type(),
          secondWeights.rows(),
          thirdOutput,
          thirdWeights.data(),
          thirdWeights.type(),
          thirdWeights.rows(),
          input,
          batchSize,
          firstWeights.columns());
      return;
    }
    if (!TensorOps.supportsBatchedMatmul(firstWeights.type())
        || !TensorOps.supportsBatchedMatmul(secondWeights.type())
        || !TensorOps.supportsBatchedMatmul(thirdWeights.type())) {
      projectBatched(firstOutput, input, firstWeights, batchSize, scalarScratch, batchScratch);
      projectBatched(secondOutput, input, secondWeights, batchSize, scalarScratch, batchScratch);
      projectBatched(thirdOutput, input, thirdWeights, batchSize, scalarScratch, batchScratch);
      return;
    }
    TensorOps.ggufTripleBatchedMatmul(
        firstOutput,
        firstWeights.data(),
        firstWeights.type(),
        firstWeights.rows(),
        secondOutput,
        secondWeights.data(),
        secondWeights.type(),
        secondWeights.rows(),
        thirdOutput,
        thirdWeights.data(),
        thirdWeights.type(),
        thirdWeights.rows(),
        input,
        batchSize,
        firstWeights.columns(),
        batchScratch.quantizedActivations,
        batchScratch.quantizedActivationScales,
        batchScratch.quantizedActivationZeroPointCorrections,
        batchScratch.quantizedActivationSums,
        batchScratch.q4LaneScratch,
        q4Kernel,
        q6BatchedKernel,
        false);
  }

  private void normalizeBatch(
      float[] output, float[] input, int batchSize, int width, float[] normalizationWeight) {
    for (int batch = 0; batch < batchSize; batch++) {
      int offset = batch * width;
      TensorOps.rmsNorm(
          output, offset, input, offset, normalizationWeight, width, config.rmsNormEpsilon());
    }
  }

  private static float[] batchBuffer(int batchSize, int width) {
    return new float[Math.multiplyExact(batchSize, width)];
  }

  private static void addBatch(float[] destination, float[] source, int activeElements) {
    for (int index = 0; index < activeElements; index++) {
      destination[index] += source[index];
    }
  }

  private static void add(float[] destination, float[] source) {
    for (int index = 0; index < destination.length; index++) {
      destination[index] += source[index];
    }
  }

  private static float sigmoid(float value) {
    if (value >= 0.0f) {
      float exponential = (float) Math.exp(-value);
      return 1.0f / (1.0f + exponential);
    }
    float exponential = (float) Math.exp(value);
    return exponential / (1.0f + exponential);
  }
}
