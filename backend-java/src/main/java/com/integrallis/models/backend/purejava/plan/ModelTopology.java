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
package com.integrallis.models.backend.purejava.plan;

import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.llama.DecoderArchitecture;
import com.integrallis.models.backend.purejava.llama.LlamaConfig;
import com.integrallis.models.backend.purejava.llama.LlamaWeights;
import com.integrallis.models.backend.purejava.ops.TensorOps;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/** Tensor topology relevant to deterministic execution planning. */
public record ModelTopology(
    String architecture,
    int queryRows,
    int keyRows,
    int valueRows,
    List<LayerTopology> layers,
    boolean threadShareableProjectionWeights,
    boolean projectionTypesDescribeTheModel) {

  /**
   * A topology whose layer types are the loaded model's own.
   *
   * <p>Retained so the existing six-argument form keeps compiling: every caller that reads real
   * tensor types out of a file is describing the model, and only {@link #mappedArchitecture} is
   * not.
   */
  public ModelTopology(
      String architecture,
      int queryRows,
      int keyRows,
      int valueRows,
      List<LayerTopology> layers,
      boolean threadShareableProjectionWeights) {
    this(
        architecture,
        queryRows,
        keyRows,
        valueRows,
        layers,
        threadShareableProjectionWeights,
        true);
  }

  private static final Thread ACCESS_PROBE = Thread.ofPlatform().unstarted(() -> {});

  /** Projection tensor types for one transformer layer. */
  public record LayerTopology(
      GgufTensorType query,
      GgufTensorType key,
      GgufTensorType value,
      GgufTensorType attentionOutput,
      GgufTensorType gate,
      GgufTensorType up,
      GgufTensorType down,
      List<GgufTensorType> auxiliaryProjections) {

    public LayerTopology(
        GgufTensorType query,
        GgufTensorType key,
        GgufTensorType value,
        GgufTensorType attentionOutput,
        GgufTensorType gate,
        GgufTensorType up,
        GgufTensorType down) {
      this(query, key, value, attentionOutput, gate, up, down, List.of());
    }

    public LayerTopology {
      Objects.requireNonNull(query, "query");
      Objects.requireNonNull(key, "key");
      Objects.requireNonNull(value, "value");
      Objects.requireNonNull(attentionOutput, "attentionOutput");
      Objects.requireNonNull(gate, "gate");
      Objects.requireNonNull(up, "up");
      Objects.requireNonNull(down, "down");
      auxiliaryProjections = List.copyOf(Objects.requireNonNull(auxiliaryProjections));
    }

    boolean supportsBatchedPrefill() {
      return TensorOps.supportsBatchedMatmul(query)
          && TensorOps.supportsBatchedMatmul(key)
          && TensorOps.supportsBatchedMatmul(value)
          && TensorOps.supportsBatchedMatmul(attentionOutput)
          && TensorOps.supportsBatchedMatmul(gate)
          && TensorOps.supportsBatchedMatmul(up)
          && TensorOps.supportsBatchedMatmul(down)
          && auxiliaryProjections.stream().allMatch(TensorOps::supportsBatchedMatmul);
    }

    boolean groupsGateUp() {
      return gate == up && TensorOps.supportsGroupedMatmul(gate);
    }

    boolean groupsGateUp(GgufBatchedMatrixKernel kernel) {
      return groupsGateUp() || kernel.supportsDual(gate, up);
    }

    boolean groupsMixedKQkv() {
      return query == GgufTensorType.Q4_K
          && key == GgufTensorType.Q4_K
          && value == GgufTensorType.Q6_K;
    }

    boolean supportsStagedQuantizedFfn() {
      return supportsStagedProjection(gate)
          && supportsStagedProjection(up)
          && supportsStagedProjection(down);
    }

    boolean supportsStagedQuantizedLayer() {
      return supportsStagedProjection(attentionOutput) && supportsStagedQuantizedFfn();
    }

    boolean supportsParallelQ8FfnPreparation() {
      return supportsStagedQuantizedLayer()
          && gate == GgufTensorType.Q8_0
          && up == GgufTensorType.Q8_0;
    }

    private static boolean supportsStagedProjection(GgufTensorType type) {
      return type == GgufTensorType.Q4_0 || type == GgufTensorType.Q8_0;
    }

    String qkvMode() {
      if (TensorOps.supportsGroupedTripleMatmul(query, key, value)) {
        return "grouped";
      }
      if ((query == key && TensorOps.supportsGroupedTripleMatmul(query))
          || (query == value && TensorOps.supportsGroupedTripleMatmul(query))
          || (key == value && TensorOps.supportsGroupedTripleMatmul(key))) {
        return "partial";
      }
      return "independent";
    }

    String qkvMode(GgufBatchedMatrixKernel kernel) {
      return kernel.supportsTriple(query, key, value) ? "grouped" : qkvMode();
    }
  }

  public ModelTopology {
    if (architecture == null || architecture.isBlank()) {
      throw new IllegalArgumentException("architecture must not be blank");
    }
    architecture = architecture.trim().toLowerCase(java.util.Locale.ROOT);
    if (queryRows <= 0 || keyRows <= 0 || valueRows <= 0) {
      throw new IllegalArgumentException("projection row counts must be > 0");
    }
    layers = List.copyOf(Objects.requireNonNull(layers, "layers"));
    if (layers.isEmpty()) {
      throw new IllegalArgumentException("layers must not be empty");
    }
  }

  /** Builds planning topology from the tensors actually loaded from GGUF. */
  public static ModelTopology from(String architecture, LlamaConfig config, LlamaWeights weights) {
    List<LayerTopology> layers = new ArrayList<>(config.numLayers());
    for (int layer = 0; layer < config.numLayers(); layer++) {
      LlamaWeights.LayerWeights value = weights.layer(layer);
      // A routed layer has no dense feed-forward, so its planning topology describes the expert
      // tensors -- the weights the layer actually multiplies. Reporting nulls here would make a
      // plan's topology unmatchable and tell the kernel chooser nothing about the quantization it
      // has to handle, which for Qwen3-30B-A3B is Q4_K gate/up against a Q6_K down.
      LlamaWeights.MoeWeights moe = value.moe();
      layers.add(
          new LayerTopology(
              value.wqType(),
              value.wkType(),
              value.wvType(),
              value.woType(),
              moe != null ? moe.gateType() : value.ffnGateType(),
              moe != null ? moe.upType() : value.ffnUpType(),
              moe != null ? moe.downType() : value.ffnDownType(),
              // The attention output gate is a projection like any other: if its type had no
              // batched kernel the batched route could not run it, so the planner must see it.
              value.attentionGate() == null ? List.of() : List.of(value.attentionGateType())));
    }
    return new ModelTopology(
        architecture,
        config.queryDim(),
        config.keyDim(),
        config.valueDim(),
        layers,
        threadShareableProjectionWeights(config, weights));
  }

  /** Builds a conservative plan topology for a mapped non-GGUF architecture. */
  public static ModelTopology mappedArchitecture(
      String architecture, int queryRows, int keyRows, int valueRows, int layerCount) {
    if (layerCount <= 0) {
      throw new IllegalArgumentException("layerCount must be > 0");
    }
    LayerTopology neutral =
        new LayerTopology(
            GgufTensorType.F32,
            GgufTensorType.F32,
            GgufTensorType.F32,
            GgufTensorType.F32,
            GgufTensorType.F32,
            GgufTensorType.F32,
            GgufTensorType.F32);
    return new ModelTopology(
        architecture,
        queryRows,
        keyRows,
        valueRows,
        java.util.Collections.nCopies(layerCount, neutral),
        true,
        // These F32 layers are a placeholder, not the file's types, so every projection-kernel
        // decision derived from them is about this topology and not about the model. Saying so
        // here is what lets ExecutionPlanner avoid phrasing those decisions as facts about the
        // artifact -- it reported "the loaded model has no Q4_0 projection tensors" for an lfm2moe
        // file whose 132 projection tensors are all Q4_0, which sent a diagnosis the wrong way
        // twice before anyone read the GGUF by hand.
        false);
  }

  /**
   * Returns the projection tensor types that have no retained batched kernel, in declaration order.
   * Empty for architectures whose projections are not routed through the Llama-style batched
   * prefill (Gemma 4, Needle 2).
   */
  public Set<GgufTensorType> unbatchedProjectionTypes() {
    Set<GgufTensorType> unbatched = EnumSet.noneOf(GgufTensorType.class);
    if (!supportsLlamaProjectionRouting()) {
      return unbatched;
    }
    for (LayerTopology layer : layers) {
      for (GgufTensorType type :
          List.of(
              layer.query(),
              layer.key(),
              layer.value(),
              layer.attentionOutput(),
              layer.gate(),
              layer.up(),
              layer.down())) {
        if (!TensorOps.supportsBatchedMatmul(type)) {
          unbatched.add(type);
        }
      }
      for (GgufTensorType type : layer.auxiliaryProjections()) {
        if (!TensorOps.supportsBatchedMatmul(type)) {
          unbatched.add(type);
        }
      }
    }
    return unbatched;
  }

  boolean supportsBatchedPrefill() {
    return supportsLlamaProjectionRouting()
        && layers.stream().allMatch(LayerTopology::supportsBatchedPrefill);
  }

  boolean hasGroupedProjection() {
    return supportsLlamaProjectionRouting()
        && layers.stream()
            .anyMatch(layer -> layer.groupsGateUp() || !"independent".equals(layer.qkvMode()));
  }

  boolean hasGroupedProjection(GgufBatchedMatrixKernel kernel) {
    return hasGroupedProjection() || hasInjectedGroupedProjection(kernel);
  }

  /** Returns whether an injected kernel can group at least one loaded projection set. */
  public boolean hasInjectedGroupedProjection(GgufBatchedMatrixKernel kernel) {
    Objects.requireNonNull(kernel, "kernel");
    return supportsLlamaProjectionRouting()
        && layers.stream()
            .anyMatch(
                layer ->
                    kernel.supportsDual(layer.gate(), layer.up())
                        || kernel.supportsTriple(layer.query(), layer.key(), layer.value()));
  }

  int mixedKProjectionLayers() {
    if (!supportsLlamaProjectionRouting()) {
      return 0;
    }
    return Math.toIntExact(layers.stream().filter(LayerTopology::groupsMixedKQkv).count());
  }

  int stagedQuantizedFfnLayers() {
    if (!supportsStandardLlamaLayerSemantics() || !threadShareableProjectionWeights) {
      return 0;
    }
    return Math.toIntExact(
        layers.stream().filter(LayerTopology::supportsStagedQuantizedFfn).count());
  }

  int stagedQuantizedLayerLayers() {
    if (!supportsStandardLlamaLayerSemantics() || !threadShareableProjectionWeights) {
      return 0;
    }
    return Math.toIntExact(
        layers.stream().filter(LayerTopology::supportsStagedQuantizedLayer).count());
  }

  int parallelQ8FfnPreparationLayers() {
    if (!supportsStandardLlamaLayerSemantics() || !threadShareableProjectionWeights) {
      return 0;
    }
    return Math.toIntExact(
        layers.stream().filter(LayerTopology::supportsParallelQ8FfnPreparation).count());
  }

  boolean supportsParallelQ8FfnPreparation() {
    int stagedLayers = stagedQuantizedLayerLayers();
    return stagedLayers > 0 && parallelQ8FfnPreparationLayers() == stagedLayers;
  }

  boolean hasStagedQ8Projection(boolean includeAttentionOutput) {
    if (!supportsStandardLlamaLayerSemantics() || !threadShareableProjectionWeights) {
      return false;
    }
    return layers.stream()
        .anyMatch(
            layer ->
                (includeAttentionOutput
                        ? layer.supportsStagedQuantizedLayer()
                        : layer.supportsStagedQuantizedFfn())
                    && (layer.gate() == GgufTensorType.Q8_0
                        || layer.up() == GgufTensorType.Q8_0
                        || layer.down() == GgufTensorType.Q8_0
                        || (includeAttentionOutput
                            && layer.attentionOutput() == GgufTensorType.Q8_0)));
  }

  private static boolean threadShareableProjectionWeights(
      LlamaConfig config, LlamaWeights weights) {
    for (int layer = 0; layer < config.numLayers(); layer++) {
      LlamaWeights.LayerWeights value = weights.layer(layer);
      if (!threadShareable(value.wo())) {
        return false;
      }
      // A routed layer's dense feed-forward segments are null, exactly as its dense tensor types
      // are above. Probing them threw a NullPointerException out of model loading for every
      // Qwen3-30B-A3B in the fleet, which is the whole reason this walks the layer's own shape.
      if (!threadShareable(feedForwardSegments(value))) {
        return false;
      }
    }
    return true;
  }

  /** The feed-forward segments a layer actually holds, dense or routed. */
  private static MemorySegment[] feedForwardSegments(LlamaWeights.LayerWeights layer) {
    LlamaWeights.MoeWeights moe = layer.moe();
    if (moe == null) {
      return new MemorySegment[] {layer.ffnGate(), layer.ffnUp(), layer.ffnDown()};
    }
    // The per-expert arrays are slices of one mapped tensor each, so probing every expert asks the
    // same question many times -- but cheaply, once per load, and without assuming they share an
    // arena.
    List<MemorySegment> segments = new ArrayList<>();
    segments.add(moe.router());
    segments.addAll(Arrays.asList(moe.gate()));
    segments.addAll(Arrays.asList(moe.up()));
    segments.addAll(Arrays.asList(moe.down()));
    return segments.toArray(new MemorySegment[0]);
  }

  private static boolean threadShareable(MemorySegment... segments) {
    for (MemorySegment segment : segments) {
      if (!segment.isAccessibleBy(ACCESS_PROBE)) {
        return false;
      }
    }
    return true;
  }

  boolean uses(GgufTensorType type) {
    Objects.requireNonNull(type, "type");
    return layers.stream()
        .anyMatch(
            layer ->
                layer.query() == type
                    || layer.key() == type
                    || layer.value() == type
                    || layer.attentionOutput() == type
                    || layer.gate() == type
                    || layer.up() == type
                    || layer.down() == type);
  }

  boolean supportsFinalLayerPrefillPruning() {
    if (!supportsStandardLlamaLayerSemantics()) {
      return false;
    }
    LayerTopology finalLayer = layers.getLast();
    GgufTensorType type = finalLayer.gate();
    return type == finalLayer.up()
        && type == finalLayer.down()
        && supportsFinalLayerPromptPruning(type);
  }

  boolean supportsFinalLayerKvOnlyPrefill() {
    if (!supportsStandardLlamaLayerSemantics()) {
      return false;
    }
    LayerTopology finalLayer = layers.getLast();
    GgufTensorType type = finalLayer.query();
    return supportsFinalLayerPrefillPruning()
        && type == finalLayer.gate()
        && type == finalLayer.key()
        && type == finalLayer.value()
        && type == finalLayer.attentionOutput()
        && supportsFinalLayerPromptPruning(type);
  }

  private static boolean supportsFinalLayerPromptPruning(GgufTensorType type) {
    return type == GgufTensorType.Q4_0
        || type == GgufTensorType.Q8_0
        || type == GgufTensorType.Q4_K;
  }

  private boolean supportsStandardLlamaLayerSemantics() {
    // The decoder's own list decides for every architecture the Llama graph runs. This used to
    // repeat it as "not gemma3", so Gemma 1 got the staged quantized FFN and LlamaForwardPass
    // refused the plan at load. qwen35 has its own decoder and is not a DecoderArchitecture.
    return DecoderArchitecture.find(architecture)
            .map(DecoderArchitecture::usesStandardLlamaLayerSemantics)
            .orElse(true)
        && !"qwen35".equals(architecture)
        && supportsLlamaProjectionRouting();
  }

  boolean supportsBatchedAttentionKernels() {
    return supportsLlamaProjectionRouting();
  }

  private boolean supportsLlamaProjectionRouting() {
    return !"gemma4".equals(architecture) && !"needle2".equals(architecture);
  }

  String finalLayerFfnFormats() {
    LayerTopology finalLayer = layers.getLast();
    return finalLayer.gate() + "," + finalLayer.up() + "," + finalLayer.down();
  }

  String finalLayerAttentionFormats() {
    LayerTopology finalLayer = layers.getLast();
    return finalLayer.query()
        + ","
        + finalLayer.key()
        + ","
        + finalLayer.value()
        + ","
        + finalLayer.attentionOutput();
  }

  String qkvMode(GgufBatchedMatrixKernel kernel) {
    Objects.requireNonNull(kernel, "kernel");
    boolean anyGrouped =
        layers.stream().anyMatch(layer -> !"independent".equals(layer.qkvMode(kernel)));
    boolean allGrouped = layers.stream().allMatch(layer -> "grouped".equals(layer.qkvMode(kernel)));
    if (allGrouped) {
      return "grouped";
    }
    return anyGrouped ? "partial" : "independent";
  }

  String gateUpMode(GgufBatchedMatrixKernel kernel) {
    Objects.requireNonNull(kernel, "kernel");
    long grouped = layers.stream().filter(layer -> layer.groupsGateUp(kernel)).count();
    if (grouped == layers.size()) {
      return "grouped";
    }
    return grouped > 0 ? "partial" : "independent";
  }
}
