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
package com.integrallis.models.backend.nativekernel;

import com.integrallis.models.api.PortablePrefixCapabilities;
import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.plan.PureJavaPlanConfiguration;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import com.integrallis.vectors.core.VectorUtil;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/** Reusable off-heap workspace for Models-owned Rust quantized projection kernels. */
public final class RustGgufBatchedMatrixKernel implements GgufBatchedMatrixKernel {
  private static final int MAX_GROUPED_MATRICES = 16;

  private static final Map<String, String> PLAN_RECOMMENDATIONS =
      Map.of(
          PureJavaPlanConfiguration.GROUPED_PROJECTIONS_PROPERTY,
          "true",
          PureJavaPlanConfiguration.MIXED_K_PROJECTIONS_PROPERTY,
          "true",
          PureJavaPlanConfiguration.STAGED_QUANTIZED_FFN_PROPERTY,
          "false",
          PureJavaPlanConfiguration.STAGED_QUANTIZED_LAYER_PROPERTY,
          "false");

  private final NativeKernelLibrary library;

  /**
   * Content SHA-256 of the loaded library (see {@link NativeLibraryIdentity}); empty when it could
   * not be established, and the kernel then refuses portable prefixes.
   */
  private final Optional<String> librarySha256;

  /**
   * Whether a Q8_0 projection keeps its activations in F32.
   *
   * <p>False by default, so every existing caller gets exactly the route it got before: Q8_0
   * weights against Q8_0 activations, llama.cpp's convention. A caller whose output is an argmax
   * opens the kernel with {@link #openBundledExactActivations(int)} instead, because the cheaper
   * route was measured on 2026-10-23 to move three of 120 answers on a typed-decision cohort.
   */
  private final boolean exactActivations;

  private volatile boolean sequentialQ4KReduction;
  private volatile boolean imagePrefill;

  private final boolean gatedDeltaNetSupported;
  private final int bfloat16Lanes;
  private final boolean bfloat16Fused;
  private Arena scratchArena;
  private MemorySegment nativeInput = MemorySegment.NULL;
  private MemorySegment nativeOutput = MemorySegment.NULL;
  private MemorySegment nativeFormats = MemorySegment.NULL;
  private MemorySegment nativeWeightPointers = MemorySegment.NULL;
  private MemorySegment nativeWeightBytes = MemorySegment.NULL;
  private MemorySegment nativeRows = MemorySegment.NULL;
  private MemorySegment nativeBatchSizes = MemorySegment.NULL;
  private final int[] groupedOutputElements = new int[MAX_GROUPED_MATRICES];
  private final int[] uniformBatchSizes = new int[MAX_GROUPED_MATRICES];
  private int inputCapacity;
  private int outputCapacity;
  private boolean closed;

  /** Opens the bundled kernel in the mode that keeps Q8_0 activations in F32. */
  public static RustGgufBatchedMatrixKernel openBundledExactActivations(int recommendedThreads) {
    Path path = BundledNativeKernelLibrary.resolve();
    NativeKernelLibrary library = NativeKernelLibrary.open(path, recommendedThreads);
    parkJavaExecutor();
    return new RustGgufBatchedMatrixKernel(library, true, library.contentSha256());
  }

  private RustGgufBatchedMatrixKernel(
      NativeKernelLibrary library, boolean exactActivations, Optional<String> librarySha256) {
    this.librarySha256 = Objects.requireNonNull(librarySha256, "librarySha256");
    this.exactActivations = exactActivations;
    this.library = Objects.requireNonNull(library, "library");
    // Runtime arithmetic capabilities and the loaded native ABI are immutable for this provider.
    // Resolve once: the diagnostic capability snapshot constructs strings and must not allocate
    // in every recurrent layer/token eligibility check.
    var capabilities = VectorUtil.runtimeCapabilities();
    bfloat16Lanes = capabilities.vectorApi() ? capabilities.activeVectorBits() / Float.SIZE : 0;
    bfloat16Fused = capabilities.fastVectorFma();
    gatedDeltaNetSupported =
        library.supports(NativeKernelCapability.GATED_DELTA_NET_F32)
            && capabilities.fastScalarFma()
            && (!capabilities.vectorApi() || capabilities.fastVectorFma());
  }

  /** Opens a Rust kernel provider from an explicit platform library. */
  public static RustGgufBatchedMatrixKernel open(Path libraryPath) {
    return open(libraryPath, NativeKernelSettings.fromSystemProperties(Map.of()));
  }

  /**
   * Opens an explicit platform library in the mode that keeps Q8_0 activations in F32.
   *
   * <p>The bundled counterpart is {@link #openBundledExactActivations(int)}. Both exist for the
   * same reason {@code SopranoTextToSpeechModel} offers a bundled and an explicit-path opener: a
   * caller holding the library itself should not have to go through resource resolution.
   */
  public static RustGgufBatchedMatrixKernel openExactActivations(
      Path libraryPath, int recommendedThreads) {
    NativeKernelLibrary library = NativeKernelLibrary.open(libraryPath, recommendedThreads);
    parkJavaExecutor();
    return new RustGgufBatchedMatrixKernel(library, true, library.contentSha256());
  }

  /** Opens an explicit platform library with a model-specific worker recommendation. */
  public static RustGgufBatchedMatrixKernel open(Path libraryPath, int recommendedThreads) {
    return open(
        libraryPath,
        NativeKernelSettings.fromSystemProperties(
            Map.of(
                NativeKernelLibrary.THREAD_COUNT_PROPERTY, Integer.toString(recommendedThreads))));
  }

  /** Opens the integrity-checked native kernel distributed for the current platform. */
  public static RustGgufBatchedMatrixKernel openBundled() {
    return open(BundledNativeKernelLibrary.resolve());
  }

  /** Opens the bundled kernel with a model-specific worker recommendation. */
  public static RustGgufBatchedMatrixKernel openBundled(int recommendedThreads) {
    return open(BundledNativeKernelLibrary.resolve(), recommendedThreads);
  }

  static RustGgufBatchedMatrixKernel open(Path libraryPath, NativeKernelSettings settings) {
    Objects.requireNonNull(settings, "settings");
    NativeKernelLibrary library = NativeKernelLibrary.open(libraryPath, settings.threadCount());
    parkJavaExecutor();
    return new RustGgufBatchedMatrixKernel(library, false, library.contentSha256());
  }

  /**
   * Opens a library whose identity the caller states instead of the one read at load. Empty is a
   * library whose identity could not be established: the kernel runs, and refuses portable prefixes
   * with {@code NATIVE_IDENTITY_UNAVAILABLE}.
   */
  static RustGgufBatchedMatrixKernel open(
      Path libraryPath, NativeKernelSettings settings, Optional<String> librarySha256) {
    Objects.requireNonNull(settings, "settings");
    NativeKernelLibrary library = NativeKernelLibrary.open(libraryPath, settings.threadCount());
    parkJavaExecutor();
    return new RustGgufBatchedMatrixKernel(library, false, librarySha256);
  }

  @Override
  public boolean supportsPortablePrefixes() {
    return portablePrefixBlocker().isEmpty();
  }

  /**
   * The image-prefill and ordered-Q4_K policies have no qualified prefix transfer; every other
   * policy transfers exactly between kernels with one library content identity and one set of
   * arithmetic settings (see {@link #portablePrefixFingerprint()}).
   */
  @Override
  public Optional<PortablePrefixCapabilities.Status> portablePrefixBlocker() {
    if (imagePrefill || sequentialQ4KReduction) {
      return Optional.of(PortablePrefixCapabilities.Status.MATRIX_KERNEL_UNSUPPORTED);
    }
    if (librarySha256.isEmpty()) {
      return Optional.of(PortablePrefixCapabilities.Status.NATIVE_IDENTITY_UNAVAILABLE);
    }
    return Optional.empty();
  }

  /**
   * SHA-256 over the loaded library's content digest, this kernel's arithmetic identity and this
   * class's own bytes. The arithmetic identity is the implementation level (which names the
   * capability set the library reported), the ABI version, the Q8_0 activation mode, the worker and
   * decode-worker counts, the poll budget, and the runtime vector capabilities that choose the BF16
   * and DeltaNet routes. The library path is not part of it.
   */
  @Override
  public String portablePrefixFingerprint() throws java.io.IOException {
    var blocker = portablePrefixBlocker();
    if (blocker.isPresent())
      throw new UnsupportedOperationException(
          "native kernel cannot transfer portable prefixes: " + blocker.orElseThrow());
    return com.integrallis.models.backend.purejava.cache.PrefixFingerprint.ofArtifactDigest(
        librarySha256.orElseThrow(),
        implementation()
            + ";abi="
            + NativeKernelLibrary.ABI_VERSION
            + ";exactActivations="
            + exactActivations
            + ";threads="
            + threadCount()
            + ";decodeThreads="
            + decodeThreadCount()
            + ";poll="
            + pollMillis()
            + ";bf16Lanes="
            + bfloat16Lanes
            + ";bf16Fused="
            + bfloat16Fused
            + ";gatedDeltaNet="
            + gatedDeltaNetSupported,
        getClass());
  }

  /**
   * The native worker pool owns this box's compute once it is open; the vectors persistent
   * executor, which the Java side still uses for its parallel ops, must park at its barriers
   * instead of polling beside it. Measured on a c7a.4xlarge (2026-09-16): both pools polling cut
   * prefill from 126 to 40 tok/s and raised context switches from 0.2 M to 24 M per run; parking
   * the Java executor restored 126 and left decode unchanged.
   */
  static void parkJavaExecutor() {
    VectorUtil.setGgufPollMillis(0);
  }

  @Override
  public synchronized void requireSequentialQ4KReduction() {
    requireOpen();
    sequentialQ4KReduction = true;
  }

  @Override
  public String implementation() {
    if (imagePrefill) return "rust-ffm-quantized-v16-packed-q4-k";
    if (sequentialQ4KReduction) return "rust-ffm-quantized-v15-ordered-q4-k";
    if (library.supports(NativeKernelCapability.PTQ1_0_Q8_0_BATCHED_MATMUL)) {
      return "rust-ffm-quantized-v14";
    }
    if (library.supports(NativeKernelCapability.GATED_DELTA_NET_F32)) {
      return "rust-ffm-quantized-v13";
    }
    if (library.supports(NativeKernelCapability.INDEPENDENT_BATCHED_MATMUL)) {
      return "rust-ffm-quantized-v12";
    }
    if (library.supports(NativeKernelCapability.Q4_K_BATCH_VECTOR_ACCUMULATION)) {
      return "rust-ffm-quantized-v10";
    }
    return library.supports(NativeKernelCapability.K_QUANT_BATCH_WEIGHT_REUSE)
        ? "rust-ffm-quantized-v9"
        : "rust-ffm-quantized-v8";
  }

  @Override
  public boolean usesReferenceDecoderArithmetic() {
    return imagePrefill;
  }

  @Override
  public Map<String, String> planRecommendations() {
    if (!imagePrefill) return PLAN_RECOMMENDATIONS;
    var recommendations = new java.util.HashMap<>(PLAN_RECOMMENDATIONS);
    recommendations.put(PureJavaPlanConfiguration.PREFILL_BATCH_SIZE_PROPERTY, "128");
    return Map.copyOf(recommendations);
  }

  /** Selects the measured image-prefill policy only when the loaded library provides it. */
  synchronized boolean configureImagePrefill() {
    requireOpen();
    if (!library.supports(NativeKernelCapability.REFERENCE_K_QUANT_REDUCTION)) return false;
    imagePrefill = true;
    return true;
  }

  /** Whether the loaded recurrence preserves this Java runtime's fused arithmetic contract. */
  @Override
  public boolean supportsGatedDeltaNet() {
    return gatedDeltaNetSupported;
  }

  @Override
  public boolean supportsGatedDeltaNet(int keyDimension, int valueDimension) {
    return supportsGatedDeltaNet()
        && keyDimension > 0
        && keyDimension <= 256
        && valueDimension > 0
        && valueDimension <= 256;
  }

  @Override
  public synchronized void gatedDeltaNet(
      float[] query,
      float[] key,
      float[] value,
      float[] logDecay,
      float[] beta,
      float[] state,
      float[] output,
      int tokenCount,
      int keyHeadCount,
      int valueHeadCount,
      int keyDimension,
      int valueDimension) {
    requireOpen();
    library.gatedDeltaNetF32(
        query,
        key,
        value,
        logDecay,
        beta,
        state,
        output,
        tokenCount,
        keyHeadCount,
        valueHeadCount,
        keyDimension,
        valueDimension);
  }

  /** Whether independent recurrent state slots can share one native worker dispatch. */
  @Override
  public boolean supportsGroupedGatedDeltaNet() {
    return supportsGatedDeltaNet() && library.supportsGroupedGatedDeltaNet();
  }

  @Override
  public synchronized void groupedGatedDeltaNet(
      float[] query,
      float[] key,
      float[] value,
      float[] logDecay,
      float[] beta,
      float[] state,
      float[] output,
      int[] rowStateSlot,
      int rowCount,
      int stateSlotCount,
      int keyHeadCount,
      int valueHeadCount,
      int keyDimension,
      int valueDimension) {
    requireOpen();
    library.groupedGatedDeltaNetF32(
        query,
        key,
        value,
        logDecay,
        beta,
        state,
        output,
        rowStateSlot,
        rowCount,
        stateSlotCount,
        keyHeadCount,
        valueHeadCount,
        keyDimension,
        valueDimension);
  }

  boolean supportsHeadMajorAttention() {
    return library.supportsHeadMajorAttention();
  }

  synchronized void headMajorAttention(
      float[] query,
      float[] keys,
      float[] values,
      float[] output,
      float[] scores,
      int heads,
      int width,
      int capacity,
      int positions,
      float scale) {
    library.headMajorAttentionF32(
        query, keys, values, output, scores, heads, width, capacity, positions, scale);
  }

  int threadCount() {
    return library.threadCount();
  }

  int decodeThreadCount() {
    return library.decodeThreadCount();
  }

  long pollMillis() {
    return library.pollMillis();
  }

  /** Whether the loaded library applied the poll budget (capability bit 21). */
  boolean supportsPollBudget() {
    return library.supportsPollBudget();
  }

  /**
   * Whether grouped attention runs in the shim. Capability decides; there is no setting.
   *
   * <p>This was {@code models.native.groupedAttention}, an opt-out defaulting to on, read straight
   * from {@code System.getProperty} and so not even subject to {@link NativeKernelSettings}
   * validation. Every certified record was produced with it on, so removing it changes nothing a
   * user sees and removes a second route nobody should pick.
   */
  @Override
  public boolean supportsGroupedAttention() {
    return library.supports(NativeKernelCapability.GROUPED_ATTENTION_F32);
  }

  @Override
  public synchronized void groupedAttention(
      float[] query,
      int queryOffset,
      float[] keysA,
      int keysAOffset,
      float[] valuesA,
      int valuesAOffset,
      int positionsA,
      float[] keysB,
      int keysBOffset,
      float[] valuesB,
      int valuesBOffset,
      int positionsB,
      float[] output,
      int outputOffset,
      float[] scores,
      int keyDim,
      int valueDim,
      int keyLength,
      int valueLength,
      int numHeads,
      int numKvHeads,
      float scale) {
    requireOpen();
    library.groupedAttentionF32(
        query,
        queryOffset,
        keysA,
        keysAOffset,
        valuesA,
        valuesAOffset,
        positionsA,
        keysB,
        keysBOffset,
        valuesB,
        valuesBOffset,
        positionsB,
        output,
        outputOffset,
        scores,
        keyDim,
        valueDim,
        keyLength,
        valueLength,
        numHeads,
        numKvHeads,
        scale);
  }

  @Override
  public boolean supportsRecurrentActivations() {
    return bfloat16Lanes == 4 && library.supports(NativeKernelCapability.SLEEF_ACTIVATIONS_F32);
  }

  @Override
  public synchronized boolean trySigmoidAndScaledSoftplus(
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
      int length) {
    requireOpen();
    return bfloat16Lanes == 4
        && library.trySigmoidAndScaledSoftplus(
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

  @Override
  public synchronized boolean tryCausalDepthwiseConv1dSilu(
      float[] values,
      int valuesAt,
      float[] history,
      int historyAt,
      float[] weights,
      int weightsAt,
      int channels,
      int kernel) {
    requireOpen();
    return bfloat16Lanes == 4
        && library.tryCausalDepthwiseConv1dSilu(
            values,
            valuesAt,
            history,
            historyAt,
            weights,
            weightsAt,
            channels,
            kernel,
            bfloat16Fused);
  }

  @Override
  public synchronized boolean trySigmoidAndScaledSoftplus(
      FloatArrayView sigmoid,
      int sigmoidAt,
      FloatArrayView softplus,
      int softplusAt,
      FloatArrayView bias,
      int biasAt,
      FloatArrayView scale,
      int scaleAt,
      FloatArrayView out,
      int outAt,
      int length) {
    requireOpen();
    if (!(sigmoid instanceof NativeFloatArrayView s)
        || !(softplus instanceof NativeFloatArrayView p)
        || !(bias instanceof NativeFloatArrayView b)
        || !(scale instanceof NativeFloatArrayView m)
        || !(out instanceof NativeFloatArrayView o)) return false;
    return bfloat16Lanes == 4
        && library.trySigmoidAndScaledSoftplus(
            s.segment(),
            sigmoidAt,
            p.segment(),
            softplusAt,
            b.segment(),
            biasAt,
            m.segment(),
            scaleAt,
            o.segment(),
            outAt,
            length);
  }

  @Override
  public synchronized boolean tryCausalDepthwiseConv1dSilu(
      FloatArrayView values,
      int valuesAt,
      FloatArrayView history,
      int historyAt,
      FloatArrayView weights,
      int weightsAt,
      int channels,
      int kernel) {
    requireOpen();
    if (!(values instanceof NativeFloatArrayView v)
        || !(history instanceof NativeFloatArrayView h)
        || !(weights instanceof NativeFloatArrayView w)) return false;
    return bfloat16Lanes == 4
        && library.tryCausalDepthwiseConv1dSilu(
            v.segment(),
            valuesAt,
            h.segment(),
            historyAt,
            w.segment(),
            weightsAt,
            channels,
            kernel,
            bfloat16Fused);
  }

  private record NativeFloatArrayView(float[] values, MemorySegment segment)
      implements FloatArrayView {}

  @Override
  public synchronized FloatArrayView prepareFloatArray(float[] values) {
    requireOpen();
    Objects.requireNonNull(values, "values");
    if (bfloat16Lanes < 4) return null;
    return new NativeFloatArrayView(values, MemorySegment.ofArray(values));
  }

  @Override
  public synchronized boolean trySwiGlu(
      FloatArrayView out,
      int outAt,
      FloatArrayView gate,
      int gateAt,
      FloatArrayView up,
      int upAt,
      int length) {
    requireOpen();
    if (!(out instanceof NativeFloatArrayView o)
        || !(gate instanceof NativeFloatArrayView g)
        || !(up instanceof NativeFloatArrayView u)) return false;
    return bfloat16Lanes >= 4
        && (!library.supports(NativeKernelCapability.SLEEF_ACTIVATIONS_F32) || bfloat16Lanes == 4)
        && library.trySwiGlu(o.segment(), outAt, g.segment(), gateAt, u.segment(), upAt, length);
  }

  @Override
  public synchronized boolean trySwiGlu(
      float[] out, int outAt, float[] gate, int gateAt, float[] up, int upAt, int length) {
    requireOpen();
    return bfloat16Lanes >= 4
        && (!library.supports(NativeKernelCapability.SLEEF_ACTIVATIONS_F32) || bfloat16Lanes == 4)
        && library.trySwiGlu(out, outAt, gate, gateAt, up, upAt, length);
  }

  @Override
  public boolean supports(GgufTensorType type) {
    if (type == null) {
      return false;
    }
    return switch (type) {
      case BF16 ->
          library.supports(NativeKernelCapability.BF16_F32_BATCHED_MATMUL)
              && (bfloat16Lanes == 4 || bfloat16Lanes == 8);
      case Q4_0 -> library.supports(NativeKernelCapability.Q4_0_F32_BATCHED_MATMUL);
      case Q5_0 -> library.supports(NativeKernelCapability.Q5_0_F32_BATCHED_MATMUL);
      case Q5_1 -> library.supports(NativeKernelCapability.Q5_1_F32_BATCHED_MATMUL);
      case PTQ1_0 -> library.supports(NativeKernelCapability.PTQ1_0_Q8_0_BATCHED_MATMUL);
      case TQ1_0 -> library.supports(NativeKernelCapability.TQ1_0_Q8_K_BATCHED_MATMUL);
      case Q8_0 ->
          exactActivations
              ? library.supports(NativeKernelCapability.Q8_0_F32_ACTIVATION_BATCHED_MATMUL)
              : library.supports(NativeKernelCapability.Q8_0_F32_BATCHED_MATMUL);
      case Q4_K ->
          library.supports(
              sequentialQ4KReduction
                  ? NativeKernelCapability.Q4_K_ORDERED_REDUCTION
                  : NativeKernelCapability.Q4_K_F32_BATCHED_MATMUL);
      case Q5_K -> library.supports(NativeKernelCapability.Q5_K_F32_BATCHED_MATMUL);
      case Q6_K -> library.supports(NativeKernelCapability.Q6_K_F32_BATCHED_MATMUL);
      default -> false;
    };
  }

  @Override
  public boolean isEligible(GgufTensorType type, int batchSize, int rows, int cols) {
    if (type == GgufTensorType.BF16)
      return supports(type) && rows == 48 && cols == 5120 && batchSize >= 1 && batchSize <= 32;
    // Q5_1 capability is advertised only with AVX2/FMA/F16C or NEON. The
    // row-reuse comparison covers decode and batches through 32; retain Java
    // outside that measured batch range. BERT does not install this provider.
    return supports(type) && (type != GgufTensorType.Q5_1 || (batchSize >= 1 && batchSize <= 32));
  }

  @Override
  public boolean supportsDual(GgufTensorType firstType, GgufTensorType secondType) {
    return supportsGrouped(firstType)
        && supportsGrouped(secondType)
        && groupable(firstType)
        && groupable(secondType)
        && compatibleGroup(firstType, secondType);
  }

  @Override
  public boolean isDualEligible(
      GgufTensorType firstType,
      int firstRows,
      GgufTensorType secondType,
      int secondRows,
      int batchSize,
      int cols) {
    return supportsDual(firstType, secondType);
  }

  @Override
  public synchronized void multiplyDual(
      float[] firstOutput,
      MemorySegment firstWeights,
      GgufTensorType firstType,
      int firstRows,
      float[] secondOutput,
      MemorySegment secondWeights,
      GgufTensorType secondType,
      int secondRows,
      float[] input,
      int batchSize,
      int cols) {
    requireOpen();
    int firstElements =
        validateGroupedProjection(firstOutput, firstWeights, firstType, batchSize, firstRows, cols);
    int secondElements =
        validateGroupedProjection(
            secondOutput, secondWeights, secondType, batchSize, secondRows, cols);
    int totalOutputElements = Math.addExact(firstElements, secondElements);
    int inputElements = prepareGroupedWorkspace(input, batchSize, cols, totalOutputElements);
    configureGroupedProjection(0, firstWeights, firstType, firstRows, cols);
    configureGroupedProjection(1, secondWeights, secondType, secondRows, cols);
    invokeGrouped(
        firstType, secondType, null, inputElements, batchSize, cols, 2, totalOutputElements);
    copyOutput(firstOutput, 0, firstElements);
    copyOutput(secondOutput, firstElements, secondElements);
  }

  @Override
  public boolean supportsTriple(
      GgufTensorType firstType, GgufTensorType secondType, GgufTensorType thirdType) {
    return supportsGrouped(firstType)
        && supportsGrouped(secondType)
        && supportsGrouped(thirdType)
        && groupable(firstType)
        && groupable(secondType)
        && groupable(thirdType)
        && compatibleGroup(firstType, secondType, thirdType);
  }

  @Override
  public boolean isTripleEligible(
      GgufTensorType firstType,
      int firstRows,
      GgufTensorType secondType,
      int secondRows,
      GgufTensorType thirdType,
      int thirdRows,
      int batchSize,
      int cols) {
    return supportsTriple(firstType, secondType, thirdType);
  }

  @Override
  public synchronized void multiplyTriple(
      float[] firstOutput,
      MemorySegment firstWeights,
      GgufTensorType firstType,
      int firstRows,
      float[] secondOutput,
      MemorySegment secondWeights,
      GgufTensorType secondType,
      int secondRows,
      float[] thirdOutput,
      MemorySegment thirdWeights,
      GgufTensorType thirdType,
      int thirdRows,
      float[] input,
      int batchSize,
      int cols) {
    requireOpen();
    int firstElements =
        validateGroupedProjection(firstOutput, firstWeights, firstType, batchSize, firstRows, cols);
    int secondElements =
        validateGroupedProjection(
            secondOutput, secondWeights, secondType, batchSize, secondRows, cols);
    int thirdElements =
        validateGroupedProjection(thirdOutput, thirdWeights, thirdType, batchSize, thirdRows, cols);
    int firstTwoElements = Math.addExact(firstElements, secondElements);
    int totalOutputElements = Math.addExact(firstTwoElements, thirdElements);
    int inputElements = prepareGroupedWorkspace(input, batchSize, cols, totalOutputElements);
    configureGroupedProjection(0, firstWeights, firstType, firstRows, cols);
    configureGroupedProjection(1, secondWeights, secondType, secondRows, cols);
    configureGroupedProjection(2, thirdWeights, thirdType, thirdRows, cols);
    invokeGrouped(
        firstType, secondType, thirdType, inputElements, batchSize, cols, 3, totalOutputElements);
    copyOutput(firstOutput, 0, firstElements);
    copyOutput(secondOutput, firstElements, secondElements);
    copyOutput(thirdOutput, firstTwoElements, thirdElements);
  }

  @Override
  public boolean isGroupedEligible(
      GgufTensorType[] types, int[] rows, int matrixCount, int batchSize, int cols) {
    if (matrixCount < 2
        || matrixCount > MAX_GROUPED_MATRICES
        || types == null
        || rows == null
        || types.length < matrixCount
        || rows.length < matrixCount
        || !library.supports(NativeKernelCapability.MANY_GROUPED_BATCHED_MATMUL)) {
      return false;
    }
    GgufTensorType firstType = types[0];
    for (int index = 0; index < matrixCount; index++) {
      if (rows[index] < 1
          || !supportsGrouped(types[index])
          || !groupable(types[index])
          || !compatibleGroup(firstType, types[index])) {
        return false;
      }
    }
    return true;
  }

  /**
   * Per-matrix support for an independent dispatch, which is NOT the same set as grouped.
   *
   * <p>An independent dispatch gives every matrix its own activation. Q5_0's exclusion from
   * grouping is about sharing one quantized activation -- measured slower, which is why the grouped
   * Q5_0 capability was retired -- and that says nothing about this path. The native side carries
   * the Q5/Q5Avx2/Q5Neon row arms either way.
   *
   * <p>This matters to a real file: {@code Mellum2-12B-A2.5B-Thinking-Q4_K_M} stores its expert
   * down projections as Q8_0 in 14 of its 28 blocks and Q5_0 in the other 14, read from the
   * artifact's tensor table rather than assumed. The Q5_0 half fell back to one dispatch per expert
   * -- 8 calls a layer, 112 a token -- while the Q8_0 half took a single dispatch.
   */
  private boolean supportsIndependent(GgufTensorType type) {
    if (type == GgufTensorType.Q5_0) {
      return library.supports(NativeKernelCapability.Q5_0_INDEPENDENT_BATCHED_MATMUL)
          && library.supports(NativeKernelCapability.Q5_0_F32_BATCHED_MATMUL);
    }
    return supportsGrouped(type);
  }

  /** {@link #groupable} widened for the independent path, where Q5_0 has nothing to share. */
  private boolean independentlyGroupable(GgufTensorType type) {
    return type == GgufTensorType.Q5_0
        ? library.supports(NativeKernelCapability.Q5_0_INDEPENDENT_BATCHED_MATMUL)
        : groupable(type);
  }

  /** Identical types always match; otherwise the activation families must agree. */
  private boolean compatibleIndependent(GgufTensorType firstType, GgufTensorType secondType) {
    return firstType == secondType || compatibleGroup(firstType, secondType);
  }

  @Override
  public synchronized void multiplyGrouped(
      float[][] outputs,
      MemorySegment[] weights,
      GgufTensorType[] types,
      int[] rows,
      int matrixCount,
      float[] input,
      int batchSize,
      int cols) {
    requireOpen();
    if (!isGroupedEligible(types, rows, matrixCount, batchSize, cols)) {
      throw new UnsupportedOperationException(
          "Rust kernel does not support this grouped projection");
    }
    Objects.requireNonNull(outputs, "outputs");
    Objects.requireNonNull(weights, "weights");
    if (outputs.length < matrixCount || weights.length < matrixCount) {
      throw new IllegalArgumentException("grouped projection arrays are smaller than matrixCount");
    }
    int totalOutputElements = 0;
    for (int index = 0; index < matrixCount; index++) {
      groupedOutputElements[index] =
          validateGroupedProjection(
              outputs[index], weights[index], types[index], batchSize, rows[index], cols);
      totalOutputElements = Math.addExact(totalOutputElements, groupedOutputElements[index]);
    }
    int inputElements = prepareGroupedWorkspace(input, batchSize, cols, totalOutputElements);
    for (int index = 0; index < matrixCount; index++) {
      configureGroupedProjection(index, weights[index], types[index], rows[index], cols);
    }
    invokeGrouped(types, matrixCount, inputElements, batchSize, cols, totalOutputElements);
    int outputOffset = 0;
    for (int index = 0; index < matrixCount; index++) {
      copyOutput(outputs[index], outputOffset, groupedOutputElements[index]);
      outputOffset += groupedOutputElements[index];
    }
  }

  @Override
  public boolean isIndependentEligible(
      GgufTensorType[] types, int[] rows, int matrixCount, int batchSize, int cols) {
    if (matrixCount < 2
        || matrixCount > MAX_GROUPED_MATRICES
        || types == null
        || rows == null
        || types.length < matrixCount
        || rows.length < matrixCount
        || !library.supports(NativeKernelCapability.INDEPENDENT_BATCHED_MATMUL)) {
      return false;
    }
    GgufTensorType firstType = types[0];
    for (int index = 0; index < matrixCount; index++) {
      if (rows[index] < 1
          || !supportsIndependent(types[index])
          || !independentlyGroupable(types[index])
          || !compatibleIndependent(firstType, types[index])) {
        return false;
      }
    }
    return true;
  }

  @Override
  public synchronized void multiplyIndependent(
      float[][] outputs,
      MemorySegment[] weights,
      GgufTensorType[] types,
      int[] rows,
      int matrixCount,
      float[][] inputs,
      int batchSize,
      int cols) {
    for (int index = 0; index < matrixCount; index++) {
      uniformBatchSizes[index] = batchSize;
    }
    multiplyRaggedIndependent(
        outputs, weights, types, rows, uniformBatchSizes, matrixCount, inputs, cols);
  }

  @Override
  public boolean isRaggedIndependentEligible(
      GgufTensorType[] types, int[] rows, int[] batchSizes, int matrixCount, int cols) {
    if (matrixCount < 2
        || matrixCount > MAX_GROUPED_MATRICES
        || types == null
        || rows == null
        || batchSizes == null
        || types.length < matrixCount
        || rows.length < matrixCount
        || batchSizes.length < matrixCount
        || !library.supports(NativeKernelCapability.INDEPENDENT_BATCHED_MATMUL)) {
      return false;
    }
    GgufTensorType firstType = types[0];
    for (int index = 0; index < matrixCount; index++) {
      if (rows[index] < 1
          || !supportsIndependent(types[index])
          || !independentlyGroupable(types[index])
          || !compatibleIndependent(firstType, types[index])) {
        return false;
      }
    }
    return cols > 0;
  }

  @Override
  public synchronized void multiplyRaggedIndependent(
      float[][] outputs,
      MemorySegment[] weights,
      GgufTensorType[] types,
      int[] rows,
      int[] batchSizes,
      int matrixCount,
      float[][] inputs,
      int cols) {
    requireOpen();
    if (!isRaggedIndependentEligible(types, rows, batchSizes, matrixCount, cols)) {
      throw new UnsupportedOperationException(
          "Rust kernel does not support this ragged independent projection");
    }
    Objects.requireNonNull(outputs, "outputs");
    Objects.requireNonNull(weights, "weights");
    Objects.requireNonNull(inputs, "inputs");
    if (outputs.length < matrixCount
        || weights.length < matrixCount
        || inputs.length < matrixCount) {
      throw new IllegalArgumentException(
          "independent projection arrays are smaller than matrixCount");
    }
    int totalInputElements = 0;
    int totalOutputElements = 0;
    for (int index = 0; index < matrixCount; index++) {
      int inputElements = Math.multiplyExact(batchSizes[index], cols);
      Objects.requireNonNull(inputs[index], "inputs[" + index + "]");
      if (inputs[index].length < inputElements) {
        throw new IllegalArgumentException(
            "independent projection input " + index + " is smaller than its shape");
      }
      groupedOutputElements[index] =
          validateProjectionForDispatch(
              outputs[index],
              weights[index],
              types[index],
              batchSizes[index],
              rows[index],
              cols,
              true);
      totalInputElements = Math.addExact(totalInputElements, inputElements);
      totalOutputElements = Math.addExact(totalOutputElements, groupedOutputElements[index]);
    }
    ensureCapacity(totalInputElements, totalOutputElements);
    int inputOffset = 0;
    for (int index = 0; index < matrixCount; index++) {
      int inputElements = Math.multiplyExact(batchSizes[index], cols);
      MemorySegment.copy(
          inputs[index],
          0,
          nativeInput,
          ValueLayout.JAVA_FLOAT,
          Math.multiplyExact((long) inputOffset, Float.BYTES),
          inputElements);
      configureGroupedProjection(index, weights[index], types[index], rows[index], cols);
      nativeBatchSizes.setAtIndex(ValueLayout.JAVA_INT, index, batchSizes[index]);
      inputOffset += inputElements;
    }
    library.quantizedF32IndependentBatchedMatmul(
        nativeFormats,
        nativeWeightPointers,
        nativeWeightBytes,
        nativeRows,
        nativeBatchSizes,
        matrixCount,
        nativeInput,
        totalInputElements,
        nativeOutput,
        totalOutputElements,
        cols);
    int outputOffset = 0;
    for (int index = 0; index < matrixCount; index++) {
      copyOutput(outputs[index], outputOffset, groupedOutputElements[index]);
      outputOffset += groupedOutputElements[index];
    }
  }

  @Override
  public synchronized void multiply(
      float[] output,
      float[] input,
      MemorySegment weights,
      GgufTensorType type,
      int batchSize,
      int rows,
      int cols) {
    requireOpen();
    Objects.requireNonNull(type, "type");
    if (!supports(type)) {
      throw new UnsupportedOperationException("Rust kernel does not support GGUF " + type);
    }
    Objects.requireNonNull(output, "output");
    Objects.requireNonNull(input, "input");
    Objects.requireNonNull(weights, "weights");
    if (type == GgufTensorType.BF16) {
      library.bfloat16F32BatchedMatmul(
          weights, input, output, batchSize, rows, cols, bfloat16Lanes, bfloat16Fused);
      return;
    }
    int blockElements = blockElements(type);
    if (batchSize < 1 || rows < 1 || cols < 1 || cols % blockElements != 0) {
      throw new IllegalArgumentException(
          type
              + " batch and rows must be positive and cols must be a multiple of "
              + blockElements);
    }
    int inputElements = Math.multiplyExact(batchSize, cols);
    int outputElements = Math.multiplyExact(batchSize, rows);
    long weightBytes = requiredWeightBytes(type, rows, cols);
    if (input.length < inputElements
        || output.length < outputElements
        || weights.byteSize() < weightBytes) {
      throw new IllegalArgumentException(type + " projection buffers are smaller than its shape");
    }
    if (!weights.isNative()) {
      throw new IllegalArgumentException("weights must be backed by native or mapped memory");
    }

    ensureCapacity(inputElements, outputElements);
    MemorySegment.copy(input, 0, nativeInput, ValueLayout.JAVA_FLOAT, 0, inputElements);
    switch (type) {
      case Q4_0 ->
          library.q4_0F32BatchedMatmul(
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
      case Q5_0 ->
          library.q5_0F32BatchedMatmul(
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
      case Q5_1 ->
          library.q5_1F32BatchedMatmul(
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
      case PTQ1_0 ->
          library.ptq1_0F32BatchedMatmul(
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
      case TQ1_0 ->
          library.tq1_0F32BatchedMatmul(
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
      case Q8_0 -> {
        if (exactActivations) {
          library.q8_0F32ActivationBatchedMatmul(
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
        } else {
          library.q8_0F32BatchedMatmul(
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
        }
      }
      case Q4_K -> {
        if (sequentialQ4KReduction) {
          library.q4_KOrderedBatchedMatmul(
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
        } else if (imagePrefill && rows % 8 == 0) {
          library.q4_KRepackedBatchedMatmul(
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
        } else {
          library.q4_KF32BatchedMatmul(
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
        }
      }
      case Q5_K ->
          library.q5_KF32BatchedMatmul(
              imagePrefill,
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
      case Q6_K ->
          library.q6_KF32BatchedMatmul(
              imagePrefill,
              weights,
              weightBytes,
              nativeInput,
              inputElements,
              nativeOutput,
              outputElements,
              batchSize,
              rows,
              cols);
      default -> throw new AssertionError("validated unsupported GGUF type " + type);
    }
    MemorySegment.copy(nativeOutput, ValueLayout.JAVA_FLOAT, 0, output, 0, outputElements);
  }

  @Override
  public synchronized void close() {
    if (closed) {
      return;
    }
    closed = true;
    RuntimeException closeFailure = null;
    if (scratchArena != null) {
      try {
        scratchArena.close();
      } catch (RuntimeException failure) {
        closeFailure = failure;
      }
    }
    try {
      library.close();
    } catch (RuntimeException failure) {
      if (closeFailure == null) {
        closeFailure = failure;
      } else {
        closeFailure.addSuppressed(failure);
      }
    }
    if (closeFailure != null) {
      throw closeFailure;
    }
  }

  private void ensureCapacity(int requiredInput, int requiredOutput) {
    if (requiredInput <= inputCapacity && requiredOutput <= outputCapacity) {
      return;
    }
    int newInputCapacity = Math.max(requiredInput, inputCapacity);
    int newOutputCapacity = Math.max(requiredOutput, outputCapacity);
    if (scratchArena != null) {
      scratchArena.close();
    }
    scratchArena = Arena.ofShared();
    nativeInput = scratchArena.allocate(ValueLayout.JAVA_FLOAT, newInputCapacity);
    nativeOutput = scratchArena.allocate(ValueLayout.JAVA_FLOAT, newOutputCapacity);
    nativeFormats = scratchArena.allocate(ValueLayout.JAVA_INT, MAX_GROUPED_MATRICES);
    nativeWeightPointers = scratchArena.allocate(ValueLayout.ADDRESS, MAX_GROUPED_MATRICES);
    nativeWeightBytes = scratchArena.allocate(ValueLayout.JAVA_LONG, MAX_GROUPED_MATRICES);
    nativeRows = scratchArena.allocate(ValueLayout.JAVA_INT, MAX_GROUPED_MATRICES);
    nativeBatchSizes = scratchArena.allocate(ValueLayout.JAVA_INT, MAX_GROUPED_MATRICES);
    inputCapacity = newInputCapacity;
    outputCapacity = newOutputCapacity;
  }

  private void requireOpen() {
    if (closed) {
      throw new IllegalStateException("Rust GGUF kernel is closed");
    }
  }

  private boolean supportsGrouped(GgufTensorType type) {
    if (type == null) {
      return false;
    }
    return switch (type) {
      case Q4_0 -> library.supports(NativeKernelCapability.Q4_0_F32_GROUPED_BATCHED_MATMUL);
      case Q8_0 -> library.supports(NativeKernelCapability.Q8_0_F32_GROUPED_BATCHED_MATMUL);
      case Q4_K ->
          supports(type)
              && library.supports(NativeKernelCapability.Q4_K_F32_GROUPED_BATCHED_MATMUL);
      case Q5_K -> library.supports(NativeKernelCapability.Q5_K_F32_GROUPED_BATCHED_MATMUL);
      case Q6_K -> library.supports(NativeKernelCapability.Q6_K_F32_GROUPED_BATCHED_MATMUL);
      case TQ1_0 -> library.supports(NativeKernelCapability.TQ1_0_Q8_K_GROUPED_BATCHED_MATMUL);
      default -> false;
    };
  }

  private int validateGroupedProjection(
      float[] output,
      MemorySegment weights,
      GgufTensorType type,
      int batchSize,
      int rows,
      int cols) {
    return validateProjectionForDispatch(output, weights, type, batchSize, rows, cols, false);
  }

  /**
   * Shape and support validation shared by the grouped and independent dispatches.
   *
   * <p>{@code independent} is not cosmetic: the two dispatches support different type sets. Q5_0 is
   * admissible on the independent path, where every matrix quantizes its own activation, and
   * refused on the grouped one, where the group shares a single activation and that sharing
   * measured slower. Validating both against {@link #supportsGrouped} rejected a Q5_0 independent
   * dispatch that the kernel performs correctly.
   */
  private int validateProjectionForDispatch(
      float[] output,
      MemorySegment weights,
      GgufTensorType type,
      int batchSize,
      int rows,
      int cols,
      boolean independent) {
    Objects.requireNonNull(output, "output");
    Objects.requireNonNull(weights, "weights");
    Objects.requireNonNull(type, "type");
    if (independent ? !supportsIndependent(type) : !supportsGrouped(type)) {
      throw new UnsupportedOperationException(
          "Rust "
              + (independent ? "independent" : "grouped")
              + " kernel does not support GGUF "
              + type);
    }
    int blockElements = blockElements(type);
    if (batchSize < 1 || rows < 1 || cols < 1 || cols % blockElements != 0) {
      throw new IllegalArgumentException(
          type
              + " batch and rows must be positive and cols must be a multiple of "
              + blockElements);
    }
    int outputElements = Math.multiplyExact(batchSize, rows);
    long requiredWeightBytes = requiredWeightBytes(type, rows, cols);
    if (output.length < outputElements || weights.byteSize() < requiredWeightBytes) {
      throw new IllegalArgumentException(type + " projection buffers are smaller than its shape");
    }
    if (!weights.isNative()) {
      throw new IllegalArgumentException("weights must be backed by native or mapped memory");
    }
    return outputElements;
  }

  private void configureGroupedProjection(
      int index, MemorySegment weights, GgufTensorType type, int rows, int cols) {
    long requiredWeightBytes = requiredWeightBytes(type, rows, cols);
    nativeFormats.setAtIndex(ValueLayout.JAVA_INT, index, formatCode(type, rows));
    nativeWeightPointers.setAtIndex(ValueLayout.ADDRESS, index, weights);
    nativeWeightBytes.setAtIndex(ValueLayout.JAVA_LONG, index, requiredWeightBytes);
    nativeRows.setAtIndex(ValueLayout.JAVA_INT, index, rows);
  }

  private int prepareGroupedWorkspace(float[] input, int batchSize, int cols, int outputElements) {
    Objects.requireNonNull(input, "input");
    int inputElements = Math.multiplyExact(batchSize, cols);
    if (input.length < inputElements) {
      throw new IllegalArgumentException("quantized projection input is smaller than its shape");
    }
    ensureCapacity(inputElements, outputElements);
    MemorySegment.copy(input, 0, nativeInput, ValueLayout.JAVA_FLOAT, 0, inputElements);
    return inputElements;
  }

  private void invokeGrouped(
      GgufTensorType firstType,
      GgufTensorType secondType,
      GgufTensorType thirdType,
      int inputElements,
      int batchSize,
      int cols,
      int matrixCount,
      int outputElements) {
    boolean mixed = firstType != secondType || (thirdType != null && firstType != thirdType);
    NativeKernelCapability capability =
        mixed
            ? NativeKernelCapability.MIXED_K_F32_GROUPED_BATCHED_MATMUL
            : groupedCapability(firstType);
    String type = mixed ? "mixed K-quant" : firstType.toString();
    library.quantizedF32GroupedBatchedMatmul(
        type,
        capability,
        nativeFormats,
        nativeWeightPointers,
        nativeWeightBytes,
        nativeRows,
        matrixCount,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        cols);
  }

  private void invokeGrouped(
      GgufTensorType[] types,
      int matrixCount,
      int inputElements,
      int batchSize,
      int cols,
      int outputElements) {
    GgufTensorType firstType = types[0];
    boolean mixed = false;
    for (int index = 1; index < matrixCount; index++) {
      mixed |= firstType != types[index];
    }
    NativeKernelCapability capability =
        mixed
            ? NativeKernelCapability.MIXED_K_F32_GROUPED_BATCHED_MATMUL
            : groupedCapability(firstType);
    library.quantizedF32GroupedBatchedMatmul(
        mixed ? "mixed K-quant" : firstType.toString(),
        capability,
        nativeFormats,
        nativeWeightPointers,
        nativeWeightBytes,
        nativeRows,
        matrixCount,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        cols);
  }

  private static long requiredWeightBytes(GgufTensorType type, int rows, int cols) {
    long blockBytes =
        switch (type) {
          case Q4_0 -> 18L;
          case Q5_0 -> 22L;
          case Q5_1 -> 24L;
          case PTQ1_0 -> 28L;
          case TQ1_0 -> 54L;
          case Q8_0 -> 34L;
          case Q4_K -> 144L;
          case Q5_K -> 176L;
          case Q6_K -> 210L;
          default -> throw new UnsupportedOperationException("unsupported GGUF type " + type);
        };
    return Math.multiplyExact(
        Math.multiplyExact((long) rows, cols / blockElements(type)), blockBytes);
  }

  private boolean compatibleGroup(GgufTensorType firstType, GgufTensorType secondType) {
    return firstType == secondType
        || (isKQuant(firstType)
            && isKQuant(secondType)
            && library.supports(NativeKernelCapability.MIXED_K_F32_GROUPED_BATCHED_MATMUL))
        || sharedQ8Activation(firstType, secondType);
  }

  /**
   * Whether two different formats may group because they quantize activations identically.
   *
   * <p>Grouping shares one quantized activation across the group, so the real requirement is that
   * every matrix wants the same activation format -- which is exactly what the native entry point
   * checks, and why it is named {@code quantized_f32_mixed_grouped_batched_matmul}. Q4_0, Q8_0 and
   * PTQ1_0 all quantize to Q8_0, so a group mixing them is valid and always was.
   *
   * <p>This side was stricter than the kernel it guards: it grouped identical formats, or K-quants
   * under {@code MIXED_K}, and refused everything else. So a file whose projections mix formats
   * that want the same activation -- Q4_0 beside Q8_0, or TQ1_0 beside a K-quant head -- fell back
   * to one dispatch per matrix even though the group was valid.
   *
   * <p>Scope, measured rather than assumed: this is a no-op for a file whose projections are all
   * one type, which already grouped on the identity arm. LFM2.5-8B-A1B-Q4_0 is such a file -- its
   * 132 projection tensors are uniformly Q4_0, with F32 norms and a single Q6_K embedding -- and
   * regrouping it measured 28.52 against 28.74 tok/s, flat. The gap this closes is for mixed files
   * and for TQ1_0 models like maple, whose ternary projections could not group with their Q4_K head
   * under any previous rule.
   */
  private boolean sharedQ8Activation(GgufTensorType firstType, GgufTensorType secondType) {
    ActivationFamily family = activationFamily(firstType);
    return family != ActivationFamily.UNSHAREABLE
        && family == activationFamily(secondType)
        && library.supports(
            family == ActivationFamily.Q8_0
                ? NativeKernelCapability.MIXED_Q8_ACTIVATION_F32_GROUPED_BATCHED_MATMUL
                : NativeKernelCapability.MIXED_K_F32_GROUPED_BATCHED_MATMUL);
  }

  /** The activation quantization a weight format wants, which is what a group must agree on. */
  private enum ActivationFamily {
    Q8_0,
    Q8_K,
    UNSHAREABLE
  }

  /**
   * Mirrors the Rust {@code WeightFormat::activation_format}, which is the group's real constraint.
   *
   * <p>Q5_1 and the F32-activation Q8_0 variant map to F32 and have no quantized activation to
   * share, so they are {@code UNSHAREABLE}; Q5_0 is refused by {@link #groupable} for its own
   * measured reason and never reaches here.
   */
  private static ActivationFamily activationFamily(GgufTensorType type) {
    return switch (type) {
      case Q4_0, Q8_0 -> ActivationFamily.Q8_0;
      case Q4_K, Q5_K, Q6_K, TQ1_0 -> ActivationFamily.Q8_K;
      default -> ActivationFamily.UNSHAREABLE;
    };
  }

  /**
   * Whether a projection type may share one activation quantization with its group.
   *
   * <p>Every type the shim groups may, except Q5_0. On the controlled Qwen2.5-0.5B x86-64 profile
   * fused grouping recovered worker-barrier overhead and still decoded slower than independent Q5_0
   * projections — 37.33 against 38.94 tokens/s. This was a setting ({@code
   * models.native.q5_0.grouped}) that defaulted to off; it is now simply the decision, because a
   * route measured slower is not a route to offer. The figures are recorded in {@code
   * backend-native/README.md} but have no committed raw artifact, so they are due a re-run under
   * protocol before the grouped Q5_0 kernel is either adopted or deleted.
   */
  private static boolean groupable(GgufTensorType type) {
    // Q5_1 is excluded for a different reason from Q5_0's measured one: grouping shares a single
    // quantized activation between matrices, and Q5_1 dots against F32 activations, so there is
    // nothing to share. The shim refuses such a group rather than reading an empty activation.
    return type != GgufTensorType.Q5_0 && type != GgufTensorType.Q5_1;
  }

  private boolean compatibleGroup(
      GgufTensorType firstType, GgufTensorType secondType, GgufTensorType thirdType) {
    return (firstType == secondType && firstType == thirdType)
        || (isKQuant(firstType)
            && isKQuant(secondType)
            && isKQuant(thirdType)
            && library.supports(NativeKernelCapability.MIXED_K_F32_GROUPED_BATCHED_MATMUL))
        || (sharedQ8Activation(firstType, secondType) && sharedQ8Activation(secondType, thirdType));
  }

  private static boolean isKQuant(GgufTensorType type) {
    return type == GgufTensorType.Q4_K
        || type == GgufTensorType.Q5_K
        || type == GgufTensorType.Q6_K;
  }

  private static NativeKernelCapability groupedCapability(GgufTensorType type) {
    return switch (type) {
      case Q4_0 -> NativeKernelCapability.Q4_0_F32_GROUPED_BATCHED_MATMUL;
      case Q8_0 -> NativeKernelCapability.Q8_0_F32_GROUPED_BATCHED_MATMUL;
      case Q4_K -> NativeKernelCapability.Q4_K_F32_GROUPED_BATCHED_MATMUL;
      case Q5_K -> NativeKernelCapability.Q5_K_F32_GROUPED_BATCHED_MATMUL;
      case Q6_K -> NativeKernelCapability.Q6_K_F32_GROUPED_BATCHED_MATMUL;
      default -> throw new UnsupportedOperationException("unsupported GGUF type " + type);
    };
  }

  @Override
  public boolean preservesPrunedBatchRow(GgufTensorType type, int batchSize, int rowIndex) {
    if (!imagePrefill) return true;
    return switch (type) {
      case Q4_K -> rowIndex >= batchSize / 4 * 4;
      case Q5_K, Q6_K -> batchSize < 8;
      default -> true;
    };
  }

  private int formatCode(GgufTensorType type, int rows) {
    if (type == GgufTensorType.Q4_K && sequentialQ4KReduction) return 10;
    if (type == GgufTensorType.Q4_K && imagePrefill && rows % 8 == 0) return 11;
    if (imagePrefill && type == GgufTensorType.Q5_K) return 12;
    if (imagePrefill && type == GgufTensorType.Q6_K) return 13;
    return switch (type) {
      case Q4_0 -> 0;
      case Q8_0 -> 1;
      case Q4_K -> 2;
      case Q6_K -> 3;
      case Q5_K -> 4;
      case Q5_0 -> 5;
      case Q5_1 -> 6;
      default -> throw new UnsupportedOperationException("unsupported GGUF type " + type);
    };
  }

  private static int blockElements(GgufTensorType type) {
    return switch (type) {
      case Q4_0, Q5_0, Q5_1, Q8_0 -> 32;
      case PTQ1_0 -> 128;
      case TQ1_0 -> 256;
      case Q4_K, Q5_K, Q6_K -> 256;
      default -> throw new UnsupportedOperationException("unsupported GGUF type " + type);
    };
  }

  private void copyOutput(float[] output, int nativeOffset, int outputElements) {
    MemorySegment.copy(
        nativeOutput,
        ValueLayout.JAVA_FLOAT,
        Math.multiplyExact((long) nativeOffset, Float.BYTES),
        output,
        0,
        outputElements);
  }
}
