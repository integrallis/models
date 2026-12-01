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
package com.integrallis.models.backend.purejava.spi;

import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import java.lang.foreign.MemorySegment;
import java.util.Map;

/** Optional batched GGUF projection implementation injected into the Java transformer pipeline. */
public interface GgufBatchedMatrixKernel extends AutoCloseable {

  /** Whether this provider binds all arithmetic settings and native code to a portable identity. */
  default boolean supportsPortablePrefixes() {
    return false;
  }

  /**
   * Why this kernel cannot identify its portable-prefix arithmetic, or empty when it can.
   *
   * <p>The default derives the answer from {@link #supportsPortablePrefixes()}: a kernel that has
   * not opted in reports {@code MATRIX_KERNEL_UNSUPPORTED}. A native kernel that has opted in but
   * could not establish the identity of the library it loaded reports {@code
   * NATIVE_IDENTITY_UNAVAILABLE}. Implementations keep this consistent with {@link
   * #supportsPortablePrefixes()}.
   */
  default java.util.Optional<com.integrallis.models.api.PortablePrefixCapabilities.Status>
      portablePrefixBlocker() {
    return supportsPortablePrefixes()
        ? java.util.Optional.empty()
        : java.util.Optional.of(
            com.integrallis.models.api.PortablePrefixCapabilities.Status.MATRIX_KERNEL_UNSUPPORTED);
  }

  /** Stable exact implementation/configuration identity, never a display name or native path. */
  default String portablePrefixFingerprint() throws java.io.IOException {
    throw new UnsupportedOperationException("kernel does not identify portable prefix arithmetic");
  }

  /** Whether projecting one retained row preserves this batch's accumulation order. */
  default boolean preservesPrunedBatchRow(GgufTensorType type, int batchSize, int rowIndex) {
    return true;
  }

  /** Stable implementation identifier used in diagnostics. */
  default String implementation() {
    return "custom";
  }

  /**
   * Whether this decoder route requires the reference RMS and SwiGLU float32 arithmetic. The vision
   * route uses float64 accumulation of float32 squared values and a fixed exponential polynomial;
   * existing text routes retain their pinned reduction and activation contracts.
   */
  default boolean usesReferenceDecoderArithmetic() {
    return false;
  }

  /** Load-time planner recommendations needed to route eligible projections through this kernel. */
  default Map<String, String> planRecommendations() {
    return Map.of();
  }

  /** Returns whether this kernel can execute the Qwen 3.5 float32 Gated DeltaNet recurrence. */
  default boolean supportsGatedDeltaNet() {
    return false;
  }

  /** Whether the recurrence can serve these state dimensions. */
  default boolean supportsGatedDeltaNet(int keyDimension, int valueDimension) {
    return supportsGatedDeltaNet();
  }

  /** Applies a Gated DeltaNet token prefix while retaining caller-owned recurrent state. */
  default void gatedDeltaNet(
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
    throw new UnsupportedOperationException("injected kernel does not support Gated DeltaNet");
  }

  /**
   * Returns whether this kernel can advance a group of independent sequences in one launch.
   *
   * <p>Answering N questions about one piece of evidence is N independent recurrences that share
   * nothing. Issuing them one at a time leaves each on the calling thread; issuing them together is
   * what lets a kernel spread them across its pool.
   */
  default boolean supportsGroupedGatedDeltaNet() {
    return false;
  }

  /**
   * Advances {@code rowCount} sequences by one token each against one recurrent state apiece.
   *
   * <p>{@code state} is addressed by slot and {@code rowStateSlot} maps row to slot, because a
   * group whose questions differ in length stops feeding the short ones first and the rows still
   * advancing are then a scattered subset of the slots. Null means row {@code i} owns slot {@code
   * i}.
   */
  default void groupedGatedDeltaNet(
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
    throw new UnsupportedOperationException(
        "injected kernel does not support grouped Gated DeltaNet");
  }

  /** A prepared view owned by the same scratch owner as its backing array. */
  interface FloatArrayView {
    /** Returns the original array; preparation must not copy or replace it. */
    float[] values();
  }

  /**
   * Prepares an optional reusable view without retaining it in the provider. The caller owns the
   * returned view and its lifetime together with the backing array. Java-only providers return
   * null.
   */
  default FloatArrayView prepareFloatArray(float[] values) {
    return null;
  }

  /** Prepared equivalent of {@link #trySwiGlu(float[], int, float[], int, float[], int, int)}. */
  default boolean trySwiGlu(
      FloatArrayView out,
      int outAt,
      FloatArrayView gate,
      int gateAt,
      FloatArrayView up,
      int upAt,
      int length) {
    return false;
  }

  /**
   * Executes the float SwiGLU contract when supported for these inputs. Returning false must leave
   * every caller buffer untouched so the Java implementation can perform the operation.
   */
  default boolean trySwiGlu(
      float[] out, int outAt, float[] gate, int gateAt, float[] up, int upAt, int length) {
    return false;
  }

  /** Whether this provider can prepare the paired gates and convolution activations. */
  default boolean supportsRecurrentActivations() {
    return false;
  }

  /** Optional sigmoid and scaled softplus. A declined operation leaves every array untouched. */
  default boolean trySigmoidAndScaledSoftplus(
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
    return false;
  }

  /** Prepared counterpart; a declined operation leaves all arrays untouched. */
  default boolean trySigmoidAndScaledSoftplus(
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
    return false;
  }

  /** Optional causal convolution/SiLU. A declined operation leaves values and history untouched. */
  default boolean tryCausalDepthwiseConv1dSilu(
      float[] values,
      int valuesAt,
      float[] history,
      int historyAt,
      float[] weights,
      int weightsAt,
      int channels,
      int kernel) {
    return false;
  }

  /** Prepared counterpart; a declined operation leaves all arrays untouched. */
  default boolean tryCausalDepthwiseConv1dSilu(
      FloatArrayView values,
      int valuesAt,
      FloatArrayView history,
      int historyAt,
      FloatArrayView weights,
      int weightsAt,
      int channels,
      int kernel) {
    return false;
  }

  /**
   * Requires Java's sequential Q4_K floating-point block fold before any projections execute.
   * Implementations must select that arithmetic or decline Q4_K eligibility, including groups. This
   * setting belongs to this provider, not to a shared native worker context.
   */
  default void requireSequentialQ4KReduction() {
    if (supports(GgufTensorType.Q4_K)) {
      throw new UnsupportedOperationException("kernel cannot guarantee sequential Q4_K reduction");
    }
  }

  /** Returns whether this implementation supports the given GGUF weight format. */
  boolean supports(GgufTensorType type);

  /**
   * Returns whether this implementation should execute a particular projection shape.
   *
   * <p>Implementations may reject supported formats when boundary or scheduling overhead would make
   * a specific shape slower than the Java kernel.
   */
  default boolean isEligible(GgufTensorType type, int batchSize, int rows, int cols) {
    return supports(type);
  }

  /** Returns whether two weight formats can share one activation preparation. */
  default boolean supportsDual(GgufTensorType firstType, GgufTensorType secondType) {
    return false;
  }

  /** Returns whether two projections can share one native activation preparation. */
  default boolean isDualEligible(
      GgufTensorType firstType,
      int firstRows,
      GgufTensorType secondType,
      int secondRows,
      int batchSize,
      int cols) {
    return false;
  }

  /** Computes two projections from the same batch-major input. */
  default void multiplyDual(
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
    throw new UnsupportedOperationException("injected kernel does not support dual projections");
  }

  /** Returns whether three weight formats can share one activation preparation. */
  default boolean supportsTriple(
      GgufTensorType firstType, GgufTensorType secondType, GgufTensorType thirdType) {
    return false;
  }

  /** Returns whether three projections can share one native activation preparation. */
  default boolean isTripleEligible(
      GgufTensorType firstType,
      int firstRows,
      GgufTensorType secondType,
      int secondRows,
      GgufTensorType thirdType,
      int thirdRows,
      int batchSize,
      int cols) {
    return false;
  }

  /** Computes three projections from the same batch-major input. */
  default void multiplyTriple(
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
    throw new UnsupportedOperationException("injected kernel does not support triple projections");
  }

  /** Returns whether several projections can share one activation preparation. */
  default boolean isGroupedEligible(
      GgufTensorType[] types, int[] rows, int matrixCount, int batchSize, int cols) {
    return false;
  }

  /** Computes several projections from the same batch-major input. */
  default void multiplyGrouped(
      float[][] outputs,
      MemorySegment[] weights,
      GgufTensorType[] types,
      int[] rows,
      int matrixCount,
      float[] input,
      int batchSize,
      int cols) {
    throw new UnsupportedOperationException("injected kernel does not support grouped projections");
  }

  /** Returns whether several projections with distinct inputs can share one native dispatch. */
  default boolean isIndependentEligible(
      GgufTensorType[] types, int[] rows, int matrixCount, int batchSize, int cols) {
    return false;
  }

  /** Computes several independent projections in one dispatch. */
  default void multiplyIndependent(
      float[][] outputs,
      MemorySegment[] weights,
      GgufTensorType[] types,
      int[] rows,
      int matrixCount,
      float[][] inputs,
      int batchSize,
      int cols) {
    throw new UnsupportedOperationException(
        "injected kernel does not support independent projections");
  }

  /** Returns whether independent projections may use different batch sizes in one dispatch. */
  default boolean isRaggedIndependentEligible(
      GgufTensorType[] types, int[] rows, int[] batchSizes, int matrixCount, int cols) {
    return false;
  }

  /** Computes independent projections with one batch size per matrix in one dispatch. */
  default void multiplyRaggedIndependent(
      float[][] outputs,
      MemorySegment[] weights,
      GgufTensorType[] types,
      int[] rows,
      int[] batchSizes,
      int matrixCount,
      float[][] inputs,
      int cols) {
    throw new UnsupportedOperationException(
        "injected kernel does not support ragged independent projections");
  }

  /** Computes batch-major matrix multiplication for a supported mapped GGUF tensor. */
  void multiply(
      float[] output,
      float[] input,
      MemorySegment weights,
      GgufTensorType type,
      int batchSize,
      int rows,
      int cols);

  @Override
  default void close() {}

  /** Returns the no-op provider used by the pure-Java backend. */
  static GgufBatchedMatrixKernel none() {
    return NoKernel.INSTANCE;
  }

  enum NoKernel implements GgufBatchedMatrixKernel {
    INSTANCE;

    @Override
    public boolean supportsPortablePrefixes() {
      return true;
    }

    @Override
    public String portablePrefixFingerprint() {
      return "vector-api";
    }

    @Override
    public String implementation() {
      return "vector-api";
    }

    @Override
    public boolean supports(GgufTensorType type) {
      return false;
    }

    @Override
    public void multiply(
        float[] output,
        float[] input,
        MemorySegment weights,
        GgufTensorType type,
        int batchSize,
        int rows,
        int cols) {
      throw new UnsupportedOperationException("no injected GGUF batched matrix kernel");
    }
  }

  /** Whether {@link #groupedAttention} is backed by a native kernel. */
  default boolean supportsGroupedAttention() {
    return false;
  }

  /**
   * Grouped-query attention for one query row over up to two cached key/value spans (the second may
   * have zero positions), writing every head's output. Only valid when {@link
   * #supportsGroupedAttention()} is true.
   */
  default void groupedAttention(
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
    throw new UnsupportedOperationException("no grouped attention kernel");
  }
}
