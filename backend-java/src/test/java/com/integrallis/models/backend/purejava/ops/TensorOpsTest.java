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
package com.integrallis.models.backend.purejava.ops;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.quant.Mxfp4Dequantizer;
import com.integrallis.vectors.core.GgufQ4Kernel;
import com.integrallis.vectors.core.GgufQ6BatchedKernel;
import com.integrallis.vectors.core.VectorUtil;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.function.IntUnaryOperator;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("unit")
class TensorOpsTest {

  @Nested
  class RmsNorm {

    @Test
    void doubleAccumulationMatchesIndependentGgmlFixturesWithOffsetsAndAliases() throws Exception {
      for (int size : new int[] {7, 32, 4096, 8193}) {
        float[][] fixture = new float[3][];
        String[] parts = {"input", "weight", "expected"};
        for (int part = 0; part < parts.length; part++) {
          try (var stream =
              TensorOpsTest.class.getResourceAsStream(
                  "/rms-ggml/" + size + "-" + parts[part] + ".f32")) {
            assertThat(stream).isNotNull();
            var values =
                ByteBuffer.wrap(stream.readAllBytes())
                    .order(ByteOrder.LITTLE_ENDIAN)
                    .asFloatBuffer();
            fixture[part] = new float[values.remaining()];
            values.get(fixture[part]);
          }
        }
        float[] input = new float[size + 2];
        input[0] = 99f;
        input[size + 1] = 77f;
        System.arraycopy(fixture[0], 0, input, 1, size);
        float[] output = input.clone();
        TensorOps.rmsNorm(output, 1, input, 1, fixture[1], size, 1e-5f, true);
        assertThat(java.util.Arrays.copyOfRange(output, 1, size + 1)).containsExactly(fixture[2]);
        assertThat(output[0]).isEqualTo(99f);
        assertThat(output[size + 1]).isEqualTo(77f);
        TensorOps.rmsNorm(input, 1, input, 1, fixture[1], size, 1e-5f, true);
        assertThat(input).containsExactly(output);
      }
    }

    @Test
    void identityWeightNormalizesCorrectly() {
      float[] x = {3.0f, 4.0f};
      float[] weight = {1.0f, 1.0f};
      float[] out = new float[2];

      TensorOps.rmsNorm(out, x, weight, 2, 1e-5f);

      // rms = sqrt((9+16)/2) = sqrt(12.5) ≈ 3.536
      float rms = (float) Math.sqrt(12.5f);
      assertThat(out[0]).isCloseTo(3.0f / rms, within(1e-4f));
      assertThat(out[1]).isCloseTo(4.0f / rms, within(1e-4f));
    }

    @Test
    void weightScalesOutput() {
      float[] x = {1.0f, 1.0f};
      float[] weight = {2.0f, 3.0f};
      float[] out = new float[2];

      TensorOps.rmsNorm(out, x, weight, 2, 1e-5f);

      // rms = sqrt((1+1)/2) = 1.0
      assertThat(out[0]).isCloseTo(2.0f, within(1e-4f));
      assertThat(out[1]).isCloseTo(3.0f, within(1e-4f));
    }
  }

  @Nested
  class LayerNorm {

    @Test
    void centersScalesAndBiasesTheRow() {
      float[] x = {1.0f, 2.0f, 3.0f};
      float[] weight = {2.0f, 3.0f, 4.0f};
      float[] bias = {0.5f, 1.0f, 1.5f};
      float[] out = new float[3];

      TensorOps.layerNorm(out, 0, x, 0, weight, bias, 3, 0.0f);

      assertThat(out[0]).isCloseTo(-1.9494897f, within(1e-6f));
      assertThat(out[1]).isEqualTo(1.0f);
      assertThat(out[2]).isCloseTo(6.3989797f, within(1e-6f));
    }

    @Test
    void supportsOffsetsAndInPlaceNormalization() {
      float[] values = {99.0f, 1.0f, 2.0f, 3.0f, 98.0f};
      float[] weight = {1.0f, 1.0f, 1.0f};
      float[] bias = {0.0f, 0.0f, 0.0f};

      TensorOps.layerNorm(values, 1, values, 1, weight, bias, 3, 0.0f);

      assertThat(values[0]).isEqualTo(99.0f);
      assertThat(values[1]).isCloseTo(-1.2247449f, within(1e-6f));
      assertThat(values[2]).isZero();
      assertThat(values[3]).isCloseTo(1.2247449f, within(1e-6f));
      assertThat(values[4]).isEqualTo(98.0f);
    }
  }

  @Nested
  class Matmul {

    @Test
    void identityMatrix() {
      // 2x2 identity * [1, 2] = [1, 2]
      float[] weight = {1, 0, 0, 1};
      float[] x = {1.0f, 2.0f};
      float[] out = new float[2];

      TensorOps.matmul(out, x, weight, 2, 2);

      assertThat(out[0]).isEqualTo(1.0f);
      assertThat(out[1]).isEqualTo(2.0f);
    }

    @Test
    void known3x2Product() {
      // [[1,2],[3,4],[5,6]] * [1,2] = [5, 11, 17]
      float[] weight = {1, 2, 3, 4, 5, 6};
      float[] x = {1.0f, 2.0f};
      float[] out = new float[3];

      TensorOps.matmul(out, x, weight, 3, 2);

      assertThat(out[0]).isEqualTo(5.0f);
      assertThat(out[1]).isEqualTo(11.0f);
      assertThat(out[2]).isEqualTo(17.0f);
    }

    @Test
    void delegatesToVectorsRowMajorGemvSemantics() {
      int rows = 5;
      int cols = 7;
      float[] x = {0.25f, -1.0f, 2.5f, 0.0f, 3.0f, -0.5f, 1.25f};
      float[] weight = new float[rows * cols];
      for (int i = 0; i < weight.length; i++) {
        weight[i] = (i % 9 - 4) * 0.125f;
      }
      float[] expected = new float[rows];
      float[] actual = new float[rows];

      VectorUtil.batchDotProduct(x, weight, rows, cols, expected);
      TensorOps.matmul(actual, x, weight, rows, cols);

      for (int row = 0; row < rows; row++) {
        assertThat(actual[row]).isCloseTo(expected[row], within(1e-5f));
      }
    }

    @Test
    void ggufF32MatrixUsesMappedVectorsKernel() {
      float[] x = {1.0f, 2.0f};
      ByteBuffer bytes = ByteBuffer.allocate(6 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
      for (float value : new float[] {1, 2, 3, 4, 5, 6}) {
        bytes.putFloat(value);
      }

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment weight = arena.allocate(bytes.capacity());
        MemorySegment.copy(bytes.array(), 0, weight, ValueLayout.JAVA_BYTE, 0, bytes.capacity());
        float[] actual = new float[3];

        TensorOps.ggufMatmul(actual, x, weight, GgufTensorType.F32, 3, 2);

        assertThat(actual).containsExactly(5.0f, 11.0f, 17.0f);
      }
    }

    /**
     * The F32 projection must not depend on JIT state. vectors-core's mapped F32 GEMV reduces its
     * lanes with {@code reduceLanes(ADD)}, whose float order differs between the interpreted/C1
     * fallback and the C2 intrinsic, so the same projection changed its last bits once C2 compiled
     * it (see benchmark-results/2026-09-16-flaky-injected-attention). Requiring equality with the
     * independent eight-lane scalar reference pins the arithmetic to one reduction order in every
     * tier.
     */
    @Test
    void ggufF32MatrixIsBitIdenticalToTheOrderDefinedRowDotProduct() {
      int rows = 7;
      int cols = 67;
      java.util.Random random = new java.util.Random(20260916L);
      float[] x = new float[cols];
      float[] weights = new float[rows * cols];
      for (int col = 0; col < cols; col++) {
        x[col] = (float) (random.nextGaussian() * Math.pow(10, random.nextInt(7) - 3));
      }
      for (int index = 0; index < weights.length; index++) {
        weights[index] = (float) (random.nextGaussian() * Math.pow(10, random.nextInt(7) - 3));
      }
      ByteBuffer bytes =
          ByteBuffer.allocate(weights.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
      for (float value : weights) {
        bytes.putFloat(value);
      }
      float[] expected = new float[rows];
      for (int row = 0; row < rows; row++) {
        expected[row] = PinnedReductionTest.referenceDot(x, 0, weights, row * cols, cols);
      }

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment weight = arena.allocate(bytes.capacity());
        MemorySegment.copy(bytes.array(), 0, weight, ValueLayout.JAVA_BYTE, 0, bytes.capacity());
        float[] actual = new float[rows];

        TensorOps.ggufMatmul(actual, x, weight, GgufTensorType.F32, rows, cols);

        assertThat(actual).containsExactly(expected);
      }
    }

    @Test
    void bf16MatrixUsesMappedVectorsKernelForSingleAndBatchedActivations() {
      float[] singleInput = {1.0f, 2.0f};
      float[] batchInput = {1.0f, 2.0f, -1.0f, 0.5f};
      MemorySegment weight =
          MemorySegment.ofArray(bf16Bits(0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0));
      float[] singleOutput = new float[3];
      float[] batchOutput = new float[6];

      TensorOps.ggufMatmul(singleOutput, singleInput, weight, GgufTensorType.BF16, 3, 2);
      TensorOps.ggufBatchedMatmul(
          batchOutput,
          batchInput,
          weight,
          GgufTensorType.BF16,
          2,
          3,
          2,
          new byte[0],
          new float[0],
          new int[0],
          new short[0],
          new float[0],
          GgufQ4Kernel.WIDENED);

      assertThat(TensorOps.supportsBatchedMatmul(GgufTensorType.BF16)).isTrue();
      assertThat(singleOutput).containsExactly(5.0f, 11.0f, 17.0f);
      assertThat(batchOutput).containsExactly(5.0f, 11.0f, 17.0f, 0.0f, -1.0f, -2.0f);
    }

    @Test
    void f16MatrixSupportsBatchedActivationsWithoutExpandingWeights() {
      float[] batchInput = {1.0f, 2.0f, -1.0f, 0.5f};
      MemorySegment weight = MemorySegment.ofArray(f16Bits(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f));
      float[] batchOutput = new float[6];

      TensorOps.ggufBatchedMatmul(
          batchOutput,
          batchInput,
          weight,
          GgufTensorType.F16,
          2,
          3,
          2,
          new byte[0],
          new float[0],
          new int[0],
          new short[0],
          new float[0],
          GgufQ4Kernel.WIDENED);

      assertThat(TensorOps.supportsBatchedMatmul(GgufTensorType.F16)).isTrue();
      assertThat(batchOutput).containsExactly(5.0f, 11.0f, 17.0f, 0.0f, -1.0f, -2.0f);
    }

    @Test
    void exactMappedProjectionRetainsF32Activations() {
      float[] batchInput = {1.0f, 2.0f, -1.0f, 0.5f};
      MemorySegment weight = MemorySegment.ofArray(f16Bits(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f));
      float[] actual = new float[6];

      TensorOps.ggufExactBatchedMatmul(
          actual, batchInput, weight, GgufTensorType.F16, 2, 3, 2, new float[2]);

      assertThat(actual).containsExactly(5.0f, 11.0f, 17.0f, 0.0f, -1.0f, -2.0f);
    }
  }

  @Nested
  class QuantizedMatmul {

    @Test
    void explicitQ4KernelPolicyReachesTheVectorKernel() {
      int cols = 1024;
      int rows = 2;
      float[] query = new float[cols];
      for (int col = 0; col < cols; col++) {
        query[col] = (col - 509) / 127.0f;
      }
      byte[] block = q4Block(0.125f);
      byte[] weights = new byte[rows * (cols / 32) * block.length];
      for (int offset = 0; offset < weights.length; offset += block.length) {
        System.arraycopy(block, 0, weights, offset, block.length);
      }
      float[] widened = new float[rows];
      float[] pairwise = new float[rows];
      float[] unsignedPairwise = new float[rows];
      MemorySegment qWeight = MemorySegment.ofArray(weights);

      TensorOps.ggufMatmul(
          widened,
          query,
          qWeight,
          GgufTensorType.Q4_0,
          rows,
          cols,
          new byte[cols],
          new float[cols / 32],
          q4Corrections(cols),
          new short[cols / 16],
          GgufQ4Kernel.WIDENED);
      TensorOps.ggufMatmul(
          pairwise,
          query,
          qWeight,
          GgufTensorType.Q4_0,
          rows,
          cols,
          new byte[cols],
          new float[cols / 32],
          q4Corrections(cols),
          new short[cols / 16],
          GgufQ4Kernel.SHORT_PAIRWISE);
      TensorOps.ggufMatmul(
          unsignedPairwise,
          query,
          qWeight,
          GgufTensorType.Q4_0,
          rows,
          cols,
          new byte[cols],
          new float[cols / 32],
          q4Corrections(cols),
          new short[cols / 16],
          GgufQ4Kernel.UNSIGNED_PAIRWISE);

      assertThat(pairwise).containsExactly(widened);
      assertThat(unsignedPairwise).containsExactly(widened);
    }

    @Test
    void q4_0BatchedMatmulMatchesIndependentQueries() {
      int batchSize = 3;
      int cols = 32;
      float[] queries = new float[batchSize * cols];
      float[] expected = new float[batchSize];
      float[] actual = new float[batchSize];
      for (int batch = 0; batch < batchSize; batch++) {
        for (int col = 0; col < cols; col++) {
          queries[batch * cols + col] = ((batch + 1) * (col - 13)) / 17.0f;
        }
      }

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, q4Block(0.5f));
        for (int batch = 0; batch < batchSize; batch++) {
          float[] query = new float[cols];
          System.arraycopy(queries, batch * cols, query, 0, cols);
          float[] result = new float[1];
          TensorOps.ggufMatmul(result, query, qWeight, GgufTensorType.Q4_0, 1, cols);
          expected[batch] = result[0];
        }

        TensorOps.ggufBatchedMatmul(
            actual,
            queries,
            qWeight,
            GgufTensorType.Q4_0,
            batchSize,
            1,
            cols,
            new byte[batchSize * cols],
            new float[batchSize * (cols / 32)],
            q4Corrections(batchSize * cols),
            new short[batchSize * (cols / 16)],
            new float[batchSize * 8],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(actual).containsExactly(expected);
    }

    @Test
    void q8_0BatchedMatmulMatchesIndependentQueries() {
      int batchSize = 3;
      int cols = 32;
      float[] queries = new float[batchSize * cols];
      float[] expected = new float[batchSize];
      float[] actual = new float[batchSize];
      for (int batch = 0; batch < batchSize; batch++) {
        for (int col = 0; col < cols; col++) {
          queries[batch * cols + col] =
              (float) Math.sin((batch + 0.5) * (col + 0.75)) * (batch + 0.625f);
        }
      }

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, q8Block(0.125f));
        for (int batch = 0; batch < batchSize; batch++) {
          float[] query = new float[cols];
          System.arraycopy(queries, batch * cols, query, 0, cols);
          float[] result = new float[1];
          TensorOps.ggufMatmul(result, query, qWeight, GgufTensorType.Q8_0, 1, cols);
          expected[batch] = result[0];
        }

        TensorOps.ggufBatchedMatmul(
            actual,
            queries,
            qWeight,
            GgufTensorType.Q8_0,
            batchSize,
            1,
            cols,
            new byte[batchSize * cols],
            new float[batchSize * (cols / 32)],
            q4Corrections(batchSize * cols),
            new short[0],
            new float[0],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(TensorOps.supportsBatchedMatmul(GgufTensorType.Q8_0)).isTrue();
      assertThat(actual).containsExactly(expected);
    }

    @Test
    void q5_0BatchedMatmulMatchesIndependentQueries() {
      int batchSize = 3;
      int cols = 32;
      float[] queries = repeatingQueries(batchSize, cols);
      float[] expected = new float[batchSize];
      float[] actual = new float[batchSize];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, q5Block(0.25f, i -> (i * 7) % 32 - 16));
        for (int batch = 0; batch < batchSize; batch++) {
          float[] query = new float[cols];
          System.arraycopy(queries, batch * cols, query, 0, cols);
          float[] result = new float[1];
          TensorOps.ggufMatmul(result, query, qWeight, GgufTensorType.Q5_0, 1, cols);
          expected[batch] = result[0];
        }

        TensorOps.ggufBatchedMatmul(
            actual,
            queries,
            qWeight,
            GgufTensorType.Q5_0,
            batchSize,
            1,
            cols,
            new byte[batchSize * cols],
            new float[batchSize * (cols / 32)],
            q4Corrections(batchSize * cols),
            new short[0],
            new float[0],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(TensorOps.supportsBatchedMatmul(GgufTensorType.Q5_0)).isTrue();
      assertThat(actual).containsExactly(expected);
    }

    @Test
    void q8_0DualBatchedMatmulMatchesSeparateBatchedProjectionsExactly() {
      int batchSize = 3;
      int cols = 32;
      float[] input = repeatingQueries(batchSize, cols);
      float[] expectedFirst = new float[batchSize];
      float[] expectedSecond = new float[batchSize];
      float[] actualFirst = new float[batchSize];
      float[] actualSecond = new float[batchSize];
      byte[] quants = new byte[batchSize * cols];
      float[] scales = new float[batchSize * (cols / 32)];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment firstWeight = copy(arena, q8Block(0.125f));
        MemorySegment secondWeight = copy(arena, q8Block(-0.25f));
        TensorOps.ggufBatchedMatmul(
            expectedFirst,
            input,
            firstWeight,
            GgufTensorType.Q8_0,
            batchSize,
            1,
            cols,
            quants,
            scales,
            q4Corrections(batchSize * cols),
            new short[0],
            new float[0],
            GgufQ4Kernel.WIDENED);
        TensorOps.ggufBatchedMatmul(
            expectedSecond,
            input,
            secondWeight,
            GgufTensorType.Q8_0,
            batchSize,
            1,
            cols,
            quants,
            scales,
            q4Corrections(batchSize * cols),
            new short[0],
            new float[0],
            GgufQ4Kernel.WIDENED);

        TensorOps.ggufDualBatchedMatmul(
            actualFirst,
            firstWeight,
            GgufTensorType.Q8_0,
            1,
            actualSecond,
            secondWeight,
            GgufTensorType.Q8_0,
            1,
            input,
            batchSize,
            cols,
            quants,
            scales,
            q4Corrections(batchSize * cols),
            new short[0],
            new float[0],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(actualFirst).containsExactly(expectedFirst);
      assertThat(actualSecond).containsExactly(expectedSecond);
    }

    @Test
    void q4_KBatchedMatmulMatchesIndependentQueries() {
      int batchSize = 3;
      int cols = 256;
      float[] queries = new float[batchSize * cols];
      float[] expected = new float[batchSize];
      float[] actual = new float[batchSize];
      for (int batch = 0; batch < batchSize; batch++) {
        for (int col = 0; col < cols; col++) {
          queries[batch * cols + col] =
              (float) Math.cos((batch + 1.0) * (col + 0.5)) * (batch + 0.25f);
        }
      }

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, q4KBlock(0.125f, 0.0625f, 7));
        for (int batch = 0; batch < batchSize; batch++) {
          float[] query = new float[cols];
          System.arraycopy(queries, batch * cols, query, 0, cols);
          float[] result = new float[1];
          TensorOps.ggufMatmul(result, query, qWeight, GgufTensorType.Q4_K, 1, cols);
          expected[batch] = result[0];
        }

        TensorOps.ggufBatchedMatmul(
            actual,
            queries,
            qWeight,
            GgufTensorType.Q4_K,
            batchSize,
            1,
            cols,
            new byte[batchSize * cols],
            new float[batchSize * (cols / 256)],
            q4Corrections(batchSize * cols),
            new short[batchSize * (cols / 16)],
            new float[0],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(TensorOps.supportsBatchedMatmul(GgufTensorType.Q4_K)).isTrue();
      assertThat(actual).containsExactly(expected);
    }

    @Test
    void q5_KBatchedMatmulMatchesIndependentQueries() {
      int batchSize = 3;
      int cols = 256;
      float[] queries = new float[batchSize * cols];
      float[] expected = new float[batchSize];
      float[] actual = new float[batchSize];
      for (int batch = 0; batch < batchSize; batch++) {
        for (int col = 0; col < cols; col++) {
          queries[batch * cols + col] =
              (float) Math.sin((batch + 0.75) * (col + 0.25)) * (batch + 0.5f);
        }
      }
      int[] scales = {5, 12, 30, 60, 7, 15, 31, 63};
      int[] mins = {3, 8, 20, 45, 1, 10, 25, 50};

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight =
            copy(arena, q5KBlock(0.125f, 0.0625f, i -> (i * 7 + 3) % 32, scales, mins));
        for (int batch = 0; batch < batchSize; batch++) {
          float[] query = new float[cols];
          System.arraycopy(queries, batch * cols, query, 0, cols);
          float[] result = new float[1];
          TensorOps.ggufMatmul(result, query, qWeight, GgufTensorType.Q5_K, 1, cols);
          expected[batch] = result[0];
        }

        TensorOps.ggufBatchedMatmul(
            actual,
            queries,
            qWeight,
            GgufTensorType.Q5_K,
            batchSize,
            1,
            cols,
            new byte[batchSize * cols],
            new float[batchSize * (cols / 256)],
            q4Corrections(batchSize * cols),
            new short[batchSize * (cols / 16)],
            new float[0],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(TensorOps.supportsBatchedMatmul(GgufTensorType.Q5_K)).isTrue();
      assertThat(actual).containsExactly(expected);
    }

    @Test
    void q6_KBatchedMatmulMatchesIndependentQueries() {
      int batchSize = 5;
      int cols = 256;
      float[] queries = new float[batchSize * cols];
      float[] expected = new float[batchSize];
      float[] actual = new float[batchSize];
      for (int batch = 0; batch < batchSize; batch++) {
        for (int col = 0; col < cols; col++) {
          queries[batch * cols + col] =
              (float) Math.sin((batch + 0.5) * (col + 1.0)) * (batch + 0.75f);
        }
      }

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight =
            copy(arena, q6KBlock(0.125f, i -> (i * 11) % 64 - 32, i -> (i % 9) - 4));
        for (int batch = 0; batch < batchSize; batch++) {
          float[] query = new float[cols];
          System.arraycopy(queries, batch * cols, query, 0, cols);
          float[] result = new float[1];
          TensorOps.ggufMatmul(result, query, qWeight, GgufTensorType.Q6_K, 1, cols);
          expected[batch] = result[0];
        }

        TensorOps.ggufBatchedMatmul(
            actual,
            queries,
            qWeight,
            GgufTensorType.Q6_K,
            batchSize,
            1,
            cols,
            new byte[batchSize * cols],
            new float[batchSize * (cols / 256)],
            q4Corrections(batchSize * cols),
            new short[0],
            new float[0],
            GgufQ4Kernel.WIDENED,
            GgufQ6BatchedKernel.TWO_QUERY_BLOCK);
      }

      assertThat(TensorOps.supportsBatchedMatmul(GgufTensorType.Q6_K)).isTrue();
      assertThat(actual).containsExactly(expected);
    }

    @Test
    void q4_0MatchesVectorsGgmlQ8_0ActivationSemantics() {
      float[] x = repeatingQuery(32);
      byte[] row = q4Block(0.5f);
      float[] expected = new float[1];
      float[] actual = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, row);

        VectorUtil.ggufQ4_0Q8_0BatchDotProduct(
            x, qWeight, 1, 32, expected, new byte[32], new float[1], q4Corrections(32));
        TensorOps.quantizedMatmul(actual, x, qWeight, GgufTensorType.Q4_0, 1, 32);

        assertThat(actual[0]).isCloseTo(expected[0], within(1e-5f));
      }
    }

    @Test
    void q4_0DualMatmulMatchesSeparateProjectionsExactly() {
      int cols = 32;
      float[] input = repeatingQuery(cols);
      float[] expectedFirst = new float[1];
      float[] expectedSecond = new float[1];
      float[] actualFirst = new float[1];
      float[] actualSecond = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment firstWeight = copy(arena, q4Block(0.5f));
        MemorySegment secondWeight = copy(arena, q4Block(-0.25f));
        TensorOps.ggufMatmul(expectedFirst, input, firstWeight, GgufTensorType.Q4_0, 1, cols);
        TensorOps.ggufMatmul(expectedSecond, input, secondWeight, GgufTensorType.Q4_0, 1, cols);

        TensorOps.ggufDualMatmul(
            actualFirst,
            firstWeight,
            GgufTensorType.Q4_0,
            1,
            actualSecond,
            secondWeight,
            GgufTensorType.Q4_0,
            1,
            input,
            cols,
            new byte[cols],
            new float[cols / 32],
            q4Corrections(cols),
            new short[cols / 16],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(actualFirst).containsExactly(expectedFirst);
      assertThat(actualSecond).containsExactly(expectedSecond);
    }

    @Test
    void q4_0TripleMatmulMatchesSeparateProjectionsExactly() {
      int cols = 32;
      float[] input = repeatingQuery(cols);
      float[] expectedFirst = new float[1];
      float[] expectedSecond = new float[1];
      float[] expectedThird = new float[1];
      float[] actualFirst = new float[1];
      float[] actualSecond = new float[1];
      float[] actualThird = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment firstWeight = copy(arena, q4Block(0.5f));
        MemorySegment secondWeight = copy(arena, q4Block(-0.25f));
        MemorySegment thirdWeight = copy(arena, q4Block(0.125f));
        TensorOps.ggufMatmul(expectedFirst, input, firstWeight, GgufTensorType.Q4_0, 1, cols);
        TensorOps.ggufMatmul(expectedSecond, input, secondWeight, GgufTensorType.Q4_0, 1, cols);
        TensorOps.ggufMatmul(expectedThird, input, thirdWeight, GgufTensorType.Q4_0, 1, cols);

        TensorOps.ggufTripleMatmul(
            actualFirst,
            firstWeight,
            GgufTensorType.Q4_0,
            1,
            actualSecond,
            secondWeight,
            GgufTensorType.Q4_0,
            1,
            actualThird,
            thirdWeight,
            GgufTensorType.Q4_0,
            1,
            input,
            cols,
            new byte[cols],
            new float[cols / 32],
            q4Corrections(cols),
            new short[cols / 16],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(actualFirst).containsExactly(expectedFirst);
      assertThat(actualSecond).containsExactly(expectedSecond);
      assertThat(actualThird).containsExactly(expectedThird);
    }

    @Test
    void groupedMatmulSupportIncludesKQuantProjectionTypes() {
      assertThat(TensorOps.supportsGroupedMatmul(GgufTensorType.Q4_0)).isTrue();
      assertThat(TensorOps.supportsGroupedMatmul(GgufTensorType.Q8_0)).isTrue();
      assertThat(TensorOps.supportsGroupedMatmul(GgufTensorType.Q4_K)).isTrue();
      assertThat(TensorOps.supportsGroupedMatmul(GgufTensorType.Q5_K)).isTrue();
      assertThat(TensorOps.supportsGroupedBatchedMatmul(GgufTensorType.Q4_0)).isTrue();
      assertThat(TensorOps.supportsGroupedBatchedMatmul(GgufTensorType.Q4_K)).isTrue();
      assertThat(TensorOps.supportsGroupedBatchedMatmul(GgufTensorType.Q8_0)).isTrue();
    }

    @Test
    void groupedTriplePlanRetainsMatchingPairInMixedKQuantLayers() {
      assertThat(
              TensorOps.groupedProjectionPlan(
                  GgufTensorType.Q4_K, GgufTensorType.Q4_K, GgufTensorType.Q4_K))
          .isEqualTo(TensorOps.GroupedProjectionPlan.ALL);
      assertThat(
              TensorOps.groupedProjectionPlan(
                  GgufTensorType.Q4_K, GgufTensorType.Q4_K, GgufTensorType.Q6_K))
          .isEqualTo(TensorOps.GroupedProjectionPlan.MIXED_Q4_K_Q4_K_Q6_K);
      assertThat(
              TensorOps.groupedProjectionPlan(
                  GgufTensorType.Q4_K, GgufTensorType.Q6_K, GgufTensorType.Q4_K))
          .isEqualTo(TensorOps.GroupedProjectionPlan.FIRST_THIRD);
      assertThat(
              TensorOps.groupedProjectionPlan(
                  GgufTensorType.Q6_K, GgufTensorType.Q4_K, GgufTensorType.Q4_K))
          .isEqualTo(TensorOps.GroupedProjectionPlan.SECOND_THIRD);
      assertThat(
              TensorOps.groupedProjectionPlan(
                  GgufTensorType.Q6_K, GgufTensorType.Q6_K, GgufTensorType.Q6_K))
          .isEqualTo(TensorOps.GroupedProjectionPlan.NONE);
      assertThat(
              TensorOps.groupedProjectionPlan(
                  GgufTensorType.Q5_K, GgufTensorType.Q5_K, GgufTensorType.Q5_K))
          .isEqualTo(TensorOps.GroupedProjectionPlan.ALL);
      assertThat(
              TensorOps.groupedProjectionPlan(
                  GgufTensorType.Q5_K, GgufTensorType.Q5_K, GgufTensorType.Q6_K))
          .isEqualTo(TensorOps.GroupedProjectionPlan.FIRST_SECOND);
      assertThat(
              TensorOps.groupedProjectionPlan(
                  GgufTensorType.Q8_0, GgufTensorType.Q8_0, GgufTensorType.Q8_0))
          .as("Q8 triple grouping must remain disabled until its measured regression is resolved")
          .isEqualTo(TensorOps.GroupedProjectionPlan.NONE);
    }

    @Test
    void q4_KDualMatmulMatchesSeparateProjectionsExactly() {
      int cols = 256;
      float[] input = repeatingQuery(cols);
      float[] expectedFirst = new float[1];
      float[] expectedSecond = new float[1];
      float[] actualFirst = new float[1];
      float[] actualSecond = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment firstWeight = copy(arena, q4KBlock(0.125f, 0.0625f, 7));
        MemorySegment secondWeight = copy(arena, q4KBlock(-0.25f, 0.03125f, 3));
        TensorOps.ggufMatmul(expectedFirst, input, firstWeight, GgufTensorType.Q4_K, 1, cols);
        TensorOps.ggufMatmul(expectedSecond, input, secondWeight, GgufTensorType.Q4_K, 1, cols);

        TensorOps.ggufDualMatmul(
            actualFirst,
            firstWeight,
            GgufTensorType.Q4_K,
            1,
            actualSecond,
            secondWeight,
            GgufTensorType.Q4_K,
            1,
            input,
            cols,
            new byte[cols],
            new float[cols / 256],
            q4Corrections(cols),
            new short[cols / 16],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(actualFirst).containsExactly(expectedFirst);
      assertThat(actualSecond).containsExactly(expectedSecond);
    }

    @Test
    void q4_KDualBatchedMatmulMatchesSeparateBatchedProjectionsExactly() {
      int batchSize = 3;
      int cols = 256;
      float[] input = repeatingQueries(batchSize, cols);
      float[] expectedFirst = new float[batchSize];
      float[] expectedSecond = new float[batchSize];
      float[] actualFirst = new float[batchSize];
      float[] actualSecond = new float[batchSize];
      byte[] quants = new byte[batchSize * cols];
      float[] scales = new float[batchSize * (cols / 256)];
      short[] sums = new short[batchSize * (cols / 16)];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment firstWeight = copy(arena, q4KBlock(0.125f, 0.0625f, 7));
        MemorySegment secondWeight = copy(arena, q4KBlock(-0.25f, 0.03125f, 3));
        TensorOps.ggufBatchedMatmul(
            expectedFirst,
            input,
            firstWeight,
            GgufTensorType.Q4_K,
            batchSize,
            1,
            cols,
            quants,
            scales,
            q4Corrections(batchSize * cols),
            sums,
            new float[0],
            GgufQ4Kernel.WIDENED);
        TensorOps.ggufBatchedMatmul(
            expectedSecond,
            input,
            secondWeight,
            GgufTensorType.Q4_K,
            batchSize,
            1,
            cols,
            quants,
            scales,
            q4Corrections(batchSize * cols),
            sums,
            new float[0],
            GgufQ4Kernel.WIDENED);

        TensorOps.ggufDualBatchedMatmul(
            actualFirst,
            firstWeight,
            GgufTensorType.Q4_K,
            1,
            actualSecond,
            secondWeight,
            GgufTensorType.Q4_K,
            1,
            input,
            batchSize,
            cols,
            quants,
            scales,
            q4Corrections(batchSize * cols),
            sums,
            new float[0],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(actualFirst).containsExactly(expectedFirst);
      assertThat(actualSecond).containsExactly(expectedSecond);
    }

    @Test
    void q4_KTripleMatmulMatchesSeparateProjectionsExactly() {
      int cols = 256;
      float[] input = repeatingQuery(cols);
      float[] expectedFirst = new float[1];
      float[] expectedSecond = new float[1];
      float[] expectedThird = new float[1];
      float[] actualFirst = new float[1];
      float[] actualSecond = new float[1];
      float[] actualThird = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment firstWeight = copy(arena, q4KBlock(0.125f, 0.0625f, 7));
        MemorySegment secondWeight = copy(arena, q4KBlock(-0.25f, 0.03125f, 3));
        MemorySegment thirdWeight = copy(arena, q4KBlock(0.5f, -0.015625f, 11));
        TensorOps.ggufMatmul(expectedFirst, input, firstWeight, GgufTensorType.Q4_K, 1, cols);
        TensorOps.ggufMatmul(expectedSecond, input, secondWeight, GgufTensorType.Q4_K, 1, cols);
        TensorOps.ggufMatmul(expectedThird, input, thirdWeight, GgufTensorType.Q4_K, 1, cols);

        TensorOps.ggufTripleMatmul(
            actualFirst,
            firstWeight,
            GgufTensorType.Q4_K,
            1,
            actualSecond,
            secondWeight,
            GgufTensorType.Q4_K,
            1,
            actualThird,
            thirdWeight,
            GgufTensorType.Q4_K,
            1,
            input,
            cols,
            new byte[cols],
            new float[cols / 256],
            q4Corrections(cols),
            new short[cols / 16],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(actualFirst).containsExactly(expectedFirst);
      assertThat(actualSecond).containsExactly(expectedSecond);
      assertThat(actualThird).containsExactly(expectedThird);
    }

    @Test
    void mixedQ4_KQ6_KTripleMatmulMatchesSeparateProjectionsExactly() {
      int cols = 256;
      float[] input = repeatingQuery(cols);
      float[] expectedFirst = new float[1];
      float[] expectedSecond = new float[1];
      float[] expectedThird = new float[1];
      float[] actualFirst = new float[1];
      float[] actualSecond = new float[1];
      float[] actualThird = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment firstWeight = copy(arena, q4KBlock(0.125f, 0.0625f, 7));
        MemorySegment secondWeight = copy(arena, q4KBlock(-0.25f, 0.03125f, 3));
        MemorySegment thirdWeight =
            copy(arena, q6KBlock(0.25f, i -> (i * 11) % 64 - 32, i -> (i % 9) - 4));
        TensorOps.ggufMatmul(expectedFirst, input, firstWeight, GgufTensorType.Q4_K, 1, cols);
        TensorOps.ggufMatmul(expectedSecond, input, secondWeight, GgufTensorType.Q4_K, 1, cols);
        TensorOps.ggufMatmul(expectedThird, input, thirdWeight, GgufTensorType.Q6_K, 1, cols);

        TensorOps.ggufTripleMatmul(
            actualFirst,
            firstWeight,
            GgufTensorType.Q4_K,
            1,
            actualSecond,
            secondWeight,
            GgufTensorType.Q4_K,
            1,
            actualThird,
            thirdWeight,
            GgufTensorType.Q6_K,
            1,
            input,
            cols,
            new byte[cols],
            new float[cols / 256],
            q4Corrections(cols),
            new short[cols / 16],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(actualFirst).containsExactly(expectedFirst);
      assertThat(actualSecond).containsExactly(expectedSecond);
      assertThat(actualThird).containsExactly(expectedThird);
    }

    @Test
    void mixedQ4_KQ6_KTripleBatchedMatmulMatchesSeparateBatchedProjectionsExactly() {
      int batchSize = 5;
      int cols = 256;
      float[] input = repeatingQueries(batchSize, cols);
      float[] expectedFirst = new float[batchSize];
      float[] expectedSecond = new float[batchSize];
      float[] expectedThird = new float[batchSize];
      float[] actualFirst = new float[batchSize];
      float[] actualSecond = new float[batchSize];
      float[] actualThird = new float[batchSize];
      byte[] quants = new byte[batchSize * cols];
      float[] scales = new float[batchSize * (cols / 256)];
      short[] sums = new short[batchSize * (cols / 16)];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment firstWeight = copy(arena, q4KBlock(0.125f, 0.0625f, 7));
        MemorySegment secondWeight = copy(arena, q4KBlock(-0.25f, 0.03125f, 3));
        MemorySegment thirdWeight =
            copy(arena, q6KBlock(0.25f, i -> (i * 11) % 64 - 32, i -> (i % 9) - 4));
        TensorOps.ggufBatchedMatmul(
            expectedFirst,
            input,
            firstWeight,
            GgufTensorType.Q4_K,
            batchSize,
            1,
            cols,
            quants,
            scales,
            q4Corrections(batchSize * cols),
            sums,
            new float[0],
            GgufQ4Kernel.WIDENED);
        TensorOps.ggufBatchedMatmul(
            expectedSecond,
            input,
            secondWeight,
            GgufTensorType.Q4_K,
            batchSize,
            1,
            cols,
            quants,
            scales,
            q4Corrections(batchSize * cols),
            sums,
            new float[0],
            GgufQ4Kernel.WIDENED);
        TensorOps.ggufBatchedMatmul(
            expectedThird,
            input,
            thirdWeight,
            GgufTensorType.Q6_K,
            batchSize,
            1,
            cols,
            quants,
            scales,
            q4Corrections(batchSize * cols),
            sums,
            new float[0],
            GgufQ4Kernel.WIDENED);

        TensorOps.ggufTripleBatchedMatmul(
            actualFirst,
            firstWeight,
            GgufTensorType.Q4_K,
            1,
            actualSecond,
            secondWeight,
            GgufTensorType.Q4_K,
            1,
            actualThird,
            thirdWeight,
            GgufTensorType.Q6_K,
            1,
            input,
            batchSize,
            cols,
            quants,
            scales,
            q4Corrections(batchSize * cols),
            sums,
            new float[0],
            GgufQ4Kernel.WIDENED,
            GgufQ6BatchedKernel.TWO_QUERY_BLOCK,
            true);
      }

      assertThat(actualFirst).containsExactly(expectedFirst);
      assertThat(actualSecond).containsExactly(expectedSecond);
      assertThat(actualThird).containsExactly(expectedThird);
    }

    @Test
    void q5_KDualMatmulMatchesSeparateProjectionsExactly() {
      int cols = 256;
      float[] input = repeatingQuery(cols);
      int[] scales = {5, 12, 30, 60, 7, 15, 31, 63};
      int[] mins = {3, 8, 20, 45, 1, 10, 25, 50};
      float[] expectedFirst = new float[1];
      float[] expectedSecond = new float[1];
      float[] actualFirst = new float[1];
      float[] actualSecond = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment firstWeight =
            copy(arena, q5KBlock(0.125f, 0.0625f, i -> (i * 7 + 3) % 32, scales, mins));
        MemorySegment secondWeight =
            copy(arena, q5KBlock(-0.25f, 0.03125f, i -> 31 - i % 32, scales, mins));
        TensorOps.ggufMatmul(expectedFirst, input, firstWeight, GgufTensorType.Q5_K, 1, cols);
        TensorOps.ggufMatmul(expectedSecond, input, secondWeight, GgufTensorType.Q5_K, 1, cols);

        TensorOps.ggufDualMatmul(
            actualFirst,
            firstWeight,
            GgufTensorType.Q5_K,
            1,
            actualSecond,
            secondWeight,
            GgufTensorType.Q5_K,
            1,
            input,
            cols,
            new byte[cols],
            new float[cols / 256],
            q4Corrections(cols),
            new short[cols / 16],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(actualFirst).containsExactly(expectedFirst);
      assertThat(actualSecond).containsExactly(expectedSecond);
    }

    @Test
    void q5_KTripleMatmulMatchesSeparateProjectionsExactly() {
      int cols = 256;
      float[] input = repeatingQuery(cols);
      int[] scales = {5, 12, 30, 60, 7, 15, 31, 63};
      int[] mins = {3, 8, 20, 45, 1, 10, 25, 50};
      float[] expectedFirst = new float[1];
      float[] expectedSecond = new float[1];
      float[] expectedThird = new float[1];
      float[] actualFirst = new float[1];
      float[] actualSecond = new float[1];
      float[] actualThird = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment firstWeight =
            copy(arena, q5KBlock(0.125f, 0.0625f, i -> (i * 7 + 3) % 32, scales, mins));
        MemorySegment secondWeight =
            copy(arena, q5KBlock(-0.25f, 0.03125f, i -> 31 - i % 32, scales, mins));
        MemorySegment thirdWeight =
            copy(arena, q5KBlock(0.5f, -0.015625f, i -> i * 11 % 32, scales, mins));
        TensorOps.ggufMatmul(expectedFirst, input, firstWeight, GgufTensorType.Q5_K, 1, cols);
        TensorOps.ggufMatmul(expectedSecond, input, secondWeight, GgufTensorType.Q5_K, 1, cols);
        TensorOps.ggufMatmul(expectedThird, input, thirdWeight, GgufTensorType.Q5_K, 1, cols);

        TensorOps.ggufTripleMatmul(
            actualFirst,
            firstWeight,
            GgufTensorType.Q5_K,
            1,
            actualSecond,
            secondWeight,
            GgufTensorType.Q5_K,
            1,
            actualThird,
            thirdWeight,
            GgufTensorType.Q5_K,
            1,
            input,
            cols,
            new byte[cols],
            new float[cols / 256],
            q4Corrections(cols),
            new short[cols / 16],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(actualFirst).containsExactly(expectedFirst);
      assertThat(actualSecond).containsExactly(expectedSecond);
      assertThat(actualThird).containsExactly(expectedThird);
    }

    @Test
    void q8_0MatchesVectorsGgmlQ8_0ActivationSemantics() {
      float[] x = repeatingQuery(32);
      byte[] row = q8Block(0.25f);
      float[] expected = new float[1];
      float[] actual = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, row);

        VectorUtil.ggufQ8_0Q8_0BatchDotProduct(
            x, qWeight, 1, 32, expected, new byte[32], new float[1]);
        TensorOps.quantizedMatmul(actual, x, qWeight, GgufTensorType.Q8_0, 1, 32);

        assertThat(actual[0]).isCloseTo(expected[0], within(1e-5f));
      }
    }

    @Test
    void q8_0DualMatmulMatchesSeparateProjectionsExactly() {
      int cols = 32;
      float[] input = repeatingQuery(cols);
      float[] expectedFirst = new float[1];
      float[] expectedSecond = new float[1];
      float[] actualFirst = new float[1];
      float[] actualSecond = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment firstWeight = copy(arena, q8Block(0.25f));
        MemorySegment secondWeight = copy(arena, q8Block(-0.125f));
        TensorOps.ggufMatmul(expectedFirst, input, firstWeight, GgufTensorType.Q8_0, 1, cols);
        TensorOps.ggufMatmul(expectedSecond, input, secondWeight, GgufTensorType.Q8_0, 1, cols);

        TensorOps.ggufDualMatmul(
            actualFirst,
            firstWeight,
            GgufTensorType.Q8_0,
            1,
            actualSecond,
            secondWeight,
            GgufTensorType.Q8_0,
            1,
            input,
            cols,
            new byte[cols],
            new float[cols / 32],
            q4Corrections(cols),
            new short[cols / 16],
            GgufQ4Kernel.WIDENED);
      }

      assertThat(actualFirst).containsExactly(expectedFirst);
      assertThat(actualSecond).containsExactly(expectedSecond);
    }

    @Test
    void q6_KMatchesVectorsGgmlQ8_KActivationSemantics() {
      float[] x = repeatingQuery(256);
      byte[] row = q6KBlock(0.125f, i -> (i % 64) - 32, i -> (i % 7) - 3);
      float[] expected = new float[1];
      float[] actual = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, row);

        VectorUtil.ggufQ6_KQ8_KBatchDotProduct(
            x, qWeight, 1, 256, expected, new byte[256], new float[1]);
        TensorOps.quantizedMatmul(actual, x, qWeight, GgufTensorType.Q6_K, 1, 256);

        assertThat(actual[0]).isCloseTo(expected[0], within(1e-5f));
      }
    }

    @Test
    void q4_KMatchesVectorsGgmlQ8_KActivationSemantics() {
      float[] x = repeatingQuery(256);
      byte[] row = q4KBlock(0.125f, 0.0625f, 7);
      float[] expected = new float[1];
      float[] actual = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, row);

        VectorUtil.ggufQ4_KQ8_KBatchDotProduct(
            x, qWeight, 1, 256, expected, new byte[256], new float[1], new short[16]);
        TensorOps.quantizedMatmul(actual, x, qWeight, GgufTensorType.Q4_K, 1, 256);

        assertThat(actual[0]).isCloseTo(expected[0], within(1e-5f));
      }
    }

    @Test
    void q5_KMatchesVectorsGgmlQ8_KActivationSemantics() {
      float[] x = repeatingQuery(256);
      int[] scales = {1, 2, 3, 4, 5, 6, 7, 8};
      int[] mins = {8, 7, 6, 5, 4, 3, 2, 1};
      byte[] row = q5KBlock(0.125f, 0.0625f, i -> (i * 7 + 3) % 32, scales, mins);
      float[] expected = new float[1];
      float[] actual = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, row);

        VectorUtil.ggufQ5_KQ8_KBatchDotProduct(
            x, qWeight, 1, 256, expected, new byte[256], new float[1], new short[16]);
        TensorOps.quantizedMatmul(actual, x, qWeight, GgufTensorType.Q5_K, 1, 256);

        assertThat(actual[0]).isCloseTo(expected[0], within(1e-5f));
      }
    }

    @Test
    void q5_0MatchesVectorsGgmlQ8_0ActivationSemantics() {
      float[] x = repeatingQuery(32);
      byte[] row = q5Block(0.25f, i -> (i * 7) % 32 - 16);
      float[] expected = new float[1];
      float[] actual = new float[1];

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, row);

        VectorUtil.ggufQ5_0Q8_0BatchDotProduct(
            x, qWeight, 1, 32, expected, new byte[32], new float[1]);
        TensorOps.quantizedMatmul(actual, x, qWeight, GgufTensorType.Q5_0, 1, 32);

        assertThat(actual[0]).isCloseTo(expected[0], within(1e-5f));
      }
    }

    @Test
    void q4_1SingleTokenAndBatchedPathsAgree() {
      // Same contract as Q5_1: both dispatches run one routine, so a decoder and an embedder on
      // the same weights agree exactly rather than closely. Two rows and a batch of two, because
      // one row cannot fail on a row-stride mistake and a batch of one cannot fail on a batch one.
      int cols = 64;
      int rows = 2;
      byte[] weights = new byte[rows * 2 * 20];
      ByteBuffer buffer = ByteBuffer.wrap(weights).order(ByteOrder.LITTLE_ENDIAN);
      for (int block = 0; block < rows * 2; block++) {
        int base = block * 20;
        buffer.putShort(base, (short) (block % 2 == 0 ? 0x3C00 : 0x3800));
        // The minimum alternates sign so the term Q4_0 does not have cannot cancel out.
        buffer.putShort(base + 2, (short) ((block % 2 == 0 ? 0x0000 : 0x8000) | 0x3400));
        for (int i = 0; i < 16; i++) {
          weights[base + 4 + i] = (byte) ((i * 11 + block * 7 + 1) & 0xFF);
        }
      }

      float[] x = new float[2 * cols];
      for (int i = 0; i < x.length; i++) {
        x[i] = (i % 11) * 0.125f - 0.75f;
      }

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, weights);

        float[] batched = new float[2 * rows];
        TensorOps.ggufExactBatchedMatmul(
            batched, x, qWeight, GgufTensorType.Q4_1, 2, rows, cols, new float[cols]);

        float[] single = new float[rows];
        TensorOps.quantizedMatmul(single, x, qWeight, GgufTensorType.Q4_1, rows, cols);

        for (int row = 0; row < rows; row++) {
          assertThat(single[row]).as("row %s", row).isEqualTo(batched[row]);
        }
        assertThat(batched[rows])
            .as("the second batch element must differ, or the fixture proves nothing")
            .isNotEqualTo(batched[0]);
      }
    }

    @Test
    void q5_1SingleTokenAndBatchedPathsAgree() {
      // Q5_1 reached the batched dispatch when the mixed-quantization embedding artifacts needed
      // it and the single-token dispatch had no case at all, so a decoder carrying a Q5_1 tensor
      // threw where an embedder succeeded. Two rows and a batch of two, because one row cannot
      // fail on a row-stride mistake and a batch of one cannot fail on a batch-stride one.
      int cols = 64;
      int rows = 2;
      byte[] weights = new byte[rows * 2 * 24];
      ByteBuffer buffer = ByteBuffer.wrap(weights).order(ByteOrder.LITTLE_ENDIAN);
      for (int block = 0; block < rows * 2; block++) {
        int base = block * 24;
        buffer.putShort(base, (short) (block % 2 == 0 ? 0x3C00 : 0x3800));
        buffer.putShort(base + 2, (short) (block % 2 == 0 ? 0xC200 : 0x4100));
        buffer.putInt(base + 4, 0x3C5A_A5C3 + block);
        for (int i = 0; i < 16; i++) {
          weights[base + 8 + i] = (byte) ((i * 13 + block * 7 + 1) & 0xFF);
        }
      }

      float[] x = new float[2 * cols];
      for (int i = 0; i < x.length; i++) {
        x[i] = (i % 11) * 0.125f - 0.75f;
      }

      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, weights);

        float[] batched = new float[2 * rows];
        TensorOps.ggufExactBatchedMatmul(
            batched, x, qWeight, GgufTensorType.Q5_1, 2, rows, cols, new float[cols]);

        float[] single = new float[rows];
        TensorOps.quantizedMatmul(single, x, qWeight, GgufTensorType.Q5_1, rows, cols);

        for (int row = 0; row < rows; row++) {
          // Exactly, not closely: a decoder and an embedder on the same weights must not disagree
          // in the last bits because of which dispatch they took.
          assertThat(single[row]).as("row %s", row).isEqualTo(batched[row]);
        }
        assertThat(batched[rows])
            .as("the second batch element must not equal the first, or the fixture proves nothing")
            .isNotEqualTo(batched[0]);
      }
    }

    @Test
    void rejectsNonBlockAlignedQ4_0Dimensions() {
      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, q4Block(1.0f));

        assertThatThrownBy(
                () ->
                    TensorOps.quantizedMatmul(
                        new float[1], repeatingQuery(31), qWeight, GgufTensorType.Q4_0, 1, 31))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("multiple of 32");
      }
    }

    @Test
    void rejectsNonBlockAlignedQ8_0Dimensions() {
      try (Arena arena = Arena.ofConfined()) {
        MemorySegment qWeight = copy(arena, q8Block(1.0f));

        assertThatThrownBy(
                () ->
                    TensorOps.quantizedMatmul(
                        new float[1], repeatingQuery(31), qWeight, GgufTensorType.Q8_0, 1, 31))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("multiple of 32");
      }
    }

    private static float[] repeatingQuery(int length) {
      float[] out = new float[length];
      for (int i = 0; i < length; i++) {
        out[i] = (i % 7) - 3.0f;
      }
      return out;
    }

    private static int[] q4Corrections(int activationEntries) {
      return new int[(activationEntries + 3) / 4];
    }

    private static float[] repeatingQueries(int batchSize, int cols) {
      float[] out = new float[batchSize * cols];
      for (int batch = 0; batch < batchSize; batch++) {
        for (int col = 0; col < cols; col++) {
          out[batch * cols + col] = ((batch + 1) * (col % 7)) - 3.0f;
        }
      }
      return out;
    }

    private static byte[] q4Block(float scale) {
      byte[] block = new byte[18];
      ByteBuffer.wrap(block)
          .order(ByteOrder.LITTLE_ENDIAN)
          .putShort(0, Float.floatToFloat16(scale));
      for (int i = 0; i < 16; i++) {
        int lo = i & 0x0F;
        int hi = 15 - i;
        block[2 + i] = (byte) (lo | (hi << 4));
      }
      return block;
    }

    private static byte[] q8Block(float scale) {
      byte[] block = new byte[34];
      ByteBuffer.wrap(block)
          .order(ByteOrder.LITTLE_ENDIAN)
          .putShort(0, Float.floatToFloat16(scale));
      for (int i = 0; i < 32; i++) {
        block[2 + i] = (byte) (i - 16);
      }
      return block;
    }

    private static byte[] q4KBlock(float scale, float minScale, int quant) {
      byte[] block = new byte[144];
      ByteBuffer buffer = ByteBuffer.wrap(block).order(ByteOrder.LITTLE_ENDIAN);
      buffer.putShort(0, Float.floatToFloat16(scale));
      buffer.putShort(2, Float.floatToFloat16(minScale));
      for (int group = 0; group < 4; group++) {
        block[4 + group] = 1;
      }
      for (int group = 4; group < 8; group++) {
        block[4 + group + 4] = 1;
      }
      java.util.Arrays.fill(block, 16, block.length, (byte) (quant | (quant << 4)));
      return block;
    }

    private static byte[] q5Block(float scale, IntUnaryOperator quantFactory) {
      byte[] block = new byte[22];
      ByteBuffer buffer = ByteBuffer.wrap(block).order(ByteOrder.LITTLE_ENDIAN);
      buffer.putShort(0, Float.floatToFloat16(scale));
      int highBits = 0;
      for (int index = 0; index < 16; index++) {
        int lowQuant = quantFactory.applyAsInt(index) + 16;
        int highQuant = quantFactory.applyAsInt(index + 16) + 16;
        block[6 + index] = (byte) ((lowQuant & 0x0F) | ((highQuant & 0x0F) << 4));
        highBits |= ((lowQuant >>> 4) & 1) << index;
        highBits |= ((highQuant >>> 4) & 1) << (index + 16);
      }
      buffer.putInt(2, highBits);
      return block;
    }

    private static byte[] q5KBlock(
        float scale, float minScale, IntUnaryOperator quantFactory, int[] scales, int[] mins) {
      byte[] block = new byte[176];
      ByteBuffer buffer = ByteBuffer.wrap(block).order(ByteOrder.LITTLE_ENDIAN);
      buffer.putShort(0, Float.floatToFloat16(scale));
      buffer.putShort(2, Float.floatToFloat16(minScale));

      for (int group = 0; group < 4; group++) {
        block[4 + group] = (byte) scales[group];
        block[8 + group] = (byte) mins[group];
      }
      for (int group = 4; group < 8; group++) {
        block[8 + group] = (byte) ((scales[group] & 0x0F) | ((mins[group] & 0x0F) << 4));
        block[group] |= (byte) ((scales[group] >>> 4) << 6);
        block[4 + group] |= (byte) ((mins[group] >>> 4) << 6);
      }

      for (int group = 0; group < 8; group++) {
        int byteOffset = 48 + (group >>> 1) * 32;
        int shift = (group & 1) * 4;
        for (int index = 0; index < 32; index++) {
          int quant = quantFactory.applyAsInt(group * 32 + index);
          block[byteOffset + index] |= (byte) ((quant & 0x0F) << shift);
          block[16 + index] |= (byte) (((quant >>> 4) & 1) << group);
        }
      }
      return block;
    }

    private static byte[] q6KBlock(
        float scale, IntUnaryOperator quantFactory, IntUnaryOperator scaleFactory) {
      byte[] block = new byte[210];
      for (int i = 0; i < 16; i++) {
        block[192 + i] = (byte) scaleFactory.applyAsInt(i);
      }
      ByteBuffer.wrap(block)
          .order(ByteOrder.LITTLE_ENDIAN)
          .putShort(208, Float.floatToFloat16(scale));

      for (int superBlock = 0; superBlock < 2; superBlock++) {
        int positionBase = superBlock * 128;
        int qlBase = superBlock * 64;
        int qhBase = 128 + superBlock * 32;
        for (int l = 0; l < 32; l++) {
          int q1 = quantFactory.applyAsInt(positionBase + l) + 32;
          int q2 = quantFactory.applyAsInt(positionBase + l + 32) + 32;
          int q3 = quantFactory.applyAsInt(positionBase + l + 64) + 32;
          int q4 = quantFactory.applyAsInt(positionBase + l + 96) + 32;
          block[qlBase + l] = (byte) ((q1 & 0x0F) | ((q3 & 0x0F) << 4));
          block[qlBase + 32 + l] = (byte) ((q2 & 0x0F) | ((q4 & 0x0F) << 4));
          block[qhBase + l] =
              (byte)
                  (((q1 >>> 4) & 0x03)
                      | (((q2 >>> 4) & 0x03) << 2)
                      | (((q3 >>> 4) & 0x03) << 4)
                      | (((q4 >>> 4) & 0x03) << 6));
        }
      }
      return block;
    }

    private static MemorySegment copy(Arena arena, byte[] bytes) {
      MemorySegment segment = arena.allocate(bytes.length);
      MemorySegment.copy(bytes, 0, segment, ValueLayout.JAVA_BYTE, 0, bytes.length);
      return segment;
    }
  }

  private static byte[] bf16Bits(int... bits) {
    ByteBuffer bytes =
        ByteBuffer.allocate(bits.length * Short.BYTES).order(ByteOrder.LITTLE_ENDIAN);
    for (int value : bits) {
      bytes.putShort((short) value);
    }
    return bytes.array();
  }

  private static byte[] f16Bits(float... values) {
    ByteBuffer bytes =
        ByteBuffer.allocate(values.length * Short.BYTES).order(ByteOrder.LITTLE_ENDIAN);
    for (float value : values) {
      bytes.putShort(Float.floatToFloat16(value));
    }
    return bytes.array();
  }

  @Nested
  class Softmax {

    @Test
    void uniformInputProducesUniform() {
      float[] x = {1.0f, 1.0f, 1.0f, 1.0f};
      TensorOps.softmax(x, 0, 4);

      for (float v : x) {
        assertThat(v).isCloseTo(0.25f, within(1e-5f));
      }
    }

    @Test
    void sumsToOne() {
      float[] x = {1.0f, 2.0f, 3.0f};
      TensorOps.softmax(x, 0, 3);

      float sum = x[0] + x[1] + x[2];
      assertThat(sum).isCloseTo(1.0f, within(1e-5f));
    }

    @Test
    void numericallyStableWithLargeValues() {
      float[] x = {1000.0f, 1001.0f, 1002.0f};
      TensorOps.softmax(x, 0, 3);

      float sum = x[0] + x[1] + x[2];
      assertThat(sum).isCloseTo(1.0f, within(1e-5f));
      // All values should be finite
      for (float v : x) {
        assertThat(v).isFinite();
        assertThat(v).isGreaterThan(0.0f);
      }
    }

    @Test
    void respectsOffset() {
      float[] x = {99.0f, 1.0f, 2.0f, 3.0f, 99.0f};
      TensorOps.softmax(x, 1, 3);

      assertThat(x[0]).isEqualTo(99.0f); // untouched
      assertThat(x[4]).isEqualTo(99.0f); // untouched
      float sum = x[1] + x[2] + x[3];
      assertThat(sum).isCloseTo(1.0f, within(1e-5f));
    }

    @Test
    void preservesNegativeInfinityAsAZeroProbabilityMask() {
      float[] x = {1.0f, Float.NEGATIVE_INFINITY, 2.0f};

      TensorOps.softmax(x, 0, x.length);

      assertThat(x[1]).isZero();
      assertThat(x[0] + x[2]).isCloseTo(1.0f, within(1e-5f));
    }

    @Test
    void zeroValueSinkMatchesFreeTokenOnlineSoftmaxInitialization() {
      float[] scores = {99.0f, 1.25f, -0.75f, 0.5f, 99.0f};

      TensorOps.softmaxWithZeroValueSink(scores, 1, 3, 0.2f);

      assertThat(scores[0]).isEqualTo(99.0f);
      assertThat(scores[4]).isEqualTo(99.0f);
      assertThat(scores)
          .containsSequence(new float[] {0.51081926f, 0.06913187f, 0.24129394f}, within(1.0e-6f));
      assertThat(scores[1] + scores[2] + scores[3])
          .as("the missing probability belongs to the learned zero-value sink")
          .isCloseTo(0.8212451f, within(1.0e-6f));
    }

    @Test
    void zeroValueSinkHandlesACompletelyMaskedKeyRange() {
      float[] scores = {Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY};

      TensorOps.softmaxWithZeroValueSink(scores, 0, scores.length, -0.5f);

      assertThat(scores).containsOnly(0.0f);
    }

    @Test
    void rejectsEmptyAndNegativeSizes() {
      float[] x = {1.0f};

      assertThatThrownBy(() -> TensorOps.softmax(x, 0, 0))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("size must be positive");
      assertThatThrownBy(() -> TensorOps.softmax(x, 0, -1))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("size must be positive");
    }

    @Test
    void rejectsAnAllMaskedRow() {
      float[] x = {Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY};

      assertThatThrownBy(() -> TensorOps.softmax(x, 0, x.length))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("finite");
    }

    @Test
    void rejectsNaNAndPositiveInfinity() {
      assertThatThrownBy(() -> TensorOps.softmax(new float[] {1.0f, Float.NaN}, 0, 2))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("NaN");
      assertThatThrownBy(() -> TensorOps.softmax(new float[] {1.0f, Float.POSITIVE_INFINITY}, 0, 2))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("positive infinity");
      assertThatThrownBy(
              () -> TensorOps.softmaxWithZeroValueSink(new float[] {1.0f}, 0, 1, Float.NaN))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("sink");
    }
  }

  @Nested
  class Rope {

    @Test
    void positionZeroIsIdentity() {
      float[] q = {1.0f, 2.0f, 3.0f, 4.0f};
      float[] k = {5.0f, 6.0f, 7.0f, 8.0f};
      float[] qOrig = q.clone();
      float[] kOrig = k.clone();

      TensorOps.rope(q, k, 0, 4, 10000.0f);

      // At position 0, angle=0, cos=1, sin=0, so values unchanged
      for (int i = 0; i < 4; i++) {
        assertThat(q[i]).isCloseTo(qOrig[i], within(1e-5f));
        assertThat(k[i]).isCloseTo(kOrig[i], within(1e-5f));
      }
    }

    @Test
    void preservesNorm() {
      float[] q = {1.0f, 2.0f, 3.0f, 4.0f};
      float[] k = {5.0f, 6.0f, 7.0f, 8.0f};

      float qNormBefore = norm(q);
      float kNormBefore = norm(k);

      TensorOps.rope(q, k, 7, 4, 10000.0f);

      assertThat(norm(q)).isCloseTo(qNormBefore, within(1e-4f));
      assertThat(norm(k)).isCloseTo(kNormBefore, within(1e-4f));
    }

    @Test
    void offsetAwareRopeMatchesCopiedHeadSemantics() {
      float[] q = {99.0f, 1.0f, 2.0f, 3.0f, 4.0f, 98.0f};
      float[] k = {97.0f, 5.0f, 6.0f, 7.0f, 8.0f, 96.0f};
      float[] expectedQ = {1.0f, 2.0f, 3.0f, 4.0f};
      float[] expectedK = {5.0f, 6.0f, 7.0f, 8.0f};

      TensorOps.rope(expectedQ, expectedK, 7, 4, 10000.0f);
      TensorOps.rope(q, 1, k, 1, 7, 4, 10000.0f);

      assertThat(q[0]).isEqualTo(99.0f);
      assertThat(q[5]).isEqualTo(98.0f);
      assertThat(k[0]).isEqualTo(97.0f);
      assertThat(k[5]).isEqualTo(96.0f);
      for (int i = 0; i < expectedQ.length; i++) {
        assertThat(q[1 + i]).isCloseTo(expectedQ[i], within(1e-5f));
        assertThat(k[1 + i]).isCloseTo(expectedK[i], within(1e-5f));
      }
    }

    @Test
    void offsetAwareSingleVectorRopeMatchesCopiedHeadSemantics() {
      float[] q = {99.0f, 98.0f, 1.0f, 2.0f, 3.0f, 4.0f, 97.0f};
      float[] expectedQ = {1.0f, 2.0f, 3.0f, 4.0f};
      float[] ignoredK = new float[4];

      TensorOps.rope(expectedQ, ignoredK, 9, 4, 10000.0f);
      TensorOps.rope(q, 2, 9, 4, 10000.0f);

      assertThat(q[0]).isEqualTo(99.0f);
      assertThat(q[1]).isEqualTo(98.0f);
      assertThat(q[6]).isEqualTo(97.0f);
      for (int i = 0; i < expectedQ.length; i++) {
        assertThat(q[2 + i]).isCloseTo(expectedQ[i], within(1e-5f));
      }
    }

    @Test
    void neoxLayoutRotatesPairsSeparatedByHalfAHead() {
      float[] vector = {1.0f, 2.0f, 3.0f, 4.0f};
      float cos = (float) Math.cos(1.0);
      float sin = (float) Math.sin(1.0);

      TensorOps.ropeNeox(vector, 0, 1, 4, 10_000.0f);

      assertThat(vector[0]).isCloseTo(1.0f * cos - 3.0f * sin, within(1e-6f));
      assertThat(vector[2]).isCloseTo(1.0f * sin + 3.0f * cos, within(1e-6f));
      float secondCos = (float) Math.cos(0.01);
      float secondSin = (float) Math.sin(0.01);
      assertThat(vector[1]).isCloseTo(2.0f * secondCos - 4.0f * secondSin, within(1e-6f));
      assertThat(vector[3]).isCloseTo(2.0f * secondSin + 4.0f * secondCos, within(1e-6f));
    }

    @Test
    void appliesFrequencyScaleToNormalAndNeoxRope() {
      float[] normal = {1.0f, 2.0f};
      float[] neox = {1.0f, 2.0f};
      float cos = (float) Math.cos(0.5f);
      float sin = (float) Math.sin(0.5f);

      TensorOps.rope(normal, 0, 2, 2, 10_000.0f, 0.25f);
      TensorOps.ropeNeox(neox, 0, 2, 2, 10_000.0f, 0.25f);

      assertThat(normal[0]).isCloseTo(cos - 2.0f * sin, within(1e-6f));
      assertThat(normal[1]).isCloseTo(sin + 2.0f * cos, within(1e-6f));
      assertThat(neox).containsExactly(normal);
    }

    private float norm(float[] v) {
      float sum = 0;
      for (float x : v) sum += x * x;
      return (float) Math.sqrt(sum);
    }
  }

  @Nested
  class SwiGlu {

    @Test
    void knownValues() {
      // silu(x) = x * sigmoid(x)
      // For x=0: silu(0) = 0, so out = 0*up = 0
      float[] gate = {0.0f};
      float[] up = {5.0f};
      float[] out = new float[1];

      TensorOps.swiGlu(out, gate, up, 1);
      assertThat(out[0]).isCloseTo(0.0f, within(1e-5f));
    }

    @Test
    void positiveGateScalesUp() {
      // For large positive gate, silu(x) ≈ x
      float[] gate = {10.0f};
      float[] up = {2.0f};
      float[] out = new float[1];

      TensorOps.swiGlu(out, gate, up, 1);
      // silu(10) ≈ 10, so out ≈ 20
      assertThat(out[0]).isCloseTo(20.0f, within(0.01f));
    }

    @Test
    void operatesOnBatchBufferOffsets() {
      float[] gate = {99.0f, 0.0f, 10.0f, 98.0f};
      float[] up = {97.0f, 5.0f, 2.0f, 96.0f};
      float[] out = {95.0f, 0.0f, 0.0f, 94.0f};

      TensorOps.swiGlu(out, 1, gate, 1, up, 1, 2);

      assertThat(out[0]).isEqualTo(95.0f);
      assertThat(out[1]).isZero();
      assertThat(out[2]).isCloseTo(20.0f, within(0.01f));
      assertThat(out[3]).isEqualTo(94.0f);
    }
  }

  @Nested
  class Gelu {

    @Test
    void matchesLlamaCppTanhApproximation() {
      float[] input = {-1.0f, 0.0f, 2.0f};
      float[] out = new float[3];

      TensorOps.gelu(out, 0, input, 0, input.length);

      assertThat(out[0]).isCloseTo(geluReference(-1.0f), within(1e-6f));
      assertThat(out[1]).isZero();
      assertThat(out[2]).isCloseTo(geluReference(2.0f), within(1e-6f));
    }

    @Test
    void matchesTheErfExactBertActivation() {
      float[] input = {-1.0f, 0.0f, 2.0f};
      float[] out = new float[3];

      TensorOps.geluErf(out, 0, input, 0, input.length);

      assertThat(out[0]).isCloseTo(-0.15865526f, within(2.0e-7f));
      assertThat(out[1]).isZero();
      assertThat(out[2]).isCloseTo(1.9544997f, within(2.0e-7f));
    }

    private static float geluReference(float value) {
      return 0.5f
          * value
          * (1.0f
              + (float)
                  Math.tanh(0.7978845608028654f * value * (1.0f + 0.044715f * value * value)));
    }
  }

  @Nested
  class GeluGlu {

    @Test
    void matchesLlamaCppTanhApproximation() {
      float[] gate = {-1.0f, 0.0f, 2.0f};
      float[] up = {3.0f, 4.0f, 5.0f};
      float[] out = new float[3];

      TensorOps.geluGlu(out, gate, up, 3);

      assertThat(out[0]).isCloseTo(gelu(-1.0f) * 3.0f, within(1e-6f));
      assertThat(out[1]).isZero();
      assertThat(out[2]).isCloseTo(gelu(2.0f) * 5.0f, within(1e-6f));
    }

    @Test
    void operatesOnBatchBufferOffsets() {
      float[] gate = {99.0f, -1.0f, 2.0f, 98.0f};
      float[] up = {97.0f, 3.0f, 5.0f, 96.0f};
      float[] out = {95.0f, 0.0f, 0.0f, 94.0f};

      TensorOps.geluGlu(out, 1, gate, 1, up, 1, 2);

      assertThat(out[0]).isEqualTo(95.0f);
      assertThat(out[1]).isCloseTo(gelu(-1.0f) * 3.0f, within(1e-6f));
      assertThat(out[2]).isCloseTo(gelu(2.0f) * 5.0f, within(1e-6f));
      assertThat(out[3]).isEqualTo(94.0f);
    }

    @Test
    void lookupApproximationStaysWithinFloatPrecisionAcrossTheActivationRange() {
      int samples = 40_001;
      float[] gate = new float[samples];
      float[] up = new float[samples];
      float[] out = new float[samples];
      for (int index = 0; index < samples; index++) {
        gate[index] = -20.0f + index * 0.001f;
        up[index] = 1.0f;
      }

      TensorOps.geluGlu(out, gate, up, samples);

      for (int index = 0; index < samples; index++) {
        assertThat(out[index])
            .as("gate[%s]=%s", index, gate[index])
            .isCloseTo(gelu(gate[index]), within(2.0e-6f));
      }
    }

    private static float gelu(float value) {
      return 0.5f
          * value
          * (1.0f
              + (float)
                  Math.tanh(0.7978845608028654f * value * (1.0f + 0.044715f * value * value)));
    }
  }

  /**
   * Splitting an MXFP4 projection across threads must not move a single bit.
   *
   * <p>The serial row loop meant an MXFP4 model decoded on one core while every other quantization
   * used all of them: the K-quant and Q4_0 types hand the whole matrix to vectors-core's {@code
   * gguf*BatchDotProduct}, which parallelises above a one-mebibyte threshold, and MXFP4 alone
   * looped rows on the calling thread. Measured on a 16-vCPU qualification worker running gpt-oss
   * from a GGUF, whose every expert is MXFP4: a flat 8% CPU, about one core, where the models on
   * K-quant weights pegged it.
   *
   * <p>Asserted bit-identical rather than close, and that is the whole point of the change being
   * safe. Each output element is its own dot product over its own row, so threads split which
   * reduction runs where and never how one is folded -- in a backend that pins float reduction
   * order on purpose, an "approximately equal" assertion here would be admitting the opposite.
   */
  @Test
  void aThreadedMxfp4ProjectionIsBitIdenticalToTheSerialOne() {
    // Over the one-mebibyte threshold, or this runs on the serial path and proves nothing:
    // 4096 rows x (512/32 blocks x 17 bytes) = 1,114,112 bytes.
    int rows = 4096;
    int cols = 512;
    int blocksPerRow = cols / Mxfp4Dequantizer.BLOCK_SIZE;
    long rowBytes = (long) blocksPerRow * Mxfp4Dequantizer.BLOCK_BYTES;

    try (Arena arena = Arena.ofShared()) {
      MemorySegment weight = arena.allocate((long) rows * rowBytes);

      assertThat(TensorOps.packedProjectionThreads(rows, rowBytes, weight))
          .describedAs("this fixture must actually take the threaded path")
          .isGreaterThan(1);
      assertThat(TensorOps.packedProjectionThreads(2, rowBytes, weight))
          .describedAs("a projection below the threshold stays on the calling thread")
          .isEqualTo(1);

      java.util.Random rng = new java.util.Random(20_260_929L);
      for (int block = 0; block < rows * blocksPerRow; block++) {
        long base = (long) block * Mxfp4Dequantizer.BLOCK_BYTES;
        weight.set(ValueLayout.JAVA_BYTE, base, (byte) (120 + (block % 13)));
        for (int j = 0; j < Mxfp4Dequantizer.BLOCK_SIZE / 2; j++) {
          weight.set(ValueLayout.JAVA_BYTE, base + 1 + j, (byte) rng.nextInt(256));
        }
      }
      float[] x = new float[cols];
      for (int i = 0; i < cols; i++) {
        x[i] = (rng.nextFloat() - 0.5f) * 2.0f;
      }

      float[] threaded = new float[rows];
      TensorOps.ggufMatmul(threaded, x, weight, GgufTensorType.MXFP4, rows, cols);

      // The reference is the same kernel the serial loop called, row by row on this thread.
      float[] serial = new float[rows];
      for (int row = 0; row < rows; row++) {
        serial[row] = Mxfp4Dequantizer.dotProduct(weight, row * rowBytes, x, 0, cols);
      }

      assertThat(threaded).containsExactly(serial);
      // And the work was real: an all-zero result would satisfy the comparison above.
      assertThat(threaded[0]).isNotEqualTo(0.0f);
      assertThat(threaded[rows - 1]).isNotEqualTo(0.0f);

      float[] interrupted = new float[rows];
      boolean stillInterrupted;
      Thread.currentThread().interrupt();
      try {
        TensorOps.ggufMatmul(interrupted, x, weight, GgufTensorType.MXFP4, rows, cols);
      } finally {
        stillInterrupted = Thread.interrupted();
      }
      assertThat(interrupted).containsExactly(serial);
      assertThat(stillInterrupted).isTrue();
    }
  }

  /** Every row is written exactly once, including when the row count does not divide evenly. */
  @Test
  void aThreadedMxfp4ProjectionWritesEveryRowWhenChunksAreUneven() {
    // 4095 is prime to the chunk size on any core count, so the last band is short.
    int rows = 4095;
    int cols = 512;
    int blocksPerRow = cols / Mxfp4Dequantizer.BLOCK_SIZE;
    long rowBytes = (long) blocksPerRow * Mxfp4Dequantizer.BLOCK_BYTES;
    try (Arena arena = Arena.ofShared()) {
      MemorySegment weight = arena.allocate((long) rows * rowBytes);
      assertThat(TensorOps.packedProjectionThreads(rows, rowBytes, weight)).isGreaterThan(1);
      for (int block = 0; block < rows * blocksPerRow; block++) {
        long base = (long) block * Mxfp4Dequantizer.BLOCK_BYTES;
        weight.set(ValueLayout.JAVA_BYTE, base, (byte) 127);
        for (int j = 0; j < Mxfp4Dequantizer.BLOCK_SIZE / 2; j++) {
          weight.set(ValueLayout.JAVA_BYTE, base + 1 + j, (byte) 0x21);
        }
      }
      float[] x = new float[cols];
      java.util.Arrays.fill(x, 0.5f);

      float[] threaded = new float[rows];
      TensorOps.ggufMatmul(threaded, x, weight, GgufTensorType.MXFP4, rows, cols);

      float[] serial = new float[rows];
      for (int row = 0; row < rows; row++) {
        serial[row] = Mxfp4Dequantizer.dotProduct(weight, row * rowBytes, x, 0, cols);
      }
      assertThat(threaded).containsExactly(serial);
      // Uniform weights, so a row left unwritten shows up as a zero among identical values.
      assertThat(threaded).doesNotContain(0.0f);
    }
  }

  /**
   * A confined-arena segment must stay on the calling thread, however large the projection.
   *
   * <p>This is the defect the first version of the threaded path had, and it is not a wrong number
   * but a crash: a segment allocated from {@link Arena#ofConfined()} is readable only by the thread
   * that allocated it, so a pool thread reading its rows throws {@code WrongThreadException} from
   * inside the dot product. Big enough to clear the threshold on every axis except that one, so the
   * only thing keeping it serial is the accessibility check.
   */
  @Test
  void aConfinedMxfp4SegmentIsProjectedOnTheCallingThread() {
    int rows = 4096;
    int cols = 512;
    int blocksPerRow = cols / Mxfp4Dequantizer.BLOCK_SIZE;
    long rowBytes = (long) blocksPerRow * Mxfp4Dequantizer.BLOCK_BYTES;

    try (Arena confined = Arena.ofConfined()) {
      MemorySegment weight = confined.allocate((long) rows * rowBytes);
      assertThat(TensorOps.packedProjectionThreads(rows, rowBytes, weight))
          .describedAs("a confined segment may only be read by its owning thread")
          .isEqualTo(1);

      for (int block = 0; block < rows * blocksPerRow; block++) {
        long base = (long) block * Mxfp4Dequantizer.BLOCK_BYTES;
        weight.set(ValueLayout.JAVA_BYTE, base, (byte) 127);
        for (int j = 0; j < Mxfp4Dequantizer.BLOCK_SIZE / 2; j++) {
          weight.set(ValueLayout.JAVA_BYTE, base + 1 + j, (byte) 0x21);
        }
      }
      float[] x = new float[cols];
      java.util.Arrays.fill(x, 0.5f);

      // The assertion is that this returns at all: before the check it threw WrongThreadException.
      float[] actual = new float[rows];
      TensorOps.ggufMatmul(actual, x, weight, GgufTensorType.MXFP4, rows, cols);

      float[] expected = new float[rows];
      for (int row = 0; row < rows; row++) {
        expected[row] = Mxfp4Dequantizer.dotProduct(weight, row * rowBytes, x, 0, cols);
      }
      assertThat(actual).containsExactly(expected);
      assertThat(actual).doesNotContain(0.0f);
    }
  }

  /**
   * GELU must not throw for inputs that scale onto the last slot of the tanh table.
   *
   * <p>The tabulated tanh interpolates between {@code TANH_TABLE[index]} and {@code [index + 1]},
   * and the table holds one more entry than its size so that the last interpolation has somewhere
   * to read. A value just under the table's limit still scales to exactly that last slot in float
   * arithmetic, and the read then goes one past the end.
   *
   * <p>Found in production, not here: a gemma3n run died 456 seconds in with {@code
   * ArrayIndexOutOfBoundsException: Index 65537 out of bounds for length 65537} from inside {@code
   * gelu}. The activation value only has to arrive at the boundary once, so a larger output budget
   * -- 256 tokens instead of 64 -- was enough to find it where the shorter run had not. This is
   * shared code: any architecture whose feed-forward uses GELU could have hit it.
   *
   * <p>Asserted as continuity rather than as "it does not throw": at the boundary the result must
   * still be tanh, so it is checked against {@link Math#tanh} to the table's resolution, and
   * against the value just inside the boundary so the last slot cannot silently return something
   * unrelated.
   */
  @Test
  void geluIsFiniteAndContinuousForValuesAtTheTanhTableBoundary() {
    // gelu applies tanh(0.797884 * v * (1 + 0.044715 * v^2)); the tanh argument reaches the table's
    // limit of 10 at v of about 2.9, so sweep across and past that with fine steps.
    float[] input = new float[4001];
    for (int index = 0; index < input.length; index++) {
      input[index] = 2.0f + index * 0.001f;
    }
    float[] out = new float[input.length];

    TensorOps.gelu(out, 0, input, 0, input.length);

    for (int index = 0; index < input.length; index++) {
      float value = input[index];
      double argument = 0.7978845608028654 * value * (1.0 + 0.044715 * value * value);
      double expected = 0.5 * value * (1.0 + Math.tanh(argument));
      assertThat(out[index])
          .describedAs("gelu(%f) with tanh argument %f", value, argument)
          .isCloseTo((float) expected, within(1.0e-4f));
    }

    // The boundary itself, hit directly rather than hoped for. The last representable float below
    // the
    // table's limit of 10 scales to exactly the final slot, because adding 10.0f rounds it to 20.0f
    // and
    // 20.0f * scale is exactly TANH_TABLE_SIZE. That single ulp is the whole bug, and the sweep
    // above
    // does not reach it -- written first, it passed against the crashing version.
    float justInside = Math.nextDown(10.0f);
    assertThat(TensorOps.tableTanh(justInside))
        .describedAs("tanh at the table's last slot")
        .isCloseTo((float) Math.tanh(justInside), within(1.0e-6f));

    // Either side of it, so the last slot cannot return something unrelated and still pass.
    assertThat(TensorOps.tableTanh(10.0f)).isEqualTo(1.0f);
    assertThat(TensorOps.tableTanh(Math.nextDown(justInside)))
        .isCloseTo((float) Math.tanh(Math.nextDown(justInside)), within(1.0e-6f));
    assertThat(TensorOps.tableTanh(-justInside))
        .isCloseTo((float) Math.tanh(-justInside), within(1.0e-6f));
  }

  @Test
  void ggufMatmulMultipliesMxfp4WeightsInsteadOfRefusingThem() {
    // Before this, GgufTensorType.MXFP4 fell through to the switch default and ggufMatmul threw
    // UnsupportedOperationException: an MXFP4 tensor could be decoded but not multiplied. That is
    // what blocked the GGUF route for gpt-oss, whose expert tensors are MXFP4.
    int rows = 3;
    int cols = 64; // two 32-weight blocks per row
    int blocksPerRow = cols / Mxfp4Dequantizer.BLOCK_SIZE;
    try (Arena arena = Arena.ofConfined()) {
      MemorySegment weight =
          arena.allocate((long) rows * blocksPerRow * Mxfp4Dequantizer.BLOCK_BYTES);
      java.util.Random rng = new java.util.Random(4242L);
      for (int block = 0; block < rows * blocksPerRow; block++) {
        long base = (long) block * Mxfp4Dequantizer.BLOCK_BYTES;
        weight.set(ValueLayout.JAVA_BYTE, base, (byte) (126 + (block % 5)));
        for (int j = 0; j < Mxfp4Dequantizer.BLOCK_SIZE / 2; j++) {
          weight.set(ValueLayout.JAVA_BYTE, base + 1 + j, (byte) rng.nextInt(256));
        }
      }
      float[] x = new float[cols];
      for (int i = 0; i < cols; i++) {
        x[i] = (rng.nextFloat() - 0.5f) * 2.0f;
      }

      float[] actual = new float[rows];
      TensorOps.ggufMatmul(actual, x, weight, GgufTensorType.MXFP4, rows, cols);

      // Reference: dequantise each row and multiply in plain floats.
      long rowBytes = (long) blocksPerRow * Mxfp4Dequantizer.BLOCK_BYTES;
      float[] rowWeights = new float[cols];
      for (int row = 0; row < rows; row++) {
        Mxfp4Dequantizer.dequantize(weight, row * rowBytes, rowWeights, 0, cols);
        float expected = 0.0f;
        for (int i = 0; i < cols; i++) {
          expected += rowWeights[i] * x[i];
        }
        assertThat(actual[row]).isEqualTo(expected, within(1.0e-3f));
      }
      // And the result is not trivially zero, so the assertions above have content.
      boolean anyNonZero = false;
      for (float value : actual) {
        anyNonZero |= Math.abs(value) > 1.0e-4f;
      }
      assertThat(anyNonZero).describedAs("a zero result would satisfy any tolerance").isTrue();
    }
  }

  @Test
  void ggufMatmulRefusesAnMxfp4RowThatIsNotAWholeNumberOfBlocks() {
    try (Arena arena = Arena.ofConfined()) {
      MemorySegment weight = arena.allocate(Mxfp4Dequantizer.BLOCK_BYTES);
      float[] x = new float[40];
      float[] out = new float[1];

      assertThatThrownBy(() -> TensorOps.ggufMatmul(out, x, weight, GgufTensorType.MXFP4, 1, 40))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("MXFP4 row length");
    }
  }
}
