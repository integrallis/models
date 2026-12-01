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
import static org.assertj.core.api.Assertions.within;

import com.integrallis.models.backend.purejava.gguf.GgufParser;
import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.gguf.SyntheticGgufBuilder;
import java.lang.foreign.Arena;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Qwen3-Next and Qwen3.5 order the Gated DeltaNet's value heads differently, and each needs its own
 * key-head mapping.
 *
 * <p>Qwen3-Next keeps the checkpoint's <b>grouped</b> order: value head {@code v} reads key head
 * {@code v / (valueHeads / keyHeads)}. llama.cpp builds this with an explicit repeat-interleave of
 * query and key before the recurrence (src/models/qwen3next.cpp:503-525 at 7dfa2410) and names the
 * pattern {@code [k0_v0, k0_v1, k1_v2, k1_v3]} (src/llama-model.cpp:764-766). The Qwen3.5
 * conversion instead reorders every value-side tensor to <b>tiled</b> order so that the recurrence
 * can broadcast with {@code v % keyHeads} (conversion/qwen.py:505-735, the {@code ggml} op at
 * ggml/src/ggml-cpu/ops.cpp:11355-11356).
 *
 * <p>So the same network written both ways must compute the same logits: a qwen3next file in
 * grouped order, and a qwen35 file whose value rows, gate rows, convolution channels, beta, alpha,
 * decay, time-step bias and output columns have been moved to tiled order exactly as that
 * conversion moves them. The fixture has two key heads with two value heads each; with one key
 * head, or one value head per key head, the two orders are the same bytes and the test would prove
 * nothing, which {@link #theTwoOrdersAreNotTheSameNetwork} guards.
 */
@Tag("unit")
class Qwen3NextGroupedValueHeadsTest {

  private static final int DIMENSION = 8;
  private static final int HEAD_DIMENSION = 4;
  private static final int VALUE_HEADS = 4;
  private static final int KEY_HEADS = 2;
  private static final int GROUP = VALUE_HEADS / KEY_HEADS;
  private static final int VALUE_DIMENSION = VALUE_HEADS * HEAD_DIMENSION;
  private static final int KEY_DIMENSION = KEY_HEADS * HEAD_DIMENSION;
  private static final int CONVOLUTION_DIMENSION = 2 * KEY_DIMENSION + VALUE_DIMENSION;
  private static final int CONVOLUTION_KERNEL = 3;
  private static final int HIDDEN_DIMENSION = 8;
  private static final int VOCABULARY_SIZE = 8;

  @Test
  void aGroupedQwen3NextFileComputesWhatItsTiledQwen35ConversionDoes(@TempDir Path directory)
      throws Exception {
    Network network = Network.random(new Random(3_580));
    float[] grouped = decode(write(directory, "grouped.gguf", "qwen3next", network));
    float[] tiled = decode(write(directory, "tiled.gguf", "qwen35", network.tiled()));

    assertThat(grouped).hasSameSizeAs(tiled);
    for (int index = 0; index < tiled.length; index++) {
      assertThat(grouped[index])
          .describedAs("qwen3next logit %s against its tiled qwen35 equivalent", index)
          .isEqualTo(tiled[index], within(1.0e-5f));
    }
  }

  @Test
  void theTwoOrdersAreNotTheSameNetwork(@TempDir Path directory) throws Exception {
    Network network = Network.random(new Random(3_580));
    float[] tiled = decode(write(directory, "tiled.gguf", "qwen35", network.tiled()));
    float[] unconverted = decode(write(directory, "unconverted.gguf", "qwen35", network));

    assertThat(unconverted)
        .describedAs("the grouped bytes read in tiled order must be a different network")
        .isNotEqualTo(tiled);
  }

  @Test
  void onlyQwen3NextUsesTheGroupedOrder(@TempDir Path directory) throws Exception {
    Network network = Network.random(new Random(3_580));
    try (Arena arena = Arena.ofConfined()) {
      assertThat(config(directory, "a.gguf", "qwen3next", network, arena).gdnValueHeadsGrouped())
          .isTrue();
      assertThat(config(directory, "b.gguf", "qwen35", network, arena).gdnValueHeadsGrouped())
          .isFalse();
    }
  }

  /**
   * The grouped-decision path steps each branch's recurrence through its own slot with the tiled
   * mapping and has no grouped-order expansion, so a grouped-order file is refused there rather
   * than answered with half its value heads on the wrong key head.
   */
  @Test
  void groupedDecisionsRefuseTheGroupedOrder(@TempDir Path directory) throws Exception {
    Path model = write(directory, "grouped.gguf", "qwen3next", Network.random(new Random(3_580)));
    try (Arena arena = Arena.ofConfined()) {
      Qwen35ForwardPass graph = Qwen35ForwardPass.fromGgufFile(GgufParser.parse(model, arena));
      Qwen35ForwardPass.Session session = graph.openSession(8);
      graph.forward(session, 1, 0);

      assertThatThrownBy(() -> graph.decideGrouped(session, new int[][] {{2}, {3}}))
          .isInstanceOf(UnsupportedOperationException.class)
          .hasMessageContaining("qwen3next");
    }
  }

  private static Qwen35Config config(
      Path directory, String name, String architecture, Network network, Arena arena)
      throws Exception {
    return Qwen35Config.fromMetadata(
        GgufParser.parse(write(directory, name, architecture, network), arena).metadata());
  }

  private static float[] decode(Path model) throws Exception {
    try (Arena arena = Arena.ofConfined()) {
      Qwen35ForwardPass graph = Qwen35ForwardPass.fromGgufFile(GgufParser.parse(model, arena));
      Qwen35ForwardPass.Session session = graph.openSession(4);
      graph.forward(session, 1, 0);
      graph.forward(session, 2, 1);
      return graph.forward(session, 3, 2);
    }
  }

  /**
   * The Gated DeltaNet's weights in grouped order, plus the shared rest of a one-layer model.
   *
   * <p>Row-major {@code [rows][columns]}, as GGUF stores a {@code {columns, rows}} matrix.
   */
  private record Network(
      float[] embedding,
      float[] ffnGate,
      float[] ffnUp,
      float[] ffnDown,
      float[] queryKeyValue,
      float[] outputGate,
      float[] convolution,
      float[] beta,
      float[] alpha,
      float[] timeStepBias,
      float[] decay,
      float[] output) {

    static Network random(Random random) {
      float[] decay = new float[VALUE_HEADS];
      float[] bias = new float[VALUE_HEADS];
      for (int head = 0; head < VALUE_HEADS; head++) {
        decay[head] = -0.3f - 0.2f * random.nextFloat();
        bias[head] = (random.nextFloat() - 0.5f) * 0.4f;
      }
      return new Network(
          floats(random, DIMENSION * VOCABULARY_SIZE),
          floats(random, HIDDEN_DIMENSION * DIMENSION),
          floats(random, HIDDEN_DIMENSION * DIMENSION),
          floats(random, DIMENSION * HIDDEN_DIMENSION),
          floats(random, CONVOLUTION_DIMENSION * DIMENSION, 1.5f),
          floats(random, VALUE_DIMENSION * DIMENSION, 1.5f),
          floats(random, CONVOLUTION_KERNEL * CONVOLUTION_DIMENSION, 1.5f),
          floats(random, VALUE_HEADS * DIMENSION, 1.5f),
          floats(random, VALUE_HEADS * DIMENSION, 1.5f),
          bias,
          decay,
          floats(random, DIMENSION * VALUE_DIMENSION, 1.5f));
    }

    /**
     * The same network with every value-side tensor moved to tiled order, as the Qwen3.5
     * conversion's {@code _reorder_v_heads} moves it: {@code [keyHeads, group, width]} becomes
     * {@code [group, keyHeads, width]}. Query and key rows stay where they are.
     */
    Network tiled() {
      float[] qkv = queryKeyValue.clone();
      reorderRows(queryKeyValue, 2 * KEY_DIMENSION * DIMENSION, HEAD_DIMENSION * DIMENSION, qkv);
      float[] gate = outputGate.clone();
      reorderRows(outputGate, 0, HEAD_DIMENSION * DIMENSION, gate);
      // ssm_conv1d is {kernel, channels}: each channel's taps are contiguous.
      float[] conv = convolution.clone();
      reorderRows(
          convolution,
          2 * KEY_DIMENSION * CONVOLUTION_KERNEL,
          HEAD_DIMENSION * CONVOLUTION_KERNEL,
          conv);
      float[] tiledBeta = beta.clone();
      reorderRows(beta, 0, DIMENSION, tiledBeta);
      float[] tiledAlpha = alpha.clone();
      reorderRows(alpha, 0, DIMENSION, tiledAlpha);
      float[] tiledBias = timeStepBias.clone();
      reorderRows(timeStepBias, 0, 1, tiledBias);
      float[] tiledDecay = decay.clone();
      reorderRows(decay, 0, 1, tiledDecay);
      // ssm_out reads the value heads along its columns.
      float[] out = output.clone();
      for (int row = 0; row < DIMENSION; row++) {
        for (int tiledHead = 0; tiledHead < VALUE_HEADS; tiledHead++) {
          int groupedHead = groupedSource(tiledHead);
          System.arraycopy(
              output,
              row * VALUE_DIMENSION + groupedHead * HEAD_DIMENSION,
              out,
              row * VALUE_DIMENSION + tiledHead * HEAD_DIMENSION,
              HEAD_DIMENSION);
        }
      }
      return new Network(
          embedding,
          ffnGate,
          ffnUp,
          ffnDown,
          qkv,
          gate,
          conv,
          tiledBeta,
          tiledAlpha,
          tiledBias,
          tiledDecay,
          out);
    }

    /** Which grouped head the tiled position {@code t} holds: key head t % K, member t / K. */
    private static int groupedSource(int tiledHead) {
      return (tiledHead % KEY_HEADS) * GROUP + tiledHead / KEY_HEADS;
    }

    /** Moves {@code VALUE_HEADS} blocks of {@code width} floats starting at {@code base}. */
    private static void reorderRows(float[] source, int base, int width, float[] destination) {
      for (int tiledHead = 0; tiledHead < VALUE_HEADS; tiledHead++) {
        System.arraycopy(
            source,
            base + groupedSource(tiledHead) * width,
            destination,
            base + tiledHead * width,
            width);
      }
    }
  }

  private static Path write(Path directory, String name, String architecture, Network network)
      throws Exception {
    String prefix = architecture + ".";
    SyntheticGgufBuilder builder =
        new SyntheticGgufBuilder()
            .addString("general.architecture", architecture)
            .addString("general.name", "Toy " + architecture)
            .addUint32(prefix + "embedding_length", DIMENSION)
            .addUint32(prefix + "block_count", 1)
            .addUint32(prefix + "attention.head_count", 2)
            .addUint32(prefix + "attention.head_count_kv", 1)
            .addUint32(prefix + "attention.key_length", HEAD_DIMENSION)
            .addUint32(prefix + "vocab_size", VOCABULARY_SIZE)
            .addUint32(prefix + "context_length", 8)
            .addUint32(prefix + "feed_forward_length", HIDDEN_DIMENSION)
            .addFloat32(prefix + "rope.freq_base", 5_000_000.0f)
            .addUint32(prefix + "rope.dimension_count", HEAD_DIMENSION)
            .addFloat32(prefix + "attention.layer_norm_rms_epsilon", 1.0e-6f)
            .addUint32(prefix + "ssm.conv_kernel", CONVOLUTION_KERNEL)
            .addUint32(prefix + "ssm.state_size", HEAD_DIMENSION)
            .addUint32(prefix + "ssm.group_count", KEY_HEADS)
            .addUint32(prefix + "ssm.time_step_rank", VALUE_HEADS)
            .addUint32(prefix + "ssm.inner_size", VALUE_DIMENSION)
            // Interval 2 over one layer: (0 + 1) % 2 != 0, so the single layer is Gated DeltaNet.
            .addUint32(prefix + "full_attention_interval", 2)
            .addStringArray(
                "tokenizer.ggml.tokens", List.of("<s>", "</s>", "a", "b", "c", "d", "e", "f"))
            .addFloat32Array(
                "tokenizer.ggml.scores", List.of(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f))
            .addUint32("tokenizer.ggml.bos_token_id", 0)
            .addUint32("tokenizer.ggml.eos_token_id", 1);
    matrix(builder, "token_embd.weight", VOCABULARY_SIZE, DIMENSION, network.embedding());
    vector(builder, "output_norm.weight", ones(DIMENSION));
    String layer = "blk.0.";
    vector(builder, layer + "attn_norm.weight", ones(DIMENSION));
    vector(builder, layer + "post_attention_norm.weight", ones(DIMENSION));
    matrix(builder, layer + "ffn_gate.weight", HIDDEN_DIMENSION, DIMENSION, network.ffnGate());
    matrix(builder, layer + "ffn_up.weight", HIDDEN_DIMENSION, DIMENSION, network.ffnUp());
    matrix(builder, layer + "ffn_down.weight", DIMENSION, HIDDEN_DIMENSION, network.ffnDown());
    matrix(
        builder,
        layer + "attn_qkv.weight",
        CONVOLUTION_DIMENSION,
        DIMENSION,
        network.queryKeyValue());
    matrix(builder, layer + "attn_gate.weight", VALUE_DIMENSION, DIMENSION, network.outputGate());
    matrix(
        builder,
        layer + "ssm_conv1d.weight",
        CONVOLUTION_DIMENSION,
        CONVOLUTION_KERNEL,
        network.convolution());
    matrix(builder, layer + "ssm_beta.weight", VALUE_HEADS, DIMENSION, network.beta());
    matrix(builder, layer + "ssm_alpha.weight", VALUE_HEADS, DIMENSION, network.alpha());
    vector(builder, layer + "ssm_dt.bias", network.timeStepBias());
    vector(builder, layer + "ssm_a", network.decay());
    vector(builder, layer + "ssm_norm.weight", ones(HEAD_DIMENSION));
    matrix(builder, layer + "ssm_out.weight", DIMENSION, VALUE_DIMENSION, network.output());

    Path model = directory.resolve(name);
    Files.write(model, builder.build());
    return model;
  }

  private static void matrix(
      SyntheticGgufBuilder builder, String name, int rows, int columns, float[] values) {
    builder.addTensor(name, GgufTensorType.F32, new long[] {columns, rows}, bytes(values));
  }

  private static void vector(SyntheticGgufBuilder builder, String name, float[] values) {
    builder.addTensor(name, GgufTensorType.F32, new long[] {values.length}, bytes(values));
  }

  private static float[] floats(Random random, int length) {
    return floats(random, length, 0.2f);
  }

  private static float[] floats(Random random, int length, float spread) {
    float[] values = new float[length];
    for (int index = 0; index < length; index++) {
      values[index] = (random.nextFloat() - 0.5f) * spread;
    }
    return values;
  }

  private static float[] ones(int length) {
    float[] values = new float[length];
    java.util.Arrays.fill(values, 1.0f);
    return values;
  }

  private static byte[] bytes(float[] values) {
    ByteBuffer buffer =
        ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
    for (float value : values) {
      buffer.putFloat(value);
    }
    return buffer.array();
  }
}
