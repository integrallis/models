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
package com.integrallis.models.backend.purejava.bert;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.backend.purejava.gguf.GgufFile;
import com.integrallis.models.backend.purejava.gguf.GgufParser;
import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.gguf.SyntheticGgufBuilder;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The token-type table of a BERT GGUF, in the two shapes real converters write.
 *
 * <p>An XLM-RoBERTa checkpoint (bge-m3, granite-embedding-multilingual) has {@code type_vocab_size
 * = 1}, and {@code gpustack/bge-m3-GGUF}'s Q8_0 stores that single row as the one-dimensional
 * {@code token_types.weight [1024]}, not {@code [1024, 1]}. llama.cpp reads that as one row ({@code
 * src/models/bert.cpp} creates it as {@code {n_embd, n_token_types}}), and the loader here refused
 * it, so the model could not be loaded at all (#483).
 */
@Tag("unit")
class BertWeightsTokenTypesTest {

  private static final int DIM = 32;
  private static final int HEADS = 2;
  private static final int LAYERS = 1;
  private static final int VOCAB = 6;
  private static final int CONTEXT = 8;
  private static final int HIDDEN = 64;

  @Test
  void readsAOneDimensionalTokenTypeTableAsASingleRow(@TempDir Path directory) throws IOException {
    try (Arena arena = Arena.ofConfined()) {
      GgufFile file = parse(directory, "one-dim.gguf", new long[] {DIM}, arena);

      BertWeights weights = BertWeights.load(file, BertConfig.fromMetadata(file.metadata()));

      assertThat(weights.tokenTypeCount()).isEqualTo(1);
    }
  }

  @Test
  void encodesIdenticallyWhetherTheSingleRowIsWrittenAsOneOrTwoDimensions(@TempDir Path directory)
      throws IOException {
    int[] tokens = {0, 4, 5, 2};
    try (Arena arena = Arena.ofConfined()) {
      GgufFile oneDimension = parse(directory, "one-dim.gguf", new long[] {DIM}, arena);
      GgufFile twoDimensions = parse(directory, "two-dim.gguf", new long[] {DIM, 1}, arena);

      float[] fromOne =
          BertForwardPass.fromGgufFile(
                  oneDimension, BertConfig.fromMetadata(oneDimension.metadata()))
              .encode(tokens);
      float[] fromTwo =
          BertForwardPass.fromGgufFile(
                  twoDimensions, BertConfig.fromMetadata(twoDimensions.metadata()))
              .encode(tokens);

      assertThat(fromOne).containsExactly(fromTwo);
    }
  }

  @Test
  void stillRejectsATokenTypeTableOfTheWrongWidth(@TempDir Path directory) throws IOException {
    try (Arena arena = Arena.ofConfined()) {
      GgufFile file = parse(directory, "wrong.gguf", new long[] {DIM + 1}, arena);
      BertConfig config = BertConfig.fromMetadata(file.metadata());

      assertThatThrownBy(() -> BertWeights.load(file, config))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("token_types.weight shape");
    }
  }

  private static GgufFile parse(Path directory, String name, long[] tokenTypeShape, Arena arena)
      throws IOException {
    Random random = new Random(483);
    List<String> vocab = new ArrayList<>();
    for (int token = 0; token < VOCAB; token++) {
      vocab.add("t" + token);
    }
    SyntheticGgufBuilder builder =
        new SyntheticGgufBuilder()
            .addString("general.architecture", "bert")
            .addBool("bert.attention.causal", false)
            .addUint32("bert.embedding_length", DIM)
            .addUint32("bert.block_count", LAYERS)
            .addUint32("bert.attention.head_count", HEADS)
            .addUint32("bert.context_length", CONTEXT)
            .addUint32("bert.feed_forward_length", HIDDEN)
            .addFloat32("bert.attention.layer_norm_epsilon", 1.0e-5f)
            .addUint32("bert.pooling_type", 2)
            .addStringArray("tokenizer.ggml.tokens", vocab);
    f32(builder, "token_embd.weight", random, DIM, VOCAB);
    f32(builder, "position_embd.weight", random, DIM, CONTEXT);
    int typeValues = 1;
    for (long extent : tokenTypeShape) {
      typeValues = Math.multiplyExact(typeValues, Math.toIntExact(extent));
    }
    builder.addTensor(
        "token_types.weight", GgufTensorType.F32, tokenTypeShape, values(random, typeValues, 0f));
    norm(builder, "token_embd_norm", random);
    for (int layer = 0; layer < LAYERS; layer++) {
      String prefix = "blk." + layer + ".";
      for (String projection : new String[] {"attn_q", "attn_k", "attn_v", "attn_output"}) {
        f16(builder, prefix + projection + ".weight", random, DIM, DIM);
        f32(builder, prefix + projection + ".bias", random, DIM);
      }
      norm(builder, prefix + "attn_output_norm", random);
      f16(builder, prefix + "ffn_up.weight", random, DIM, HIDDEN);
      f32(builder, prefix + "ffn_up.bias", random, HIDDEN);
      f16(builder, prefix + "ffn_down.weight", random, HIDDEN, DIM);
      f32(builder, prefix + "ffn_down.bias", random, DIM);
      norm(builder, prefix + "layer_output_norm", random);
    }
    Path artifact = directory.resolve(name);
    Files.write(artifact, builder.build());
    return GgufParser.parse(artifact, arena);
  }

  private static void norm(SyntheticGgufBuilder builder, String name, Random random) {
    builder.addTensor(
        name + ".weight", GgufTensorType.F32, new long[] {DIM}, values(random, DIM, 1f));
    f32(builder, name + ".bias", random, DIM);
  }

  private static void f32(SyntheticGgufBuilder builder, String name, Random random, long... shape) {
    int count = 1;
    for (long extent : shape) {
      count = Math.multiplyExact(count, Math.toIntExact(extent));
    }
    builder.addTensor(name, GgufTensorType.F32, shape, values(random, count, 0f));
  }

  /** Projections are F16: the batched projection path takes no F32 GGUF weights. */
  private static void f16(SyntheticGgufBuilder builder, String name, Random random, long... shape) {
    int count = Math.multiplyExact(Math.toIntExact(shape[0]), Math.toIntExact(shape[1]));
    ByteBuffer buffer = ByteBuffer.allocate(count * Short.BYTES).order(ByteOrder.LITTLE_ENDIAN);
    for (int index = 0; index < count; index++) {
      buffer.putShort(Float.floatToFloat16((random.nextFloat() * 2 - 1) * 0.5f));
    }
    builder.addTensor(name, GgufTensorType.F16, shape, buffer.array());
  }

  private static byte[] values(Random random, int count, float offset) {
    ByteBuffer buffer = ByteBuffer.allocate(count * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
    for (int index = 0; index < count; index++) {
      buffer.putFloat(offset + (random.nextFloat() * 2 - 1) * 0.5f);
    }
    return buffer.array();
  }
}
