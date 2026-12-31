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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.api.LogitBatch;
import com.integrallis.models.backend.purejava.cache.KvCache;
import com.integrallis.models.backend.purejava.gguf.GgufFile;
import com.integrallis.models.backend.purejava.gguf.GgufParser;
import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.gguf.SyntheticGgufBuilder;
import com.integrallis.models.backend.purejava.plan.ExecutionPlanner;
import com.integrallis.models.backend.purejava.plan.ModelTopology;
import com.integrallis.models.backend.purejava.plan.PureJavaExecutionPlan;
import com.integrallis.models.backend.purejava.plan.PureJavaPlanConfiguration;
import com.integrallis.models.backend.purejava.plan.RuntimeFingerprint;
import com.integrallis.vectors.core.GgufQ4Kernel;
import com.integrallis.vectors.core.GgufQ6BatchedKernel;
import com.integrallis.vectors.core.GgufQ8BlockMajorKernel;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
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
 * The muse-glimmer graph on a real GGUF file, every route against a reference written from
 * upstream.
 *
 * <p>The reference below is a direct, scalar transcription of {@code src/models/muse-glimmer.cpp}
 * at ggml-org/llama.cpp 627e27c65c9c6aa9f737683cecba7d93dff4b99b, written for this test and sharing
 * no code with the decoder. It is not the oracle -- that is llama.cpp itself on the published
 * weights, under experiments/architecture-parity -- but it is what lets every route through {@link
 * LlamaForwardPass} be checked offline, including the window boundary the published prompts are too
 * short to reach.
 *
 * <p>The fixture is built so each architectural feature changes the logits: the window is 3 and the
 * sequence 11, so local layers drop keys; the layer pattern is three local then one global, so both
 * kinds run; the attention-output projection is small enough that the 1e-8 post-norm epsilon and
 * the 1e-5 one give visibly different results; embeddings are far from unit RMS, so the embedding
 * norm matters; and the logit multiplier and softcap are both away from 1 and from saturation.
 */
@Tag("unit")
class MuseGlimmerForwardPassTest {

  private static final String ARCH = "muse-glimmer";
  private static final int DIM = 16;
  private static final int HEADS = 4;
  private static final int KV_HEADS = 2;
  private static final int HEAD_DIM = 8;
  private static final int Q_DIM = HEADS * HEAD_DIM;
  private static final int KV_DIM = KV_HEADS * HEAD_DIM;
  private static final int HIDDEN = 24;
  private static final int VOCAB = 40;
  private static final int LAYERS = 8;
  private static final int CONTEXT = 64;
  private static final int WINDOW = 3;
  private static final float EPS = 1e-5f;
  private static final float POST_EPS = 1e-8f;
  private static final float ROPE_BASE_SWA = 500000.0f;
  private static final float ROPE_BASE_GLOBAL = 10000.0f;
  private static final float LOGIT_SCALE = 0.75f;
  private static final float SOFTCAP = 4.0f;
  private static final int[] TOKENS = {3, 17, 5, 29, 11, 2, 38, 7, 21, 13, 33};

  /** Float32 summation order differs between the decoder and the reference; nothing else may. */
  private static final double TOLERANCE = 2e-4;

  @TempDir Path temp;

  @Test
  void tokenByTokenDecodeMatchesTheReference() throws Exception {
    try (Arena arena = Arena.ofShared()) {
      Model model = model(arena);
      LlamaForwardPass pass = pass(model, 1);
      float[][] expected = new Reference(model.file).logits(TOKENS);
      for (int position = 0; position < TOKENS.length; position++) {
        assertClose(pass.forward(TOKENS[position], position), expected[position], position);
      }
    }
  }

  @Test
  void batchedPrefillMatchesTheReference() throws Exception {
    try (Arena arena = Arena.ofShared()) {
      Model model = model(arena);
      float[][] expected = new Reference(model.file).logits(TOKENS);
      for (int batch : new int[] {2, 4, 16}) {
        LlamaForwardPass pass = pass(model, batch);
        assertThat(pass.usesBatchedPrefill()).isTrue();
        float[] last = pass.prefill(TOKENS, 0);
        assertClose(last, expected[TOKENS.length - 1], TOKENS.length - 1);
      }
    }
  }

  @Test
  void verifyScoresEveryPositionLikeTheReference() throws Exception {
    try (Arena arena = Arena.ofShared()) {
      Model model = model(arena);
      float[][] expected = new Reference(model.file).logits(TOKENS);
      LlamaForwardPass pass = pass(model, 4);
      LogitBatch batch = pass.verify(TOKENS, 0);
      for (int position = 0; position < TOKENS.length; position++) {
        assertClose(batch.copyRow(position), expected[position], position);
      }
    }
  }

  @Test
  void prefillThenIncrementalDecodeContinuesPastTheWindow() throws Exception {
    try (Arena arena = Arena.ofShared()) {
      Model model = model(arena);
      float[][] expected = new Reference(model.file).logits(TOKENS);
      LlamaForwardPass pass = pass(model, 4);
      LlamaForwardPass.Session session = pass.openSession();
      int split = 5;
      pass.prefill(session, java.util.Arrays.copyOf(TOKENS, split), 0);
      for (int position = split; position < TOKENS.length; position++) {
        assertClose(
            pass.forward(session, TOKENS[position], position), expected[position], position);
      }
    }
  }

  @Test
  void independentSessionsBatchedTogetherMatchTheReference() throws Exception {
    try (Arena arena = Arena.ofShared()) {
      Model model = model(arena);
      int[] other = {9, 1, 36, 4, 27, 15, 8, 30, 19, 6, 25};
      Reference reference = new Reference(model.file);
      float[][] expectedFirst = reference.logits(TOKENS);
      float[][] expectedSecond = reference.logits(other);
      LlamaForwardPass pass = pass(model, 4);
      LlamaForwardPass.Session first = pass.openSession();
      LlamaForwardPass.Session second = pass.openSession();
      // Different lengths, so the two rows sit at different positions inside one batch.
      pass.prefill(first, java.util.Arrays.copyOf(TOKENS, 4), 0);
      pass.prefill(second, java.util.Arrays.copyOf(other, 2), 0);
      int a = 4;
      int b = 2;
      while (a < TOKENS.length && b < other.length) {
        LogitBatch step =
            pass.forwardBatch(
                new LlamaForwardPass.Session[] {first, second}, new int[] {TOKENS[a], other[b]});
        assertClose(step.copyRow(0), expectedFirst[a], a);
        assertClose(step.copyRow(1), expectedSecond[b], b);
        a++;
        b++;
      }
    }
  }

  @Test
  void resetSessionStartsFromAnEmptyCache() throws Exception {
    try (Arena arena = Arena.ofShared()) {
      Model model = model(arena);
      float[][] expected = new Reference(model.file).logits(TOKENS);
      LlamaForwardPass pass = pass(model, 4);
      LlamaForwardPass.Session session = pass.openSession();
      pass.prefill(session, new int[] {1, 2, 3, 4, 5, 6, 7}, 0);
      pass.reset(session);
      float[] last = pass.prefill(session, TOKENS, 0);
      assertClose(last, expected[TOKENS.length - 1], TOKENS.length - 1);
    }
  }

  @Test
  void externalEmbeddingsAreRefusedRatherThanLeftUnnormalised() throws Exception {
    try (Arena arena = Arena.ofShared()) {
      Model model = model(arena);
      LlamaForwardPass pass = pass(model, 4);
      assertThatThrownBy(() -> pass.prefillEmbeddings(new float[DIM * 2], 0))
          .isInstanceOf(UnsupportedOperationException.class)
          .hasMessageContaining("muse-glimmer");
    }
  }

  @Test
  void aMissingAttentionGateIsRefusedAtLoad() throws Exception {
    try (Arena arena = Arena.ofShared()) {
      GgufFile file = parse(arena, build(new Random(7), false));
      LlamaConfig config = LlamaConfig.fromMetadata(file.metadata());
      assertThatThrownBy(() -> LlamaWeights.fromGgufFile(file, config))
          .hasMessageContaining("attn_gate");
    }
  }

  @Test
  void aMissingLogitScaleIsRefusedAtLoad() throws Exception {
    // Upstream reads it with get_key and no default; scaling by an assumed 1 would shift every
    // logit by a factor of five.
    try (Arena arena = Arena.ofShared()) {
      GgufFile file = parse(arena, build(new Random(7), java.util.Set.of("logit_scale"), HEAD_DIM));
      assertThatThrownBy(() -> LlamaConfig.fromMetadata(file.metadata()))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("muse-glimmer.logit_scale");
    }
  }

  @Test
  void aMissingOutputHeadIsRefusedRatherThanTiedToTheEmbedding() throws Exception {
    try (Arena arena = Arena.ofShared()) {
      GgufFile file =
          parse(arena, build(new Random(7), java.util.Set.of("output.weight"), HEAD_DIM));
      LlamaConfig config = LlamaConfig.fromMetadata(file.metadata());
      assertThatThrownBy(() -> LlamaWeights.fromGgufFile(file, config))
          .hasMessageContaining("output.weight");
    }
  }

  @Test
  void unequalKeyAndValueWidthsAreRefused() throws Exception {
    // GGML_ASSERT(n_embd_head == hparams.n_embd_head_k()) in muse-glimmer.cpp; the gate is loaded
    // at the query width and applied at the attention-output width, which only agree when they
    // are equal.
    try (Arena arena = Arena.ofShared()) {
      GgufFile file = parse(arena, build(new Random(7), java.util.Set.of(), HEAD_DIM / 2));
      assertThatThrownBy(() -> LlamaConfig.fromMetadata(file.metadata()))
          .isInstanceOf(IllegalArgumentException.class)
          .hasMessageContaining("key_length");
    }
  }

  // ---------------------------------------------------------------------------------------------

  private record Model(GgufFile file, LlamaConfig config, LlamaWeights weights) {}

  private Model model(Arena arena) throws Exception {
    GgufFile file = parse(arena, build(new Random(573), true));
    LlamaConfig config = LlamaConfig.fromMetadata(file.metadata());
    return new Model(file, config, LlamaWeights.fromGgufFile(file, config));
  }

  private GgufFile parse(Arena arena, byte[] bytes) throws Exception {
    Path path = Files.createTempFile(temp, "muse-glimmer", ".gguf");
    Files.write(path, bytes);
    return GgufParser.parse(path, arena);
  }

  private static LlamaForwardPass pass(Model model, int prefillBatch) {
    LlamaConfig config = model.config;
    return new LlamaForwardPass(
        config,
        model.weights,
        new KvCache(config.numLayers(), CONTEXT, config.keyDim(), config.valueDim()),
        plan(config, model.weights, prefillBatch));
  }

  private static PureJavaExecutionPlan plan(
      LlamaConfig config, LlamaWeights weights, int prefillBatch) {
    return ExecutionPlanner.plan(
        RuntimeFingerprint.capture(),
        ModelTopology.from(ARCH, config, weights),
        new PureJavaPlanConfiguration(
            true,
            true,
            GgufQ4Kernel.WIDENED,
            GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
            prefillBatch,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            GgufQ8BlockMajorKernel.SCATTERED,
            false,
            PureJavaPlanConfiguration.MODEL_MAXIMUM_CONTEXT));
  }

  private static void assertClose(float[] actual, float[] expected, int position) {
    assertThat(actual).hasSize(expected.length);
    double worst = 0.0;
    for (int index = 0; index < expected.length; index++) {
      worst = Math.max(worst, Math.abs(actual[index] - expected[index]));
    }
    assertThat(worst).as("max |logit difference| at position %d", position).isLessThan(TOLERANCE);
  }

  private static byte[] build(Random random, boolean withGate) {
    return build(random, withGate ? java.util.Set.of() : java.util.Set.of("attn_gate"), HEAD_DIM);
  }

  /** The fixture, with the named header keys or tensors left out and a chosen value width. */
  private static byte[] build(Random random, java.util.Set<String> omit, int valueLength) {
    boolean withGate = !omit.contains("attn_gate");
    String a = ARCH + ".";
    List<Boolean> pattern = new ArrayList<>();
    for (int layer = 0; layer < LAYERS; layer++) {
      pattern.add(layer % 4 != 3);
    }
    SyntheticGgufBuilder builder =
        new SyntheticGgufBuilder()
            .addString("general.architecture", ARCH)
            .addUint32(a + "block_count", LAYERS)
            .addUint32(a + "embedding_length", DIM)
            .addUint32(a + "feed_forward_length", HIDDEN)
            .addUint32(a + "attention.head_count", HEADS)
            .addUint32(a + "attention.head_count_kv", KV_HEADS)
            .addUint32(a + "attention.key_length", HEAD_DIM)
            .addUint32(a + "attention.value_length", valueLength)
            .addUint32(a + "rope.dimension_count", HEAD_DIM)
            .addFloat32(a + "rope.freq_base", ROPE_BASE_GLOBAL)
            .addFloat32(a + "rope.freq_base_swa", ROPE_BASE_SWA)
            .addFloat32(a + "attention.layer_norm_rms_epsilon", EPS)
            .addFloat32(a + "final_logit_softcapping", SOFTCAP)
            .addUint32(a + "attention.sliding_window", WINDOW)
            .addBoolArray(a + "attention.sliding_window_pattern", pattern)
            .addUint32(a + "vocab_size", VOCAB)
            .addUint32(a + "context_length", CONTEXT);
    if (!omit.contains("logit_scale")) {
      builder.addFloat32(a + "logit_scale", LOGIT_SCALE);
    }
    // Embeddings well away from unit RMS, so the unweighted embedding norm is visible.
    builder.addTensor(
        "token_embd.weight",
        GgufTensorType.F16,
        new long[] {DIM, VOCAB},
        f16(random, DIM * VOCAB, 3f));
    builder.addTensor(
        "output_norm.weight", GgufTensorType.F32, new long[] {DIM}, around1(random, DIM));
    if (!omit.contains("output.weight")) {
      builder.addTensor(
          "output.weight",
          GgufTensorType.F16,
          new long[] {DIM, VOCAB},
          f16(random, DIM * VOCAB, 1.5f));
    }
    for (int layer = 0; layer < LAYERS; layer++) {
      String p = "blk." + layer + ".";
      builder.addTensor(
          p + "attn_norm.weight", GgufTensorType.F32, new long[] {DIM}, around1(random, DIM));
      builder.addTensor(
          p + "attn_q.weight",
          GgufTensorType.F16,
          new long[] {DIM, Q_DIM},
          f16(random, DIM * Q_DIM, 0.6f));
      builder.addTensor(
          p + "attn_k.weight",
          GgufTensorType.F16,
          new long[] {DIM, KV_DIM},
          f16(random, DIM * KV_DIM, 0.6f));
      builder.addTensor(
          p + "attn_v.weight",
          GgufTensorType.F16,
          new long[] {DIM, KV_DIM},
          f16(random, DIM * KV_DIM, 0.6f));
      if (withGate) {
        builder.addTensor(
            p + "attn_gate.weight",
            GgufTensorType.F16,
            new long[] {DIM, Q_DIM},
            f16(random, DIM * Q_DIM, 0.8f));
      }
      // Small enough that RMS^2 is near 1e-5, so a 1e-5 epsilon would distort this post-norm.
      builder.addTensor(
          p + "attn_output.weight",
          GgufTensorType.F16,
          new long[] {Q_DIM, DIM},
          f16(random, Q_DIM * DIM, 0.004f));
      builder.addTensor(
          p + "post_attention_norm.weight",
          GgufTensorType.F32,
          new long[] {DIM},
          around1(random, DIM));
      builder.addTensor(
          p + "attn_q_norm.weight",
          GgufTensorType.F32,
          new long[] {HEAD_DIM},
          around1(random, HEAD_DIM));
      builder.addTensor(
          p + "attn_k_norm.weight",
          GgufTensorType.F32,
          new long[] {HEAD_DIM},
          around1(random, HEAD_DIM));
      builder.addTensor(
          p + "ffn_norm.weight", GgufTensorType.F32, new long[] {DIM}, around1(random, DIM));
      builder.addTensor(
          p + "ffn_gate.weight",
          GgufTensorType.F16,
          new long[] {DIM, HIDDEN},
          f16(random, DIM * HIDDEN, 0.6f));
      builder.addTensor(
          p + "ffn_up.weight",
          GgufTensorType.F16,
          new long[] {DIM, HIDDEN},
          f16(random, DIM * HIDDEN, 0.6f));
      builder.addTensor(
          p + "ffn_down.weight",
          GgufTensorType.F16,
          new long[] {HIDDEN, DIM},
          f16(random, HIDDEN * DIM, 0.004f));
      builder.addTensor(
          p + "post_ffw_norm.weight", GgufTensorType.F32, new long[] {DIM}, around1(random, DIM));
    }
    return builder.build();
  }

  /** F16 matrices: a type with a batched kernel, so the planner admits the batched routes. */
  private static byte[] f16(Random random, int count, float scale) {
    ByteBuffer buffer = ByteBuffer.allocate(count * 2).order(ByteOrder.LITTLE_ENDIAN);
    for (int index = 0; index < count; index++) {
      buffer.putShort(Float.floatToFloat16((random.nextFloat() - 0.5f) * scale));
    }
    return buffer.array();
  }

  private static byte[] around1(Random random, int count) {
    ByteBuffer buffer = ByteBuffer.allocate(count * 4).order(ByteOrder.LITTLE_ENDIAN);
    for (int index = 0; index < count; index++) {
      buffer.putFloat(0.5f + random.nextFloat());
    }
    return buffer.array();
  }

  /**
   * src/models/muse-glimmer.cpp, transcribed into plain loops over the file's own F32 tensors.
   * Double accumulation throughout; the decoder's float arithmetic is held to {@link #TOLERANCE}.
   */
  private static final class Reference {
    private final GgufFile file;

    Reference(GgufFile file) {
      this.file = file;
    }

    float[][] logits(int[] tokens) {
      int n = tokens.length;
      double[][] x = new double[n][];
      double[] embedding = tensor("token_embd.weight");
      for (int t = 0; t < n; t++) {
        double[] row = new double[DIM];
        System.arraycopy(embedding, tokens[t] * DIM, row, 0, DIM);
        x[t] = rms(row, null, EPS); // build_norm(inpL, nullptr, ...) right after the lookup
      }
      for (int layer = 0; layer < LAYERS; layer++) {
        String p = "blk." + layer + ".";
        boolean local = layer % 4 != 3;
        double[][] h = new double[n][];
        double[][] q = new double[n][];
        double[][] k = new double[n][];
        double[][] v = new double[n][];
        for (int t = 0; t < n; t++) {
          h[t] = rms(x[t], tensor(p + "attn_norm.weight"), EPS);
          q[t] = matvec(tensor(p + "attn_q.weight"), h[t], Q_DIM);
          k[t] = matvec(tensor(p + "attn_k.weight"), h[t], KV_DIM);
          v[t] = matvec(tensor(p + "attn_v.weight"), h[t], KV_DIM);
          for (int head = 0; head < HEADS; head++) {
            headNorm(q[t], head * HEAD_DIM, tensor(p + "attn_q_norm.weight"));
            if (local) ropeNorm(q[t], head * HEAD_DIM, t, ROPE_BASE_SWA);
          }
          for (int head = 0; head < KV_HEADS; head++) {
            headNorm(k[t], head * HEAD_DIM, tensor(p + "attn_k_norm.weight"));
            if (local) ropeNorm(k[t], head * HEAD_DIM, t, ROPE_BASE_SWA);
          }
        }
        double scale = 1.0 / Math.sqrt(HEAD_DIM);
        for (int t = 0; t < n; t++) {
          double[] out = new double[Q_DIM];
          for (int head = 0; head < HEADS; head++) {
            int kvHead = head / (HEADS / KV_HEADS);
            double[] scores = new double[t + 1];
            double max = Double.NEGATIVE_INFINITY;
            for (int s = 0; s <= t; s++) {
              // LLAMA_SWA_TYPE_STANDARD masks a key when p1 - p0 >= n_swa.
              if (local && t - s >= WINDOW) {
                scores[s] = Double.NEGATIVE_INFINITY;
                continue;
              }
              double dot = 0;
              for (int d = 0; d < HEAD_DIM; d++) {
                dot += q[t][head * HEAD_DIM + d] * k[s][kvHead * HEAD_DIM + d];
              }
              scores[s] = dot * scale;
              max = Math.max(max, scores[s]);
            }
            double sum = 0;
            for (int s = 0; s <= t; s++) {
              scores[s] = scores[s] == Double.NEGATIVE_INFINITY ? 0 : Math.exp(scores[s] - max);
              sum += scores[s];
            }
            for (int s = 0; s <= t; s++) {
              for (int d = 0; d < HEAD_DIM; d++) {
                out[head * HEAD_DIM + d] += scores[s] / sum * v[s][kvHead * HEAD_DIM + d];
              }
            }
          }
          // gate = sigmoid(wqkv_gate @ attn_inp); cur = cur * gate; then o_proj.
          double[] gate = matvec(tensor(p + "attn_gate.weight"), h[t], Q_DIM);
          for (int i = 0; i < Q_DIM; i++) {
            out[i] *= 1.0 / (1.0 + Math.exp(-gate[i]));
          }
          double[] attention = matvec(tensor(p + "attn_output.weight"), out, DIM);
          attention = rms(attention, tensor(p + "post_attention_norm.weight"), POST_EPS);
          double[] ffnIn = add(attention, x[t]);
          double[] f = rms(ffnIn, tensor(p + "ffn_norm.weight"), EPS);
          double[] g = matvec(tensor(p + "ffn_gate.weight"), f, HIDDEN);
          double[] u = matvec(tensor(p + "ffn_up.weight"), f, HIDDEN);
          for (int i = 0; i < HIDDEN; i++) {
            g[i] = g[i] / (1.0 + Math.exp(-g[i])) * u[i];
          }
          double[] ffn = matvec(tensor(p + "ffn_down.weight"), g, DIM);
          ffn = rms(ffn, tensor(p + "post_ffw_norm.weight"), POST_EPS);
          x[t] = add(ffn, ffnIn);
        }
      }
      float[][] logits = new float[n][VOCAB];
      for (int t = 0; t < n; t++) {
        double[] normed = rms(x[t], tensor("output_norm.weight"), EPS);
        double[] row = matvec(tensor("output.weight"), normed, VOCAB);
        for (int i = 0; i < VOCAB; i++) {
          double scaled = row[i] * LOGIT_SCALE;
          logits[t][i] = (float) (SOFTCAP * Math.tanh(scaled / SOFTCAP));
        }
      }
      return logits;
    }

    private double[] tensor(String name) {
      var tensor = file.getTensor(name);
      MemorySegment segment = tensor.dataSegment();
      boolean half = tensor.type() == GgufTensorType.F16;
      int count = (int) (segment.byteSize() / (half ? 2 : 4));
      double[] values = new double[count];
      for (int index = 0; index < count; index++) {
        values[index] =
            half
                ? Float.float16ToFloat(segment.getAtIndex(ValueLayout.JAVA_SHORT_UNALIGNED, index))
                : segment.getAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, index);
      }
      return values;
    }

    private static double[] matvec(double[] weight, double[] input, int rows) {
      int columns = input.length;
      double[] out = new double[rows];
      for (int r = 0; r < rows; r++) {
        double sum = 0;
        for (int c = 0; c < columns; c++) {
          sum += weight[r * columns + c] * input[c];
        }
        out[r] = sum;
      }
      return out;
    }

    private static double[] rms(double[] input, double[] weight, float epsilon) {
      double sum = 0;
      for (double value : input) {
        sum += value * value;
      }
      double inverse = 1.0 / Math.sqrt(sum / input.length + epsilon);
      double[] out = new double[input.length];
      for (int i = 0; i < input.length; i++) {
        out[i] = input[i] * inverse * (weight == null ? 1.0 : weight[i]);
      }
      return out;
    }

    private static void headNorm(double[] vector, int offset, double[] weight) {
      double[] head = java.util.Arrays.copyOfRange(vector, offset, offset + HEAD_DIM);
      double[] normed = rms(head, weight, EPS);
      System.arraycopy(normed, 0, vector, offset, HEAD_DIM);
    }

    /** LLAMA_ROPE_TYPE_NORM: consecutive pairs (2i, 2i+1), theta = pos * base^(-2i/n_rot). */
    private static void ropeNorm(double[] vector, int offset, int position, float base) {
      for (int i = 0; i < HEAD_DIM / 2; i++) {
        double theta = position * Math.pow(base, -2.0 * i / HEAD_DIM);
        double cos = Math.cos(theta);
        double sin = Math.sin(theta);
        double x0 = vector[offset + 2 * i];
        double x1 = vector[offset + 2 * i + 1];
        vector[offset + 2 * i] = x0 * cos - x1 * sin;
        vector[offset + 2 * i + 1] = x0 * sin + x1 * cos;
      }
    }

    private static double[] add(double[] left, double[] right) {
      double[] out = new double[left.length];
      for (int i = 0; i < left.length; i++) {
        out[i] = left[i] + right[i];
      }
      return out;
    }
  }
}
