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
package com.integrallis.models.backend.purejava.gliner;

import com.integrallis.models.backend.purejava.tensor.TensorSource;
import com.integrallis.vectors.core.VectorUtil;
import java.util.Arrays;

/**
 * The span-architecture entity heads of a GLiNER2 checkpoint, in float32: the count predictor, the
 * {@code count_lstm_v2} count embedding that turns each {@code [E]} marker into a span query, and
 * the {@code markerV0} span representation scored against those queries.
 *
 * <p>Translated from gliner2 2.2.0 (Apache License 2.0, Copyright the GLiNER2 authors, Fastino AI,
 * https://github.com/fastino-ai/GLiNER2): {@code create_mlp}, {@code CompileSafeGRU}, {@code
 * CountLSTMv2}, {@code DownscaledTransformer}, {@code SpanMarkerV0.score_queries} in {@code
 * gliner2/layers.py}, and the head wiring of {@code SpanExtractorModel} ({@code
 * gliner2/models/span/model.py}) as {@code _compute_direct_span_logits_batched} in {@code
 * gliner2/inference/runtime.py} drives it. {@code SpanMarkerV0} itself is the publisher's copy of
 * the GLiNER package's layer (Apache License 2.0).
 *
 * <p>Entity decoding reads only count instance 0, and instance 0 of {@code CountLSTMv2} does not
 * depend on the predicted count: the GRU's first step sees position embedding 0 and the marker
 * embedding, and the downscaled transformer attends across entity types within one count instance.
 * So {@link #queries} runs that single instance; the predicted count only gates extraction, which
 * the publisher skips when it is zero.
 */
public final class GlinerSpanHead {
  /** Attention heads of the publisher's {@code CountLSTMv2} transformer ({@code layers.py:196}). */
  private static final int COUNT_HEADS = 4;

  private static final int COUNT_LAYERS = 2;
  private static final float LAYER_NORM_EPSILON = 1e-5f;

  private final int hidden;
  private final int inner;
  private final int maxWidth;
  // span_rep.span_rep_layer
  private final Linear projectStart0;
  private final Linear projectStart3;
  private final Linear projectEnd0;
  private final Linear projectEnd3;
  private final float[] outProject0Weight;
  private final float[] outProject0Bias;
  private final float[] outProject3WeightTransposed;
  private final float[] outProject3Bias;
  // count_pred
  private final Linear countPred0;
  private final Linear countPred2;
  // count_embed
  private final float[] firstPosition;
  private final Linear gruInput;
  private final Linear gruHidden;
  private final Linear inProjector;
  private final TransformerLayer[] layers;
  private final Linear outProjector0;
  private final Linear outProjector2;
  private final Linear outProjector4;

  private GlinerSpanHead(TensorSource source, int hidden, int maxWidth) {
    if (hidden < 1 || maxWidth < 1) {
      throw new IllegalArgumentException("hidden size and max width must be positive");
    }
    this.hidden = hidden;
    this.inner = hidden * 4;
    this.maxWidth = maxWidth;
    String span = "span_rep.span_rep_layer.";
    projectStart0 = Linear.load(source, span + "project_start.0", inner, hidden);
    projectStart3 = Linear.load(source, span + "project_start.3", hidden, inner);
    projectEnd0 = Linear.load(source, span + "project_end.0", inner, hidden);
    projectEnd3 = Linear.load(source, span + "project_end.3", hidden, inner);
    outProject0Weight =
        GlinerClassificationModel.f32(source, span + "out_project.0.weight", inner, 2L * hidden);
    outProject0Bias = GlinerClassificationModel.f32(source, span + "out_project.0.bias", inner);
    outProject3WeightTransposed =
        transpose(
            GlinerClassificationModel.f32(source, span + "out_project.3.weight", hidden, inner),
            hidden,
            inner);
    outProject3Bias = GlinerClassificationModel.f32(source, span + "out_project.3.bias", hidden);
    countPred0 = Linear.load(source, "count_pred.0", hidden * 2, hidden);
    int counts = (int) source.tensor("count_pred.2.weight").shape()[0];
    countPred2 = Linear.load(source, "count_pred.2", counts, hidden * 2);
    float[] positions =
        GlinerClassificationModel.f32(
            source,
            "count_embed.pos_embedding.weight",
            source.tensor("count_embed.pos_embedding.weight").shape()[0],
            hidden);
    firstPosition = Arrays.copyOf(positions, hidden);
    gruInput =
        new Linear(
            GlinerClassificationModel.f32(
                source, "count_embed.gru.weight_ih_l0", 3L * hidden, hidden),
            GlinerClassificationModel.f32(source, "count_embed.gru.bias_ih_l0", 3L * hidden),
            3 * hidden,
            hidden);
    gruHidden =
        new Linear(
            GlinerClassificationModel.f32(
                source, "count_embed.gru.weight_hh_l0", 3L * hidden, hidden),
            GlinerClassificationModel.f32(source, "count_embed.gru.bias_hh_l0", 3L * hidden),
            3 * hidden,
            hidden);
    String transformer = "count_embed.transformer.";
    int width = (int) source.tensor(transformer + "in_projector.weight").shape()[0];
    if (width % COUNT_HEADS != 0) {
      throw new IllegalArgumentException("count transformer width is not divisible by its heads");
    }
    inProjector = Linear.load(source, transformer + "in_projector", width, hidden);
    layers = new TransformerLayer[COUNT_LAYERS];
    for (int layer = 0; layer < COUNT_LAYERS; layer++) {
      layers[layer] =
          TransformerLayer.load(source, transformer + "transformer.layers." + layer + ".", width);
    }
    outProjector0 = Linear.load(source, transformer + "out_projector.0", hidden, width + hidden);
    outProjector2 = Linear.load(source, transformer + "out_projector.2", hidden, hidden);
    outProjector4 = Linear.load(source, transformer + "out_projector.4", hidden, hidden);
  }

  /** Loads and copies the heads; the source may be closed afterwards. */
  public static GlinerSpanHead load(TensorSource source, int hidden, int maxWidth) {
    return new GlinerSpanHead(source, hidden, maxWidth);
  }

  /** The widest span, in words, the head scores. */
  public int maxWidth() {
    return maxWidth;
  }

  /** {@code count_pred(prompt).argmax()}: the first index of the largest count logit. */
  public int predictedCount(float[] prompt) {
    requireWidth(prompt);
    float[] logits = countPred2.apply(relu(countPred0.apply(prompt)));
    int best = 0;
    for (int index = 0; index < logits.length; index++) {
      if (!Float.isFinite(logits[index])) {
        throw new IllegalStateException("non-finite GLiNER count logit");
      }
      if (logits[index] > logits[best]) {
        best = index;
      }
    }
    return best;
  }

  /** Count instance 0 of {@code CountLSTMv2}: one span query per entity-type marker. */
  public float[][] queries(float[][] labels) {
    int count = labels.length;
    float[] gi = gruInput.apply(firstPosition);
    float[][] fields = new float[count][];
    for (int label = 0; label < count; label++) {
      float[] h = labels[label];
      requireWidth(h);
      float[] gh = gruHidden.apply(h);
      float[] field = new float[hidden];
      for (int i = 0; i < hidden; i++) {
        float r = sigmoid(gi[i] + gh[i]);
        float z = sigmoid(gi[hidden + i] + gh[hidden + i]);
        float n = (float) Math.tanh(gi[2 * hidden + i] + r * gh[2 * hidden + i]);
        float next = (1 - z) * n + z * h[i];
        field[i] = next + h[i]; // GRU output plus the broadcast marker embedding
      }
      fields[label] = field;
    }
    float[][] states = new float[count][];
    for (int label = 0; label < count; label++) {
      states[label] = inProjector.apply(fields[label]);
    }
    for (TransformerLayer layer : layers) {
      states = layer.apply(states);
    }
    float[][] queries = new float[count][];
    for (int label = 0; label < count; label++) {
      float[] joined = new float[states[label].length + hidden];
      System.arraycopy(states[label], 0, joined, 0, states[label].length);
      System.arraycopy(fields[label], 0, joined, states[label].length, hidden);
      queries[label] =
          outProjector4.apply(relu(outProjector2.apply(relu(outProjector0.apply(joined)))));
    }
    return queries;
  }

  /**
   * {@code SpanMarkerV0.score_queries}: raw logits {@code [query][startWord][width]}, with spans
   * that run past the last word set to negative infinity.
   */
  public float[][][] logits(float[][] queries, float[][] words) {
    int length = words.length;
    float[][] startHidden = new float[length][inner];
    float[][] endHidden = new float[length][inner];
    for (int word = 0; word < length; word++) {
      requireWidth(words[word]);
      float[] start = relu(projectStart3.apply(relu(projectStart0.apply(words[word]))));
      float[] end = relu(projectEnd3.apply(relu(projectEnd0.apply(words[word]))));
      VectorUtil.batchDotProductExact(
          start, 0, outProject0Weight, 0, 2 * hidden, inner, hidden, startHidden[word], 0);
      VectorUtil.batchDotProductExact(
          end, 0, outProject0Weight, hidden, 2 * hidden, inner, hidden, endHidden[word], 0);
    }
    float[][][] logits = new float[queries.length][length][maxWidth];
    float[][] folded = new float[queries.length][inner];
    float[] queryBias = new float[queries.length];
    for (int query = 0; query < queries.length; query++) {
      requireWidth(queries[query]);
      VectorUtil.batchDotProduct(
          queries[query], outProject3WeightTransposed, inner, hidden, folded[query]);
      queryBias[query] = VectorUtil.dotProduct(queries[query], outProject3Bias);
    }
    float[] span = new float[inner];
    for (int start = 0; start < length; start++) {
      for (int width = 0; width < maxWidth; width++) {
        int end = start + width;
        if (end >= length) {
          for (int query = 0; query < queries.length; query++) {
            logits[query][start][width] = Float.NEGATIVE_INFINITY;
          }
          continue;
        }
        for (int k = 0; k < inner; k++) {
          span[k] = Math.max(0f, startHidden[start][k] + endHidden[end][k] + outProject0Bias[k]);
        }
        for (int query = 0; query < queries.length; query++) {
          float logit = VectorUtil.dotProduct(span, folded[query]) + queryBias[query];
          if (!Float.isFinite(logit)) {
            throw new IllegalStateException("non-finite GLiNER span logit");
          }
          logits[query][start][width] = logit;
        }
      }
    }
    return logits;
  }

  private void requireWidth(float[] vector) {
    if (vector.length != hidden) {
      throw new IllegalArgumentException("GLiNER span head expects width " + hidden);
    }
  }

  static float sigmoid(float x) {
    return (float) (1.0 / (1.0 + Math.exp(-x)));
  }

  private static float[] relu(float[] values) {
    for (int i = 0; i < values.length; i++) {
      values[i] = Math.max(0f, values[i]);
    }
    return values;
  }

  private static float[] transpose(float[] matrix, int rows, int columns) {
    float[] transposed = new float[matrix.length];
    for (int row = 0; row < rows; row++) {
      for (int column = 0; column < columns; column++) {
        transposed[column * rows + row] = matrix[row * columns + column];
      }
    }
    return transposed;
  }

  /** {@code nn.Linear}: {@code y = W x + b} with a row-major {@code [out, in]} weight. */
  private record Linear(float[] weight, float[] bias, int out, int in) {
    static Linear load(TensorSource source, String prefix, int out, int in) {
      return new Linear(
          GlinerClassificationModel.f32(source, prefix + ".weight", out, in),
          GlinerClassificationModel.f32(source, prefix + ".bias", out),
          out,
          in);
    }

    float[] apply(float[] x) {
      float[] y = new float[out];
      VectorUtil.batchDotProduct(x, weight, out, in, y);
      for (int i = 0; i < out; i++) {
        y[i] += bias[i];
      }
      return y;
    }
  }

  /**
   * {@code nn.TransformerEncoderLayer} as the publisher builds it: post-norm, ReLU, batch-first,
   * feed-forward twice the width, layer-norm epsilon 1e-5, attending across entity types.
   */
  private record TransformerLayer(
      Linear inProjection,
      Linear outProjection,
      Linear linear1,
      Linear linear2,
      float[] norm1Weight,
      float[] norm1Bias,
      float[] norm2Weight,
      float[] norm2Bias,
      int width) {
    static TransformerLayer load(TensorSource source, String prefix, int width) {
      return new TransformerLayer(
          new Linear(
              GlinerClassificationModel.f32(
                  source, prefix + "self_attn.in_proj_weight", 3L * width, width),
              GlinerClassificationModel.f32(source, prefix + "self_attn.in_proj_bias", 3L * width),
              3 * width,
              width),
          Linear.load(source, prefix + "self_attn.out_proj", width, width),
          Linear.load(source, prefix + "linear1", width * 2, width),
          Linear.load(source, prefix + "linear2", width, width * 2),
          GlinerClassificationModel.f32(source, prefix + "norm1.weight", width),
          GlinerClassificationModel.f32(source, prefix + "norm1.bias", width),
          GlinerClassificationModel.f32(source, prefix + "norm2.weight", width),
          GlinerClassificationModel.f32(source, prefix + "norm2.bias", width),
          width);
    }

    float[][] apply(float[][] states) {
      int count = states.length;
      int headWidth = width / COUNT_HEADS;
      float[][] qkv = new float[count][];
      for (int position = 0; position < count; position++) {
        qkv[position] = inProjection.apply(states[position]);
      }
      double scale = 1.0 / Math.sqrt(headWidth);
      float[][] attended = new float[count][width];
      float[] weights = new float[count];
      for (int head = 0; head < COUNT_HEADS; head++) {
        int q = head * headWidth;
        int k = width + q;
        int v = 2 * width + q;
        for (int query = 0; query < count; query++) {
          float max = Float.NEGATIVE_INFINITY;
          for (int key = 0; key < count; key++) {
            weights[key] =
                (float) (VectorUtil.dotProduct(qkv[query], q, qkv[key], k, headWidth) * scale);
            max = Math.max(max, weights[key]);
          }
          double sum = 0;
          for (int key = 0; key < count; key++) {
            weights[key] = (float) Math.exp(weights[key] - max);
            sum += weights[key];
          }
          for (int key = 0; key < count; key++) {
            float weight = (float) (weights[key] / sum);
            for (int i = 0; i < headWidth; i++) {
              attended[query][q + i] += weight * qkv[key][v + i];
            }
          }
        }
      }
      float[][] result = new float[count][];
      for (int position = 0; position < count; position++) {
        float[] attention = outProjection.apply(attended[position]);
        float[] residual = new float[width];
        for (int i = 0; i < width; i++) {
          residual[i] = states[position][i] + attention[i];
        }
        float[] normed = layerNorm(residual, norm1Weight, norm1Bias);
        float[] feedForward = linear2.apply(relu(linear1.apply(normed)));
        for (int i = 0; i < width; i++) {
          residual[i] = normed[i] + feedForward[i];
        }
        result[position] = layerNorm(residual, norm2Weight, norm2Bias);
      }
      return result;
    }

    private static float[] layerNorm(float[] x, float[] weight, float[] bias) {
      double mean = 0;
      for (float value : x) {
        mean += value;
      }
      mean /= x.length;
      double variance = 0;
      for (float value : x) {
        variance += (value - mean) * (value - mean);
      }
      variance /= x.length;
      double inverse = 1.0 / Math.sqrt(variance + LAYER_NORM_EPSILON);
      float[] y = new float[x.length];
      for (int i = 0; i < x.length; i++) {
        y[i] = (float) ((x[i] - mean) * inverse) * weight[i] + bias[i];
      }
      return y;
    }
  }
}
