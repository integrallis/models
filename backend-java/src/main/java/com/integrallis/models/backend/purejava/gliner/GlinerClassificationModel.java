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

import com.integrallis.models.api.EntityExtractionModel;
import com.integrallis.models.api.SchemaClassificationModel;
import com.integrallis.models.backend.purejava.deberta.DebertaV2Config;
import com.integrallis.models.backend.purejava.deberta.DebertaV2Encoder;
import com.integrallis.models.backend.purejava.deberta.DebertaV2Kernels;
import com.integrallis.models.backend.purejava.safetensors.SafetensorsBundle;
import com.integrallis.models.backend.purejava.tensor.SafetensorsTensorSource;
import com.integrallis.models.backend.purejava.tensor.TensorSource;
import com.integrallis.models.backend.purejava.tensor.TensorStorage;
import com.integrallis.vectors.core.VectorUtil;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.function.Function;

/**
 * GLiNER2 span-checkpoint classification and entity-extraction heads over the shared DeBERTa
 * encoder. Both tasks run the same encoder pass; entity extraction is available when the
 * checkpoint's count embedding is {@code count_lstm_v2}, the one this runtime implements.
 */
public final class GlinerClassificationModel
    implements SchemaClassificationModel, EntityExtractionModel {
  private static final String SUPPORTED_COUNTING_LAYER = "count_lstm_v2";
  private DebertaV2Encoder encoder;
  private final GlinerSchemaCompiler compiler;
  private final String countingLayer;
  private final GlinerSpanHead spanHead;
  private final int hiddenSize;
  private final float[] up;
  private final float[] bias;
  private final float[] down;
  private final float outputBias;

  private GlinerClassificationModel(
      DebertaV2Encoder encoder,
      GlinerSchemaCompiler compiler,
      String countingLayer,
      GlinerSpanHead spanHead,
      int hiddenSize,
      float[] up,
      float[] bias,
      float[] down,
      float outputBias) {
    this.encoder = encoder;
    this.compiler = compiler;
    this.countingLayer = countingLayer;
    this.spanHead = spanHead;
    this.hiddenSize = hiddenSize;
    this.up = up;
    this.bias = bias;
    this.down = down;
    this.outputBias = outputBias;
  }

  /**
   * Loads F32 weights using caller-owned tokenizer and kernels whose lifetimes enclose this model.
   */
  public static GlinerClassificationModel load(
      Path snapshot, Function<String, int[]> tokenizer, DebertaV2Kernels kernels)
      throws IOException {
    Objects.requireNonNull(kernels, "kernels");
    GlinerConfig gliner = GlinerConfig.parse(snapshot.resolve("config.json"));
    DebertaV2Config config =
        DebertaV2Config.parseEncoder(snapshot.resolve("encoder_config/config.json"));
    try (Arena arena = Arena.ofConfined()) {
      TensorSource source = new SafetensorsTensorSource(SafetensorsBundle.open(snapshot, arena));
      int dim = config.hiddenSize();
      return new GlinerClassificationModel(
          DebertaV2Encoder.loadWithKernels(source, config, "encoder.", kernels),
          new GlinerSchemaCompiler(tokenizer, config.maxPositions()),
          gliner.countingLayer(),
          SUPPORTED_COUNTING_LAYER.equals(gliner.countingLayer())
              ? GlinerSpanHead.load(source, dim, gliner.maxWidth())
              : null,
          dim,
          f32(source, "classifier.0.weight", dim * 2, dim),
          f32(source, "classifier.0.bias", dim * 2),
          f32(source, "classifier.2.weight", 1, dim * 2),
          f32(source, "classifier.2.bias", 1)[0]);
    }
  }

  /** Exposes exactly the production preprocessing for parity evidence. */
  public synchronized GlinerSchemaCompiler.Encoded compile(
      SchemaClassificationModel.Request request) {
    requireOpen();
    return compiler.compile(request);
  }

  /** Raw head logits in task/label order, using the production inference path. */
  public synchronized float[] logits(SchemaClassificationModel.Request request) {
    return logits(compile(request));
  }

  private float[] logits(GlinerSchemaCompiler.Encoded input) {
    requireOpen();
    float[][] states = encoder.encode(input.tokenIds(), input.markerPositions());
    float[] logits = new float[states.length];
    float[] intermediate = new float[bias.length];
    for (int label = 0; label < states.length; label++) {
      VectorUtil.batchDotProductExact(
          states[label], 0, up, 0, hiddenSize, bias.length, hiddenSize, intermediate, 0);
      for (int index = 0; index < intermediate.length; index++) {
        intermediate[index] = Math.max(0.0f, intermediate[index] + bias[index]);
      }
      logits[label] = VectorUtil.dotProduct(intermediate, down) + outputBias;
      if (!Float.isFinite(logits[label])) {
        throw new IllegalStateException("non-finite GLiNER logit");
      }
    }
    return logits;
  }

  @Override
  public synchronized List<Result> classify(SchemaClassificationModel.Request request) {
    return decode(request, logits(request));
  }

  /** Publisher's softmax/sigmoid decoding, including multi-label top-label fallback. */
  public static List<Result> decode(SchemaClassificationModel.Request request, float[] logits) {
    int expected = request.tasks().stream().mapToInt(t -> t.labels().size()).sum();
    if (logits.length != expected) {
      throw new IllegalArgumentException("logit count differs from label count");
    }
    List<Result> results = new ArrayList<>();
    int offset = 0;
    for (Task task : request.tasks()) {
      int count = task.labels().size();
      int best = 0;
      for (int i = 0; i < count; i++) {
        if (!Float.isFinite(logits[offset + i])) {
          throw new IllegalArgumentException("non-finite logit");
        }
        if (logits[offset + i] > logits[offset + best]) {
          best = i;
        }
      }
      double[] scores = new double[count];
      double sum = 0;
      for (int i = 0; i < count; i++) {
        scores[i] =
            task.multiLabel()
                ? 1.0 / (1.0 + Math.exp(-logits[offset + i]))
                : Math.exp(logits[offset + i] - logits[offset + best]);
        sum += scores[i];
      }
      boolean any = false;
      for (int i = 0; i < count; i++) {
        if (!task.multiLabel()) {
          scores[i] /= sum;
        }
        any |= scores[i] >= task.threshold();
      }
      boolean fallback = task.multiLabel() && !any;
      List<LabelScore> labels = new ArrayList<>();
      for (int i = 0; i < count; i++) {
        boolean selected =
            task.multiLabel()
                ? scores[i] >= task.threshold() || (fallback && i == best)
                : i == best;
        labels.add(new LabelScore(task.labels().get(i).name(), scores[i], selected));
      }
      results.add(new Result(task.name(), labels, fallback));
      offset += count;
    }
    return List.copyOf(results);
  }

  /** Exposes exactly the production entity preprocessing for parity evidence. */
  public synchronized GlinerSchemaCompiler.EncodedEntities compileEntities(
      EntityExtractionModel.Request request) {
    requireOpen();
    return compiler.compileEntities(request);
  }

  /**
   * One encoder pass over the entity schema and text, then the publisher's span route: the count
   * predictor gates extraction (zero predicts no entities), count instance 0 gives one query per
   * type, and every span of up to {@code max_width} words is scored and decoded.
   */
  @Override
  public synchronized List<Entity> extract(EntityExtractionModel.Request request) {
    requireOpen();
    if (spanHead == null) {
      throw new UnsupportedOperationException(
          "GLiNER entity extraction is implemented for counting_layer "
              + SUPPORTED_COUNTING_LAYER
              + "; this checkpoint uses "
              + countingLayer);
    }
    GlinerSchemaCompiler.EncodedEntities input = compiler.compileEntities(request);
    int[] labels = input.labelPositions();
    int[] words = input.wordPositions();
    int[] positions = new int[1 + labels.length + words.length];
    positions[0] = input.promptPosition();
    System.arraycopy(labels, 0, positions, 1, labels.length);
    System.arraycopy(words, 0, positions, 1 + labels.length, words.length);
    float[][] states = encoder.encode(input.tokenIds(), positions);
    if (spanHead.predictedCount(states[0]) <= 0) {
      return List.of();
    }
    float[][] queries = spanHead.queries(Arrays.copyOfRange(states, 1, 1 + labels.length));
    float[][][] logits =
        spanHead.logits(queries, Arrays.copyOfRange(states, 1 + labels.length, states.length));
    for (float[][] byStart : logits) {
      for (float[] byWidth : byStart) {
        for (int width = 0; width < byWidth.length; width++) {
          byWidth[width] = GlinerSpanHead.sigmoid(byWidth[width]);
        }
      }
    }
    return GlinerEntityDecoder.decode(request, logits, input.wordStarts(), input.wordEnds());
  }

  private void requireOpen() {
    if (encoder == null) {
      throw new IllegalStateException("GLiNER model is closed");
    }
  }

  @Override
  public synchronized void close() {
    encoder = null;
  }

  static float[] f32(TensorSource source, String name, long... shape) {
    var tensor = source.tensor(name);
    if (!Arrays.equals(tensor.shape(), shape)
        || !tensor.storage().equals(new TensorStorage("safetensors", "F32", 1, Float.BYTES))) {
      throw new IllegalArgumentException("unexpected GLiNER tensor shape/storage: " + name);
    }
    return tensor
        .data()
        .toArray(ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN));
  }
}
