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
package com.integrallis.models.backend.purejava.deberta;

import com.integrallis.models.backend.purejava.internal.ComputeThreads;
import com.integrallis.models.backend.purejava.internal.Workers;
import com.integrallis.models.backend.purejava.ops.TensorOps;
import com.integrallis.vectors.core.VectorUtil;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

/** Whole-sequence DeBERTa-v2 encoder with disentangled relative attention. */
final class DebertaV2ForwardPass {

  static final String PARALLELISM_PROPERTY = "models.deberta.threads";

  private record RelativeProjections(float[] queries, float[] keys) {}

  private record Worker(float[] scores) {}

  private final DebertaV2Config config;
  private final DebertaV2Weights weights;
  private final RelativeProjections[] relativeProjections;
  private final float[] tokenEmbedding;
  private final float[] pooled;
  private final Worker[] workers;
  private final DebertaV2Kernels projection;
  private final Map<DebertaV2Weights.Matrix, DebertaV2Kernels.Projection> preparedMatrices =
      new IdentityHashMap<>();

  private float[] hidden = new float[0];
  private float[] queries = new float[0];
  private float[] keys = new float[0];
  private float[] values = new float[0];
  private float[] attention = new float[0];
  private float[] attentionProjected = new float[0];
  private float[] normalized = new float[0];
  private float[] feedForward = new float[0];
  private float[] feedForwardProjected = new float[0];
  private int capacity;
  private int[] relativeIndices = new int[0];
  private int[] byDistanceScratch = new int[0];
  private int relativeIndexLength;

  DebertaV2ForwardPass(DebertaV2Config config, DebertaV2Weights weights) {
    this(config, weights, null);
  }

  DebertaV2ForwardPass(
      DebertaV2Config config, DebertaV2Weights weights, DebertaV2Kernels projection) {
    this.projection = projection;
    this.config = Objects.requireNonNull(config, "config");
    this.weights = Objects.requireNonNull(weights, "weights");
    this.tokenEmbedding = new float[config.hiddenSize()];
    this.pooled = new float[config.poolerHiddenSize()];
    this.workers = new Worker[resolveParallelism()];
    for (int worker = 0; worker < workers.length; worker++) {
      workers[worker] = new Worker(new float[config.maxPositions()]);
    }
    if (projection != null) {
      for (int index = 0; index < config.numLayers(); index++) {
        var layer = weights.layer(index);
        for (var matrix :
            new DebertaV2Weights.Matrix[] {
              layer.query(),
              layer.key(),
              layer.value(),
              layer.attentionOutput(),
              layer.feedForwardUp(),
              layer.feedForwardDown()
            }) {
          preparedMatrices.computeIfAbsent(
              matrix, value -> projection.prepare(value.values(), value.rows(), value.columns()));
        }
      }
    }
    this.relativeProjections = prepareRelativeProjections();
  }

  /** The single logit of a one-label head, computed exactly as before the N-label head existed. */
  synchronized double score(int[] tokens) {
    if (config.labelCount() != 1) {
      throw new IllegalStateException(
          "score() reads a one-logit head; this classifier has " + config.labelCount() + " labels");
    }
    pool(tokens);
    return VectorUtil.dotProduct(pooled, weights.classifierWeight()) + weights.classifierBias()[0];
  }

  /**
   * Every logit of the classifier head, in label order (#355): {@code classifier.weight} row {@code
   * i} against the pooled state, plus {@code classifier.bias[i]}.
   */
  synchronized float[] logits(int[] tokens) {
    pool(tokens);
    int width = pooled.length;
    float[] weight = weights.classifierWeight();
    float[] logits = new float[config.labelCount()];
    for (int label = 0; label < logits.length; label++) {
      float sum = 0f;
      for (int column = 0; column < width; column++) {
        sum += pooled[column] * weight[label * width + column];
      }
      logits[label] = sum + weights.classifierBias()[label];
    }
    return logits;
  }

  private void pool(int[] tokens) {
    Objects.requireNonNull(tokens, "tokens");
    if (tokens.length == 0 || tokens.length > config.maxPositions()) {
      throw new IllegalArgumentException(
          "token count must be between 1 and " + config.maxPositions() + ": " + tokens.length);
    }
    execute(tokens);
    projectSingle(pooled, hidden, 0, weights.pooler());
    addBias(pooled, 1, pooled.length, weights.poolerBias());
    TensorOps.geluErf(pooled, 0, pooled, 0, pooled.length);
  }

  synchronized float[][] encode(int[] tokens, int[] positions) {
    Objects.requireNonNull(tokens, "tokens");
    Objects.requireNonNull(positions, "positions");
    if (tokens.length == 0 || tokens.length > config.maxPositions()) {
      throw new IllegalArgumentException("token count outside encoder context: " + tokens.length);
    }
    for (int position : positions) {
      if (position < 0 || position >= tokens.length) {
        throw new IllegalArgumentException("marker position outside input: " + position);
      }
    }
    execute(tokens);
    float[][] result = new float[positions.length][config.hiddenSize()];
    for (int row = 0; row < positions.length; row++) {
      System.arraycopy(
          hidden, positions[row] * config.hiddenSize(), result[row], 0, config.hiddenSize());
    }
    return result;
  }

  static int relativeBucket(int relativePosition, int bucketSize, int maxPosition) {
    if (bucketSize <= 0 || maxPosition <= bucketSize / 2) {
      throw new IllegalArgumentException("invalid relative-position bucket geometry");
    }
    int sign = Integer.signum(relativePosition);
    int absolute = Math.abs(relativePosition);
    int midpoint = bucketSize / 2;
    if (absolute <= midpoint) {
      return relativePosition;
    }
    double logarithmic =
        Math.ceil(
                Math.log(absolute / (double) midpoint)
                    / Math.log((maxPosition - 1.0) / midpoint)
                    * (midpoint - 1))
            + midpoint;
    return sign * Math.min(bucketSize - 1, (int) logarithmic);
  }

  private void execute(int[] tokens) {
    int sequenceLength = tokens.length;
    int dim = config.hiddenSize();
    ensureCapacity(sequenceLength);
    if (relativeIndexLength != sequenceLength) {
      // Grown on demand rather than reallocated whenever the length changes. The cache above
      // already avoids a per-call allocation, but a reranker sees alternating query-document
      // lengths, and each change previously threw away a sequenceLength^2 array to allocate
      // another. Held to the longest sequence seen instead; the indices below are recomputed
      // regardless, because they depend on the length.
      int required = Math.multiplyExact(sequenceLength, sequenceLength);
      if (relativeIndices.length < required) {
        relativeIndices = new int[required];
      }
      int spread = 2 * sequenceLength - 1;
      if (byDistanceScratch.length < spread) {
        byDistanceScratch = new int[spread];
      }
      int[] byDistance = byDistanceScratch;
      for (int distance = 1 - sequenceLength; distance < sequenceLength; distance++) {
        int bucket =
            relativeBucket(distance, config.positionBuckets(), config.maxRelativePositions());
        byDistance[distance + sequenceLength - 1] =
            Math.max(
                0, Math.min(config.positionBuckets() * 2 - 1, bucket + config.positionBuckets()));
      }
      for (int q = 0; q < sequenceLength; q++) {
        for (int k = 0; k < sequenceLength; k++) {
          relativeIndices[q * sequenceLength + k] = byDistance[q - k + sequenceLength - 1];
        }
      }
      relativeIndexLength = sequenceLength;
    }
    for (int position = 0; position < sequenceLength; position++) {
      weights.wordEmbedding(tokens[position], tokenEmbedding);
      TensorOps.layerNorm(
          hidden,
          position * dim,
          tokenEmbedding,
          0,
          weights.embeddingNormWeight(),
          weights.embeddingNormBias(),
          dim,
          config.layerNormEpsilon());
    }
    for (int layer = 0; layer < config.numLayers(); layer++) {
      executeLayer(layer, sequenceLength);
    }
  }

  private void executeLayer(int layerIndex, int sequenceLength) {
    DebertaV2Weights.Layer layer = weights.layer(layerIndex);
    int dim = config.hiddenSize();
    int elements = sequenceLength * dim;
    project(queries, hidden, sequenceLength, layer.query());
    project(keys, hidden, sequenceLength, layer.key());
    project(values, hidden, sequenceLength, layer.value());
    addBias(queries, sequenceLength, dim, layer.queryBias());
    addBias(keys, sequenceLength, dim, layer.keyBias());
    addBias(values, sequenceLength, dim, layer.valueBias());

    attend(sequenceLength, relativeProjections[layerIndex]);
    project(attentionProjected, attention, sequenceLength, layer.attentionOutput());
    addBias(attentionProjected, sequenceLength, dim, layer.attentionOutputBias());
    for (int index = 0; index < elements; index++) {
      attentionProjected[index] += hidden[index];
    }
    normalizeRows(
        normalized,
        attentionProjected,
        sequenceLength,
        layer.attentionNormWeight(),
        layer.attentionNormBias());

    project(feedForward, normalized, sequenceLength, layer.feedForwardUp());
    addBias(feedForward, sequenceLength, config.intermediateSize(), layer.feedForwardUpBias());
    forEachRow(
        sequenceLength,
        (row, worker) -> {
          int offset = row * config.intermediateSize();
          TensorOps.geluErf(feedForward, offset, feedForward, offset, config.intermediateSize());
        });
    project(feedForwardProjected, feedForward, sequenceLength, layer.feedForwardDown());
    addBias(feedForwardProjected, sequenceLength, dim, layer.feedForwardDownBias());
    for (int index = 0; index < elements; index++) {
      feedForwardProjected[index] += normalized[index];
    }
    normalizeRows(
        hidden,
        feedForwardProjected,
        sequenceLength,
        layer.outputNormWeight(),
        layer.outputNormBias());
  }

  private void attend(int sequenceLength, RelativeProjections relative) {
    int dim = config.hiddenSize();
    if (projection != null) {
      projection.attend(
          attention,
          queries,
          keys,
          values,
          relative.queries(),
          relative.keys(),
          relativeIndices,
          sequenceLength,
          dim,
          config.numHeads(),
          config.positionBuckets() * 2);
      return;
    }
    int headSize = config.headSize();
    float scale = (float) Math.sqrt(headSize * 3.0);
    Arrays.fill(attention, 0, sequenceLength * dim, 0.0f);
    forEachRow(
        sequenceLength,
        (queryPosition, worker) -> {
          float[] scores = worker.scores();
          int queryOffset = queryPosition * dim;
          for (int head = 0; head < config.numHeads(); head++) {
            int headOffset = head * headSize;
            VectorUtil.batchDotProductExact(
                queries,
                queryOffset + headOffset,
                keys,
                headOffset,
                dim,
                sequenceLength,
                headSize,
                scores,
                0);
            for (int keyPosition = 0; keyPosition < sequenceLength; keyPosition++) {
              int relativeOffset =
                  relativeIndices[queryPosition * sequenceLength + keyPosition] * dim;
              float contentToPosition =
                  VectorUtil.dotProduct(
                      queries,
                      queryOffset + headOffset,
                      relative.keys(),
                      relativeOffset + headOffset,
                      headSize);
              float positionToContent =
                  VectorUtil.dotProduct(
                      keys,
                      keyPosition * dim + headOffset,
                      relative.queries(),
                      relativeOffset + headOffset,
                      headSize);
              scores[keyPosition] =
                  (scores[keyPosition] + contentToPosition + positionToContent) / scale;
            }
            TensorOps.softmax(scores, 0, sequenceLength);
            VectorUtil.addWeightedRowsInPlace(
                attention,
                queryOffset + headOffset,
                values,
                headOffset,
                dim,
                scores,
                0,
                sequenceLength,
                headSize);
          }
        });
  }

  private RelativeProjections[] prepareRelativeProjections() {
    int rows = weights.relativeEmbeddings().rows();
    int dim = config.hiddenSize();
    float[] relative = weights.relativeEmbeddings().values().clone();
    for (int row = 0; row < rows; row++) {
      int offset = row * dim;
      TensorOps.layerNorm(
          relative,
          offset,
          relative,
          offset,
          weights.relativeNormWeight(),
          weights.relativeNormBias(),
          dim,
          config.layerNormEpsilon());
    }
    RelativeProjections[] prepared = new RelativeProjections[config.numLayers()];
    for (int layerIndex = 0; layerIndex < prepared.length; layerIndex++) {
      DebertaV2Weights.Layer layer = weights.layer(layerIndex);
      float[] relativeQueries = new float[rows * dim];
      float[] relativeKeys = new float[rows * dim];
      project(relativeQueries, relative, rows, layer.query());
      project(relativeKeys, relative, rows, layer.key());
      addBias(relativeQueries, rows, dim, layer.queryBias());
      addBias(relativeKeys, rows, dim, layer.keyBias());
      prepared[layerIndex] = new RelativeProjections(relativeQueries, relativeKeys);
    }
    return prepared;
  }

  private void normalizeRows(
      float[] output, float[] input, int rows, float[] normWeight, float[] normBias) {
    int dim = config.hiddenSize();
    for (int row = 0; row < rows; row++) {
      int offset = row * dim;
      TensorOps.layerNorm(
          output, offset, input, offset, normWeight, normBias, dim, config.layerNormEpsilon());
    }
  }

  private void project(float[] output, float[] input, int rows, DebertaV2Weights.Matrix matrix) {
    if (projection != null) {
      preparedMatrices.get(matrix).project(output, input, rows);
      return;
    }
    forEachRow(
        rows,
        (row, worker) ->
            projectSingle(output, row * matrix.rows(), input, row * matrix.columns(), matrix));
  }

  private static void projectSingle(
      float[] output, float[] input, int inputOffset, DebertaV2Weights.Matrix matrix) {
    projectSingle(output, 0, input, inputOffset, matrix);
  }

  private static void projectSingle(
      float[] output,
      int outputOffset,
      float[] input,
      int inputOffset,
      DebertaV2Weights.Matrix matrix) {
    VectorUtil.batchDotProductExact(
        input,
        inputOffset,
        matrix.values(),
        0,
        matrix.columns(),
        matrix.rows(),
        matrix.columns(),
        output,
        outputOffset);
  }

  private static void addBias(float[] output, int rows, int columns, float[] bias) {
    for (int row = 0; row < rows; row++) {
      int offset = row * columns;
      for (int column = 0; column < columns; column++) {
        output[offset + column] += bias[column];
      }
    }
  }

  private void ensureCapacity(int sequenceLength) {
    if (capacity >= sequenceLength) {
      return;
    }
    int dim = config.hiddenSize();
    int stateElements = Math.multiplyExact(sequenceLength, dim);
    hidden = new float[stateElements];
    queries = new float[stateElements];
    keys = new float[stateElements];
    values = new float[stateElements];
    attention = new float[stateElements];
    attentionProjected = new float[stateElements];
    normalized = new float[stateElements];
    feedForward = new float[Math.multiplyExact(sequenceLength, config.intermediateSize())];
    feedForwardProjected = new float[stateElements];
    capacity = sequenceLength;
  }

  static int resolveParallelism() {
    return ComputeThreads.fromProperty(PARALLELISM_PROPERTY, defaultParallelism());
  }

  /**
   * Two logical processors fewer than the machine has once it has more than four. #481 moved this
   * pool to the compute-thread rule and measured both on a dedicated CCX33 (8 logical processors):
   * the rule's 4 threads were slower than the 6 here, beyond the error bars, for a pair (24.11 ±
   * 1.35 against 21.26 ± 0.16 ms) and a batch of six (171.12 ± 9.05 against 138.00 ± 1.14 ms), so
   * the frozen decision reverted this pool's default
   * (benchmark-results/2026-12-dedicated-box/raw/q481/summary.md).
   */
  static int defaultParallelism() {
    int processors = ComputeThreads.logicalProcessors();
    return processors > 4 ? processors - 2 : processors;
  }

  private void forEachRow(int rows, RowWork body) {
    int parallelism = Math.min(workers.length, rows);
    if (parallelism == 1) {
      for (int row = 0; row < rows; row++) {
        body.run(row, workers[0]);
      }
      return;
    }
    Thread[] threads = new Thread[parallelism];
    AtomicReference<RuntimeException> failure = new AtomicReference<>();
    for (int worker = 0; worker < parallelism; worker++) {
      int index = worker;
      threads[worker] =
          Thread.ofVirtual()
              .start(
                  () -> {
                    try {
                      for (int row = index; row < rows; row += parallelism) {
                        body.run(row, workers[index]);
                      }
                    } catch (RuntimeException thrown) {
                      failure.compareAndSet(null, thrown);
                    }
                  });
    }
    Workers.join(threads);
    RuntimeException thrown = failure.get();
    if (thrown != null) {
      throw thrown;
    }
  }

  @FunctionalInterface
  private interface RowWork {
    void run(int row, Worker worker);
  }
}
