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
package com.integrallis.models.backend.purejava;

import com.integrallis.models.api.EmbeddingBackend;
import com.integrallis.models.api.InputTooLongException;
import com.integrallis.models.api.Pooling;
import com.integrallis.models.api.Tokenizer;
import java.util.List;
import java.util.Objects;

/**
 * Produces sentence embeddings from a GGUF model using the pure-Java forward pass.
 *
 * <p>An embedding is the generative pass with its head removed: the transformer stack runs
 * unchanged, and the vocabulary projection — the widest matmul in the pass — is skipped in favour
 * of the activation it would have consumed. Embedding a token therefore costs strictly less than
 * generating one on the same weights.
 *
 * <p>Pooling and normalization travel with the instance because they are properties of the
 * embedding model. Getting them wrong does not fail; it quietly degrades retrieval, which is a far
 * worse failure mode than an exception.
 *
 * <p>Some models leave no such choice. An encoder declares its pooling in metadata and may carry a
 * dense projection head, so the vector it was trained to produce is a function of the whole
 * sequence and of weights the caller cannot see. Those models are handed the sequence whole and
 * pool themselves; only normalization stays a caller decision.
 *
 * <p>{@link #embedAll(List)} embeds independent documents together where the model has a
 * multi-document route: an encoder packs them into one pass, and a decoder with batched hidden
 * states prefills one session per document. Either way no document attends to or pools over
 * another, and each row equals what {@link #embed(String)} returns for that text alone. Batches are
 * bounded by {@link Builder#maxBatchDocuments(int)} and {@link Builder#maxBatchTokens(int)},
 * because a batch holds activations or cache for every token in it at once.
 *
 * <p>Not thread-safe: each call drives sequences through shared backend state and resets it between
 * texts. Use one instance per thread, or guard it.
 */
public final class GgufEmbeddingBackend implements EmbeddingBackend {

  /** Default document bound for one {@link #embedAll(List)} batch. */
  public static final int DEFAULT_MAX_BATCH_DOCUMENTS = 16;

  /** Default token bound for one {@link #embedAll(List)} batch, before the context capacity. */
  public static final int DEFAULT_MAX_BATCH_TOKENS = 4096;

  private final PureJavaBackend backend;
  private final Pooling pooling;
  private final boolean normalize;
  private final boolean modelOwnsPooling;
  private final int dimension;
  private final int maxBatchDocuments;
  private final int maxBatchTokens;
  private boolean closed;
  private long multiDocumentBatches;
  private int largestBatchDocuments;
  private int largestBatchTokens;

  private GgufEmbeddingBackend(Builder builder) {
    this.backend = builder.backend;
    this.pooling = builder.pooling;
    this.normalize = builder.normalize;
    this.modelOwnsPooling = backend.supportsSequenceEmbedding();
    int full = backend.metadata().embeddingDim();
    if (builder.matryoshkaDimensions > full) {
      throw new IllegalArgumentException(
          "cannot truncate to "
              + builder.matryoshkaDimensions
              + " dimensions: the model produces "
              + full);
    }
    this.dimension = builder.matryoshkaDimensions > 0 ? builder.matryoshkaDimensions : full;
    this.maxBatchDocuments = builder.maxBatchDocuments;
    // Never more than one full-length document's worth of tokens, which the single-document path
    // can already be asked for; and never more than DEFAULT_MAX_BATCH_TOKENS, because some models
    // declare contexts (EmbeddingGemma 2: 262,144) far beyond what an ingest batch should hold.
    this.maxBatchTokens =
        builder.maxBatchTokens > 0
            ? builder.maxBatchTokens
            : Math.max(1, Math.min(DEFAULT_MAX_BATCH_TOKENS, backend.contextCapacity()));
    if (!modelOwnsPooling && !backend.supportsHiddenState()) {
      throw new IllegalArgumentException(
          "model architecture "
              + backend.metadata().modelFamily()
              + " does not expose hidden states for embedding");
    }
    if (modelOwnsPooling && builder.poolingRequested) {
      // Honouring the request would produce a vector of the right width computed the wrong way,
      // which retrieval absorbs as slightly worse results rather than reporting.
      throw new IllegalArgumentException(
          "model architecture "
              + backend.metadata().modelFamily()
              + " pools internally and cannot be told to use "
              + builder.pooling
              + "; drop the pooling() call and let the model decide");
    }
  }

  /** Starts configuring an embedding backend over an already-loaded model. */
  public static Builder builder(PureJavaBackend backend) {
    return new Builder(backend);
  }

  @Override
  public int dimension() {
    return dimension;
  }

  @Override
  public float[] embed(String text) {
    Objects.requireNonNull(text, "text");
    checkOpen();
    // Every text is an independent sequence; embedTokens resets the backend first, without which
    // the previous one stays in the KV cache and results depend on call order.
    return embedTokens(tokenize(text));
  }

  /**
   * Truncates and normalizes one pooled vector, the same way on every route.
   *
   * <p>Truncate before normalizing: a Matryoshka prefix is only a unit vector once rescaled to its
   * own length, and cosine over an unrescaled prefix is not the similarity the model was trained to
   * produce.
   */
  private float[] finish(float[] pooled) {
    if (dimension != pooled.length) {
      pooled = java.util.Arrays.copyOf(pooled, dimension);
    }
    if (normalize) {
      l2Normalize(pooled);
    }
    return pooled;
  }

  /**
   * Embeds independent documents, in bounded batches where the model has a multi-document route.
   *
   * <p>Documents are taken in input order and grouped greedily: a batch closes before it would
   * exceed {@link Builder#maxBatchDocuments(int)} documents or {@link Builder#maxBatchTokens(int)}
   * tokens. A document longer than the token bound still runs, alone. Each row is caller-owned and
   * equals what {@link #embed(String)} returns for that text.
   */
  @Override
  public float[][] embedAll(List<String> texts) {
    Objects.requireNonNull(texts, "texts");
    checkOpen();
    int count = texts.size();
    float[][] rows = new float[count][];
    if (count == 0) {
      return rows;
    }
    int documentBound = documentBound();
    if (documentBound <= 1) {
      for (int index = 0; index < count; index++) {
        rows[index] =
            embed(Objects.requireNonNull(texts.get(index), "texts must not contain null"));
      }
      return rows;
    }
    // Tokenize everything first so a null or a failing text aborts before any model work.
    int[][] tokens = new int[count][];
    for (int index = 0; index < count; index++) {
      tokens[index] =
          tokenize(Objects.requireNonNull(texts.get(index), "texts must not contain null"));
    }
    int first = 0;
    while (first < count) {
      int end = first + 1;
      long batchTokens = tokens[first].length;
      while (end < count
          && end - first < documentBound
          && batchTokens + tokens[end].length <= maxBatchTokens) {
        batchTokens += tokens[end].length;
        end++;
      }
      embedBatch(tokens, first, end, rows);
      first = end;
    }
    return rows;
  }

  /**
   * How many documents one batch may hold on this model: one where no multi-document route exists.
   */
  private int documentBound() {
    if (modelOwnsPooling) {
      return maxBatchDocuments;
    }
    if (pooling == Pooling.LAST_TOKEN && backend.supportsBatchedHiddenStates()) {
      return Math.min(maxBatchDocuments, backend.maxBatchSize());
    }
    // Mean and CLS pooling read per-position states one token at a time; there is no batched
    // route for them, so each document runs alone.
    return 1;
  }

  private void embedBatch(int[][] tokens, int first, int end, float[][] rows) {
    int size = end - first;
    if (size == 1) {
      rows[first] = embedTokens(tokens[first]);
      return;
    }
    int[][] batch = java.util.Arrays.copyOfRange(tokens, first, end);
    int batchTokens = 0;
    for (int[] document : batch) {
      batchTokens += document.length;
    }
    multiDocumentBatches++;
    largestBatchDocuments = Math.max(largestBatchDocuments, size);
    largestBatchTokens = Math.max(largestBatchTokens, batchTokens);
    float[][] pooled =
        modelOwnsPooling ? backend.embedSequences(batch) : batchedLastTokenStates(batch);
    for (int index = 0; index < size; index++) {
      rows[first + index] = finish(pooled[index]);
    }
  }

  /** The single-document route over already tokenized text; {@link #embed(String)} in all else. */
  private float[] embedTokens(int[] tokens) {
    backend.reset();
    float[] pooled;
    if (modelOwnsPooling) {
      pooled = backend.embedSequence(tokens);
    } else {
      pooled =
          switch (pooling) {
            case MEAN -> meanPooled(tokens);
            case CLS -> clsPooled(tokens);
            case LAST_TOKEN -> lastTokenPooled(tokens);
          };
    }
    return finish(pooled);
  }

  /**
   * Final hidden states for LAST_TOKEN pooling, one independent backend session per document.
   *
   * <p>Each document's own session holds its own KV cache, so attention isolation is structural;
   * {@link PureJavaBackend#prefillBatchHiddenStates} advances their rows together. The returned
   * rows are freshly allocated.
   */
  private float[][] batchedLastTokenStates(int[][] tokenBatches) {
    int count = tokenBatches.length;
    com.integrallis.models.api.InferenceSession[] sessions =
        new com.integrallis.models.api.InferenceSession[count];
    boolean failed = false;
    try {
      for (int i = 0; i < count; i++) {
        sessions[i] = backend.openSession();
      }
      return backend.prefillBatchHiddenStates(sessions, tokenBatches, new int[count]);
    } catch (RuntimeException e) {
      failed = true;
      throw e;
    } finally {
      for (com.integrallis.models.api.InferenceSession session : sessions) {
        if (session != null) {
          try {
            session.close();
          } catch (RuntimeException e) {
            if (!failed) throw e;
            // If already failing, suppress secondary close errors.
          }
        }
      }
    }
  }

  /** Multi-document batches run so far; a test's evidence that the batched route was taken. */
  long multiDocumentBatches() {
    return multiDocumentBatches;
  }

  /** Most documents any one batch has carried. */
  int largestBatchDocuments() {
    return largestBatchDocuments;
  }

  /** Most tokens any one multi-document batch has carried. */
  int largestBatchTokens() {
    return largestBatchTokens;
  }

  /** The document bound in force, after the model's own session capacity. */
  int effectiveMaxBatchDocuments() {
    return documentBound();
  }

  /** The token bound in force. */
  int maxBatchTokens() {
    return maxBatchTokens;
  }

  @Override
  public void close() {
    if (!closed) {
      closed = true;
      backend.close();
    }
  }

  /**
   * Encodes text, substituting the beginning-of-sequence token when it yields nothing, or the
   * end-of-sequence token for a vocabulary that defines no beginning-of-sequence token.
   *
   * <p>A blank row in a corpus should embed to something stable rather than abort an ingest run.
   */
  private int[] tokenize(String text) {
    Tokenizer tokenizer = backend.tokenizer();
    int[] tokens = tokenizer.encode(text);
    if (tokens.length > 0) {
      // An encoder checks its own window, and CLS pooling evaluates only the first token.
      if (!modelOwnsPooling
          && pooling != Pooling.CLS
          && tokens.length > backend.contextCapacity()) {
        throw new InputTooLongException(tokens.length, backend.contextCapacity());
      }
      return tokens;
    }
    int bos = tokenizer.bosToken();
    return new int[] {bos >= 0 ? bos : tokenizer.eosToken()};
  }

  /** Takes the final position's state: the only one that has attended to the whole input. */
  private float[] lastTokenPooled(int[] tokens) {
    return backend.prefillHiddenState(tokens, 0).clone();
  }

  /**
   * The first position's state, which is all CLS pooling reads.
   *
   * <p>One token is evaluated, not the sequence. In a causal decoder position zero attends to
   * nothing but itself, so running the remaining tokens would change the answer only by advancing
   * the KV cache underneath it — which is exactly the bug an earlier draft of this method had, by
   * prefilling the whole sequence and then re-reading position zero on top of a cache that already
   * held it. {@link #meanPooled} reads each position the same way.
   */
  private float[] clsPooled(int[] tokens) {
    return backend.hiddenState(tokens[0], 0).clone();
  }

  /** Averages every position's state, which costs one hidden state per token. */
  private float[] meanPooled(int[] tokens) {
    double[] sum = new double[dimension];
    for (int index = 0; index < tokens.length; index++) {
      float[] hidden = backend.hiddenState(tokens[index], index);
      for (int component = 0; component < dimension; component++) {
        sum[component] += hidden[component];
      }
    }
    float[] pooled = new float[dimension];
    for (int component = 0; component < dimension; component++) {
      pooled[component] = (float) (sum[component] / tokens.length);
    }
    return pooled;
  }

  /** Scales to unit length so downstream cosine similarity reduces to a dot product. */
  private static void l2Normalize(float[] vector) {
    double sumOfSquares = 0;
    for (float value : vector) {
      sumOfSquares += (double) value * value;
    }
    double magnitude = Math.sqrt(sumOfSquares);
    if (magnitude == 0.0) {
      // A zero vector has no direction; scaling would divide by zero.
      return;
    }
    for (int index = 0; index < vector.length; index++) {
      vector[index] = (float) (vector[index] / magnitude);
    }
  }

  private void checkOpen() {
    if (closed) {
      throw new IllegalStateException("embedding backend is closed");
    }
  }

  /** Configures pooling and normalization, which must match how the model was trained. */
  public static final class Builder {

    private final PureJavaBackend backend;
    private Pooling pooling = Pooling.LAST_TOKEN;
    private boolean poolingRequested;
    private boolean normalize = true;
    private int matryoshkaDimensions;
    private int maxBatchDocuments = DEFAULT_MAX_BATCH_DOCUMENTS;
    private int maxBatchTokens;

    /**
     * Keeps only the first {@code dimensions} components, rescaling to unit length afterwards.
     *
     * <p>Valid <em>only</em> for models trained with Matryoshka Representation Learning, which
     * arranges the vector so that each prefix is itself a usable embedding. Truncating any other
     * model discards trained dimensions and degrades retrieval without failing.
     *
     * <p>No GGUF metadata records whether a model was trained this way, so nothing here can check
     * it. Hence the name: a caller who does not already know what Matryoshka means will not reach
     * for this method by accident, which a plain {@code dimensions()} would invite.
     *
     * <p>EmbeddingGemma publishes 768, 512, 256 and 128. Sizes between those are not wrong so much
     * as unmeasured — the published quality figures only cover the listed widths.
     *
     * @param dimensions the prefix length to keep, at most the model's full width
     */
    public Builder matryoshkaDimensions(int dimensions) {
      if (dimensions <= 0) {
        throw new IllegalArgumentException("dimensions must be > 0: " + dimensions);
      }
      this.matryoshkaDimensions = dimensions;
      return this;
    }

    private Builder(PureJavaBackend backend) {
      this.backend = Objects.requireNonNull(backend, "backend");
    }

    /**
     * Defaults to {@link Pooling#LAST_TOKEN}, correct for causal decoder-only embedders.
     *
     * <p>Rejected by models that pool internally. Tracked separately from the value so that the
     * default never counts as a request — a model that owns its pooling should not have to reject a
     * choice the caller never made.
     */
    public Builder pooling(Pooling pooling) {
      this.pooling = Objects.requireNonNull(pooling, "pooling");
      this.poolingRequested = true;
      return this;
    }

    /** Defaults to true; unit vectors are what retrieval and semantic caching expect. */
    public Builder normalize(boolean normalize) {
      this.normalize = normalize;
      return this;
    }

    /**
     * The most documents {@link GgufEmbeddingBackend#embedAll(List)} runs in one batch; defaults to
     * {@value GgufEmbeddingBackend#DEFAULT_MAX_BATCH_DOCUMENTS}. A decoder is further limited to
     * the sessions its execution plan can batch. One disables multi-document batching.
     */
    public Builder maxBatchDocuments(int documents) {
      if (documents < 1) {
        throw new IllegalArgumentException("documents must be >= 1: " + documents);
      }
      this.maxBatchDocuments = documents;
      return this;
    }

    /**
     * The most tokens one multi-document batch carries; defaults to the smaller of {@value
     * GgufEmbeddingBackend#DEFAULT_MAX_BATCH_TOKENS} and the model's context capacity. A batch
     * therefore never holds more tokens than one full-length document, which the single-document
     * path can already be asked to hold. A document longer than this still runs, alone.
     */
    public Builder maxBatchTokens(int tokens) {
      if (tokens < 1) {
        throw new IllegalArgumentException("tokens must be >= 1: " + tokens);
      }
      this.maxBatchTokens = tokens;
      return this;
    }

    public GgufEmbeddingBackend build() {
      return new GgufEmbeddingBackend(this);
    }
  }
}
