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

import com.integrallis.models.api.InferenceSession;
import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.RerankingModel;
import com.integrallis.models.api.Tokenizer;
import com.integrallis.models.backend.purejava.gguf.GgufFile;
import com.integrallis.models.backend.purejava.gguf.GgufMetadata;
import com.integrallis.models.backend.purejava.gguf.GgufParser;
import com.integrallis.models.backend.purejava.gguf.GgufTensorData;
import com.integrallis.models.backend.purejava.gguf.GgufTensorValues;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * A decoder-only reranker that scores a pair by the model's own yes/no answer (#355).
 *
 * <p>The contract is llama.cpp's {@code LLAMA_POOLING_TYPE_RANK} for qwen3, read at {@code
 * src/llama-graph.cpp} {@code build_pooling}. The GGUF declares {@code pooling_type = 4}, the
 * labels {@code ["yes", "no"]}, a {@code cls.output.weight} of shape {@code [width, 2]} whose rows
 * are the LM-head rows of those two tokens, and a {@code tokenizer.chat_template.rerank} prompt
 * holding {@code {query}} and {@code {document}}. The score is {@code softmax([yes, no])[0]}, the
 * probability of {@code yes}, over the final normalized hidden state of the prompt's last token.
 * That is the value {@code llama-server} returns from {@code /rerank}.
 *
 * <p><b>Prefix resume.</b> Every pair's prompt is the same up to the document, so {@link
 * #scoreBatch} prefills that shared part once per call and returns to it for each document. Where a
 * pair's prompt splits is a function of that pair alone: the longest common prefix of its tokens
 * with the tokens of the query-only prompt, less the last query-prompt token, which the template's
 * trailing space lets the document's first word absorb. {@link #score} runs the same split on a
 * fresh session, so resuming cannot change a score; only whether the shared part is recomputed
 * differs. A pair whose split falls short of the batch's is scored on its own split, and counted.
 *
 * <p>Query and document are tokenized as ordinary text: a literal {@code <|im_end|>} inside a
 * document stays text. {@code llama-server} parses special tokens throughout the rendered prompt,
 * so the two differ only for inputs that contain the model's control strings.
 *
 * <p>A pair longer than the runtime context is refused, not truncated.
 *
 * <p>HALF-FINISHED (#355): only {@code qwen3} is accepted, because it is the only architecture
 * whose rank softmax was read upstream and checked against llama.cpp here. The instruction line is
 * the template's own, with no way to replace it. Ranking is sequential; documents are not batched
 * across sessions.
 */
public final class GgufDecoderRerankingModel implements RerankingModel {

  static final String RERANK_TEMPLATE_KEY = "tokenizer.chat_template.rerank";
  private static final int RANK_POOLING = 4;
  private static final List<String> LABELS = List.of("yes", "no");

  private final Arena arena;
  private final PureJavaBackend backend;
  private final Tokenizer tokenizer;
  private final PromptTemplate template;
  private final float[] yesRow;
  private final float[] noRow;
  private final AtomicBoolean closed = new AtomicBoolean();
  private final AtomicLong unsharedPairs = new AtomicLong();

  private GgufDecoderRerankingModel(
      Arena arena, PureJavaBackend backend, PromptTemplate template, float[] yes, float[] no) {
    this.arena = arena;
    this.backend = backend;
    this.tokenizer = backend.tokenizer();
    this.template = template;
    this.yesRow = yes;
    this.noRow = no;
  }

  /** Loads and validates a yes/no rank GGUF. The returned model owns its mapping and backend. */
  public static GgufDecoderRerankingModel load(Path modelPath) {
    Objects.requireNonNull(modelPath, "modelPath");
    Arena arena = Arena.ofShared();
    PureJavaBackend backend = null;
    try {
      GgufFile file = GgufParser.parse(modelPath, arena);
      GgufMetadata metadata = file.metadata();
      String architecture =
          metadata
              .getString("general.architecture")
              .orElseThrow(() -> new IllegalArgumentException("GGUF has no architecture"));
      if (!"qwen3".equals(architecture)) {
        throw new IllegalArgumentException(
            "yes/no rank head is implemented for qwen3 only, not " + architecture);
      }
      int pooling =
          metadata
              .getUint32(architecture + ".pooling_type")
              .orElseThrow(
                  () ->
                      new IllegalArgumentException(
                          "GGUF declares no pooling type; not a rank model"));
      if (pooling != RANK_POOLING) {
        throw new IllegalArgumentException(
            "pooling_type must be " + RANK_POOLING + " (rank): " + pooling);
      }
      List<String> labels =
          metadata.getStringArray(architecture + ".classifier.output_labels").orElse(List.of());
      if (!LABELS.equals(labels)) {
        throw new IllegalArgumentException("classifier labels must be " + LABELS + ": " + labels);
      }
      int width =
          metadata
              .getUint32(architecture + ".embedding_length")
              .orElseThrow(() -> new IllegalArgumentException("GGUF declares no embedding length"));
      GgufTensorData head = file.getTensor("cls.output.weight");
      if (!Arrays.equals(head.shape(), new long[] {width, 2})) {
        throw new IllegalArgumentException(
            "cls.output.weight must be [" + width + ", 2]: " + Arrays.toString(head.shape()));
      }
      float[] rows = GgufTensorValues.toFloatArray(head);
      PromptTemplate template =
          PromptTemplate.parse(
              metadata
                  .getString(RERANK_TEMPLATE_KEY)
                  .orElseThrow(
                      () -> new IllegalArgumentException("GGUF has no " + RERANK_TEMPLATE_KEY)));
      backend = PureJavaBackend.load(modelPath);
      return new GgufDecoderRerankingModel(
          arena,
          backend,
          template,
          Arrays.copyOfRange(rows, 0, width),
          Arrays.copyOfRange(rows, width, 2 * width));
    } catch (IOException failure) {
      arena.close();
      throw new UncheckedIOException("Failed to load reranking model: " + modelPath, failure);
    } catch (RuntimeException | Error failure) {
      if (backend != null) {
        backend.close();
      }
      arena.close();
      throw failure;
    }
  }

  /** Scores one pair on a fresh session. */
  @Override
  public synchronized double score(String query, String document) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(document, "document");
    checkOpen();
    return checkedScore(probabilityOfYes(freshHiddenState(query, document), yesRow, noRow));
  }

  /** The final hidden state {@link #score} reads, computed the same way on a fresh session. */
  private float[] freshHiddenState(String query, String document) {
    int[] prefix = tokenizer.encode(template.prefix(query));
    int[] tokens = tokenizer.encode(template.pair(query, document));
    int split = split(prefix, tokens);
    try (InferenceSession session = backend.openSession()) {
      if (split > 0) {
        backend.prefillHiddenState(session, Arrays.copyOf(tokens, split), 0);
      }
      return suffixHiddenState(session, tokens, split);
    }
  }

  /**
   * {@code logit(yes) - logit(no)} for one pair, on the path {@link #score} takes: the quantity the
   * unquantized-reference comparison is stated in (#583 review).
   */
  synchronized double margin(String query, String document) {
    checkOpen();
    return margin(freshHiddenState(query, document), yesRow, noRow);
  }

  /** Scores documents in caller order, prefilling the shared query prompt once. */
  @Override
  public synchronized List<Double> scoreBatch(String query, List<String> documents) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(documents, "documents");
    checkOpen();
    if (documents.isEmpty()) {
      return List.of();
    }
    int[] prefix = tokenizer.encode(template.prefix(query));
    int[][] pairs = new int[documents.size()][];
    int[] splits = new int[documents.size()];
    for (int index = 0; index < pairs.length; index++) {
      String document =
          Objects.requireNonNull(documents.get(index), "documents must not contain null");
      pairs[index] = tokenizer.encode(template.pair(query, document));
      splits[index] = split(prefix, pairs[index]);
    }
    int common = mostCommonSplit(splits);
    List<Double> scores = new ArrayList<>(pairs.length);
    try (InferenceSession session = backend.openSession()) {
      boolean prefilled = false;
      for (int index = 0; index < pairs.length; index++) {
        double score;
        if (splits[index] == common && common > 0) {
          if (!prefilled) {
            backend.prefillHiddenState(session, Arrays.copyOf(pairs[index], common), 0);
            prefilled = true;
          } else {
            backend.rewind(session, common);
          }
          score = scoreSuffix(session, pairs[index], common);
        } else {
          unsharedPairs.incrementAndGet();
          try (InferenceSession own = backend.openSession()) {
            if (splits[index] > 0) {
              backend.prefillHiddenState(own, Arrays.copyOf(pairs[index], splits[index]), 0);
            }
            score = scoreSuffix(own, pairs[index], splits[index]);
          }
        }
        scores.add(score);
      }
    }
    return List.copyOf(scores);
  }

  /** Pairs that could not resume from their batch's shared prefix, since this model was opened. */
  public long unsharedPairs() {
    return unsharedPairs.get();
  }

  @Override
  public synchronized void close() {
    if (closed.compareAndSet(false, true)) {
      try {
        backend.close();
      } finally {
        arena.close();
      }
    }
  }

  private double scoreSuffix(InferenceSession session, int[] tokens, int split) {
    return checkedScore(probabilityOfYes(suffixHiddenState(session, tokens, split), yesRow, noRow));
  }

  private float[] suffixHiddenState(InferenceSession session, int[] tokens, int split) {
    return backend.prefillHiddenState(
        session, Arrays.copyOfRange(tokens, split, tokens.length), split);
  }

  private static double checkedScore(double score) {
    if (!Double.isFinite(score)) {
      throw new IllegalStateException("reranking model returned a non-finite score: " + score);
    }
    return score;
  }

  /** {@code yes . h - no . h}, accumulated in double as {@link #probabilityOfYes} does. */
  static double margin(float[] hidden, float[] yes, float[] no) {
    if (hidden.length != yes.length || hidden.length != no.length) {
      throw new IllegalArgumentException(
          "hidden width " + hidden.length + " does not match the rank head " + yes.length);
    }
    double yesLogit = 0;
    double noLogit = 0;
    for (int index = 0; index < hidden.length; index++) {
      yesLogit += (double) yes[index] * hidden[index];
      noLogit += (double) no[index] * hidden[index];
    }
    return yesLogit - noLogit;
  }

  PromptTemplate template() {
    return template;
  }

  PureJavaBackend backend() {
    return backend;
  }

  double probabilityOfYes(float[] hidden) {
    return probabilityOfYes(hidden, yesRow, noRow);
  }

  /** {@code softmax([yes . h, no . h])[0]}, accumulated in double. */
  static double probabilityOfYes(float[] hidden, float[] yes, float[] no) {
    if (hidden.length != yes.length || hidden.length != no.length) {
      throw new IllegalArgumentException(
          "hidden width " + hidden.length + " does not match the rank head " + yes.length);
    }
    double yesLogit = 0;
    double noLogit = 0;
    for (int index = 0; index < hidden.length; index++) {
      yesLogit += (double) yes[index] * hidden[index];
      noLogit += (double) no[index] * hidden[index];
    }
    return 1.0 / (1.0 + Math.exp(noLogit - yesLogit));
  }

  /**
   * Where a pair's prompt splits into its shared prefix and its own suffix: the longest common
   * prefix with the query-only prompt, less that prompt's last token, and always leaving at least
   * one token to score.
   */
  static int split(int[] prefix, int[] pair) {
    int common = 0;
    int limit = Math.min(prefix.length, pair.length);
    while (common < limit && prefix[common] == pair[common]) {
      common++;
    }
    return Math.max(0, Math.min(Math.min(common, prefix.length - 1), pair.length - 1));
  }

  private static int mostCommonSplit(int[] splits) {
    int best = splits[0];
    int bestCount = 0;
    for (int candidate : splits) {
      int count = 0;
      for (int other : splits) {
        if (other == candidate) {
          count++;
        }
      }
      if (count > bestCount) {
        best = candidate;
        bestCount = count;
      }
    }
    return best;
  }

  private void checkOpen() {
    if (closed.get()) {
      throw new IllegalStateException("reranking model is closed");
    }
  }

  /** The GGUF's rerank prompt, split around its two placeholders. */
  record PromptTemplate(String head, String middle, String tail) {

    static final String QUERY = "{query}";
    static final String DOCUMENT = "{document}";

    static PromptTemplate parse(String template) {
      Objects.requireNonNull(template, "template");
      int query = template.indexOf(QUERY);
      int document = template.indexOf(DOCUMENT);
      if (query < 0
          || document < 0
          || template.indexOf(QUERY, query + 1) >= 0
          || template.indexOf(DOCUMENT, document + 1) >= 0) {
        throw new IllegalArgumentException(
            "rerank template must hold " + QUERY + " and " + DOCUMENT + " exactly once each");
      }
      if (document < query) {
        throw new IllegalArgumentException(
            "rerank template must place " + QUERY + " before " + DOCUMENT);
      }
      return new PromptTemplate(
          template.substring(0, query),
          template.substring(query + QUERY.length(), document),
          template.substring(document + DOCUMENT.length()));
    }

    ModelPrompt prefix(String query) {
      return ModelPrompt.builder().control(head).text(query).control(middle).build();
    }

    ModelPrompt pair(String query, String document) {
      return ModelPrompt.builder()
          .control(head)
          .text(query)
          .control(middle)
          .text(document)
          .control(tail)
          .build();
    }
  }
}
