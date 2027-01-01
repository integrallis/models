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

import com.integrallis.models.backend.purejava.deberta.DebertaV2Engine;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

/**
 * A pure-Java DeBERTa-v2 sentence-pair classifier with an N-label head, loaded from Hugging Face
 * Safetensors (#355): natural-language inference, fact consistency, and any other {@code
 * DebertaV2ForSequenceClassification} checkpoint on the supported graph.
 *
 * <p>The directory holds {@code config.json}, {@code tokenizer.json} and {@code model.safetensors}.
 * The labels are the configuration's {@code id2label}, in index order, and {@link #logits} returns
 * one raw logit per label in that order, as {@code model(**inputs).logits} does in Transformers. No
 * softmax is applied and no label is chosen; those are the caller's policy.
 *
 * <p>A pair longer than the model's window is truncated longest-first, as the reference tokenizer
 * does with {@code truncation=True}, and counted in {@link #truncationReport()}.
 *
 * <p>HALF-FINISHED (#355): pairs are scored one at a time, with no batch entry point, and no
 * framework adapter (LangChain4j, Spring AI) exposes this class yet.
 */
public final class SafetensorsPairClassifier implements AutoCloseable {

  private final DebertaV2Engine engine;
  private boolean closed;

  private SafetensorsPairClassifier(DebertaV2Engine engine) {
    this.engine = engine;
  }

  /** Maps, validates, and expands a supported DeBERTa-v2 sequence-classifier directory. */
  public static SafetensorsPairClassifier load(Path directory) {
    Objects.requireNonNull(directory, "directory");
    try {
      return new SafetensorsPairClassifier(DebertaV2Engine.load(directory));
    } catch (IOException failure) {
      throw new UncheckedIOException("Failed to load sequence classifier: " + directory, failure);
    }
  }

  /** The head's labels, in logit order. */
  public List<String> labels() {
    return engine.labels();
  }

  /** One raw logit per label, in {@link #labels()} order, for the pair {@code (first, second)}. */
  public synchronized float[] logits(String first, String second) {
    Objects.requireNonNull(first, "first");
    Objects.requireNonNull(second, "second");
    checkOpen();
    return engine.logits(first, second);
  }

  /** The token IDs {@link #logits} scores for this pair, after truncation. Counts nothing. */
  public int[] tokens(String first, String second) {
    checkOpen();
    return engine.tokens(first, second);
  }

  /** Pairs truncated and tokens dropped since this classifier was opened. */
  public DebertaV2Engine.TruncationReport truncationReport() {
    return engine.truncationReport();
  }

  @Override
  public synchronized void close() {
    closed = true;
  }

  private void checkOpen() {
    if (closed) {
      throw new IllegalStateException("sequence classifier is closed");
    }
  }
}
