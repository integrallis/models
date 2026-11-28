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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.function.Function;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Bounded multi-document embedding (#390) on every route {@code embedAll} reaches.
 *
 * <p>The contract is the strongest one the arithmetic allows: each row of a batch is bit-identical
 * to embedding that text alone, whichever documents share its batch and in whatever order. The
 * encoder routes pack documents into one pass, so equality there proves attention, rotary
 * positions, sliding windows and pooling all stay inside each document. Every test also checks that
 * the batched route actually ran, because a batch path that silently fell back to one document at a
 * time would pass every equality assertion.
 */
@Tag("unit")
class MultiDocumentEmbeddingTest {

  /** Unequal lengths, a repeat, and a blank row that tokenizes to nothing. */
  private static final List<String> ENCODER_TEXTS =
      List.of("t5 t7 t11", "t3", "t13 t17 t3 t9 t21 t2 t8 t4 t6 t10 t12", "", "t5 t7 t11", "t9 t9");

  private static final List<String> GEMMA2_TEXTS =
      List.of("t2 t4 t3", "t5", "t3 t3 t4 t5 t2 t4 t5", "", "t2 t4 t3", "t4 t5");

  private static final List<String> DECODER_TEXTS =
      List.of("t5 t7 t11", "t3", "t13 t17 t3 t9 t21 t2 t8 t4", "", "t5 t7 t11", "t9 t9");

  @Test
  void gemmaEmbeddingEncoderBatchesExactly(@TempDir Path dir) throws Exception {
    Path model = EncoderPathTest.buildNanoEncoder(dir, new Random(42), true, true, "enc.gguf");
    assertContract(model, ENCODER_TEXTS, builder -> builder);
  }

  @Test
  void embeddingGemma2EncoderBatchesExactly(@TempDir Path dir) throws Exception {
    Path model = EmbeddingGemma2BackendRouteTest.write(dir);
    // The fixture's context is 16 tokens, which would otherwise split these six documents.
    assertContract(model, GEMMA2_TEXTS, builder -> builder.maxBatchTokens(256));
  }

  @Test
  void decoderLastTokenBatchesWithinTheEstablishedContract(@TempDir Path dir) throws Exception {
    Path model = PureJavaBackendTest.buildNanoModelFile(dir, new Random(42), GgufTensorType.Q4_0);
    assertContract(model, DECODER_TEXTS, builder -> builder);
  }

  /**
   * One packed pass, not one per document: the injected kernel sees one call per projection for the
   * whole batch. Encoding the three documents one at a time costs three times as many.
   */
  @Test
  void embeddingGemma2RunsTheBatchAsOnePackedPass(@TempDir Path dir) throws Exception {
    Path model = EmbeddingGemma2BackendRouteTest.write(dir);
    var kernel = new EmbeddingGemma2BackendRouteTest.CountingKernel();
    List<String> texts = List.of("t2 t4 t3", "t3 t5", "t5 t4 t2 t3");
    try (var control = GgufEmbeddingBackend.builder(PureJavaBackend.load(model)).build();
        var batched = GgufEmbeddingBackend.builder(PureJavaBackend.load(model, kernel)).build()) {
      float[][] rows = batched.embedAll(texts);
      // Nine projections per layer over two layers, plus the per-layer input projection.
      assertThat(kernel.calls).isEqualTo(19);
      assertThat(batched.multiDocumentBatches()).isEqualTo(1);
      for (int index = 0; index < texts.size(); index++) {
        assertBitIdentical(rows[index], control.embed(texts.get(index)), "row " + index);
      }
    }
  }

  @Test
  void documentBoundSplitsBatchesWithoutChangingResults(@TempDir Path dir) throws Exception {
    Path model = EncoderPathTest.buildNanoEncoder(dir, new Random(42), true, true, "enc.gguf");
    try (var reference = GgufEmbeddingBackend.builder(PureJavaBackend.load(model)).build();
        var bounded =
            GgufEmbeddingBackend.builder(PureJavaBackend.load(model))
                .maxBatchDocuments(2)
                .build()) {
      float[][] rows = bounded.embedAll(ENCODER_TEXTS);
      assertThat(bounded.largestBatchDocuments()).isEqualTo(2);
      assertThat(bounded.multiDocumentBatches()).isEqualTo(3);
      assertRowsMatchAlone(reference, ENCODER_TEXTS, rows);
    }
  }

  @Test
  void tokenBoundSplitsBatchesAndAdmitsAnOverlongDocumentAlone(@TempDir Path dir) throws Exception {
    Path model = EncoderPathTest.buildNanoEncoder(dir, new Random(42), true, true, "enc.gguf");
    try (var reference = GgufEmbeddingBackend.builder(PureJavaBackend.load(model)).build();
        var backend = PureJavaBackend.load(model);
        var bounded = GgufEmbeddingBackend.builder(backend).maxBatchTokens(6).build()) {
      int[] lengths = tokenLengths(backend, ENCODER_TEXTS);
      // The longest document exceeds the bound and must still be embedded.
      assertThat(java.util.Arrays.stream(lengths).max().orElseThrow()).isGreaterThan(6);
      float[][] rows = bounded.embedAll(ENCODER_TEXTS);
      assertThat(bounded.largestBatchTokens()).isEqualTo(6);
      assertThat(bounded.multiDocumentBatches()).isEqualTo(2);
      assertThat(bounded.multiDocumentBatches()).isPositive();
      assertRowsMatchAlone(reference, ENCODER_TEXTS, rows);
    }
  }

  @Test
  void defaultTokenBoundIsCappedByTheContextCapacity(@TempDir Path dir) throws Exception {
    Path model = EncoderPathTest.buildNanoEncoder(dir, new Random(42), true, true, "enc.gguf");
    try (var backend = PureJavaBackend.load(model);
        var embedding = GgufEmbeddingBackend.builder(backend).build()) {
      assertThat(embedding.maxBatchTokens())
          .isEqualTo(
              Math.min(GgufEmbeddingBackend.DEFAULT_MAX_BATCH_TOKENS, backend.contextCapacity()));
      assertThat(embedding.effectiveMaxBatchDocuments())
          .isEqualTo(GgufEmbeddingBackend.DEFAULT_MAX_BATCH_DOCUMENTS);
    }
  }

  @Test
  void decoderDocumentBoundIsCappedBySessionCapacityAndChunksBeyondIt(@TempDir Path dir)
      throws Exception {
    Path model = PureJavaBackendTest.buildNanoModelFile(dir, new Random(42), GgufTensorType.Q4_0);
    try (var backend = PureJavaBackend.load(model);
        var embedding = GgufEmbeddingBackend.builder(backend).maxBatchDocuments(3).build();
        var reference = GgufEmbeddingBackend.builder(PureJavaBackend.load(model)).build()) {
      int capacity = backend.maxBatchSize();
      assertThat(capacity).isGreaterThan(1);
      assertThat(embedding.effectiveMaxBatchDocuments()).isEqualTo(Math.min(3, capacity));
      // More documents than one batch holds: before #390's bound these fell back to one at a
      // time. Now they run as several bounded batches.
      List<String> many = new ArrayList<>();
      for (int copy = 0; copy < 3; copy++) {
        many.addAll(DECODER_TEXTS);
      }
      float[][] rows = embedding.embedAll(many);
      assertThat(embedding.multiDocumentBatches()).isGreaterThan(1);
      assertThat(embedding.largestBatchDocuments()).isLessThanOrEqualTo(Math.min(3, capacity));
      assertRowsMatchAlone(reference, many, rows);
    }
  }

  @Test
  void meanPoolingOnADecoderHasNoBatchedRouteAndSaysSo(@TempDir Path dir) throws Exception {
    Path model = PureJavaBackendTest.buildNanoModelFile(dir, new Random(42));
    try (var embedding =
        GgufEmbeddingBackend.builder(PureJavaBackend.load(model))
            .pooling(com.integrallis.models.api.Pooling.MEAN)
            .build()) {
      assertThat(embedding.effectiveMaxBatchDocuments()).isEqualTo(1);
      float[][] rows = embedding.embedAll(DECODER_TEXTS);
      assertThat(embedding.multiDocumentBatches()).isZero();
      assertRowsMatchAlone(embedding, DECODER_TEXTS, rows);
    }
  }

  @Test
  void rejectsNonPositiveBounds(@TempDir Path dir) throws Exception {
    Path model = EncoderPathTest.buildNanoEncoder(dir, new Random(42), true, true, "enc.gguf");
    try (var backend = PureJavaBackend.load(model)) {
      assertThatThrownBy(() -> GgufEmbeddingBackend.builder(backend).maxBatchDocuments(0))
          .isInstanceOf(IllegalArgumentException.class);
      assertThatThrownBy(() -> GgufEmbeddingBackend.builder(backend).maxBatchTokens(0))
          .isInstanceOf(IllegalArgumentException.class);
    }
  }

  @Test
  void aNullTextFailsBeforeAnyBatchRuns(@TempDir Path dir) throws Exception {
    Path model = EncoderPathTest.buildNanoEncoder(dir, new Random(42), true, true, "enc.gguf");
    try (var embedding = GgufEmbeddingBackend.builder(PureJavaBackend.load(model)).build()) {
      List<String> texts = new ArrayList<>(List.of("t5", "t7"));
      texts.add(null);
      assertThatThrownBy(() -> embedding.embedAll(texts)).isInstanceOf(NullPointerException.class);
      assertThat(embedding.multiDocumentBatches()).isZero();
    }
  }

  /** The whole contract for one model: exactness, order, isolation, emptiness and ownership. */
  private static void assertContract(
      Path model,
      List<String> texts,
      Function<GgufEmbeddingBackend.Builder, GgufEmbeddingBackend.Builder> configure)
      throws Exception {
    try (var reference =
            configure.apply(GgufEmbeddingBackend.builder(PureJavaBackend.load(model))).build();
        var batched =
            configure.apply(GgufEmbeddingBackend.builder(PureJavaBackend.load(model))).build()) {
      assertThat(batched.embedAll(List.of())).isEmpty();

      float[][] rows = batched.embedAll(texts);
      assertThat(batched.multiDocumentBatches()).isEqualTo(1);
      assertThat(batched.largestBatchDocuments()).isEqualTo(texts.size());
      assertThat(rows).hasNumberOfRows(texts.size());
      assertRowsMatchAlone(reference, texts, rows);

      // A document's vector does not depend on which documents share its batch or where it sits.
      List<String> reversed = new ArrayList<>(texts);
      Collections.reverse(reversed);
      float[][] reversedRows = batched.embedAll(reversed);
      for (int index = 0; index < texts.size(); index++) {
        assertBitIdentical(
            reversedRows[texts.size() - 1 - index], rows[index], "reversed row " + index);
      }
      List<String> rotated = new ArrayList<>(texts);
      Collections.rotate(rotated, 2);
      float[][] pairs = batched.embedAll(rotated.subList(0, 2));
      assertBitIdentical(pairs[0], rows[(texts.size() - 2) % texts.size()], "rotated pair 0");
      assertBitIdentical(pairs[1], rows[(texts.size() - 1) % texts.size()], "rotated pair 1");

      // Every row is its own caller-owned array.
      float[][] again = batched.embedAll(texts);
      for (int index = 0; index < texts.size(); index++) {
        for (int other = 0; other < index; other++) {
          assertThat(again[index]).isNotSameAs(again[other]);
        }
      }
      float saved = again[1][0];
      again[0][0] = Float.NaN;
      assertThat(again[1][0]).isEqualTo(saved);
      assertBitIdentical(batched.embedAll(texts)[0], rows[0], "after caller mutation");
    }
  }

  private static void assertRowsMatchAlone(
      GgufEmbeddingBackend reference, List<String> texts, float[][] rows) {
    for (int index = 0; index < texts.size(); index++) {
      assertBitIdentical(rows[index], reference.embed(texts.get(index)), "row " + index);
    }
  }

  private static int[] tokenLengths(PureJavaBackend backend, List<String> texts) {
    // Mirrors GgufEmbeddingBackend.tokenize: a blank text becomes one substituted token.
    int[] lengths = new int[texts.size()];
    for (int index = 0; index < texts.size(); index++) {
      lengths[index] = Math.max(1, backend.tokenizer().encode(texts.get(index)).length);
    }
    return lengths;
  }

  static void assertBitIdentical(float[] actual, float[] expected, String label) {
    assertThat(actual).describedAs(label).hasSameSizeAs(expected);
    for (int index = 0; index < expected.length; index++) {
      assertThat(Float.floatToRawIntBits(actual[index]))
          .describedAs("%s element %s: %s vs %s", label, index, actual[index], expected[index])
          .isEqualTo(Float.floatToRawIntBits(expected[index]));
    }
  }
}
