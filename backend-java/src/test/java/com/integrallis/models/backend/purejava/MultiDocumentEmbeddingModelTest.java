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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.integrallis.models.backend.nativekernel.RustFfmBackend;
import com.integrallis.models.backend.nativekernel.RustGgufBatchedMatrixKernel;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRegistry;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRequirement;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Real-weight exactness of bounded multi-document embedding (#390), on each route's pinned model.
 *
 * <p>Every document of a batch must embed to the same bits as embedding it alone, with the Java
 * projections and, when {@value RustFfmBackend#LIBRARY_PATH_PROPERTY} names the host library, with
 * the Rust kernel the product injects. The kernel is the reason this test exists: packing changes
 * the row count each projection sees, and only a real kernel on real tensor types can show that a
 * row's result does not depend on it.
 *
 * <p>When {@code models.embedding.multiDocument.smokeOutput} names a file, it also appends a
 * one-at-a-time versus batched wall-clock comparison per model and arm. That is a smoke check on
 * whatever machine runs it, not a throughput result.
 */
@Tag("integration")
@Tag("model-fixture")
class MultiDocumentEmbeddingModelTest {

  /** Pinned in experiments/embedding-throughput-390/models.json; Gemma terms, so not in CI. */
  private static final String EMBEDDING_GEMMA_300M_SHA256 =
      "b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63";

  private static final String SMOKE_OUTPUT = "models.embedding.multiDocument.smokeOutput";

  @ParameterizedTest
  @ValueSource(strings = {"embeddinggemma2", "embeddinggemma300m", "minilm", "qwen3embedding"})
  void everyBatchedRowEqualsTheDocumentEmbeddedAlone(String model) throws Exception {
    Path artifact = artifact(model);
    for (String arm : arms()) {
      GgufBatchedMatrixKernel kernel = kernel(arm);
      try (var backend = PureJavaBackend.load(artifact, kernel);
          var embedding = GgufEmbeddingBackend.builder(backend).build()) {
        List<String> texts = documents();
        float[][] batched = embedding.embedAll(texts);
        assertThat(embedding.multiDocumentBatches()).describedAs(model + "/" + arm).isPositive();
        int checked = 0;
        for (int index = 0; index < texts.size(); index++) {
          MultiDocumentEmbeddingTest.assertBitIdentical(
              batched[index], embedding.embed(texts.get(index)), model + "/" + arm + " " + index);
          checked++;
        }
        List<String> reversed = new ArrayList<>(texts);
        Collections.reverse(reversed);
        float[][] reversedRows = embedding.embedAll(reversed);
        for (int index = 0; index < texts.size(); index++) {
          MultiDocumentEmbeddingTest.assertBitIdentical(
              reversedRows[texts.size() - 1 - index],
              batched[index],
              model + "/" + arm + " reversed " + index);
        }
        System.out.printf(
            Locale.ROOT,
            "multi-document exactness %s/%s: %d rows bit-identical, %d batches, largest %d docs"
                + " / %d tokens%n",
            model,
            arm,
            checked,
            embedding.multiDocumentBatches(),
            embedding.largestBatchDocuments(),
            embedding.largestBatchTokens());
        smoke(model, arm, embedding, texts);
      }
    }
  }

  /** Alternates one-at-a-time and batched runs so drift lands on both arms. */
  private static void smoke(
      String model, String arm, GgufEmbeddingBackend embedding, List<String> texts)
      throws IOException {
    String output = System.getProperty(SMOKE_OUTPUT, "");
    if (output.isBlank()) {
      return;
    }
    int warmups = 2;
    int samples = 5;
    long[] single = new long[samples];
    long[] batched = new long[samples];
    for (int round = 0; round < warmups + samples; round++) {
      long start = System.nanoTime();
      for (String text : texts) {
        embedding.embed(text);
      }
      long middle = System.nanoTime();
      embedding.embedAll(texts);
      long end = System.nanoTime();
      if (round >= warmups) {
        single[round - warmups] = middle - start;
        batched[round - warmups] = end - middle;
      }
    }
    String line =
        String.format(
            Locale.ROOT,
            "{\"model\":\"%s\",\"arm\":\"%s\",\"documents\":%d,\"maxBatchDocuments\":%d,"
                + "\"maxBatchTokens\":%d,\"warmups\":%d,\"oneAtATimeNanos\":%s,"
                + "\"embedAllNanos\":%s,\"availableProcessors\":%d,\"javaVersion\":\"%s\","
                + "\"osArch\":\"%s\"}%n",
            model,
            arm,
            texts.size(),
            embedding.effectiveMaxBatchDocuments(),
            embedding.maxBatchTokens(),
            warmups,
            Arrays.toString(single),
            Arrays.toString(batched),
            Runtime.getRuntime().availableProcessors(),
            System.getProperty("java.version"),
            System.getProperty("os.arch"));
    Files.writeString(
        Path.of(output),
        line,
        java.nio.file.StandardOpenOption.CREATE,
        java.nio.file.StandardOpenOption.APPEND);
  }

  private static List<String> arms() {
    String library = System.getProperty(RustFfmBackend.LIBRARY_PATH_PROPERTY, "");
    return library.isBlank() ? List.of("java") : List.of("java", "rust");
  }

  private static GgufBatchedMatrixKernel kernel(String arm) {
    return arm.equals("rust")
        ? RustGgufBatchedMatrixKernel.open(
            Path.of(System.getProperty(RustFfmBackend.LIBRARY_PATH_PROPERTY)))
        : GgufBatchedMatrixKernel.none();
  }

  private static Path artifact(String model) throws Exception {
    if (model.equals("embeddinggemma300m")) {
      Path file =
          Path.of(
              System.getProperty("user.home"), ".jvllm", "models", "embeddinggemma-300M-Q8_0.gguf");
      assumeTrue(Files.isRegularFile(file), "EmbeddingGemma 300M Q8_0 is not installed");
      assertThat(sha256(file)).isEqualTo(EMBEDDING_GEMMA_300M_SHA256);
      return file;
    }
    ModelFixtureRequirement requirement =
        switch (model) {
          case "embeddinggemma2" ->
              ModelFixtureRequirement.of("hf://ggml-org/embeddinggemma-2-GGUF")
                  .version("[2.0.0,3.0.0)")
                  .variant("q8_0")
                  .backend("pure-java")
                  .capability("embedding");
          case "minilm" ->
              ModelFixtureRequirement.of("hf://second-state/All-MiniLM-L6-v2-Embedding-GGUF")
                  .version("[2.0.0,3.0.0)")
                  .variant("q4_k_m")
                  .backend("pure-java")
                  .capability("embedding");
          case "qwen3embedding" ->
              ModelFixtureRequirement.of("hf://Qwen/Qwen3-Embedding-0.6B-GGUF")
                  .version("[3.0.0,4.0.0)")
                  .variant("q8_0")
                  .backend("pure-java")
                  .capability("embedding");
          default -> throw new IllegalArgumentException(model);
        };
    var fixture = ModelFixtureRegistry.fromClasspath().resolve(requirement).orElseThrow();
    Path file = fixture.localPath().orElseThrow();
    assumeTrue(Files.isRegularFile(file), model + " fixture is not installed");
    return file;
  }

  private static String sha256(Path file) throws Exception {
    MessageDigest digest = MessageDigest.getInstance("SHA-256");
    try (InputStream input = new DigestInputStream(Files.newInputStream(file), digest)) {
      input.transferTo(OutputStream.nullOutputStream());
    }
    return HexFormat.of().formatHex(digest.digest());
  }

  /**
   * Sixteen documents of very different lengths: a blank row, a one-word query, a repeat, and a
   * passage of a few hundred tokens, so batches are ragged and the default bounds are exercised.
   */
  static List<String> documents() {
    String passage =
        "Retrieval systems split long documents into passages before embedding them, because an"
            + " encoder attends over a bounded window and a single vector cannot represent an"
            + " arbitrarily long text. ";
    List<String> documents = new ArrayList<>();
    documents.add("What is the capital of France?");
    documents.add("");
    documents.add("photosynthesis");
    documents.add(
        "The mitochondrion is the organelle in which cellular respiration produces most of a"
            + " cell's adenosine triphosphate.");
    documents.add(passage.repeat(6));
    documents.add("What is the capital of France?");
    documents.add("Rust and Java can share memory through the foreign function interface.");
    documents.add("A short note.");
    documents.add(passage.repeat(2) + "Each passage is then indexed independently.");
    documents.add("Quantum chromodynamics describes the strong interaction.");
    documents.add("How many moons does Jupiter have?");
    documents.add(
        "Bulk ingestion embeds many documents in sequence; batching amortizes the cost of"
            + " reading the weights across documents.");
    documents.add("The cat sat on the mat.");
    documents.add(passage.repeat(3));
    documents.add("Ünïcödé text, emoji 🙂 and numbers 12345 all tokenize differently.");
    documents.add("End.");
    return documents;
  }
}
