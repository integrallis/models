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

import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.integrallis.models.backend.nativekernel.RustGgufBatchedMatrixKernel;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * Correctness harness for #390 / PR #503: dumps the raw IEEE-754 bits of single-text embeddings
 * ({@code embed}) and of {@code embedAll}, so the same file can be copied into two source trees
 * (origin/main and the branch) and the dumps compared bit for bit. Not a timing harness.
 *
 * <p>Runs only when {@code EMBED_DUMP_OUT} names the output file. {@code EMBED_DUMP_RUST_LIB}, when
 * set, adds a Rust-kernel arm.
 */
class EmbeddingBitDumpTest {

  private static final String[][] MODELS = {
    {"embeddinggemma2", "embeddinggemma-2-Q8_0.gguf"},
    {"embeddinggemma300m", "embeddinggemma-300M-Q8_0.gguf"},
    {"minilm", "all-MiniLM-L6-v2-Q4_K_M.gguf"},
    {"qwen3embedding", "Qwen3-Embedding-0.6B-Q8_0.gguf"},
  };

  @Test
  void dump() throws Exception {
    String out = System.getenv("EMBED_DUMP_OUT");
    assumeTrue(out != null && !out.isBlank(), "EMBED_DUMP_OUT not set");
    String rust = System.getenv("EMBED_DUMP_RUST_LIB");
    List<String> arms = rust == null || rust.isBlank() ? List.of("java") : List.of("java", "rust");
    Path models = Path.of(System.getProperty("user.home"), ".jvllm", "models");
    List<String> texts = documents();
    try (BufferedWriter writer = Files.newBufferedWriter(Path.of(out))) {
      for (String[] model : MODELS) {
        Path file = models.resolve(model[1]);
        for (String arm : arms) {
          GgufBatchedMatrixKernel kernel =
              arm.equals("rust")
                  ? RustGgufBatchedMatrixKernel.open(Path.of(rust))
                  : GgufBatchedMatrixKernel.none();
          try (var backend = PureJavaBackend.load(file, kernel);
              var embedding = GgufEmbeddingBackend.builder(backend).build()) {
            for (int index = 0; index < texts.size(); index++) {
              write(writer, model[0], arm, "embed", index, embedding.embed(texts.get(index)));
            }
            float[][] all = embedding.embedAll(texts);
            for (int index = 0; index < texts.size(); index++) {
              write(writer, model[0], arm, "embedAll", index, all[index]);
            }
          }
        }
      }
    }
  }

  private static void write(
      BufferedWriter writer, String model, String arm, String route, int index, float[] vector)
      throws java.io.IOException {
    StringBuilder line = new StringBuilder();
    line.append(model).append('\t').append(arm).append('\t').append(route).append('\t');
    line.append(index).append('\t');
    for (int component = 0; component < vector.length; component++) {
      if (component > 0) line.append(',');
      line.append(String.format("%08x", Float.floatToRawIntBits(vector[component])));
    }
    writer.write(line.toString());
    writer.newLine();
  }

  /** The same sixteen documents as MultiDocumentEmbeddingModelTest.documents(). */
  private static List<String> documents() {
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
