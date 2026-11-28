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

import com.integrallis.models.backend.purejava.fixture.ModelFixtureRegistry;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRequirement;
import com.integrallis.models.backend.purejava.gguf.GgufFile;
import com.integrallis.models.backend.purejava.gguf.GgufParser;
import com.integrallis.models.backend.purejava.gguf.GgufTensorInfo;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Real-artifact checks for bge-m3 (XLM-RoBERTa, unigram tokenizer) on the BERT path (#483).
 *
 * <p>Runs only when the pinned {@code gpustack/bge-m3-GGUF} Q8_0 is installed ({@code ./gradlew
 * :backend-java:bgeM3EmbeddingIntegrationTest} fetches it). The token ids below were produced by
 * llama.cpp 918fe468 ({@code llama-embedding --verbose-prompt}) and by BAAI/bge-m3's own {@code
 * tokenizer.json}, which agree with each other; vector parity against llama.cpp is the models-bench
 * {@code embedding-equivalence} gate, with raw outputs under {@code
 * benchmark-results/2026-11-28-bge-m3-intake/}.
 */
@Tag("model-fixture")
class BgeM3EmbeddingModelFixtureIntegrationTest {

  private static final ModelFixtureRequirement BGE_M3 =
      ModelFixtureRequirement.of("hf://gpustack/bge-m3-GGUF")
          .version("[1.0.0,2.0.0)")
          .variant("q8_0")
          .backend("pure-java")
          .capability("embedding");

  private static Path artifact() {
    Path path =
        ModelFixtureRegistry.fromClasspath()
            .resolve(BGE_M3)
            .orElseThrow()
            .localPath()
            .orElseThrow();
    assumeTrue(Files.isRegularFile(path), "bge-m3-Q8_0.gguf is not installed at " + path);
    return path;
  }

  @Test
  void declaresTheXlmRobertaContractTheIssueRecorded() throws IOException {
    try (Arena arena = Arena.ofConfined()) {
      GgufFile file = GgufParser.parse(artifact(), arena);
      var metadata = file.metadata();

      assertThat(metadata.getString("general.architecture")).contains("bert");
      assertThat(metadata.getString("general.license")).contains("mit");
      assertThat(metadata.getUint32("bert.block_count")).contains(24);
      assertThat(metadata.getUint32("bert.embedding_length")).contains(1024);
      assertThat(metadata.getUint32("bert.attention.head_count")).contains(16);
      assertThat(metadata.getUint32("bert.feed_forward_length")).contains(4096);
      assertThat(metadata.getUint32("bert.context_length")).contains(8192);
      assertThat(metadata.getUint32("bert.pooling_type")).contains(2);
      assertThat(metadata.getBool("bert.attention.causal")).contains(false);
      assertThat(metadata.getString("tokenizer.ggml.model")).contains("t5");
      assertThat(metadata.getUint32("tokenizer.ggml.token_type_count")).contains(1);
      assertThat(metadata.getBool("tokenizer.ggml.add_space_prefix")).contains(true);
      assertThat(metadata.getBool("tokenizer.ggml.remove_extra_whitespaces")).contains(true);
      assertThat(metadata.getArraySize("tokenizer.ggml.tokens")).contains(250_002);
      assertThat(metadata.getUint32("tokenizer.ggml.mask_token_id")).contains(250_001);
      // The mask id is in range, but the converter wrote a placeholder there, not "<mask>"
      // (tokenizer.json has "<mask>" at 250001). Input text never reaches it.
      assertThat(metadata.getStringArray("tokenizer.ggml.tokens").orElseThrow().get(250_001))
          .isEqualTo("[PAD250000]");

      long parameters = 0;
      for (GgufTensorInfo tensor : file.tensorInfos()) {
        long count = 1;
        for (long extent : tensor.shape()) {
          count *= extent;
        }
        parameters += count;
      }
      assertThat(file.tensorInfos()).hasSize(389);
      assertThat(parameters).isEqualTo(566_703_104L);
      // The converter dropped XLM-RoBERTa's first padding_idx + 1 = 2 position rows: 8194 in the
      // HF checkpoint, 8192 here, so row 0 is HF position 2 and positions count from zero.
      assertThat(file.getTensor("position_embd.weight").shape()).containsExactly(1024, 8192);
      assertThat(file.getTensor("token_types.weight").shape()).containsExactly(1024);
    }
  }

  @Test
  void tokenizesLikeLlamaCppAndTheReferenceTokenizer() {
    try (PureJavaBackend backend = PureJavaBackend.load(artifact())) {
      var tokenizer = backend.tokenizer();

      assertThat(tokenizer.encode("The cat sat on the mat."))
          .containsExactly(0, 581, 7515, 11736, 98, 70, 2589, 5, 2);
      assertThat(tokenizer.encode("¿Dónde está la biblioteca?"))
          .containsExactly(0, 3936, 397, 5800, 112, 1570, 21, 38011, 32, 2);
      assertThat(tokenizer.encode("JANUARY 14th, 10:26 PM, 2543."))
          .containsExactly(
              0, 821, 132848, 123275, 616, 927, 4, 209, 28194, 7198, 4, 714, 11548, 5, 2);
      assertThat(tokenizer.encode("大地と水をテーマにしたシソの作品展が新ギャラリーで開催"))
          .containsExactly(
              0, 6, 137115, 610, 1553, 251, 94647, 99563, 12819, 40754, 154, 8320, 8869, 281, 1378,
              224801, 8697, 21711, 507, 39516, 2);
    }
  }

  @Test
  void embedsUnitLengthClsVectorsThatPairTranslations() {
    try (PureJavaBackend backend = PureJavaBackend.load(artifact());
        GgufEmbeddingBackend embedding = GgufEmbeddingBackend.builder(backend).build()) {
      List<String> texts =
          List.of(
              "Siso's depictions of land, water center new gallery exhibition",
              "Sisos Darstellungen von Land und Wasser in neuer Ausstellung",
              "The cat sat on the mat.");
      float[][] vectors = embedding.embedAll(texts);
      float[] single = embedding.embed(texts.get(0));

      assertThat(backend.metadata().modelFamily()).isEqualTo("bert");
      assertThat(backend.supportsSequenceEmbedding()).isTrue();
      assertThat(embedding.dimension()).isEqualTo(1024);
      assertThat(vectors).hasNumberOfRows(3);
      for (float[] vector : vectors) {
        assertThat(dot(vector, vector)).isBetween(0.9999, 1.0001);
      }
      // An ordering, not a score: the English headline and its German translation from WMT24++
      // must sit closer to each other than to an unrelated sentence.
      assertThat(dot(vectors[0], vectors[1])).isGreaterThan(dot(vectors[0], vectors[2]));
      // The batch route and the single-text route must agree on the same text.
      assertThat(dot(vectors[0], single)).isGreaterThan(0.99999);
    }
  }

  private static double dot(float[] left, float[] right) {
    double sum = 0.0;
    for (int index = 0; index < left.length; index++) {
      sum += (double) left[index] * right[index];
    }
    return sum;
  }
}
