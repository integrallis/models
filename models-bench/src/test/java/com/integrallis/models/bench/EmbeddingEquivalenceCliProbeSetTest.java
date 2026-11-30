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
package com.integrallis.models.bench;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The gate run over a caller's probe file and the reference generated from it (#483).
 *
 * <p>The eight committed probes cannot carry a multilingual parity study, so the CLI accepts a
 * probe file and its reference from disk. Both integrity checks the committed path makes still
 * apply: the reference must name the probe file's digest and the artifact's digest, or nothing is
 * compared.
 */
@Tag("unit")
class EmbeddingEquivalenceCliProbeSetTest {

  private static final int USAGE = 2;

  @Test
  void requiresTheReferenceWhenAProbeFileIsGiven(@TempDir Path directory) throws IOException {
    Path model = Files.writeString(directory.resolve("model.gguf"), "not a model");
    Path probes = Files.writeString(directory.resolve("probes.txt"), "one\ntwo\n");

    assertThat(
            EmbeddingEquivalenceCli.run(
                new String[] {
                  "--allow-dirty", "--model", model.toString(), "--probes", probes.toString()
                }))
        .isEqualTo(USAGE);
  }

  @Test
  void refusesAReferenceGeneratedFromOtherProbes(@TempDir Path directory) throws IOException {
    Path model = Files.writeString(directory.resolve("model.gguf"), "not a model");
    Path probes = Files.writeString(directory.resolve("probes.txt"), "one\ntwo\n");
    Path reference =
        reference(directory, Hashing.sha256(model), EmbeddingEquivalence.sha256("other\n"));

    assertThat(run(model, probes, reference)).isEqualTo(USAGE);
  }

  @Test
  void refusesAReferenceGeneratedFromOtherBytes(@TempDir Path directory) throws IOException {
    Path model = Files.writeString(directory.resolve("model.gguf"), "not a model");
    Path probes = Files.writeString(directory.resolve("probes.txt"), "one\ntwo\n");
    Path reference =
        reference(directory, "f".repeat(64), EmbeddingEquivalence.sha256("one\ntwo\n"));

    assertThat(run(model, probes, reference)).isEqualTo(USAGE);
  }

  @Test
  void parsesAReferenceFromText() {
    EmbeddingEquivalence.Reference parsed =
        EmbeddingEquivalence.parseReference(json("a".repeat(64), "b".repeat(64)), "inline");

    assertThat(parsed.artifactSha256()).isEqualTo("a".repeat(64));
    assertThat(parsed.probeSetSha256()).isEqualTo("b".repeat(64));
    assertThat(parsed.pooling()).isEqualTo("cls");
    assertThat(parsed.vectors()).hasSize(2);
    assertThat(parsed.vectors().get(1)).containsExactly(0.0f, 1.0f);
  }

  private static int run(Path model, Path probes, Path reference) throws IOException {
    return EmbeddingEquivalenceCli.run(
        new String[] {
          "--allow-dirty",
          "--model",
          model.toString(),
          "--probes",
          probes.toString(),
          "--reference",
          reference.toString()
        });
  }

  private static Path reference(Path directory, String artifactSha256, String probeSetSha256)
      throws IOException {
    return Files.writeString(
        directory.resolve("reference.json"),
        json(artifactSha256, probeSetSha256),
        StandardCharsets.UTF_8);
  }

  private static String json(String artifactSha256, String probeSetSha256) {
    return """
        {"oracleBackend": "llama.cpp", "oracleVersion": "test", "model": "test",
         "artifactSha256": "%s", "probeSetSha256": "%s", "pooling": "cls",
         "normalized": true, "embeddingDimension": 2, "vectors": [[1.0, 0.0], [0.0, 1.0]]}
        """
        .formatted(artifactSha256, probeSetSha256);
  }
}
