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

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.integrallis.models.api.InferenceBackend;
import com.integrallis.models.api.ModelMetadata;
import com.integrallis.models.api.Tokenizer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class LogitParityCliTest {

  private static final int VOCABULARY = 4;

  @TempDir Path directory;

  @Test
  void promptsAreTheBenchmarksMeasuredPrompts() throws Exception {
    Path prompts = directory.resolve("prompts");

    LogitParityCli.prompts(
        new String[] {
          "--prompt", "Explain KL.", "--iterations", "3", "--output", prompts.toString()
        });

    try (var files = Files.list(prompts)) {
      assertThat(files.map(path -> path.getFileName().toString()).sorted())
          .containsExactly("000.txt", "001.txt", "002.txt");
    }
    assertThat(Files.readString(prompts.resolve("002.txt")))
        .isEqualTo(InferenceBenchmarkCli.benchmarkPrompt("Explain KL.", "measurement", 2));
  }

  @Test
  void scoresEveryReferencePrefixThroughOnePrefillThenOneForwardPerToken() throws Exception {
    // Reference: sequence 0 = prompt [1, 2] + continuation [3, 0]; records after 2 and 3 tokens.
    // Sequence 1 = prompt [2] + continuation [1]; one record after 1 token.
    List<int[]> sequences = List.of(new int[] {1, 2, 3, 0}, new int[] {2, 1});
    Path reference = directory.resolve("reference");
    try (LogitDump.Writer writer = LogitDump.create(reference, sequences)) {
      writer.append(0, 2, new float[VOCABULARY]);
      writer.append(0, 3, new float[VOCABULARY]);
      writer.append(1, 1, new float[VOCABULARY]);
    }
    RecordingBackend backend = new RecordingBackend();
    Path candidate = directory.resolve("candidate");

    int records;
    try (LogitDump expected = LogitDump.open(reference)) {
      records = LogitParityCli.score(backend, expected, candidate);
    }

    assertThat(records).isEqualTo(3);
    assertThat(backend.calls)
        .containsExactly("reset", "prefill [1, 2] @0", "forward 3 @2", "reset", "prefill [2] @0");
    try (LogitDump dumped = LogitDump.open(candidate)) {
      assertThat(dumped.records()).isEqualTo(3);
      assertThat(dumped.prefixKey(1)).containsExactly(1, 2, 3);
      // The row after [1, 2, 3] is the logits the forward of token 3 at position 2 returned.
      assertThat(dumped.row(1)).containsExactly(RecordingBackend.logits(3, 2));
    }
  }

  @Test
  void compareCommandReportsAKlForEveryRowAndGatesOnItsBounds() throws Exception {
    List<int[]> sequences = List.<int[]>of(new int[] {1, 2, 3});
    Path reference = directory.resolve("ref");
    Path candidate = directory.resolve("cand");
    try (LogitDump.Writer writer = LogitDump.create(reference, sequences)) {
      writer.append(0, 1, new float[] {0f, 3f, 1f, 0f});
      writer.append(0, 2, new float[] {0f, 0f, 0f, 4f});
    }
    try (LogitDump.Writer writer = LogitDump.create(candidate, sequences)) {
      writer.append(0, 1, new float[] {0f, 3f, 1.01f, 0f});
      writer.append(0, 2, new float[] {0f, 0f, 0f, 4f});
    }
    Path json = directory.resolve("parity/logits.json");

    int passing =
        LogitParityCli.compare(
            new String[] {
              "--reference", reference.toString(),
              "--candidate", candidate.toString(),
              "--min-top1", "1.0",
              "--json", json.toString()
            });
    int failing =
        LogitParityCli.compare(
            new String[] {
              "--reference", reference.toString(),
              "--candidate", candidate.toString(),
              "--max-mean-kl", "1e-12"
            });

    assertThat(passing).isZero();
    assertThat(failing).isEqualTo(1);
    JsonNode report = new ObjectMapper().readTree(json.toFile());
    assertThat(report.path("summary").path("exactSequenceRate").asDouble()).isEqualTo(1.0);
    assertThat(report.path("rows")).hasSize(2);
    assertThat(report.path("rows").get(0).path("kl").asDouble()).isPositive();
    assertThat(report.path("rows").get(1).path("kl").asDouble()).isZero();
    assertThat(directory.resolve("parity/logits.meta.json")).isRegularFile();
  }

  /** Logits that depend only on the token and position fed, and a log of every call. */
  private static final class RecordingBackend implements InferenceBackend {
    final List<String> calls = new ArrayList<>();

    static float[] logits(int token, int position) {
      return new float[] {token, position, token * position, 1f};
    }

    @Override
    public float[] forward(int token, int position) {
      calls.add("forward " + token + " @" + position);
      return logits(token, position);
    }

    @Override
    public float[] prefill(int[] tokens, int startPosition) {
      calls.add("prefill " + java.util.Arrays.toString(tokens) + " @" + startPosition);
      int last = startPosition + tokens.length - 1;
      return logits(tokens[tokens.length - 1], last);
    }

    @Override
    public void reset() {
      calls.add("reset");
    }

    @Override
    public String name() {
      return "recording";
    }

    @Override
    public ModelMetadata metadata() {
      return new ModelMetadata("recording", "parity", 128, VOCABULARY, 1, 1, 1, 1);
    }

    @Override
    public Tokenizer tokenizer() {
      throw new UnsupportedOperationException("not used");
    }

    @Override
    public void close() {}
  }
}
