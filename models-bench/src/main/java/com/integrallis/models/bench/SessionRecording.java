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

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.integrallis.models.api.ModelPrompt;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * An agent session as a sequence of turns, each the exact prompt a model saw (#475).
 *
 * <p>A turn stores its prompt as {@link ModelPrompt} segments, not as chat messages: template
 * rendering decides the token prefix every turn shares with the one before it, so a replay must
 * present the bytes the model was given, with template controls kept distinct from message text.
 * Recorded output and token counts are optional evidence of what happened when the session was
 * recorded; the replay does not feed them back, it plays the recorded prompts.
 *
 * <p>The provenance says whether the session was recorded from a real client or generated. A
 * synthetic session must say how it was generated; a recorded one must name the client, its
 * version, the task and the model. Nothing synthetic may be labelled recorded.
 *
 * @param format always {@link #FORMAT}
 * @param provenance where the session came from
 * @param turns the turns in the order they were played
 */
record SessionRecording(String format, Provenance provenance, List<Turn> turns) {

  /** The only format this reader accepts. */
  static final String FORMAT = "models-bench-session/v1";

  static final String RECORDED = "recorded";
  static final String SYNTHETIC = "synthetic";

  SessionRecording {
    if (!FORMAT.equals(format)) {
      throw new IllegalArgumentException("session format must be " + FORMAT + ", got: " + format);
    }
    Objects.requireNonNull(provenance, "provenance");
    if (turns == null || turns.isEmpty()) {
      throw new IllegalArgumentException("a session needs at least one turn");
    }
    turns = List.copyOf(turns);
  }

  /** Whether the session was generated rather than recorded. */
  boolean synthetic() {
    return SYNTHETIC.equals(provenance.kind());
  }

  static SessionRecording read(Path path) throws IOException {
    Objects.requireNonNull(path, "path");
    try {
      return new ObjectMapper().readValue(path.toFile(), SessionRecording.class);
    } catch (IOException failure) {
      throw new IOException("cannot read session " + path + ": " + failure.getMessage(), failure);
    }
  }

  void write(Path path) throws IOException {
    Path parent = path.toAbsolutePath().getParent();
    if (parent != null) {
      Files.createDirectories(parent);
    }
    new ObjectMapper()
        .setDefaultPropertyInclusion(JsonInclude.Include.NON_NULL)
        .enable(SerializationFeature.INDENT_OUTPUT)
        .writeValue(path.toFile(), this);
  }

  /**
   * Where a session came from.
   *
   * @param kind {@code recorded} or {@code synthetic}
   * @param client the agent client that produced a recorded session (for example its product name)
   * @param clientVersion that client's version
   * @param task what the client was asked to do
   * @param model the model the client drove when it was recorded
   * @param modelSha256 SHA-256 of that model's bytes, when known
   * @param chatTemplate the chat template that rendered the prompts, when known
   * @param recordedAt when the recording was made (ISO-8601)
   * @param recorder the shim or tool that captured the prompts
   * @param generator for a synthetic session, the generator and every parameter it used
   * @param notes anything else a reader needs to judge the session
   */
  record Provenance(
      String kind,
      String client,
      String clientVersion,
      String task,
      String model,
      String modelSha256,
      String chatTemplate,
      String recordedAt,
      String recorder,
      Map<String, Object> generator,
      String notes) {

    Provenance {
      if (RECORDED.equals(kind)) {
        requireText(client, "client");
        requireText(clientVersion, "clientVersion");
        requireText(task, "task");
        requireText(model, "model");
        requireText(recorder, "recorder");
        if (generator != null) {
          throw new IllegalArgumentException("a recorded session has no generator");
        }
      } else if (SYNTHETIC.equals(kind)) {
        if (generator == null || generator.isEmpty()) {
          throw new IllegalArgumentException(
              "a synthetic session must record its generator and parameters");
        }
        generator = Map.copyOf(generator);
      } else {
        throw new IllegalArgumentException(
            "provenance kind must be " + RECORDED + " or " + SYNTHETIC + ": " + kind);
      }
    }

    private static void requireText(String value, String name) {
      if (value == null || value.isBlank()) {
        throw new IllegalArgumentException("a recorded session must name its " + name);
      }
    }
  }

  /**
   * One turn: the prompt the model saw and, when recorded, what it produced.
   *
   * @param prompt the prompt's segments, in order
   * @param maxTokens the completion budget to replay this turn with, when the session fixes one
   * @param recordedOutput the output sampled when the session was recorded, when recorded
   * @param recordedPromptTokens the prompt's token count as recorded, when recorded
   * @param recordedCompletionTokens the output's token count as recorded, when recorded
   */
  record Turn(
      List<Segment> prompt,
      Integer maxTokens,
      String recordedOutput,
      Integer recordedPromptTokens,
      Integer recordedCompletionTokens) {

    Turn {
      if (prompt == null || prompt.isEmpty()) {
        throw new IllegalArgumentException("a turn needs at least one prompt segment");
      }
      prompt = List.copyOf(prompt);
      requirePositive(maxTokens, "maxTokens");
      requireNonNegative(recordedPromptTokens, "recordedPromptTokens");
      requireNonNegative(recordedCompletionTokens, "recordedCompletionTokens");
    }

    /** The prompt as the runtime takes it, with control segments kept distinct from text. */
    ModelPrompt modelPrompt() {
      ModelPrompt.Builder builder = ModelPrompt.builder();
      for (Segment segment : prompt) {
        if (Segment.CONTROL.equals(segment.kind())) {
          builder.control(segment.text());
        } else {
          builder.text(segment.text());
        }
      }
      return builder.build();
    }

    /**
     * The completion budget: an explicit override, else this turn's, else what was recorded.
     *
     * @throws IllegalArgumentException when none of the three is available
     */
    int completionBudget(int override, int turnIndex) {
      if (override > 0) {
        return override;
      }
      if (maxTokens != null) {
        return maxTokens;
      }
      if (recordedCompletionTokens != null && recordedCompletionTokens > 0) {
        return recordedCompletionTokens;
      }
      throw new IllegalArgumentException(
          "turn "
              + turnIndex
              + " has no maxTokens and no recordedCompletionTokens; pass --max-tokens");
    }

    private static void requirePositive(Integer value, String name) {
      if (value != null && value <= 0) {
        throw new IllegalArgumentException(name + " must be > 0: " + value);
      }
    }

    private static void requireNonNegative(Integer value, String name) {
      if (value != null && value < 0) {
        throw new IllegalArgumentException(name + " must be >= 0: " + value);
      }
    }
  }

  /**
   * One prompt segment.
   *
   * @param kind {@code text} for ordinary input, {@code control} for trusted template text in which
   *     registered special tokens are recognised
   * @param text the segment's characters
   */
  record Segment(String kind, String text) {
    static final String TEXT = "text";
    static final String CONTROL = "control";

    Segment {
      if (!TEXT.equals(kind) && !CONTROL.equals(kind)) {
        throw new IllegalArgumentException(
            "segment kind must be " + TEXT + " or " + CONTROL + ": " + kind);
      }
      if (text == null || text.isEmpty()) {
        throw new IllegalArgumentException("segment text must not be empty");
      }
    }

    static Segment of(ModelPrompt.Segment segment) {
      return new Segment(segment.kind().name().toLowerCase(Locale.ROOT), segment.text());
    }
  }
}
