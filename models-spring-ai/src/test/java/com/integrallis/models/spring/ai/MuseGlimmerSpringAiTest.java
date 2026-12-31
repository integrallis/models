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
package com.integrallis.models.spring.ai;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.models.api.BackendDiagnostics;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.TextGenerationModel;
import com.integrallis.models.api.TokenStream;
import com.integrallis.models.runtime.chat.ChatTemplate;
import java.util.List;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.Prompt;

/**
 * Muse Glimmer through Spring AI's {@link ChatModel}: neither {@code call} nor {@code stream}
 * returns the reasoning message.
 */
@Tag("unit")
class MuseGlimmerSpringAiTest {

  private static final List<String> COMPLETION =
      List.of(
          " to",
          "=self",
          "<|message|>",
          "We need",
          " to answer.",
          "<|eom|>",
          "<|start|>",
          "assistant",
          " to",
          "=user",
          "<|message|>",
          "Blue light",
          " scatters most.");

  private static ChatModel model() {
    return new ModelsSpringAiChatModel(
        new Replaying(), ChatTemplate.MUSE_GLIMMER, SamplingOptions.builder().build());
  }

  @Test
  void callReturnsOnlyTheAnswer() {
    ChatResponse response = model().call(new Prompt("Why is the sky blue?"));
    assertThat(response.getResult().getOutput().getText()).isEqualTo("Blue light scatters most.");
  }

  @Test
  void streamEmitsOnlyTheAnswer() {
    List<ChatResponse> responses =
        model().stream(new Prompt("Why is the sky blue?"))
            .collectList()
            .blockOptional()
            .orElseThrow();
    List<String> pieces = responses.stream().map(r -> r.getResult().getOutput().getText()).toList();
    assertThat(String.join("", pieces)).isEqualTo("Blue light scatters most.");
    assertThat(pieces).noneMatch(piece -> piece.contains("need") || piece.contains("<|"));
  }

  private static final class Replaying implements TextGenerationModel {
    @Override
    public String modelName() {
      return "replaying-muse-glimmer";
    }

    @Override
    public BackendDiagnostics diagnostics() {
      return BackendDiagnostics.unavailable("replaying");
    }

    @Override
    public void generate(String prompt, SamplingOptions options, TokenStream stream) {
      COMPLETION.forEach(stream::onToken);
      stream.onComplete();
    }
  }
}
