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
package com.integrallis.models.tinystruct;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.models.api.BackendDiagnostics;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.TextGenerationModel;
import com.integrallis.models.api.TokenStream;
import com.integrallis.models.runtime.chat.ChatMessage;
import com.integrallis.models.runtime.chat.ChatTemplate;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.tinystruct.data.component.Builder;

/** Muse Glimmer through tinystruct: text and streamed tokens carry the answer, not reasoning. */
@Tag("unit")
class MuseGlimmerTinystructTest {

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

  @Test
  void textAndStreamedTokensAreTheAnswerAndRawOutputKeepsEverything() throws Exception {
    TextGenerationModel replaying =
        new TextGenerationModel() {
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
        };
    try (ModelsTinystructChatModel model =
        new ModelsTinystructChatModel(
            replaying, ChatTemplate.MUSE_GLIMMER, SamplingOptions.builder().build())) {
      List<String> tokens = new ArrayList<>();
      Builder streamed =
          model.stream(
              List.of(ChatMessage.user("Why is the sky blue?")), null, List.of(), tokens::add);
      assertThat(String.join("", tokens)).isEqualTo("Blue light scatters most.");
      assertThat(streamed.get("text")).isEqualTo("Blue light scatters most.");
      assertThat(streamed.get("raw_output")).isEqualTo(String.join("", COMPLETION));
    }
  }
}
