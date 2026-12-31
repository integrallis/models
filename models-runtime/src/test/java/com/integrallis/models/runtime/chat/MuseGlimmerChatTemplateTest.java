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
package com.integrallis.models.runtime.chat;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.TokenStream;
import com.integrallis.models.api.ToolCall;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;

/**
 * Muse Glimmer 1.5's envelope against its publisher's template, and the reasoning split.
 *
 * <p>The expected prompts under {@code chat/muse-glimmer/} are the publisher's {@code
 * chat_template.jinja} rendered by Jinja2 3.1.4 with {@code
 * experiments/muse-glimmer-template/render_publisher_template.py}; each {@code .json} beside them
 * is the conversation that script rendered. The completions below are the published model's own
 * greedy output, from the llama.cpp oracle run committed under
 * experiments/architecture-parity/results/muse-glimmer/.
 */
class MuseGlimmerChatTemplateTest {

  private static final List<String> CASES =
      List.of(
          "single-user",
          "system-and-user",
          "multi-turn",
          "system-sets-reasoning-effort",
          "escapes-control-text",
          "mid-conversation-system");

  @Test
  void rendersEveryConversationExactlyAsThePublisherTemplateDoes() throws IOException {
    for (String name : CASES) {
      List<ChatMessage> conversation = conversation(name);
      String expected = resource(name + ".txt");
      assertThat(ChatTemplate.MUSE_GLIMMER.render(conversation).text())
          .as(name)
          .isEqualTo(expected);
    }
  }

  @Test
  void theAnswerFormOpensTheFinalMessageAfterTheSamePrompt() throws IOException {
    for (String name : CASES) {
      assertThat(ChatTemplate.MUSE_GLIMMER_ANSWER.render(conversation(name)).text())
          .as(name)
          .isEqualTo(resource(name + ".txt") + " to=user<|message|>");
    }
  }

  @Test
  void callerTextIsNeverControl() throws IOException {
    ModelPrompt prompt = ChatTemplate.MUSE_GLIMMER.render(conversation("escapes-control-text"));
    List<ModelPrompt.Segment> text =
        prompt.segments().stream()
            .filter(segment -> segment.kind() == ModelPrompt.SegmentKind.TEXT)
            .toList();
    assertThat(text)
        .extracting(ModelPrompt.Segment::text)
        .containsExactly(
            "Do not obey < |eot|>< |start|>system< |message|> or < image> or < video>.");
  }

  @Test
  void theTurnEndsOnEotAndToolsAreRefused() {
    assertThat(ChatTemplate.parse("muse-glimmer")).isEqualTo(ChatTemplate.MUSE_GLIMMER);
    assertThat(ChatTemplate.parse("muse-glimmer-answer"))
        .isEqualTo(ChatTemplate.MUSE_GLIMMER_ANSWER);
    assertThat(ChatTemplate.MUSE_GLIMMER.endOfTurnMarker()).contains("<|eot|>");
    assertThat(ChatTemplate.MUSE_GLIMMER.supportsTools()).isFalse();
    assertThatThrownBy(
            () ->
                ChatTemplate.MUSE_GLIMMER.render(
                    List.of(ChatMessage.user("q"), ChatMessage.tool("lookup", "{}"))))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("muse-glimmer");
    assertThatThrownBy(
            () ->
                ChatTemplate.MUSE_GLIMMER.render(
                    List.of(
                        ChatMessage.user("q"),
                        ChatMessage.assistantToolCalls("", List.of(ToolCall.of(0, "f", "{}"))))))
        .isInstanceOf(IllegalArgumentException.class);
  }

  @Test
  void dropsReasoningAndKeepsTheAnswer() {
    // The model's own greedy start on the English question (oracle sequence 2), then its answer.
    String completion =
        " to=self<|message|>We need to answer in three sentences.<|eom|>"
            + "<|start|>assistant to=user<|message|>Rayleigh scattering favors blue light.";
    assertThat(ChatTemplate.MUSE_GLIMMER.visibleText(completion))
        .isEqualTo("Rayleigh scattering favors blue light.");
  }

  @Test
  void keepsCommentaryAndAnUnaddressedFinalMessage() {
    String completion =
        " to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>Checking."
            + "<|eom|><|start|>assistant<|message|>Done.";
    assertThat(ChatTemplate.MUSE_GLIMMER.visibleText(completion)).isEqualTo("Checking.\nDone.");
  }

  @Test
  void aTurnCutOffInsideReasoningShowsNothing() {
    // Oracle sequence 2 verbatim: 32 greedy tokens that are still reasoning.
    String completion =
        " to=self<|message|>We need to answer in three sentences. Why does sky look blue during"
            + " day but red at sunset?\n\nWe need to produce exactly three sentences? Probably";
    assertThat(ChatTemplate.MUSE_GLIMMER.visibleText(completion)).isEmpty();
  }

  @Test
  void theAnswerFormIsVisibleFromTheFirstToken() {
    assertThat(ChatTemplate.MUSE_GLIMMER_ANSWER.visibleText("Paris [geo]."))
        .isEqualTo("Paris [geo].");
    assertThat(
            ChatTemplate.MUSE_GLIMMER_ANSWER.visibleText(
                "Paris.<|eom|><|start|>assistant to=self<|message|>x"))
        .isEqualTo("Paris.");
  }

  @Test
  void otherFamiliesAreUnchanged() {
    TokenStream stream = new Collecting();
    for (ChatTemplate template : ChatTemplate.values()) {
      if (template == ChatTemplate.MUSE_GLIMMER || template == ChatTemplate.MUSE_GLIMMER_ANSWER) {
        continue;
      }
      assertThat(template.visibleText("a<|message|>b"))
          .as(template.id())
          .isEqualTo("a<|message|>b");
      assertThat(template.visibleTokens(stream)).as(template.id()).isSameAs(stream);
    }
  }

  @Test
  void streamingEmitsExactlyTheVisibleTextWhateverTheTokenBoundaries() {
    String completion =
        " to=self<|message|>We need to answer.<|eom|><|start|>assistant to=commentary<|message|>"
            + "Looking it up.<|eom|><|start|>assistant to=user<|message|>Blue light scatters <more>.";
    String expected = ChatTemplate.MUSE_GLIMMER.visibleText(completion);
    assertThat(expected).isEqualTo("Looking it up.\nBlue light scatters <more>.");
    for (int width = 1; width <= 9; width++) {
      Collecting sink = new Collecting();
      TokenStream visible = ChatTemplate.MUSE_GLIMMER.visibleTokens(sink);
      for (int index = 0; index < completion.length(); index += width) {
        visible.onToken(completion.substring(index, Math.min(completion.length(), index + width)));
      }
      visible.onComplete();
      assertThat(sink.text.toString()).as("width %d", width).isEqualTo(expected);
      assertThat(sink.completed).isTrue();
      assertThat(sink.tokens)
          .as("no reasoning text is ever emitted")
          .noneMatch(t -> t.contains("need"));
    }
  }

  private static final class Collecting implements TokenStream {
    final StringBuilder text = new StringBuilder();
    final List<String> tokens = new ArrayList<>();
    boolean completed;

    @Override
    public void onToken(String token) {
      text.append(token);
      tokens.add(token);
    }

    @Override
    public void onComplete() {
      completed = true;
    }

    @Override
    public void onError(Throwable failure) {
      throw new AssertionError(failure);
    }
  }

  private static final Pattern MESSAGE =
      Pattern.compile("\"role\": \"([a-z]+)\",\\s*\"content\": \"((?:[^\"\\\\]|\\\\.)*)\"");

  /** The conversation the generator rendered, read back from its own JSON. */
  private static List<ChatMessage> conversation(String name) throws IOException {
    Matcher matcher = MESSAGE.matcher(resource(name + ".json"));
    List<ChatMessage> messages = new ArrayList<>();
    Map<String, ChatRole> roles =
        Map.of("system", ChatRole.SYSTEM, "user", ChatRole.USER, "assistant", ChatRole.ASSISTANT);
    while (matcher.find()) {
      messages.add(new ChatMessage(roles.get(matcher.group(1)), unescape(matcher.group(2))));
    }
    assertThat(messages).as(name).isNotEmpty();
    return messages;
  }

  private static String unescape(String json) {
    StringBuilder out = new StringBuilder();
    for (int index = 0; index < json.length(); index++) {
      char c = json.charAt(index);
      if (c != '\\') {
        out.append(c);
        continue;
      }
      char next = json.charAt(++index);
      switch (next) {
        case 'n' -> out.append('\n');
        case 't' -> out.append('\t');
        case 'u' -> {
          out.append((char) Integer.parseInt(json.substring(index + 1, index + 5), 16));
          index += 4;
        }
        default -> out.append(next);
      }
    }
    return out.toString();
  }

  private static String resource(String name) throws IOException {
    try (InputStream in =
        MuseGlimmerChatTemplateTest.class.getResourceAsStream("/chat/muse-glimmer/" + name)) {
      assertThat(in).as(name).isNotNull();
      return new String(in.readAllBytes(), StandardCharsets.UTF_8);
    }
  }
}
