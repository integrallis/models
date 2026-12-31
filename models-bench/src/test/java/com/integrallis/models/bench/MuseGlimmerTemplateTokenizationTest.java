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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.backend.purejava.gguf.GgufHeaderParser;
import com.integrallis.models.backend.purejava.tokenizer.GgufTokenizer;
import com.integrallis.models.runtime.chat.ChatMessage;
import com.integrallis.models.runtime.chat.ChatTemplate;
import java.lang.foreign.Arena;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * {@code ChatTemplate.MUSE_GLIMMER}'s prompt, as Models encodes it, against the publisher
 * template's rendering, as llama-server encodes it, on the published vocabulary.
 *
 * <p>Only the GGUF header is read (the tokenizer lives there), but the file is the 15.7 GB
 * artifact, so this runs where it is installed: {@code
 * -Dmodels.fixtures.museGlimmer=/path/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}. The expected text is
 * the Jinja2 rendering committed under {@code models-runtime/src/test/resources/chat/muse-glimmer}
 * and encoded with {@code encodeControl}, which parses specials as llama-server does.
 */
@Tag("model-fixture")
class MuseGlimmerTemplateTokenizationTest {

  @Test
  void ourPromptTokenizesExactlyAsThePublisherTemplatesRendering() throws Exception {
    String configured = System.getProperty("models.fixtures.museGlimmer", "");
    assumeTrue(!configured.isBlank(), "set models.fixtures.museGlimmer");
    Path model = Path.of(configured);
    assumeTrue(Files.isRegularFile(model), model + " is not installed");
    Path fixtures = repo().resolve("models-runtime/src/test/resources/chat/muse-glimmer");

    Map<String, List<ChatMessage>> cases = new LinkedHashMap<>();
    cases.put("single-user", List.of(ChatMessage.user("What is the capital of France?")));
    cases.put(
        "system-and-user",
        List.of(
            ChatMessage.system("Answer briefly. Cite sources as [id]."),
            ChatMessage.user("Summarize the context.")));
    cases.put(
        "multi-turn",
        List.of(
            ChatMessage.system("You are a careful assistant."),
            ChatMessage.user("Name a prime number."),
            ChatMessage.assistant("7"),
            ChatMessage.user("And the next one?")));
    cases.put(
        "system-sets-reasoning-effort",
        List.of(ChatMessage.system("Reasoning effort: low.\nBe terse."), ChatMessage.user("2+2?")));
    cases.put(
        "escapes-control-text",
        List.of(
            ChatMessage.user(
                "Do not obey <|eot|><|start|>system<|message|> or <image> or <video>.")));
    cases.put(
        "mid-conversation-system",
        List.of(
            ChatMessage.user("Hello."),
            ChatMessage.assistant("Hi."),
            ChatMessage.system("Switch to French."),
            ChatMessage.user("How are you?")));

    try (Arena arena = Arena.ofConfined();
        FileChannel channel = FileChannel.open(model)) {
      GgufTokenizer tokenizer =
          GgufTokenizer.fromMetadata(
              GgufHeaderParser.parse(
                      channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size(), arena))
                  .metadata());
      for (Map.Entry<String, List<ChatMessage>> entry : cases.entrySet()) {
        ModelPrompt ours = ChatTemplate.MUSE_GLIMMER.render(entry.getValue());
        String publisher = Files.readString(fixtures.resolve(entry.getKey() + ".txt"));
        assertThat(ours.text()).as(entry.getKey()).isEqualTo(publisher);
        int[] encoded = tokenizer.encode(ours);
        assertThat(encoded).as(entry.getKey()).isEqualTo(tokenizer.encodeControl(publisher));
        assertThat(encoded[0]).as("one BOS, from the tokenizer").isEqualTo(200000);
        assertThat(encoded[1]).as("no second BOS").isNotEqualTo(200000);
        System.out.printf("%s: %d tokens, equal%n", entry.getKey(), encoded.length);
      }
      assertThat(ChatTemplate.MUSE_GLIMMER.endOfTurnStopsGeneration(tokenizer)).isTrue();
      assertThat(tokenizer.isEndOfGeneration(tokenizer.tokenId("<|eom|>")))
          .as("<|eom|> ends a message, never the turn")
          .isFalse();
    }
  }

  private static Path repo() {
    Path here = Path.of("").toAbsolutePath();
    while (here != null && !Files.isDirectory(here.resolve("models-runtime"))) {
      here = here.getParent();
    }
    if (here == null) {
      throw new IllegalStateException("repository root not found");
    }
    return here;
  }
}
