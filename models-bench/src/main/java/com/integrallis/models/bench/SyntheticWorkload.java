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

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.Tokenizer;
import com.integrallis.models.runtime.chat.ChatMessage;
import com.integrallis.models.runtime.chat.ChatTemplate;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Random;
import java.util.function.IntFunction;

/**
 * Generated workloads, always labelled synthetic: filler text sized in the model's own tokens.
 *
 * <p>Two shapes: a conversation whose prompt grows turn by turn (#475's synthetic workload beside a
 * recorded corpus), and a single long prompt of a given token length (#478's arrivals). Filler is
 * drawn from a fixed vocabulary with a fixed seed, so the same parameters and tokenizer give the
 * same prompts. It is not language and says nothing about acceptance or output quality; it fixes
 * the token geometry (how long each prompt is and how much of it the previous turn shared).
 */
final class SyntheticWorkload {

  /**
   * Filler words and how they are joined.
   *
   * @param name identifies the vocabulary in provenance
   * @param words the words drawn from
   * @param wordSeparator between words on a line
   * @param lineSeparator between lines of {@code WORDS_PER_LINE} words
   */
  record Vocabulary(String name, List<String> words, String wordSeparator, String lineSeparator) {
    Vocabulary {
      if (name == null || name.isBlank() || words == null || words.isEmpty()) {
        throw new IllegalArgumentException("a vocabulary needs a name and at least one word");
      }
      words = List.copyOf(words);
      Objects.requireNonNull(wordSeparator, "wordSeparator");
      Objects.requireNonNull(lineSeparator, "lineSeparator");
    }
  }

  /** Code-and-tool-output flavoured filler, for real tokenizers. */
  static final Vocabulary DEFAULT_VOCABULARY =
      new Vocabulary(
          "code-words-v1",
          List.of(
              "the",
              "value",
              "returns",
              "file",
              "src",
              "main",
              "java",
              "class",
              "method",
              "test",
              "error",
              "line",
              "index",
              "buffer",
              "token",
              "cache",
              "request",
              "response",
              "session",
              "prefix",
              "model",
              "tool",
              "call",
              "result",
              "string",
              "int",
              "list",
              "map",
              "null",
              "true",
              "false",
              "if",
              "else",
              "for",
              "while",
              "return",
              "import",
              "package",
              "public",
              "private",
              "static",
              "final",
              "void",
              "new",
              "throw",
              "catch",
              "try",
              "update",
              "config",
              "path",
              "read",
              "write",
              "open",
              "close",
              "build",
              "run",
              "check",
              "assert",
              "expected",
              "actual",
              "diff",
              "{",
              "}",
              "(",
              ")",
              ";",
              "=",
              "42",
              "7",
              "1024"),
          " ",
          "\n");

  static final String GROWING_CONVERSATION = "growing-conversation";

  private static final int WORDS_PER_LINE = 12;

  private SyntheticWorkload() {}

  /**
   * Parameters of the growing conversation.
   *
   * @param startTokens prompt tokens of the first turn
   * @param endTokens prompt tokens of the last turn
   * @param turns number of turns, at least one
   * @param assistantTokens approximate tokens of the assistant reply inserted between turns
   * @param maxTokens completion budget each turn is replayed with
   * @param seed filler seed
   */
  record ConversationParameters(
      int startTokens, int endTokens, int turns, int assistantTokens, int maxTokens, long seed) {
    ConversationParameters {
      if (startTokens <= 0 || endTokens < startTokens || turns <= 0 || maxTokens <= 0) {
        throw new IllegalArgumentException(
            "growing conversation needs 0 < start <= end tokens, turns > 0 and max-tokens > 0");
      }
      if (assistantTokens < 0) {
        throw new IllegalArgumentException("assistant tokens must be >= 0");
      }
    }

    /** The prompt length each turn is grown to, linear from start to end. */
    int target(int turn) {
      if (turns == 1) {
        return startTokens;
      }
      return startTokens
          + (int) Math.round((double) turn * (endTokens - startTokens) / (turns - 1));
    }
  }

  /**
   * Generates a conversation whose rendered prompt grows linearly from start to end tokens.
   *
   * <p>Turn 0 is one user message sized to the start length. Each later turn appends an assistant
   * reply of about {@code assistantTokens} and a user message sized so the rendered prompt reaches
   * that turn's target, so every prompt extends the one before it, as an agent's does. The sizes
   * recorded in each turn are what {@code tokenizer} produced; a different tokenizer gives
   * different counts for the same text.
   */
  static SessionRecording growingConversation(
      Tokenizer tokenizer,
      ChatTemplate template,
      ConversationParameters parameters,
      Vocabulary vocabulary,
      String model,
      String modelSha256) {
    Objects.requireNonNull(tokenizer, "tokenizer");
    Objects.requireNonNull(template, "template");
    Objects.requireNonNull(parameters, "parameters");
    Objects.requireNonNull(vocabulary, "vocabulary");
    List<ChatMessage> messages = new ArrayList<>();
    List<SessionRecording.Turn> turns = new ArrayList<>(parameters.turns());
    for (int turn = 0; turn < parameters.turns(); turn++) {
      if (turn > 0 && parameters.assistantTokens() > 0) {
        // the reply is sized on its own text; the rendered turn adds the template's controls
        long replySeed = parameters.seed() * 31 + 2L * turn;
        int replyWords =
            largestWordCount(
                count -> tokenizer.encode(filler(vocabulary, new Random(replySeed), count)).length,
                parameters.assistantTokens());
        messages.add(
            ChatMessage.assistant(
                filler(vocabulary, new Random(replySeed), Math.max(1, replyWords))));
      }
      long userSeed = parameters.seed() * 31 + 2L * turn + 1_000_003L;
      List<ChatMessage> before = List.copyOf(messages);
      int target = parameters.target(turn);
      int userWords =
          largestWordCount(
              count -> {
                List<ChatMessage> candidate = new ArrayList<>(before);
                candidate.add(ChatMessage.user(filler(vocabulary, new Random(userSeed), count)));
                return tokenizer.encode(template.render(candidate)).length;
              },
              target);
      messages.add(
          ChatMessage.user(filler(vocabulary, new Random(userSeed), Math.max(1, userWords))));
      ModelPrompt prompt = template.render(messages);
      turns.add(
          new SessionRecording.Turn(
              prompt.segments().stream().map(SessionRecording.Segment::of).toList(),
              parameters.maxTokens(),
              null,
              tokenizer.encode(prompt).length,
              null));
    }
    Map<String, Object> generator = new LinkedHashMap<>();
    generator.put("name", GROWING_CONVERSATION);
    generator.put("startTokens", parameters.startTokens());
    generator.put("endTokens", parameters.endTokens());
    generator.put("turns", parameters.turns());
    generator.put("assistantTokens", parameters.assistantTokens());
    generator.put("maxTokens", parameters.maxTokens());
    generator.put("seed", parameters.seed());
    generator.put("vocabulary", vocabulary.name());
    generator.put("tokenizedWith", model);
    return new SessionRecording(
        SessionRecording.FORMAT,
        new SessionRecording.Provenance(
            SessionRecording.SYNTHETIC,
            null,
            null,
            null,
            model,
            modelSha256,
            template.id(),
            null,
            null,
            generator,
            "SYNTHETIC: filler text from a fixed vocabulary, sized in the named model's tokens. "
                + "Not a recorded agent session; it fixes prompt lengths and shared prefixes only."),
        turns);
  }

  /**
   * A text prompt of at most {@code targetTokens} tokens, the longest the filler reaches.
   *
   * @return the prompt; its actual token count is for the caller to measure and report
   */
  static ModelPrompt promptOfTokens(
      Tokenizer tokenizer, int targetTokens, Vocabulary vocabulary, long seed) {
    Objects.requireNonNull(tokenizer, "tokenizer");
    Objects.requireNonNull(vocabulary, "vocabulary");
    if (targetTokens <= 0) {
      throw new IllegalArgumentException("target tokens must be > 0: " + targetTokens);
    }
    int words =
        largestWordCount(
            count ->
                tokenizer.encode(ModelPrompt.text(filler(vocabulary, new Random(seed), count)))
                    .length,
            targetTokens);
    return ModelPrompt.text(filler(vocabulary, new Random(seed), Math.max(1, words)));
  }

  /** {@code words} filler words drawn from {@code random}, one line per twelve words. */
  static String filler(Vocabulary vocabulary, Random random, int words) {
    StringBuilder text = new StringBuilder();
    List<String> pool = vocabulary.words();
    for (int word = 0; word < words; word++) {
      if (word > 0) {
        text.append(
            word % WORDS_PER_LINE == 0 ? vocabulary.lineSeparator() : vocabulary.wordSeparator());
      }
      text.append(pool.get(random.nextInt(pool.size())));
    }
    return text.toString();
  }

  /**
   * The largest word count whose token count stays at or below the target (0 when even one word
   * exceeds it). Assumes token count grows with word count, which holds for filler drawn as a
   * prefix-stable sequence: more words only append.
   */
  static int largestWordCount(IntFunction<Integer> tokensForWords, int targetTokens) {
    if (tokensForWords.apply(1) > targetTokens) {
      return 0;
    }
    int low = 1;
    int high = 2;
    while (tokensForWords.apply(high) <= targetTokens) {
      low = high;
      if (high > (1 << 24)) {
        throw new IllegalStateException("filler did not reach " + targetTokens + " tokens");
      }
      high *= 2;
    }
    // invariant: tokens(low) <= target < tokens(high)
    while (high - low > 1) {
      int middle = (low + high) >>> 1;
      if (tokensForWords.apply(middle) <= targetTokens) {
        low = middle;
      } else {
        high = middle;
      }
    }
    return low;
  }
}
