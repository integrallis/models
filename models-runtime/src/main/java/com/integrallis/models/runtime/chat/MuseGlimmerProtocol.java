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

import com.integrallis.models.api.GenerationUsage;
import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.StopReason;
import com.integrallis.models.api.TokenStream;
import java.util.List;
import java.util.Locale;
import java.util.Objects;

/**
 * Muse Glimmer 1.5's chat envelope and its assistant-message protocol.
 *
 * <p><b>Rendering</b> reproduces the publisher's {@code chat_template.jinja}
 * (meta-models/Muse-Glimmer-1.5-30B @ 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa, identical to the
 * GGUF's {@code tokenizer.chat_template}) byte for byte for conversations without tools or media,
 * with its defaults: {@code reasoning_effort} xhigh ("Reasoning strength: 512."), {@code
 * cutoff_date} 2026-02-28. Two inputs are fixed deliberately and recorded here: {@code
 * current_date} is None, so the date line is omitted and a prompt does not change with the calendar
 * day, and the template's leading {@code bos_token} is left to the tokenizer, which adds it (the
 * GGUF declares {@code add_bos_token}), exactly as llama.cpp's {@code common/chat.cpp} strips it.
 * Tests compare against the template rendered by Jinja2 under those inputs.
 *
 * <p><b>Output</b> is a list of messages {@code <|start|>assistant to=RECIPIENT<|message|>BODY},
 * each closed by {@code <|eom|>}, the turn closed by {@code <|eot|>}. {@code self} is private
 * reasoning; {@code commentary} and {@code user} (or no recipient) are visible to the user. That is
 * the reference parser's split, transcribed from llama.cpp {@code common/parsers/muse.cpp} at
 * 627e27c65 for the no-tools case. Generation stops on {@code <|eot|>} only: {@code <|eom|>} ends a
 * message, not the turn, and stopping there would end every reasoning turn before its answer.
 *
 * <p>Tools and media are refused: the ATEM tool format and the image placeholders have no evidence
 * behind them here.
 */
final class MuseGlimmerProtocol {

  static final String END_OF_TURN = "<|eot|>";
  static final String END_OF_MESSAGE = "<|eom|>";
  static final String START = "<|start|>";
  static final String MESSAGE = "<|message|>";
  static final String ASSISTANT = START + "assistant";
  static final String ANSWER_HEADER = " to=user" + MESSAGE;

  private static final String IDENTITY =
      "You are an open source large language model trained by Meta Superintelligence Labs";
  private static final String CUTOFF = "Knowledge cutoff: 2026-02-28.";
  private static final String DEFAULT_REASONING = "Reasoning strength: 512.";
  private static final String RECIPIENTS =
      "Use the appropriate recipient for each message:\n\n"
          + "- \"self\": private reasoning and tool planning.\n"
          + "- \"commentary\": user-visible intermediate updates while the assistant will continue"
          + " working, including messages sent to the user before or between tool calls.\n"
          + "- \"user\": messages that end the assistant turn, such as a completed response or"
          + " clarification question that waits for the user's reply; do not use for pre-tool"
          + " updates or partial responses.\n"
          + "\n# Valid recipients: \"self\", \"commentary\", \"user\".";

  private MuseGlimmerProtocol() {}

  /**
   * Renders the conversation, opening a free assistant turn or, with {@code answer}, the final
   * message to the user directly.
   *
   * <p>The answer form adds {@code " to=user<|message|>"} after the generation prompt, which is the
   * header the template itself renders for an assistant message with no reasoning. The model then
   * writes the user-visible answer and no reasoning; it is the prefill a fixed output budget needs,
   * as {@code gemma4-answer} is for Gemma 4.
   */
  static ModelPrompt render(List<ChatMessage> messages, boolean answer) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    int start = 0;
    String instructions = "";
    if (messages.getFirst().role() == ChatRole.SYSTEM) {
      instructions =
          escape(messages.getFirst().text())
              .replace("Reasoning effort", "Reasoning strength")
              .replace("Reasoning Effort", "Reasoning Strength")
              .replace("reasoning effort", "reasoning strength")
              .replace("REASONING EFFORT", "REASONING STRENGTH");
      start = 1;
    }
    prompt.control(START + "system" + MESSAGE + IDENTITY + "\n\n" + CUTOFF);
    if (!instructions.isEmpty()) {
      prompt.control("\n\n").text(instructions);
    }
    if (!instructions.toLowerCase(Locale.ROOT).contains("reasoning strength:")) {
      prompt.control("\n\n" + DEFAULT_REASONING);
    }
    prompt.control("\n\n" + RECIPIENTS + END_OF_TURN);

    for (int index = start; index < messages.size(); index++) {
      ChatMessage message = messages.get(index);
      if (message.hasToolCalls()) {
        throw new IllegalArgumentException(
            "muse-glimmer: tool calls are not supported; the ATEM tool format is unqualified");
      }
      switch (message.role()) {
        case SYSTEM ->
            prompt
                .control(START + "system" + MESSAGE)
                .text(escape(message.text()))
                .control(END_OF_TURN);
        case USER ->
            prompt
                .control(START + "user" + MESSAGE)
                .text(escape(message.text()))
                .control(END_OF_TURN);
        case ASSISTANT ->
            // No reasoning field exists on ChatMessage, so the template's branch is always the
            // final message to the user, closed by <|eot|> because its recipient is user.
            prompt
                .control(ASSISTANT + ANSWER_HEADER)
                .text(escape(message.text()))
                .control(END_OF_TURN);
        case TOOL ->
            throw new IllegalArgumentException(
                "muse-glimmer: tool results are not supported; the ATEM tool format is"
                    + " unqualified");
      }
    }
    return prompt.control(answer ? ASSISTANT + ANSWER_HEADER : ASSISTANT).build();
  }

  /**
   * The template's {@code esc} macro: caller text cannot spell a control sequence or a media
   * placeholder.
   */
  static String escape(String text) {
    return text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>");
  }

  /**
   * The user-visible text of a completion, in order: commentary and final messages, without
   * reasoning or message markers.
   *
   * @param completion the decoded continuation of the generation prompt; end-of-generation tokens
   *     are already absent
   * @param answer whether the prompt already opened the final message
   */
  static String visibleText(String completion, boolean answer) {
    Objects.requireNonNull(completion, "completion");
    Splitter splitter = new Splitter(answer);
    StringBuilder visible = new StringBuilder();
    splitter.accept(completion, visible::append);
    splitter.finish(visible::append);
    return visible.toString();
  }

  /** Wraps {@code downstream} so it receives only the user-visible text, as it is generated. */
  static TokenStream visibleTokens(TokenStream downstream, boolean answer) {
    Objects.requireNonNull(downstream, "downstream");
    Splitter splitter = new Splitter(answer);
    return new TokenStream() {
      @Override
      public void onToken(String token) {
        splitter.accept(token, this::emit);
      }

      private void emit(String text) {
        if (!text.isEmpty()) {
          downstream.onToken(text);
        }
      }

      @Override
      public void onComplete() {
        splitter.finish(this::emit);
        downstream.onComplete();
      }

      @Override
      public void onComplete(GenerationUsage usage) {
        splitter.finish(this::emit);
        downstream.onComplete(usage);
      }

      @Override
      public void onComplete(GenerationUsage usage, StopReason stopReason) {
        splitter.finish(this::emit);
        downstream.onComplete(usage, stopReason);
      }

      @Override
      public boolean isCancelled() {
        return downstream.isCancelled();
      }

      @Override
      public void onError(Throwable failure) {
        downstream.onError(failure);
      }
    };
  }

  /**
   * Incremental splitter over the assistant turn.
   *
   * <p>States: reading a header (after {@code <|start|>assistant}, up to {@code <|message|>}),
   * reading a body (up to {@code <|eom|>} or the next {@code <|start|>}), or between messages. Text
   * that could still turn out to be the start of a marker is held back until it cannot. Visible
   * bodies of consecutive messages are separated by one newline, as the reference parser
   * concatenates content.
   */
  private static final class Splitter {
    private enum State {
      HEADER,
      BODY,
      BETWEEN
    }

    private final StringBuilder pending = new StringBuilder();
    private final StringBuilder header = new StringBuilder();
    private State state;
    private boolean visible;
    private boolean emittedAny;
    private boolean separatorDue;

    Splitter(boolean answer) {
      // The generation prompt ends with "<|start|>assistant"; the answer form also wrote the
      // final-message header, so the completion starts inside a visible body.
      this.state = answer ? State.BODY : State.HEADER;
      this.visible = answer;
    }

    void accept(String text, java.util.function.Consumer<String> sink) {
      pending.append(text);
      drain(sink, false);
    }

    void finish(java.util.function.Consumer<String> sink) {
      drain(sink, true);
    }

    private void drain(java.util.function.Consumer<String> sink, boolean end) {
      while (true) {
        switch (state) {
          case HEADER -> {
            int marker = pending.indexOf(MESSAGE);
            if (marker < 0) {
              if (end) {
                pending.setLength(0);
              }
              return;
            }
            header.append(pending, 0, marker);
            pending.delete(0, marker + MESSAGE.length());
            visible = visibleRecipient(header.toString());
            header.setLength(0);
            state = State.BODY;
          }
          case BODY -> {
            int eom = pending.indexOf(END_OF_MESSAGE);
            int next = pending.indexOf(START);
            int stop = eom < 0 ? next : next < 0 ? eom : Math.min(eom, next);
            if (stop < 0) {
              int keep = end ? 0 : markerPrefixLength(pending);
              emitBody(sink, pending.substring(0, pending.length() - keep));
              pending.delete(0, pending.length() - keep);
              return;
            }
            emitBody(sink, pending.substring(0, stop));
            boolean byEom = stop == eom;
            pending.delete(0, stop + (byEom ? END_OF_MESSAGE.length() : 0));
            if (visible && emittedAny) {
              separatorDue = true;
            }
            state = State.BETWEEN;
          }
          case BETWEEN -> {
            int marker = pending.indexOf(ASSISTANT);
            if (marker < 0) {
              int keep = end ? 0 : markerPrefixLength(pending);
              pending.delete(0, pending.length() - keep);
              return;
            }
            pending.delete(0, marker + ASSISTANT.length());
            state = State.HEADER;
          }
        }
      }
    }

    private void emitBody(java.util.function.Consumer<String> sink, String body) {
      if (!visible || body.isEmpty()) {
        return;
      }
      if (separatorDue) {
        sink.accept("\n");
        separatorDue = false;
      }
      sink.accept(body);
      emittedAny = true;
    }

    /** {@code self} is private; {@code commentary}, {@code user} and no recipient are visible. */
    private static boolean visibleRecipient(String header) {
      String trimmed = header.strip();
      if (trimmed.isEmpty()) {
        return true;
      }
      if (!trimmed.startsWith("to=")) {
        return false;
      }
      String recipient = trimmed.substring(3).strip();
      return recipient.equals("user") || recipient.equals("commentary");
    }

    /** Length of the longest suffix of {@code text} that is a proper prefix of a marker. */
    private static int markerPrefixLength(CharSequence text) {
      int best = 0;
      for (String marker : new String[] {END_OF_MESSAGE, ASSISTANT}) {
        int limit = Math.min(marker.length() - 1, text.length());
        for (int length = limit; length > best; length--) {
          String suffix = text.subSequence(text.length() - length, text.length()).toString();
          if (marker.startsWith(suffix)) {
            best = length;
            break;
          }
        }
      }
      return best;
    }
  }
}
