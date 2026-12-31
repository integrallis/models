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

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.Tokenizer;
import com.integrallis.models.api.ToolCall;
import com.integrallis.models.api.ToolSpec;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;

/**
 * Model-facing chat envelopes used by qualified ModelJars artifacts.
 *
 * <p>Template selection is explicit because architecture names do not uniquely identify a model's
 * instruction format.
 */
public enum ChatTemplate {
  RAW("raw", ToolSyntax.NONE),
  CHATML("chatml", ToolSyntax.QWEN),
  CHATML_DIRECT("chatml-direct", ToolSyntax.QWEN),
  CHATML_ANSWER("chatml-answer", ToolSyntax.QWEN),
  CHATML_NO_THINK("chatml-no-think", ToolSyntax.QWEN),
  EDGEROCK("edgerock", ToolSyntax.QWEN),
  SMOLLM3_NO_THINK("smollm3-no-think", ToolSyntax.SMOLLM3),
  ZEPHYR("zephyr", ToolSyntax.NONE),
  LLAMA3("llama3", ToolSyntax.LLAMA3),
  MISTRAL("mistral", ToolSyntax.NONE),
  MATHSTRAL("mathstral", ToolSyntax.NONE),
  MOBILE_MOE("mobilemoe", ToolSyntax.NONE),
  GPT_OSS("gpt-oss", ToolSyntax.HARMONY),
  FLINT("flint", ToolSyntax.FLINT),
  NEEDLE2("needle2", ToolSyntax.NEEDLE2),
  HAMMER("hammer", ToolSyntax.HAMMER),
  GEMMA("gemma", ToolSyntax.NONE),
  GEMMA4("gemma4", ToolSyntax.GEMMA4),
  PHI3("phi3", ToolSyntax.NONE),
  DEEPSEEK("deepseek", ToolSyntax.NONE),
  DEEPSEEK_R1("deepseek-r1", ToolSyntax.NONE),
  H2O("h2o", ToolSyntax.NONE),
  H2O_DIRECT("h2o-direct", ToolSyntax.NONE),
  MINICPM5_NO_THINK("minicpm5-no-think", ToolSyntax.MINICPM5),
  /**
   * IBM Granite 4.x: {@code <|start_of_role|>role<|end_of_role|>} turns closed by {@code
   * <|end_of_text|>}, tool schemas inside the special {@code <tools>} pair, Hermes-style {@code
   * <tool_call>} JSON, and tool results grouped into one user turn of {@code <tool_response>}
   * blocks. Rendered byte for byte as the published chat template renders the same request.
   */
  GRANITE("granite", ToolSyntax.QWEN),
  /**
   * Muse Glimmer 1.5, as its publisher's template renders it: a system turn with the template's
   * fixed preamble, {@code <|start|>role<|message|>...<|eot|>} turns, and a free assistant turn in
   * which the model reasons ({@code to=self}) before answering ({@code to=user}). {@link
   * #visibleText} and {@link #visibleTokens} remove the reasoning. See {@code MuseGlimmerProtocol}.
   */
  MUSE_GLIMMER("muse-glimmer", ToolSyntax.NONE),
  /**
   * {@link #MUSE_GLIMMER} with the final message to the user already opened, so the model answers
   * without reasoning. The header is the one the template renders for an answer-only assistant
   * message.
   */
  MUSE_GLIMMER_ANSWER("muse-glimmer-answer", ToolSyntax.NONE);

  // Verbatim from Qwen's published chat template; the wording is part of what the model was
  // trained on, so it is reproduced exactly rather than paraphrased.
  private static final String QWEN_TOOLS_PREAMBLE =
      "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
          + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
  private static final String QWEN_TOOLS_EPILOGUE =
      "\n</tools>\n\nFor each function call, return a json object with function name and arguments"
          + " within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>,"
          + " \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";
  private static final String LLAMA3_TOOLS_PREAMBLE =
      "You have access to the following functions. To call a function, please respond with JSON"
          + " for a function call.\n\nRespond in the format {\"name\": function name,"
          + " \"parameters\": dictionary of argument name and its value}.\n\n";
  private static final String MINICPM5_TOOLS_PREAMBLE =
      "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:"
          + "\n<tools>";
  private static final String MINICPM5_TOOLS_EPILOGUE =
      "\n</tools>\n\nTool usage guidelines:\n"
          + "- You may call zero or more functions. If no function calls are needed, just answer"
          + " normally and do not include any <function ... </function>.\n"
          + "- When calling a function, return an XML object within <function ... </function>"
          + " using:\n<function name=\"function-name\"><param name=\"param-name\">param-value"
          + "</param></function>\n"
          + "- param-value may be multi-line. If it contains <, & or newline characters, wrap it"
          + " in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]>"
          + "</param><|im_end|>\n";
  private static final String GPT_OSS_SYSTEM =
      "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
          + "Knowledge cutoff: 2024-06\n\nReasoning: medium\n\n"
          + "# Valid channels: analysis, commentary, final. Channel must be included for every"
          + " message.";
  private static final String HAMMER_TASK_INSTRUCTION =
      "You are a tool calling assistant. In order to complete the user's request, you need to"
          + " select one or more appropriate tools from the following tools and fill in the"
          + " correct values for the tool parameters. Your specific tasks are:\n"
          + "1. Make one or more function/tool calls to meet the request based on the question.\n"
          + "2. If none of the function can be used, point it out and refuse to answer.\n"
          + "3. If the given question lacks the parameters required by the function, also point"
          + " it out.\n\n"
          + "The following are characters that may interact with you\n"
          + "1. user: Provides query or additional information.\n"
          + "2. tool: Returns the results of the tool calling.";
  private static final String HAMMER_FORMAT_INSTRUCTION =
      "The output MUST strictly adhere to the following JSON format, and NO other text MUST be"
          + " included.\n"
          + "The example format is as follows. Please make sure the parameter type is correct. If"
          + " no function call is needed, please directly output an empty list '[]'\n"
          + "```\n"
          + "[\n"
          + "    {\"name\": \"func_name1\", \"arguments\": {\"argument1\": \"value1\","
          + " \"argument2\": \"value2\"}},\n"
          + "    ... (more tool calls as required)\n"
          + "]\n"
          + "```";

  private static final String DEEPSEEK_BOS = "<｜begin▁of▁sentence｜>";
  private static final String DEEPSEEK_DEFAULT_SYSTEM =
      "You are an AI programming assistant, utilizing the Deepseek Coder model, developed by "
          + "Deepseek Company, and you only answer questions related to computer science. For "
          + "politically sensitive questions, security and privacy issues, and other "
          + "non-computer science questions, you will refuse to answer";

  private final String id;
  private final ToolSyntax toolSyntax;

  ChatTemplate(String id, ToolSyntax toolSyntax) {
    this.id = id;
    this.toolSyntax = toolSyntax;
  }

  /** Stable identifier recorded by ModelJars qualification metadata. */
  public String id() {
    return id;
  }

  /**
   * How this family expresses tool calls, in both directions.
   *
   * <p>Values are taken from each family's published chat template. Families with no trained format
   * map to {@link ToolSyntax#NONE}; emitting an invented format would produce output the model was
   * never trained on, which looks plausible and never parses.
   */
  public ToolSyntax toolSyntax() {
    return toolSyntax;
  }

  /**
   * The token text that terminates an assistant turn in this family, when it has one.
   *
   * <p>For every enveloped family but GPT-OSS and Flint this is the marker the renderer writes
   * after an assistant message. GPT-OSS histories close a turn with {@code <|end|>}, but a final
   * answer ends with {@code <|return|>}, which is the marker generation has to stop on; {@code
   * <|end|>} must not stop it. Flint histories use the next role prefix without a closing marker,
   * while generation can end with {@code <|end_of_text|>}. {@link #RAW} has no envelope and so no
   * marker.
   *
   * @return the marker text, as it appears in the model's vocabulary
   */
  public Optional<String> endOfTurnMarker() {
    return Optional.ofNullable(
        switch (this) {
          case RAW -> null;
          case CHATML,
              CHATML_DIRECT,
              CHATML_ANSWER,
              CHATML_NO_THINK,
              SMOLLM3_NO_THINK,
              NEEDLE2,
              HAMMER,
              MINICPM5_NO_THINK,
              EDGEROCK ->
              "<|im_end|>";
          case ZEPHYR, H2O, H2O_DIRECT, MISTRAL, MATHSTRAL -> "</s>";
          case LLAMA3 -> "<|eot_id|>";
          case MOBILE_MOE -> "<|eot|>";
          case GPT_OSS -> "<|return|>";
          case FLINT -> "<|end_of_text|>";
          case GEMMA -> "<end_of_turn>";
          case GEMMA4 -> "<turn|>";
          case PHI3 -> "<|end|>";
          case DEEPSEEK -> "<|EOT|>";
          case DEEPSEEK_R1 -> "<｜end▁of▁sentence｜>";
          case GRANITE -> "<|end_of_text|>";
          case MUSE_GLIMMER, MUSE_GLIMMER_ANSWER -> MuseGlimmerProtocol.END_OF_TURN;
        });
  }

  /**
   * Resolves {@link #endOfTurnMarker()} against a loaded vocabulary.
   *
   * @param tokenizer the model's tokenizer
   * @return the marker's token id, or empty when the family has no marker or the vocabulary does
   *     not define it as a single token
   */
  public OptionalInt endOfTurnTokenId(Tokenizer tokenizer) {
    Objects.requireNonNull(tokenizer, "tokenizer");
    Optional<String> marker = endOfTurnMarker();
    if (marker.isEmpty()) {
      return OptionalInt.empty();
    }
    int token = tokenizer.tokenId(marker.get());
    return token < 0 ? OptionalInt.empty() : OptionalInt.of(token);
  }

  /**
   * Whether generation with {@code tokenizer} stops where this family ends an assistant turn.
   *
   * <p>A template whose end-of-turn token is not in the tokenizer's end-of-generation set lets a
   * model run past the end of its answer into an invented next turn. This check lets a host verify
   * a template and model pairing before serving it. It is {@code true} for {@link #RAW}, which has
   * no marker, and {@code false} when the vocabulary lacks the marker.
   */
  public boolean endOfTurnStopsGeneration(Tokenizer tokenizer) {
    if (endOfTurnMarker().isEmpty()) {
      return true;
    }
    OptionalInt token = endOfTurnTokenId(tokenizer);
    return token.isPresent() && tokenizer.isEndOfGeneration(token.getAsInt());
  }

  /** Whether this family has a trained tool-call format at all. */
  public boolean supportsTools() {
    return toolSyntax.supportsTools();
  }

  /**
   * Whether this runtime can recover tool calls from this family's output.
   *
   * <p>This is the text-only check. It is narrower than {@link #supportsTools()}: Gemma 4 and
   * MiniCPM5 have real tool formats, but both encode arguments as tagged pairs that cannot be
   * turned into JSON without the declared tool schemas. Framework adapters should use {@link
   * #canParseToolCallsWithSchemas()} instead.
   */
  public boolean canParseToolCalls() {
    return toolSyntax.parsable();
  }

  /** Whether adapters can recover calls once the request's declared schemas are available. */
  public boolean canParseToolCallsWithSchemas() {
    return toolSyntax.parsableWithSchemas();
  }

  /** Renders a conversation while keeping template controls separate from ordinary message text. */
  public ModelPrompt render(List<ChatMessage> messages) {
    List<ChatMessage> conversation = validated(messages);
    return switch (this) {
      case RAW -> renderRaw(conversation);
      case CHATML -> renderChatMl(conversation, "", "");
      case CHATML_DIRECT -> renderChatMl(conversation, "", "The context states that ");
      case CHATML_ANSWER -> renderChatMl(conversation, "", "Answer: ");
      case CHATML_NO_THINK -> renderChatMl(conversation, "", "<think>\n\n</think>\n\n");
      // EdgeRock's own template, from Modelfile.Q4_K_M in hkust-aaron/EdgeRock-4B-GGUF: ChatML
      // with the assistant turn OPENED into a thinking block rather than closed out of one.
      // CHATML_NO_THINK is the opposite instruction and CHATML leaves the model to decide, so
      // neither reproduces what the publisher ships.
      case EDGEROCK -> renderChatMl(conversation, "", "<think>\n");
      case SMOLLM3_NO_THINK -> renderChatMl(conversation, "", "<think>\n\n</think>\n");
      case ZEPHYR -> renderZephyr(conversation);
      case LLAMA3 -> renderLlama3(conversation);
      case MISTRAL -> renderMistral(conversation, true);
      case MATHSTRAL -> renderMistral(conversation, false);
      case MOBILE_MOE -> renderMobileMoe(conversation);
      case GPT_OSS -> renderGptOss(conversation, List.of());
      case FLINT -> FlintToolProtocol.render(conversation, List.of());
      case NEEDLE2 -> renderNeedle2(conversation, List.of());
      case HAMMER -> renderHammer(conversation, List.of());
      case GEMMA -> renderGemma(conversation);
      case GEMMA4 -> renderGemma4(conversation);
      case PHI3 -> renderPhi3(conversation);
      case DEEPSEEK -> renderDeepSeek(conversation);
      case DEEPSEEK_R1 -> renderDeepSeekR1(conversation);
      case H2O -> renderH2o(conversation, "");
      case H2O_DIRECT -> renderH2o(conversation, "The context states that ");
      case MINICPM5_NO_THINK -> renderChatMl(conversation, "<s>", "<think>\n\n</think>\n\n");
      case GRANITE -> renderGranite(conversation, List.of());
      case MUSE_GLIMMER -> MuseGlimmerProtocol.render(conversation, false);
      case MUSE_GLIMMER_ANSWER -> MuseGlimmerProtocol.render(conversation, true);
    };
  }

  /**
   * The part of a completion the user should see.
   *
   * <p>Identity for every family whose completion is the answer itself. For {@link #MUSE_GLIMMER}
   * the completion is a sequence of recipient-addressed messages, and only those addressed to the
   * user (and its {@code commentary} updates) are returned, without their markers; the {@code self}
   * reasoning messages are dropped.
   *
   * @param generated the decoded completion, end-of-generation tokens excluded
   */
  public String visibleText(String generated) {
    Objects.requireNonNull(generated, "generated");
    return switch (this) {
      case MUSE_GLIMMER -> MuseGlimmerProtocol.visibleText(generated, false);
      case MUSE_GLIMMER_ANSWER -> MuseGlimmerProtocol.visibleText(generated, true);
      default -> generated;
    };
  }

  /**
   * Wraps a token stream so it receives only {@link #visibleText} as it is generated.
   *
   * <p>Returns {@code downstream} itself for every family whose completion is the answer, so
   * streaming for those is unchanged.
   */
  public com.integrallis.models.api.TokenStream visibleTokens(
      com.integrallis.models.api.TokenStream downstream) {
    Objects.requireNonNull(downstream, "downstream");
    return switch (this) {
      case MUSE_GLIMMER -> MuseGlimmerProtocol.visibleTokens(downstream, false);
      case MUSE_GLIMMER_ANSWER -> MuseGlimmerProtocol.visibleTokens(downstream, true);
      default -> downstream;
    };
  }

  /**
   * Renders a conversation that declares tools.
   *
   * <p>Delegates to {@link #render(List)} when nothing tool-related is present, so callers can use
   * this overload unconditionally.
   *
   * <p>Trust boundary: template-owned delimiters are emitted as {@code CONTROL} so they tokenize to
   * the single ids the model was trained on, while everything supplied from outside — tool schemas,
   * call arguments, and above all tool results — is emitted as {@code TEXT}. Because the tokenizer
   * only recognises registered tokens inside {@code CONTROL}, a tool result that spells out control
   * markers cannot close a span or open a turn.
   *
   * @throws IllegalArgumentException if this family cannot express tool calls
   */
  public ModelPrompt render(List<ChatMessage> messages, List<ToolSpec> tools) {
    List<ChatMessage> conversation = validated(messages);
    List<ToolSpec> declared = tools == null ? List.of() : List.copyOf(tools);
    boolean conversationCallsTools = conversation.stream().anyMatch(ChatMessage::hasToolCalls);
    if (declared.isEmpty() && !conversationCallsTools) {
      return render(messages);
    }
    if (!canParseToolCallsWithSchemas()) {
      throw new IllegalArgumentException(
          "chat template "
              + id
              + " cannot recover tool calls; check canParseToolCallsWithSchemas() first");
    }
    return switch (this) {
      case CHATML -> renderChatMlWithTools(conversation, "", "", declared);
      case CHATML_DIRECT ->
          renderChatMlWithTools(conversation, "", "The context states that ", declared);
      case CHATML_ANSWER -> renderChatMlWithTools(conversation, "", "Answer: ", declared);
      case CHATML_NO_THINK ->
          renderChatMlWithTools(conversation, "", "<think>\n\n</think>\n\n", declared);
      case EDGEROCK -> renderChatMlWithTools(conversation, "", "<think>\n", declared);
      case SMOLLM3_NO_THINK ->
          renderChatMlWithTools(
              conversation, "", "<think>\n\n</think>\n", declared, ToolSyntax.SMOLLM3);
      case LLAMA3 -> renderLlama3WithTools(conversation, declared);
      case GPT_OSS -> renderGptOss(conversation, declared);
      case FLINT -> FlintToolProtocol.render(conversation, declared);
      case NEEDLE2 -> renderNeedle2(conversation, declared);
      case HAMMER -> renderHammer(conversation, declared);
      case MINICPM5_NO_THINK -> renderMiniCpm5WithTools(conversation, declared);
      case GRANITE -> renderGranite(conversation, declared);
      default ->
          throw new IllegalArgumentException(
              "chat template "
                  + id
                  + " cannot recover tool calls; check canParseToolCallsWithSchemas() first");
    };
  }

  /** Resolves the stable identifier recorded in ModelJars metadata. */
  public static ChatTemplate parse(String value) {
    if (value != null) {
      String normalized = value.trim().toLowerCase(Locale.ROOT);
      for (ChatTemplate template : values()) {
        if (template.id.equals(normalized)) {
          return template;
        }
      }
    }
    throw new IllegalArgumentException("Unknown chat template: " + value);
  }

  // Text-only envelope shared by Mistral 7B Instruct v0.3 and Mathstral 7B v0.1.
  // Their publisher templates inject the optional system message into the final user turn.
  private static ModelPrompt renderMistral(List<ChatMessage> messages, boolean trimAssistant) {
    // Tokenizers own their configured BOS, as they do for LLAMA3 and GEMMA.
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    int start = messages.getFirst().role() == ChatRole.SYSTEM ? 1 : 0;
    if (start == messages.size()) {
      throw new IllegalArgumentException("mistral requires a user turn");
    }
    for (int i = start; i < messages.size(); i++) {
      ChatMessage message = messages.get(i);
      boolean userTurn = (i - start) % 2 == 0;
      if (message.hasToolCalls()
          || message.role() != (userTurn ? ChatRole.USER : ChatRole.ASSISTANT)) {
        throw new IllegalArgumentException("mistral requires alternating user and assistant turns");
      }
      if (userTurn) {
        prompt.control("[INST] ");
        if (i == messages.size() - 1 && start == 1) {
          prompt.text(messages.getFirst().text()).control("\n\n");
        }
        prompt.text(message.text()).control("[/INST]");
      } else {
        prompt
            .control(" ")
            .text(trimAssistant ? message.text().strip() : message.text())
            .control("</s>");
      }
    }
    return prompt.build();
  }

  private static ModelPrompt renderDeepSeekR1(List<ChatMessage> messages) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    for (int i = 0; i < messages.size(); i++) {
      ChatMessage message = messages.get(i);
      if (message.hasToolCalls() || message.role() == ChatRole.TOOL) {
        throw new IllegalArgumentException("deepseek-r1 text template does not render tools");
      }
      switch (message.role()) {
        case SYSTEM -> {
          if (i != 0)
            throw new IllegalArgumentException("deepseek-r1 system message must be first");
          prompt.text(message.text());
        }
        case USER -> prompt.control("<｜User｜>").text(message.text());
        case ASSISTANT -> {
          String content = message.text();
          int closedThought = content.lastIndexOf("</think>");
          if (closedThought >= 0) content = content.substring(closedThought + "</think>".length());
          prompt.control("<｜Assistant｜>").text(content).control("<｜end▁of▁sentence｜>");
        }
        default -> throw new IllegalArgumentException("unsupported deepseek-r1 role");
      }
    }
    return prompt.control("<｜Assistant｜><think>\n").build();
  }

  private static ModelPrompt renderChatMlWithTools(
      List<ChatMessage> messages, String prefix, String assistantPrefix, List<ToolSpec> tools) {
    return renderChatMlWithTools(messages, prefix, assistantPrefix, tools, ToolSyntax.QWEN);
  }

  private static ModelPrompt renderChatMlWithTools(
      List<ChatMessage> messages,
      String prefix,
      String assistantPrefix,
      List<ToolSpec> tools,
      ToolSyntax syntax) {
    ModelPrompt.Builder prompt = ModelPrompt.builder().control(prefix);

    int start = 0;
    if (!tools.isEmpty()) {
      // The tool declarations and any caller system prompt share a single system turn.
      prompt.control("<|im_start|>system\n");
      if (messages.get(0).role() == ChatRole.SYSTEM) {
        prompt.text(messages.get(0).text()).control("\n\n");
        start = 1;
      }
      prompt.control(QWEN_TOOLS_PREAMBLE);
      for (ToolSpec tool : tools) {
        prompt.control("\n");
        appendToolJson(prompt, tool);
      }
      prompt.control(QWEN_TOOLS_EPILOGUE);
    }

    for (int index = start; index < messages.size(); index++) {
      ChatMessage message = messages.get(index);
      if (message.role() == ChatRole.TOOL) {
        if (syntax.resultStyle() == ToolSyntax.ResultStyle.USER_PLAIN) {
          prompt.control("<|im_start|>user\n").text(message.text()).control("<|im_end|>\n");
          continue;
        }
        boolean firstOfRun = index == start || messages.get(index - 1).role() != ChatRole.TOOL;
        boolean lastOfRun =
            index == messages.size() - 1 || messages.get(index + 1).role() != ChatRole.TOOL;
        if (firstOfRun) {
          prompt.control("<|im_start|>user");
        }
        prompt.control("\n<tool_response>\n").text(message.text()).control("\n</tool_response>");
        if (lastOfRun) {
          prompt.control("<|im_end|>\n");
        }
        continue;
      }

      prompt.control("<|im_start|>" + message.role().templateName() + "\n");
      if (!message.text().isEmpty()) {
        prompt.text(message.text());
      }
      boolean firstCall = true;
      for (ToolCall call : message.toolCalls()) {
        if (!firstCall || !message.text().isEmpty()) {
          prompt.control("\n");
        }
        firstCall = false;
        prompt
            .control("<tool_call>\n{\"name\": \"")
            .text(call.name())
            .control("\", \"arguments\": ")
            .text(call.argumentsJson())
            .control("}\n</tool_call>");
      }
      prompt.control("<|im_end|>\n");
    }
    return prompt.control("<|im_start|>assistant\n" + assistantPrefix).build();
  }

  private static ModelPrompt renderLlama3WithTools(
      List<ChatMessage> messages, List<ToolSpec> tools) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();

    int start = 0;
    if (messages.get(0).role() == ChatRole.SYSTEM) {
      prompt.control("<|start_header_id|>system<|end_header_id|>\n\n");
      if (!tools.isEmpty()) {
        prompt.control("Environment: ipython\n\n");
      }
      prompt.text(messages.get(0).text().strip()).control("<|eot_id|>");
      start = 1;
    } else if (!tools.isEmpty()) {
      prompt.control(
          "<|start_header_id|>system<|end_header_id|>\n\nEnvironment: ipython<|eot_id|>");
    }

    boolean toolsRendered = tools.isEmpty();
    for (int index = start; index < messages.size(); index++) {
      ChatMessage message = messages.get(index);
      if (message.role() == ChatRole.TOOL) {
        // Llama 3.x returns results under `ipython` rather than a `tool` role.
        prompt
            .control("<|start_header_id|>ipython<|end_header_id|>\n\n")
            .text(message.text().strip())
            .control("<|eot_id|>");
        continue;
      }

      prompt.control(
          "<|start_header_id|>" + message.role().templateName() + "<|end_header_id|>\n\n");
      if (!toolsRendered && message.role() == ChatRole.USER) {
        // Schemas ride in the first user turn, not the system prompt.
        prompt.control(LLAMA3_TOOLS_PREAMBLE);
        for (ToolSpec tool : tools) {
          appendToolJson(prompt, tool);
          prompt.control("\n\n");
        }
        toolsRendered = true;
      }
      if (!message.text().isEmpty()) {
        prompt.text(message.text().strip());
      }
      if (message.toolCalls().size() > 1) {
        throw new IllegalArgumentException(
            "chat template " + ChatTemplate.LLAMA3.id + " renders at most one tool call per turn");
      }
      for (ToolCall call : message.toolCalls()) {
        prompt
            .control("{\"name\": \"")
            .text(call.name())
            .control("\", \"parameters\": ")
            .text(call.argumentsJson())
            .control("}");
      }
      prompt.control("<|eot_id|>");
    }
    return prompt.control("<|start_header_id|>assistant<|end_header_id|>\n\n").build();
  }

  /** Renders the XML tool protocol from MiniCPM5's published chat template. */
  private static ModelPrompt renderMiniCpm5WithTools(
      List<ChatMessage> messages, List<ToolSpec> tools) {
    ModelPrompt.Builder prompt = ModelPrompt.builder().control("<s><|im_start|>system\n");
    int start = 0;
    if (messages.getFirst().role() == ChatRole.SYSTEM) {
      prompt.text(messages.getFirst().text()).control("\n\n");
      start = 1;
    }
    prompt.control(MINICPM5_TOOLS_PREAMBLE);
    for (ToolSpec tool : tools) {
      prompt.control("\n");
      appendToolJson(prompt, tool);
    }
    prompt.control(MINICPM5_TOOLS_EPILOGUE);

    for (int index = start; index < messages.size(); index++) {
      ChatMessage message = messages.get(index);
      if (message.role() == ChatRole.TOOL) {
        boolean firstOfRun = index == start || messages.get(index - 1).role() != ChatRole.TOOL;
        boolean lastOfRun =
            index == messages.size() - 1 || messages.get(index + 1).role() != ChatRole.TOOL;
        if (firstOfRun) {
          prompt.control("<|im_start|>user");
        }
        prompt.control("\n<tool_response>\n").text(message.text()).control("\n</tool_response>");
        if (lastOfRun) {
          prompt.control("<|im_end|>\n");
        }
        continue;
      }

      prompt.control("<|im_start|>" + message.role().templateName() + "\n");
      if (!message.text().isEmpty()) {
        prompt.text(message.text());
      }
      for (ToolCall call : message.toolCalls()) {
        if (!message.text().isEmpty()) {
          prompt.control("\n");
        }
        appendMiniCpm5Call(prompt, call);
      }
      prompt.control("<|im_end|>\n");
    }
    return prompt.control("<|im_start|>assistant\n<think>\n\n</think>\n\n").build();
  }

  private static void appendMiniCpm5Call(ModelPrompt.Builder prompt, ToolCall call) {
    prompt.control("<function name=\"").text(call.name()).control("\">");
    for (JsonArgument argument : parseJsonArguments(call.argumentsJson())) {
      prompt.control("<param name=\"").text(argument.name()).control("\">");
      String value = argument.displayValue();
      if (value.indexOf('<') >= 0 || value.indexOf('&') >= 0 || value.indexOf('\n') >= 0) {
        prompt.control("<![CDATA[").text(value).control("]]>");
      } else {
        prompt.text(value);
      }
      prompt.control("</param>");
    }
    prompt.control("</function>");
  }

  private static List<JsonArgument> parseJsonArguments(String json) {
    String object = Objects.requireNonNull(json, "argumentsJson").strip();
    if (object.length() < 2
        || object.charAt(0) != '{'
        || object.charAt(object.length() - 1) != '}') {
      throw new IllegalArgumentException("tool arguments must be a JSON object");
    }
    List<JsonArgument> arguments = new java.util.ArrayList<>();
    int cursor = 1;
    while (true) {
      cursor = skipJsonWhitespace(object, cursor);
      if (cursor >= object.length() - 1) {
        return List.copyOf(arguments);
      }
      ParsedJsonString name = parseJsonString(object, cursor);
      cursor = skipJsonWhitespace(object, name.next());
      if (cursor >= object.length() || object.charAt(cursor) != ':') {
        throw new IllegalArgumentException("tool argument name must be followed by ':'");
      }
      cursor = skipJsonWhitespace(object, cursor + 1);
      int valueStart = cursor;
      int depth = 0;
      boolean inString = false;
      boolean escaped = false;
      while (cursor < object.length() - 1) {
        char current = object.charAt(cursor);
        if (inString) {
          if (escaped) {
            escaped = false;
          } else if (current == '\\') {
            escaped = true;
          } else if (current == '"') {
            inString = false;
          }
        } else if (current == '"') {
          inString = true;
        } else if (current == '{' || current == '[') {
          depth++;
        } else if (current == '}' || current == ']') {
          if (depth == 0) {
            break;
          }
          depth--;
        } else if (current == ',' && depth == 0) {
          break;
        }
        cursor++;
      }
      String rawValue = object.substring(valueStart, cursor).strip();
      if (rawValue.isEmpty()) {
        throw new IllegalArgumentException("tool argument value must not be empty");
      }
      String display = rawValue.charAt(0) == '"' ? parseJsonString(rawValue, 0).value() : rawValue;
      arguments.add(new JsonArgument(name.value(), display));
      cursor = skipJsonWhitespace(object, cursor);
      if (cursor < object.length() - 1 && object.charAt(cursor) == ',') {
        cursor++;
      } else if (cursor < object.length() - 1) {
        throw new IllegalArgumentException("tool arguments must be separated by ','");
      }
    }
  }

  private static ParsedJsonString parseJsonString(String json, int start) {
    if (start >= json.length() || json.charAt(start) != '"') {
      throw new IllegalArgumentException("expected a JSON string");
    }
    StringBuilder value = new StringBuilder();
    for (int index = start + 1; index < json.length(); index++) {
      char current = json.charAt(index);
      if (current == '"') {
        return new ParsedJsonString(value.toString(), index + 1);
      } else if (current == '\\') {
        if (++index >= json.length()) {
          throw new IllegalArgumentException("unterminated JSON escape");
        }
        char escape = json.charAt(index);
        if (escape == 'u') {
          if (index + 4 >= json.length()) {
            throw new IllegalArgumentException("incomplete JSON unicode escape");
          }
          int codeUnit = 0;
          for (int digitIndex = 1; digitIndex <= 4; digitIndex++) {
            int digit = Character.digit(json.charAt(index + digitIndex), 16);
            if (digit < 0) {
              throw new IllegalArgumentException("invalid JSON unicode escape");
            }
            codeUnit = (codeUnit << 4) | digit;
          }
          value.append((char) codeUnit);
          index += 4;
        } else {
          value.append(
              switch (escape) {
                case '"' -> '"';
                case '\\' -> '\\';
                case '/' -> '/';
                case 'b' -> '\b';
                case 'f' -> '\f';
                case 'n' -> '\n';
                case 'r' -> '\r';
                case 't' -> '\t';
                default -> throw new IllegalArgumentException("invalid JSON escape");
              });
        }
      } else {
        value.append(current);
      }
    }
    throw new IllegalArgumentException("unterminated JSON string");
  }

  private static int skipJsonWhitespace(String json, int start) {
    int cursor = start;
    while (cursor < json.length() && Character.isWhitespace(json.charAt(cursor))) {
      cursor++;
    }
    return cursor;
  }

  private record JsonArgument(String name, String displayValue) {}

  private record ParsedJsonString(String value, int next) {}

  /** Renders the official GPT-OSS Harmony conversation protocol. */
  private static ModelPrompt renderGptOss(List<ChatMessage> messages, List<ToolSpec> tools) {
    ModelPrompt.Builder prompt = ModelPrompt.builder().control(GPT_OSS_SYSTEM);
    if (!tools.isEmpty()) {
      prompt.control("\nCalls to these tools must go to the commentary channel: 'functions'.");
    }
    prompt.control("<|end|>");

    int start = 0;
    String instructions = "";
    if (messages.getFirst().role() == ChatRole.SYSTEM) {
      instructions = messages.getFirst().text();
      start = 1;
    }
    if (!instructions.isEmpty() || !tools.isEmpty()) {
      prompt.control("<|start|>developer<|message|>");
      if (!instructions.isEmpty()) {
        prompt.control("# Instructions\n\n").text(instructions);
        if (!tools.isEmpty()) {
          prompt.control("\n\n");
        }
      }
      if (!tools.isEmpty()) {
        prompt.text(HarmonyToolRenderer.render(tools));
      }
      prompt.control("<|end|>");
    }

    for (int index = start; index < messages.size(); index++) {
      ChatMessage message = messages.get(index);
      switch (message.role()) {
        case SYSTEM ->
            throw new IllegalArgumentException(
                "GPT-OSS accepts a system instruction only at the start");
        case USER ->
            prompt.control("<|start|>user<|message|>").text(message.text()).control("<|end|>");
        case ASSISTANT -> {
          if (!message.text().isEmpty()) {
            String channel = message.hasToolCalls() ? "analysis" : "final";
            prompt
                .control("<|start|>assistant<|channel|>" + channel + "<|message|>")
                .text(message.text())
                .control("<|end|>");
          }
          for (ToolCall call : message.toolCalls()) {
            prompt
                .control("<|start|>assistant<|channel|>commentary to=functions.")
                .text(call.name())
                .control(" <|constrain|>json<|message|>")
                .text(call.argumentsJson())
                .control("<|call|>");
          }
        }
        case TOOL -> {
          if (message.name().isBlank()) {
            throw new IllegalArgumentException("GPT-OSS Harmony requires the tool-result name");
          }
          prompt
              .control("<|start|>functions.")
              .text(message.name())
              .control(" to=assistant<|channel|>commentary<|message|>")
              .text(message.text())
              .control("<|end|>");
        }
      }
    }
    return prompt.control("<|start|>assistant").build();
  }

  /** Renders the protocol used by the official Needle 2 training and inference code. */
  private static ModelPrompt renderNeedle2(List<ChatMessage> messages, List<ToolSpec> tools) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    int start = 0;
    if (messages.getFirst().role() == ChatRole.SYSTEM) {
      prompt
          .control("<|im_start|>system\n")
          .text(messages.getFirst().text())
          .control("<|im_end|>\n");
      start = 1;
    }

    boolean toolsRendered = false;
    for (int index = start; index < messages.size(); index++) {
      ChatMessage message = messages.get(index);
      switch (message.role()) {
        case SYSTEM ->
            throw new IllegalArgumentException("needle2 accepts a system turn only at the start");
        case USER, TOOL -> {
          prompt.control("<|im_start|>user\n");
          if (!toolsRendered && message.role() == ChatRole.USER) {
            appendNeedle2Tools(prompt, tools);
            prompt.control("\n");
            toolsRendered = true;
          }
          prompt.text(message.text()).control("<|im_end|>\n");
        }
        case ASSISTANT -> {
          prompt.control("<|im_start|>assistant\n<think>");
          if (!message.text().isEmpty()) {
            prompt.text(message.text());
          }
          prompt.control("</think>\n<tool_call>[");
          for (int callIndex = 0; callIndex < message.toolCalls().size(); callIndex++) {
            if (callIndex > 0) {
              prompt.control(",");
            }
            ToolCall call = message.toolCalls().get(callIndex);
            prompt
                .control("{\"name\":\"")
                .text(escapeJson(call.name()))
                .control("\",\"arguments\":")
                .text(call.argumentsJson())
                .control("}");
          }
          prompt.control("]</tool_call><|im_end|>\n");
        }
      }
    }
    return prompt.control("<|im_start|>assistant\n").build();
  }

  private static void appendNeedle2Tools(ModelPrompt.Builder prompt, List<ToolSpec> tools) {
    prompt.control("<tools>[");
    for (int index = 0; index < tools.size(); index++) {
      if (index > 0) {
        prompt.control(",");
      }
      ToolSpec tool = tools.get(index);
      prompt
          .control("{\"name\":\"")
          .text(escapeJson(tool.name()))
          .control("\",\"description\":\"")
          .text(escapeJson(tool.description()))
          .control("\",\"parameters\":")
          .text(tool.inputSchema())
          .control("}");
    }
    prompt.control("]</tools>");
  }

  /** Renders the exact tool-specialist envelope published with Hammer 2.1. */
  private static ModelPrompt renderHammer(List<ChatMessage> messages, List<ToolSpec> tools) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    int start = 0;
    String system = "You are a helpful assistant.";
    if (messages.getFirst().role() == ChatRole.SYSTEM) {
      system = messages.getFirst().text();
      start = 1;
    }
    prompt.control("<|im_start|>system\n").text(system).control("<|im_end|>\n");

    if (!tools.isEmpty()) {
      prompt
          .control("\n<|im_start|>user\n[BEGIN OF TASK INSTRUCTION]\n")
          .control(HAMMER_TASK_INSTRUCTION)
          .control("\n\n[END OF TASK INSTRUCTION]\n\n[BEGIN OF AVAILABLE_TOOLS]\n[");
      for (int index = 0; index < tools.size(); index++) {
        if (index > 0) {
          prompt.control(", ");
        }
        appendHammerTool(prompt, tools.get(index));
      }
      prompt
          .control("]\n[END OF AVAILABLE_TOOLS]\n\n\n[BEGIN OF TASK INSTRUCTION]\n")
          .control(HAMMER_FORMAT_INSTRUCTION)
          .control("\n\n[END OF TASK INSTRUCTION]\n\n<|im_end|>\n");
    }

    for (int index = start; index < messages.size(); index++) {
      ChatMessage message = messages.get(index);
      if (message.role() == ChatRole.SYSTEM) {
        throw new IllegalArgumentException("hammer accepts a system turn only at the start");
      }
      prompt.control("<|im_start|>" + message.role().templateName() + "\n");
      if (!message.text().isEmpty()) {
        prompt.text(message.text());
      }
      if (message.hasToolCalls()) {
        prompt.control("[");
        for (int callIndex = 0; callIndex < message.toolCalls().size(); callIndex++) {
          if (callIndex > 0) {
            prompt.control(", ");
          }
          ToolCall call = message.toolCalls().get(callIndex);
          prompt
              .control("{'name': '")
              .text(escapePythonSingle(call.name()))
              .control("', 'arguments': ")
              .text(jsonToPythonLiteral(call.argumentsJson()))
              .control("}");
        }
        prompt.control("]");
      }
      prompt.control("<|im_end|>\n");
    }
    return prompt.control("<|im_start|>assistant\n").build();
  }

  private static void appendHammerTool(ModelPrompt.Builder prompt, ToolSpec tool) {
    prompt
        .control("{'type': 'function', 'function': {'name': '")
        .text(escapePythonSingle(tool.name()))
        .control("', 'description': '")
        .text(escapePythonSingle(tool.description()))
        .control("', 'parameters': ")
        .text(jsonToPythonLiteral(tool.inputSchema()))
        .control("}}");
  }

  private static String escapePythonSingle(String value) {
    return value
        .replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t");
  }

  private static String jsonToPythonLiteral(String json) {
    StringBuilder python = new StringBuilder(json.length());
    boolean inString = false;
    boolean escaped = false;
    for (int index = 0; index < json.length(); index++) {
      char current = json.charAt(index);
      if (inString) {
        if (escaped) {
          if (current == '"') {
            python.append('"');
          } else {
            python.append('\\').append(current);
          }
          escaped = false;
        } else if (current == '\\') {
          escaped = true;
        } else if (current == '"') {
          python.append('\'');
          inString = false;
        } else if (current == '\'') {
          python.append("\\'");
        } else {
          python.append(current);
        }
      } else if (current == '"') {
        python.append('\'');
        inString = true;
      } else if (json.startsWith("true", index)) {
        python.append("True");
        index += "true".length() - 1;
      } else if (json.startsWith("false", index)) {
        python.append("False");
        index += "false".length() - 1;
      } else if (json.startsWith("null", index)) {
        python.append("None");
        index += "null".length() - 1;
      } else if (current == ':') {
        python.append(": ");
      } else if (current == ',') {
        python.append(", ");
      } else if (Character.isWhitespace(current)) {
        // Python's compact container representation owns spacing outside string values.
      } else {
        python.append(current);
      }
    }
    if (inString || escaped) {
      throw new IllegalArgumentException("tool JSON contains an unterminated string");
    }
    return python.toString();
  }

  /**
   * Appends one tool declaration in the OpenAI shape both families render.
   *
   * <p>The wrapper is template-owned so it stays {@code CONTROL}; the caller's name, description
   * and schema are {@code TEXT}. Schema whitespace is normalized to the spacing emitted by the
   * published templates' {@code tojson} filter, while string contents and member order remain
   * unchanged.
   */
  private static final String GRANITE_TOOLS_PREAMBLE =
      "You are a helpful assistant with access to the following tools. You may call one or more "
          + "tools to assist with the user query.\n\n"
          + "You are provided with function signatures within ";

  private static final String GRANITE_TOOLS_EPILOGUE =
      "\n\nFor each tool call, return a json object with function name and arguments within ";
  private static final String GRANITE_TOOLS_INSTRUCTION =
      ". If a tool does not exist in the provided list of tools, notify the user that you do not "
          + "have the ability to fulfill the request.";

  /**
   * Granite 4.x. The {@code <tools>} pair and the role delimiters are special tokens; {@code
   * <tool_call>} and {@code <tool_response>} are added tokens the model was trained on as single
   * ids, so all of them are control. Caller text, schemas, arguments, and results stay text.
   */
  private static ModelPrompt renderGranite(List<ChatMessage> messages, List<ToolSpec> tools) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    int start = 0;
    boolean callerSystem = messages.get(0).role() == ChatRole.SYSTEM;
    if (callerSystem || !tools.isEmpty()) {
      prompt.control("<|start_of_role|>system<|end_of_role|>");
      if (callerSystem) {
        prompt.text(messages.get(0).text());
        start = 1;
      }
      if (!tools.isEmpty()) {
        if (callerSystem) {
          prompt.text("\n\n");
        }
        prompt.text(GRANITE_TOOLS_PREAMBLE).control("<tools></tools>").text(" XML tags:\n");
        prompt.control("<tools>");
        for (ToolSpec tool : tools) {
          prompt.text("\n");
          appendToolJson(prompt, tool);
        }
        prompt.text("\n").control("</tools>");
        prompt
            .text(GRANITE_TOOLS_EPILOGUE)
            .control("<tool_call></tool_call>")
            .text(" XML tags:\n")
            .control("<tool_call>")
            .text("\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n")
            .control("</tool_call>")
            .text(GRANITE_TOOLS_INSTRUCTION);
      }
      prompt.control("<|end_of_text|>\n");
    }
    for (int index = start; index < messages.size(); index++) {
      ChatMessage message = messages.get(index);
      if (message.role() == ChatRole.TOOL) {
        boolean firstOfRun = index == start || messages.get(index - 1).role() != ChatRole.TOOL;
        boolean lastOfRun =
            index == messages.size() - 1 || messages.get(index + 1).role() != ChatRole.TOOL;
        if (firstOfRun) {
          prompt.control("<|start_of_role|>user<|end_of_role|>");
        }
        prompt.text("\n").control("<tool_response>").text("\n" + message.text() + "\n");
        prompt.control("</tool_response>");
        if (lastOfRun) {
          prompt.control("<|end_of_text|>\n");
        }
        continue;
      }
      if (message.role() == ChatRole.SYSTEM) {
        prompt.control("<|start_of_role|>system<|end_of_role|>").text(message.text());
        prompt.control("<|end_of_text|>\n");
        continue;
      }
      prompt.control("<|start_of_role|>" + message.role().templateName() + "<|end_of_role|>");
      if (!message.text().isEmpty()) {
        prompt.text(message.text());
      }
      boolean firstCall = true;
      for (ToolCall call : message.toolCalls()) {
        if (!firstCall || !message.text().isEmpty()) {
          prompt.text("\n");
        }
        firstCall = false;
        prompt
            .control("<tool_call>")
            .text("\n{\"name\": \"")
            .text(escapeJson(call.name()))
            .text("\", \"arguments\": ")
            .text(call.argumentsJson())
            .text("}\n")
            .control("</tool_call>");
      }
      prompt.control("<|end_of_text|>\n");
    }
    return prompt.control("<|start_of_role|>assistant<|end_of_role|>").build();
  }

  private static void appendToolJson(ModelPrompt.Builder prompt, ToolSpec tool) {
    prompt
        .control("{\"type\": \"function\", \"function\": {\"name\": \"")
        .text(escapeJson(tool.name()))
        .control("\", \"description\": \"")
        .text(escapeJson(tool.description()))
        .control("\", \"parameters\": ")
        .text(normalizeJsonWhitespace(tool.inputSchema()))
        .control("}}");
  }

  private static String normalizeJsonWhitespace(String json) {
    StringBuilder normalized = new StringBuilder(json.length());
    char[] containers = new char[json.length()];
    int depth = 0;
    boolean inString = false;
    boolean escaped = false;
    for (int index = 0; index < json.length(); index++) {
      char current = json.charAt(index);
      if (inString) {
        normalized.append(current);
        if (escaped) {
          escaped = false;
        } else if (current == '\\') {
          escaped = true;
        } else if (current == '"') {
          inString = false;
        }
        continue;
      }
      switch (current) {
        case '"' -> {
          inString = true;
          normalized.append(current);
        }
        case '{', '[' -> {
          containers[depth++] = current;
          normalized.append(current);
        }
        case '}' -> {
          if (depth == 0 || containers[--depth] != '{') {
            throw new IllegalArgumentException("tool schema has unbalanced JSON containers");
          }
          normalized.append(current);
        }
        case ']' -> {
          if (depth == 0 || containers[--depth] != '[') {
            throw new IllegalArgumentException("tool schema has unbalanced JSON containers");
          }
          normalized.append(current);
        }
        case ':' -> normalized.append(": ");
        case ',' -> normalized.append(", ");
        default -> {
          if (!Character.isWhitespace(current)) {
            normalized.append(current);
          }
        }
      }
    }
    if (inString || escaped || depth != 0) {
      throw new IllegalArgumentException("tool schema has incomplete JSON syntax");
    }
    return normalized.toString();
  }

  /** Escapes a value for inclusion in a JSON string literal. */
  private static String escapeJson(String value) {
    StringBuilder escaped = new StringBuilder(value.length());
    for (int index = 0; index < value.length(); index++) {
      char current = value.charAt(index);
      switch (current) {
        case '"' -> escaped.append("\\\"");
        case '\\' -> escaped.append("\\\\");
        case '\n' -> escaped.append("\\n");
        case '\r' -> escaped.append("\\r");
        case '\t' -> escaped.append("\\t");
        default -> {
          if (current < 0x20) {
            escaped.append(String.format("\\u%04x", (int) current));
          } else {
            escaped.append(current);
          }
        }
      }
    }
    return escaped.toString();
  }

  private static List<ChatMessage> validated(List<ChatMessage> messages) {
    Objects.requireNonNull(messages, "messages");
    if (messages.isEmpty()) {
      throw new IllegalArgumentException("messages must not be empty");
    }
    return List.copyOf(messages);
  }

  private static ModelPrompt renderRaw(List<ChatMessage> messages) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    for (int index = 0; index < messages.size(); index++) {
      if (index > 0) {
        prompt.control("\n");
      }
      prompt.text(messages.get(index).text());
    }
    return prompt.build();
  }

  private static ModelPrompt renderChatMl(
      List<ChatMessage> messages, String prefix, String assistantPrefix) {
    ModelPrompt.Builder prompt = ModelPrompt.builder().control(prefix);
    for (ChatMessage message : messages) {
      prompt
          .control("<|im_start|>" + message.role().templateName() + "\n")
          .text(message.text())
          .control("<|im_end|>\n");
    }
    return prompt.control("<|im_start|>assistant\n" + assistantPrefix).build();
  }

  private static ModelPrompt renderZephyr(List<ChatMessage> messages) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    for (ChatMessage message : messages) {
      prompt
          .control("<|" + message.role().templateName() + "|>\n")
          .text(message.text())
          .control("</s>\n");
    }
    return prompt.control("<|assistant|>").build();
  }

  private static ModelPrompt renderLlama3(List<ChatMessage> messages) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    for (ChatMessage message : messages) {
      prompt
          .control("<|start_header_id|>" + message.role().templateName() + "<|end_header_id|>\n\n")
          .text(message.text().strip())
          .control("<|eot_id|>");
    }
    return prompt.control("<|start_header_id|>assistant<|end_header_id|>\n\n").build();
  }

  /** Renders Meta's MobileMoE header protocol, which is distinct from the Llama 3 protocol. */
  private static ModelPrompt renderMobileMoe(List<ChatMessage> messages) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    for (ChatMessage message : messages) {
      prompt
          .control("<|header_start|>" + message.role().templateName() + "<|header_end|>\n\n")
          .text(message.text())
          .control("<|eot|>");
    }
    return prompt.control("<|header_start|>assistant<|header_end|>\n\n").build();
  }

  private static ModelPrompt renderGemma(List<ChatMessage> messages) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    boolean pendingUser = false;
    for (ChatMessage message : messages) {
      if (message.role() == ChatRole.ASSISTANT) {
        if (pendingUser) {
          prompt.control("<end_of_turn>\n");
          pendingUser = false;
        }
        prompt
            .control("<start_of_turn>model\n")
            .text(message.text().strip())
            .control("<end_of_turn>\n");
      } else {
        if (pendingUser) {
          prompt.control("\n\n");
        } else {
          prompt.control("<start_of_turn>user\n");
        }
        prompt.text(message.text().strip());
        pendingUser = true;
      }
    }
    if (pendingUser) {
      prompt.control("<end_of_turn>\n");
    }
    return prompt.control("<start_of_turn>model\n").build();
  }

  private static ModelPrompt renderGemma4(List<ChatMessage> messages) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    for (int index = 0; index < messages.size(); index++) {
      ChatMessage message = messages.get(index);
      String role =
          switch (message.role()) {
            case SYSTEM -> {
              if (index != 0) {
                throw new IllegalArgumentException("Gemma 4 system message must be first");
              }
              yield "system";
            }
            case USER -> "user";
            case ASSISTANT -> "model";
            case TOOL ->
                throw new IllegalArgumentException(
                    "Gemma 4 text chat template does not support role " + message.role());
          };
      prompt.control("<|turn>" + role + "\n").text(message.text().strip()).control("<turn|>\n");
    }
    return prompt.control("<|turn>model\n<|channel>thought\n<channel|>").build();
  }

  private static ModelPrompt renderPhi3(List<ChatMessage> messages) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    for (ChatMessage message : messages) {
      prompt
          .control("<|" + message.role().templateName() + "|>\n")
          .text(message.text().strip())
          .control("<|end|>\n");
    }
    return prompt.control("<|assistant|>\n").build();
  }

  private static ModelPrompt renderDeepSeek(List<ChatMessage> messages) {
    ModelPrompt.Builder prompt = ModelPrompt.builder().control(DEEPSEEK_BOS);
    boolean hasSystemMessage =
        messages.stream().anyMatch(message -> message.role() == ChatRole.SYSTEM);
    if (!hasSystemMessage) {
      prompt.text(DEEPSEEK_DEFAULT_SYSTEM).control("\n");
    }

    for (ChatMessage message : messages) {
      switch (message.role()) {
        case SYSTEM -> prompt.text(message.text());
        case USER -> prompt.control("### Instruction:\n").text(message.text()).control("\n");
        case ASSISTANT ->
            prompt.control("### Response:\n").text(message.text()).control("\n<|EOT|>\n");
        case TOOL ->
            throw new IllegalArgumentException(
                "DeepSeek Coder chat template does not support role " + message.role());
      }
    }
    return prompt.control("### Response:\n").build();
  }

  private static ModelPrompt renderH2o(List<ChatMessage> messages, String assistantPrefix) {
    ModelPrompt.Builder prompt = ModelPrompt.builder();
    for (ChatMessage message : messages) {
      switch (message.role()) {
        case USER -> prompt.control("<|prompt|>").text(message.text()).control("</s>");
        case ASSISTANT -> prompt.control("<|answer|>").text(message.text()).control("</s>");
        case SYSTEM, TOOL ->
            throw new IllegalArgumentException(
                "H2O chat template does not support role " + message.role());
      }
    }
    return prompt.control("<|answer|>" + assistantPrefix).build();
  }
}
