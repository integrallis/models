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
package com.integrallis.models.rag;

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.runtime.chat.ChatMessage;
import com.integrallis.models.runtime.chat.ChatTemplate;
import com.integrallis.models.runtime.chat.GraniteDocumentsPrompt;
import java.util.List;
import java.util.Locale;

/** Explicit prompt envelopes used to keep native and pure-Java requests byte-identical. */
public enum RagPromptTemplate {
  RAW("raw"),
  FLINT("flint"),
  CHATML("chatml"),
  CHATML_DIRECT("chatml-direct"),
  CHATML_ANSWER("chatml-answer"),
  CHATML_NO_THINK("chatml-no-think"),
  EDGEROCK("edgerock"),
  ZEPHYR("zephyr"),
  LLAMA3("llama3"),
  MISTRAL("mistral"),
  MOBILE_MOE("mobilemoe"),
  GEMMA("gemma"),
  GEMMA4("gemma4"),
  GEMMA4_ANSWER("gemma4-answer"),
  PHI3("phi3"),
  DEEPSEEK("deepseek"),
  DEEPSEEK_V2("deepseek-v2"),
  H2O("h2o"),
  H2O_DIRECT("h2o-direct"),
  MINICPM5_NO_THINK("minicpm5-no-think"),
  GRANITE("granite"),
  GRANITE_DOCUMENTS("granite-documents"),
  // Muse Glimmer 1.5's own template, rendered by ChatTemplate so the bench and the runtime cannot
  // drift. The answer form opens the final message to the user, so a fixed output budget is spent
  // on the answer rather than on xhigh reasoning (experiments/muse-glimmer-template/README.md).
  MUSE_GLIMMER("muse-glimmer"),
  MUSE_GLIMMER_ANSWER("muse-glimmer-answer");

  private final String id;

  RagPromptTemplate(String id) {
    this.id = id;
  }

  /** Stable report and CLI identifier. */
  public String id() {
    return id;
  }

  /** Applies this model-facing envelope to the canonical RAG prompt. */
  public String apply(String prompt) {
    return applyPrompt(prompt).text();
  }

  /** Applies a single-turn envelope while preserving trusted template-token boundaries. */
  public ModelPrompt applyPrompt(String prompt) {
    ModelPrompt.Builder result = ModelPrompt.builder();
    return switch (this) {
      case RAW -> result.text(prompt).build();
      case FLINT -> ChatTemplate.FLINT.render(List.of(ChatMessage.user(prompt)));
      case MISTRAL -> ChatTemplate.MISTRAL.render(List.of(ChatMessage.user(prompt)));
      case MUSE_GLIMMER -> ChatTemplate.MUSE_GLIMMER.render(List.of(ChatMessage.user(prompt)));
      case MUSE_GLIMMER_ANSWER ->
          ChatTemplate.MUSE_GLIMMER_ANSWER.render(List.of(ChatMessage.user(prompt)));
      case CHATML ->
          result
              .control("<|im_start|>user\n")
              .text(prompt)
              .control("<|im_end|>\n<|im_start|>assistant\n")
              .build();
      case CHATML_DIRECT ->
          result
              .control("<|im_start|>user\n")
              .text(prompt)
              .control("<|im_end|>\n<|im_start|>assistant\n")
              .text("The context states that ")
              .build();
      case CHATML_ANSWER ->
          result
              .control("<|im_start|>user\n")
              .text(prompt)
              .control("<|im_end|>\n<|im_start|>assistant\n")
              .text("Answer: ")
              .build();
      case CHATML_NO_THINK ->
          result
              .control("<|im_start|>user\n")
              .text(prompt)
              .control("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
              .build();
      // EdgeRock's own envelope, from Modelfile.Q4_K_M in hkust-aaron/EdgeRock-4B-GGUF: the
      // assistant turn is OPENED into a thinking block. CHATML_NO_THINK above closes an empty one,
      // which instructs the opposite, and CHATML leaves the choice to the model, so neither is the
      // template the publisher ships. This enum is separate from ChatTemplate and the benchmark
      // parses prompt templates through it, so adding the value there alone left --prompt-template
      // edgerock rejected at argument parsing.
      case EDGEROCK ->
          result
              .control("<|im_start|>user\n")
              .text(prompt)
              .control("<|im_end|>\n<|im_start|>assistant\n<think>\n")
              .build();
      case ZEPHYR ->
          result.control("<|user|>\n").text(prompt).control("</s>\n<|assistant|>").build();
      case LLAMA3 ->
          result
              .control("<|start_header_id|>user<|end_header_id|>\n\n")
              .text(prompt.strip())
              .control("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
              .build();
      case MOBILE_MOE ->
          result
              .control("<|header_start|>user<|header_end|>\n\n")
              .text(prompt)
              .control("<|eot|><|header_start|>assistant<|header_end|>\n\n")
              .build();
      case GEMMA ->
          result
              .control("<start_of_turn>user\n")
              .text(prompt.strip())
              .control("<end_of_turn>\n<start_of_turn>model\n")
              .build();
      case GEMMA4, GEMMA4_ANSWER -> {
        result
            .control("<|turn>user\n")
            .text(prompt.strip())
            .control("<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        if (this == GEMMA4_ANSWER) {
          result.text("Answer: ");
        }
        yield result.build();
      }
      case PHI3 ->
          result
              .control("<|user|>\n")
              .text(prompt.strip())
              .control("<|end|>\n<|assistant|>\n")
              .build();
      case DEEPSEEK ->
          result.control("### Instruction:\n").text(prompt).control("\n### Response:\n").build();
      // DeepSeek-V2 and later replaced the "### Instruction:" format with User:/Assistant: turns.
      // Kept as a separate template rather than a change to DEEPSEEK: the V1 coder models are
      // already qualified against the older format and their greedy oracles are pinned on it, so
      // editing DEEPSEEK in place would silently change evidence that has already been published.
      //
      // Transcribed from the published GGUF's own tokenizer.chat_template, which for
      // DeepSeek-Coder-V2-Lite-Instruct is:
      //   {{ bos_token }} ... {{ 'User: ' + content + '\n\n' }} ... {{ 'Assistant: ' + ... }}
      //
      // Prompting a V2 model with the V1 markers is not a subtle degradation. On 2026-09-29 it
      // produced "###" repeated for whole completions -- the model continuing the pattern it was
      // shown -- which looked exactly like a broken decoder until the template was read.
      case DEEPSEEK_V2 ->
          result.control("User: ").text(prompt.strip()).control("\n\nAssistant:").build();
      case H2O ->
          result.control("<|prompt|>").text(prompt.strip()).control("</s><|answer|>").build();
      case H2O_DIRECT ->
          result
              .control("<|prompt|>")
              .text(prompt.strip())
              .control("</s><|answer|>")
              .text("The context states that ")
              .build();
      case MINICPM5_NO_THINK ->
          result
              .control("<s><|im_start|>user\n")
              .text(prompt)
              .control("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
              .build();
      case GRANITE, GRANITE_DOCUMENTS ->
          result
              .control("<|start_of_role|>user<|end_of_role|>")
              .text(prompt)
              .control("<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>")
              .build();
    };
  }

  /** Applies a role-aware envelope while retaining legacy prompt bytes for single-turn profiles. */
  public String apply(String systemPrompt, String userPrompt) {
    return applyPrompt(systemPrompt, userPrompt).text();
  }

  /** Applies a role-aware envelope while preserving trusted template-token boundaries. */
  public ModelPrompt applyPrompt(String systemPrompt, String userPrompt) {
    ModelPrompt.Builder result = ModelPrompt.builder();
    return switch (this) {
      case FLINT ->
          ChatTemplate.FLINT.render(
              List.of(ChatMessage.system(systemPrompt), ChatMessage.user(userPrompt)));
      case MISTRAL ->
          ChatTemplate.MISTRAL.render(
              List.of(ChatMessage.system(systemPrompt), ChatMessage.user(userPrompt)));
      case MUSE_GLIMMER ->
          ChatTemplate.MUSE_GLIMMER.render(
              List.of(ChatMessage.system(systemPrompt), ChatMessage.user(userPrompt)));
      case MUSE_GLIMMER_ANSWER ->
          ChatTemplate.MUSE_GLIMMER_ANSWER.render(
              List.of(ChatMessage.system(systemPrompt), ChatMessage.user(userPrompt)));
      case RAW -> result.text(systemPrompt).text(userPrompt).build();
      case CHATML, CHATML_DIRECT, CHATML_ANSWER, CHATML_NO_THINK, EDGEROCK -> {
        result
            .control("<|im_start|>system\n")
            .text(systemPrompt.stripTrailing())
            .control("<|im_end|>\n<|im_start|>user\n")
            .text(userPrompt)
            .control("<|im_end|>\n<|im_start|>assistant\n");
        if (this == CHATML_DIRECT) {
          result.text("The context states that ");
        } else if (this == CHATML_ANSWER) {
          result.text("Answer: ");
        } else if (this == CHATML_NO_THINK) {
          result.control("<think>\n\n</think>\n\n");
        } else if (this == EDGEROCK) {
          result.control("<think>\n");
        }
        yield result.build();
      }
      case ZEPHYR ->
          result
              .control("<|system|>\n")
              .text(systemPrompt.stripTrailing())
              .control("</s>\n<|user|>\n")
              .text(userPrompt)
              .control("</s>\n<|assistant|>")
              .build();
      case LLAMA3 ->
          result
              .control("<|start_header_id|>system<|end_header_id|>\n\n")
              .text(systemPrompt.strip())
              .control("<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n")
              .text(userPrompt.strip())
              .control("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
              .build();
      case MOBILE_MOE ->
          result
              .control("<|header_start|>system<|header_end|>\n\n")
              .text(systemPrompt)
              .control("<|eot|><|header_start|>user<|header_end|>\n\n")
              .text(userPrompt)
              .control("<|eot|><|header_start|>assistant<|header_end|>\n\n")
              .build();
      case GEMMA ->
          result
              .control("<start_of_turn>user\n")
              .text(systemPrompt.strip())
              .text("\n\n")
              .text(userPrompt.strip())
              .control("<end_of_turn>\n<start_of_turn>model\n")
              .build();
      case GEMMA4, GEMMA4_ANSWER -> {
        result
            .control("<|turn>system\n")
            .text(systemPrompt.strip())
            .control("<turn|>\n<|turn>user\n")
            .text(userPrompt.strip())
            .control("<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        if (this == GEMMA4_ANSWER) {
          result.text("Answer: ");
        }
        yield result.build();
      }
      case PHI3 ->
          result
              .control("<|system|>\n")
              .text(systemPrompt.strip())
              .control("<|end|>\n<|user|>\n")
              .text(userPrompt.strip())
              .control("<|end|>\n<|assistant|>\n")
              .build();
      case DEEPSEEK ->
          result
              .control("### Instruction:\n")
              .text(systemPrompt.stripTrailing())
              .text("\n\n")
              .text(userPrompt)
              .control("\n### Response:\n")
              .build();
      // The system prompt joins the user turn rather than getting a turn of its own: this model's
      // own chat template renders a system message as bare text before the first "User: ", with no
      // marker of its own.
      case DEEPSEEK_V2 ->
          result
              .control("User: ")
              .text(systemPrompt.stripTrailing())
              .text("\n\n")
              .text(userPrompt.strip())
              .control("\n\nAssistant:")
              .build();
      case H2O, H2O_DIRECT -> {
        result
            .control("<|prompt|>")
            .text(systemPrompt.strip())
            .text("\n\n")
            .text(userPrompt.strip())
            .control("</s><|answer|>");
        if (this == H2O_DIRECT) {
          result.text("The context states that ");
        }
        yield result.build();
      }
      case MINICPM5_NO_THINK ->
          result
              .control("<s><|im_start|>system\n")
              .text(systemPrompt.stripTrailing())
              .control("<|im_end|>\n<|im_start|>user\n")
              .text(userPrompt)
              .control("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
              .build();
      // Granite 4.x: role markers are single tokens, message text is passed through untouched, and
      // every turn closes with <|end_of_text|> plus a newline (byte-identical to the Transformers
      // chat template, see ChatTemplate.GRANITE).
      case GRANITE, GRANITE_DOCUMENTS ->
          result
              .control("<|start_of_role|>system<|end_of_role|>")
              .text(systemPrompt)
              .control("<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>")
              .text(userPrompt)
              .control("<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>")
              .build();
    };
  }

  /**
   * Applies the envelope to a grounded request whose evidence is known separately.
   *
   * <p>Every template but {@link #GRANITE_DOCUMENTS} renders the canonical text request, so the
   * bytes are those of {@link #applyPrompt(String, String)}. {@code granite-documents} instead
   * places the evidence in the Granite 4.x {@code <documents>} block of the system turn, after the
   * harness instructions, and sends the bare question as the user turn: the input format the model
   * was trained on. Each document keeps its citation id and title on the first line of its text so
   * the citation contract is unchanged.
   */
  public ModelPrompt applyGroundedPrompt(
      String instructions, List<GroundingDocument> evidence, String question, String request) {
    if (this != GRANITE_DOCUMENTS) {
      return applyPrompt(instructions, request);
    }
    List<String> documents =
        evidence.stream()
            .map(document -> "[" + document.id() + "] " + document.title() + "\n" + document.text())
            .toList();
    ModelPrompt.Builder builder =
        GraniteDocumentsPrompt.appendSystem(ModelPrompt.builder(), documents, instructions.strip());
    GraniteDocumentsPrompt.appendTurn(builder, "user", question);
    return GraniteDocumentsPrompt.finish(builder);
  }

  /** Resolves a CLI identifier. */
  public static RagPromptTemplate parse(String value) {
    for (RagPromptTemplate template : values()) {
      if (template.id.equals(value.toLowerCase(Locale.ROOT))) {
        return template;
      }
    }
    throw new IllegalArgumentException(
        "prompt-template must be one of raw, flint, chatml, chatml-direct, chatml-answer, "
            + "chatml-no-think, zephyr, llama3, mobilemoe, gemma, gemma4, gemma4-answer, phi3, "
            + "deepseek, "
            + "deepseek-v2, h2o, "
            + "h2o-direct, minicpm5-no-think, granite, granite-documents, muse-glimmer, "
            + "muse-glimmer-answer");
  }
}
