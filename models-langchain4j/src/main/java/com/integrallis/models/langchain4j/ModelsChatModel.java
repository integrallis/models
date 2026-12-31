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
package com.integrallis.models.langchain4j;

import com.integrallis.models.api.AuxiliaryTextGenerationModel;
import com.integrallis.models.api.BackendDiagnostics;
import com.integrallis.models.api.GenerationUsage;
import com.integrallis.models.api.InferenceBackend;
import com.integrallis.models.api.ModelGenerationException;
import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.StopReason;
import com.integrallis.models.api.TextGenerationModel;
import com.integrallis.models.api.TokenStream;
import com.integrallis.models.api.ToolCall;
import com.integrallis.models.api.ToolSpec;
import com.integrallis.models.runtime.ActivatedToolModel;
import com.integrallis.models.runtime.ConstrainedTextGenerationModel;
import com.integrallis.models.runtime.RuntimeTextGenerationModel;
import com.integrallis.models.runtime.SharedToolTurn;
import com.integrallis.models.runtime.TokenConstraint;
import com.integrallis.models.runtime.chat.ChatTemplate;
import com.integrallis.models.runtime.chat.ToolCallScanner;
import com.integrallis.models.runtime.chat.ToolSpecSelector;
import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.output.FinishReason;
import dev.langchain4j.model.output.TokenUsage;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;

/** LangChain4J {@link ChatModel} backed by the models runtime generation loop. */
public final class ModelsChatModel implements ChatModel, AutoCloseable {
  private final TextGenerationModel model;
  private final ChatTemplate template;
  private final SamplingOptions defaults;
  private final ToolSpecSelector toolSelector;
  private final ActivatedTurnRegistry activatedTurns = new ActivatedTurnRegistry();

  public ModelsChatModel(InferenceBackend backend) {
    this(new RuntimeTextGenerationModel(backend));
  }

  public ModelsChatModel(InferenceBackend backend, SamplingOptions defaults) {
    this(new RuntimeTextGenerationModel(backend), defaults);
  }

  public ModelsChatModel(TextGenerationModel model) {
    this(model, SamplingOptions.builder().build());
  }

  public ModelsChatModel(TextGenerationModel model, SamplingOptions defaults) {
    this(model, ChatTemplate.RAW, defaults);
  }

  public ModelsChatModel(
      InferenceBackend backend, ChatTemplate template, SamplingOptions defaults) {
    this(new RuntimeTextGenerationModel(backend), template, defaults);
  }

  public ModelsChatModel(
      TextGenerationModel model, ChatTemplate template, SamplingOptions defaults) {
    this.model = Objects.requireNonNull(model, "model");
    this.template = Objects.requireNonNull(template, "template");
    this.defaults = Objects.requireNonNull(defaults, "defaults");
    this.toolSelector =
        model instanceof AuxiliaryTextGenerationModel auxiliary
                && auxiliary.supportsContrastiveEncoding()
            ? new ToolSpecSelector(auxiliary)
            : null;
  }

  /** Returns the execution decisions selected by the wrapped backend. */
  public BackendDiagnostics diagnostics() {
    return model.diagnostics();
  }

  /**
   * Whether this model can take part in tool calling.
   *
   * <p>A trained tool format is necessary; schema-aware recovery handles both JSON and MiniCPM5's
   * tagged arguments once a request declares its tools.
   */
  public boolean supportsTools() {
    return template.canParseToolCallsWithSchemas();
  }

  @Override
  public ChatResponse doChat(ChatRequest request) {
    Objects.requireNonNull(request, "request");
    List<ToolSpec> tools = selectedTools(request, LangChain4jChatRequestMapper.tools(request));
    boolean toolsDeclared = !tools.isEmpty();
    ModelPrompt prompt = LangChain4jChatRequestMapper.prompt(request, template, tools);
    SamplingOptions requested = LangChain4jChatRequestMapper.options(request, defaults);
    if (model instanceof ActivatedToolModel activatedModel && toolsDeclared) {
      ActivatedTurnRegistry.PendingTurn pending = activatedTurns.take(request);
      return pending == null
          ? beginActivatedTurn(activatedModel, prompt, requested, tools)
          : continueActivatedTurn(pending, prompt, requested, tools);
    }
    GenerationOutput generated = generate(prompt, requested, tools);

    // Without declared tools, output that merely resembles a call is ordinary text.
    ToolCallScanner.Result scan =
        toolsDeclared
            ? ToolCallScanner.scan(generated.text(), template.toolSyntax(), tools)
            : ToolCallScanner.Result.plainText(generated.text());
    if (!scan.hasCalls()) {
      var response =
          ChatResponse.builder()
              .aiMessage(AiMessage.from(scan.content()))
              .finishReason(LangChain4jFinishReasons.of(generated.stopReason()))
              .modelName(model.modelName());
      addUsage(response, generated.usage());
      return response.build();
    }

    List<ToolExecutionRequest> requests = new ArrayList<>(scan.toolCalls().size());
    for (ToolCall call : scan.toolCalls()) {
      requests.add(
          ToolExecutionRequest.builder()
              .id(call.id())
              .name(call.name())
              .arguments(call.argumentsJson())
              .build());
    }
    // LangChain4j drives its tool loop off the finish reason; Spring AI 2.0 keys on the message
    // carrying calls instead, so this has to be set explicitly here and not there.
    var response =
        ChatResponse.builder()
            .aiMessage(new AiMessage(scan.content(), requests))
            .finishReason(FinishReason.TOOL_EXECUTION)
            .modelName(model.modelName());
    addUsage(response, generated.usage());
    return response.build();
  }

  private ChatResponse beginActivatedTurn(
      ActivatedToolModel activatedModel,
      ModelPrompt prompt,
      SamplingOptions options,
      List<ToolSpec> tools) {
    return selectActivatedTurn(activatedModel.openToolTurn(prompt), prompt, options, tools);
  }

  private ChatResponse continueActivatedTurn(
      ActivatedTurnRegistry.PendingTurn pending,
      ModelPrompt prompt,
      SamplingOptions options,
      List<ToolSpec> tools) {
    SharedToolTurn previous = pending.turn;
    SharedToolTurn next;
    try {
      next = previous.continueToolSelection(prompt);
    } finally {
      previous.close();
    }
    return selectActivatedTurn(next, prompt, options, tools);
  }

  private ChatResponse selectActivatedTurn(
      SharedToolTurn turn, ModelPrompt prompt, SamplingOptions options, List<ToolSpec> tools) {
    boolean retained = false;
    try {
      TokenConstraint constraint = toolConstraint(tools).orElseGet(TokenConstraint::unrestricted);
      String output = turn.generateToolCall(options, constraint);
      GenerationUsage usage = turn.toolMetrics().available() ? turn.toolMetrics().usage() : null;
      ToolCallScanner.Result scan = ToolCallScanner.scan(output, template.toolSyntax(), tools);
      if (!scan.hasCalls()) {
        String baseOutput = turn.generateBaseResponse(prompt, options);
        GenerationUsage baseUsage =
            turn.responseMetrics().available() ? turn.responseMetrics().usage() : null;
        return textResponse(
            baseOutput,
            combineUsage(usage, baseUsage),
            turn.responseMetrics().stopReason().orElse(null));
      }

      List<ToolExecutionRequest> requests = activatedTurns.retain(turn, toolRequests(scan));
      retained = true;
      return toolResponse(scan.content(), requests, usage);
    } finally {
      if (!retained) {
        turn.close();
      }
    }
  }

  private ChatResponse textResponse(String text, GenerationUsage usage, StopReason stopReason) {
    var response =
        ChatResponse.builder()
            .aiMessage(AiMessage.from(text))
            .finishReason(LangChain4jFinishReasons.of(stopReason))
            .modelName(model.modelName());
    addUsage(response, usage);
    return response.build();
  }

  private ChatResponse toolResponse(
      String content, List<ToolExecutionRequest> requests, GenerationUsage usage) {
    var response =
        ChatResponse.builder()
            .aiMessage(new AiMessage(content, requests))
            .finishReason(FinishReason.TOOL_EXECUTION)
            .modelName(model.modelName());
    addUsage(response, usage);
    return response.build();
  }

  private static List<ToolExecutionRequest> toolRequests(ToolCallScanner.Result scan) {
    List<ToolExecutionRequest> requests = new ArrayList<>(scan.toolCalls().size());
    for (ToolCall call : scan.toolCalls()) {
      requests.add(
          ToolExecutionRequest.builder()
              .id(call.id())
              .name(call.name())
              .arguments(call.argumentsJson())
              .build());
    }
    return List.copyOf(requests);
  }

  private GenerationOutput generate(
      ModelPrompt prompt, SamplingOptions options, List<ToolSpec> tools) {
    StringBuilder output = new StringBuilder();
    AtomicReference<GenerationUsage> usage = new AtomicReference<>();
    AtomicReference<StopReason> stopReason = new AtomicReference<>();
    AtomicReference<Throwable> failure = new AtomicReference<>();
    TokenStream stream =
        new TokenStream() {
          @Override
          public void onToken(String token) {
            output.append(token);
          }

          @Override
          public void onComplete() {}

          @Override
          public void onComplete(GenerationUsage completedUsage) {
            usage.set(completedUsage);
          }

          @Override
          public void onComplete(GenerationUsage completedUsage, StopReason completedReason) {
            usage.set(completedUsage);
            stopReason.set(completedReason);
          }

          @Override
          public void onError(Throwable generationFailure) {
            failure.compareAndSet(null, generationFailure);
          }
        };
    Optional<TokenConstraint> constraint = toolConstraint(tools);
    // The user-visible part only: a reasoning family's private messages never reach the response.
    TokenStream visible = template.visibleTokens(stream);
    if (constraint.isPresent()) {
      ((ConstrainedTextGenerationModel) model).generate(prompt, options, visible, constraint.get());
    } else {
      model.generate(prompt, options, visible);
    }
    throwFailure(failure.get());
    return new GenerationOutput(output.toString(), usage.get(), stopReason.get());
  }

  private static void addUsage(ChatResponse.Builder response, GenerationUsage usage) {
    if (usage != null) {
      response.tokenUsage(
          new TokenUsage(usage.promptTokens(), usage.completionTokens(), usage.totalTokens()));
    }
  }

  private static GenerationUsage combineUsage(GenerationUsage first, GenerationUsage second) {
    if (first == null) {
      return second;
    }
    if (second == null) {
      return first;
    }
    return new GenerationUsage(
        Math.addExact(first.promptTokens(), second.promptTokens()),
        Math.addExact(first.completionTokens(), second.completionTokens()));
  }

  private static void throwFailure(Throwable failure) {
    if (failure instanceof RuntimeException runtimeFailure) {
      throw runtimeFailure;
    }
    if (failure instanceof Error error) {
      throw error;
    }
    if (failure != null) {
      throw new ModelGenerationException("text generation failed", failure);
    }
  }

  private Optional<TokenConstraint> toolConstraint(List<ToolSpec> tools) {
    if (tools.isEmpty() || !(model instanceof ConstrainedTextGenerationModel constrainedModel)) {
      return Optional.empty();
    }
    return LangChain4jToolCallConstraint.compile(
        constrainedModel.tokenizer(),
        template.toolSyntax(),
        tools,
        model instanceof ActivatedToolModel activatedModel
            ? activatedModel.toolAbstentionOutputs()
            : List.of());
  }

  private List<ToolSpec> selectedTools(ChatRequest request, List<ToolSpec> tools) {
    if (toolSelector == null || tools.size() <= ToolSpecSelector.DEFAULT_TOOL_LIMIT) {
      return tools;
    }
    return toolSelector.select(LangChain4jChatRequestMapper.latestUserText(request), tools);
  }

  private record GenerationOutput(String text, GenerationUsage usage, StopReason stopReason) {}

  @Override
  public void close() {
    activatedTurns.close();
    model.close();
  }
}
