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

import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.runtime.chat.ChatTemplate;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Writes a synthetic growing-conversation session file (#475), sized in a model's own tokens.
 *
 * <p>The output's provenance says {@code synthetic} and records every generator parameter; the
 * session-replay report repeats that label. Recorded sessions are not produced here.
 */
final class SyntheticSessionCli {

  private static final Set<String> OPTIONS =
      Set.of(
          "model",
          "template",
          "start-tokens",
          "end-tokens",
          "turns",
          "assistant-tokens",
          "max-tokens",
          "seed",
          "output");

  private SyntheticSessionCli() {}

  static void run(String[] args) throws Exception {
    Map<String, String> values = BenchmarkCliArguments.parse(args, OPTIONS);
    PureJavaModelSource model = PureJavaModelSource.resolve(values.get("model"));
    ChatTemplate template = ChatTemplate.parse(values.getOrDefault("template", "raw"));
    SyntheticWorkload.ConversationParameters parameters =
        new SyntheticWorkload.ConversationParameters(
            BenchmarkCliArguments.integer(values, "start-tokens", 2_048),
            BenchmarkCliArguments.integer(values, "end-tokens", 32_768),
            BenchmarkCliArguments.integer(values, "turns", 8),
            BenchmarkCliArguments.integer(values, "assistant-tokens", 128),
            BenchmarkCliArguments.integer(values, "max-tokens", 128),
            Long.parseLong(values.getOrDefault("seed", "42")));
    Path output =
        Path.of(
            values.getOrDefault(
                "output", "build/reports/inference/synthetic-growing-conversation.json"));
    SessionRecording session;
    try (PureJavaBackend backend = model.load()) {
      session =
          SyntheticWorkload.growingConversation(
              backend.tokenizer(),
              template,
              parameters,
              SyntheticWorkload.DEFAULT_VOCABULARY,
              model.identity(),
              Hashing.sha256(model.artifact()));
    }
    session.write(output);
    System.out.printf(
        Locale.ROOT,
        "SYNTHETIC session: %d turns, prompt tokens %s%nwritten: %s%n",
        session.turns().size(),
        session.turns().stream().map(SessionRecording.Turn::recordedPromptTokens).toList(),
        output.toAbsolutePath());
  }
}
