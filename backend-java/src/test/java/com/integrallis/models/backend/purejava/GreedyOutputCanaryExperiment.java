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
package com.integrallis.models.backend.purejava;

import com.integrallis.models.api.Tokenizer;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureDescriptor;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRegistry;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.stream.Collectors;

/**
 * Greedy token outputs of a small generative model on a fixed prompt set, for the canary's
 * token-exact regression against the released artifact (#477).
 *
 * <p>The decode is the greedy path {@code GenerationLoop} takes at temperature zero: one prefill of
 * the prompt, the argmax of its logits, then one {@code forwardTransient} per emitted token until
 * an end-of-generation token or the token budget. It uses only {@code models-api} calls that every
 * release since 0.5.x carries, because the canary runs this class on the released jars too. It
 * prints the token ids, one array per prompt, and their SHA-256.
 */
public final class GreedyOutputCanaryExperiment {
  private static final String DEFAULT_FIXTURE_ID = "qwen3_0_6b_q4_0";
  private static final List<String> PROMPTS =
      List.of(
          "The capital of France is",
          "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
          "Question: Why is the sky blue?\nAnswer:");

  private GreedyOutputCanaryExperiment() {}

  public static void main(String[] args) throws Exception {
    int tokens = args.length > 0 ? Integer.parseInt(args[0]) : 24;
    if (tokens < 1) {
      throw new IllegalArgumentException("tokens must be positive");
    }
    String fixtureId = System.getProperty("models.canary.generation.fixtureId", DEFAULT_FIXTURE_ID);
    ModelFixtureDescriptor fixture =
        ModelFixtureRegistry.fromClasspath().descriptors().stream()
            .filter(candidate -> fixtureId.equals(candidate.id()))
            .findFirst()
            .orElseThrow(() -> new IllegalArgumentException("unknown fixture: " + fixtureId));
    // Small KV cache: the prompts are short, and the canary runs this in a 2 GiB heap.
    System.setProperty("models.purejava.maxContextLength", "256");

    List<List<Integer>> outputs = new ArrayList<>();
    try (PureJavaBackend backend = PureJavaBackend.load(fixture.localPath().orElseThrow())) {
      Tokenizer tokenizer = backend.tokenizer();
      for (String prompt : PROMPTS) {
        int[] promptTokens = tokenizer.encode(prompt);
        backend.reset();
        float[] logits = backend.prefill(promptTokens, 0);
        List<Integer> generated = new ArrayList<>();
        int position = promptTokens.length;
        for (int step = 0; step < tokens; step++) {
          int next = argmax(logits);
          generated.add(next);
          if (tokenizer.isEndOfGeneration(next) || step + 1 == tokens) {
            break;
          }
          logits = backend.forwardTransient(next, position++);
        }
        outputs.add(generated);
      }
    }
    String rendered =
        outputs.stream()
            .map(
                output ->
                    output.stream().map(String::valueOf).collect(Collectors.joining(",", "[", "]")))
            .collect(Collectors.joining(",", "[", "]"));
    String sha256 =
        HexFormat.of()
            .formatHex(
                MessageDigest.getInstance("SHA-256")
                    .digest(rendered.getBytes(StandardCharsets.UTF_8)));
    System.out.printf(
        "{%n  \"model\": \"%s\",%n  \"artifactSha256\": \"%s\",%n  \"tokens\": %d,%n"
            + "  \"outputs\": %s,%n  \"outputSha256\": \"%s\"%n}%n",
        fixture.displayName(), fixture.sha256().orElseThrow(), tokens, rendered, sha256);
  }

  private static int argmax(float[] logits) {
    int best = 0;
    for (int index = 1; index < logits.length; index++) {
      if (logits[index] > logits[best]) {
        best = index;
      }
    }
    return best;
  }
}
