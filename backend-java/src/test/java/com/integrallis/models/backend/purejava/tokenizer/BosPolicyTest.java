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
package com.integrallis.models.backend.purejava.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.backend.purejava.gguf.GgufMetadata;
import com.integrallis.models.backend.purejava.gguf.GgufMetadataValue;
import com.integrallis.models.backend.purejava.gguf.GgufValueType;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * When a byte-level BPE tokenizer adds a leading BOS (architecture parity, 2026-11-30).
 *
 * <p>Raw text follows llama.cpp ({@code src/llama-vocab.cpp}, revision recorded in
 * experiments/architecture-parity/oracle-build.txt): an explicit {@code
 * tokenizer.ggml.add_bos_token} wins; otherwise BPE adds one only for the pre-tokenizer types
 * llama.cpp lists. A model whose own chat template opens with {@code bos_token} owns that BOS in
 * its envelope, so a template-rendered prompt carries exactly one -- never two. Before this, Models
 * added the template's BOS to raw text too: Hunyuan 0.5B ({@code pre = hunyuan-dense}, no flag,
 * template emits BOS) encoded every raw prompt with a BOS llama.cpp does not add, and every
 * rendered chat prompt with two.
 */
@Tag("unit")
class BosPolicyTest {

  private static final int BOS = 0;
  private static final String TEMPLATE_WITH_BOS =
      "{{ bos_token }}{% for m in messages %}<|u|>{{ m['content'] }}{% endfor %}<|a|>";

  @Test
  void rawTextGetsNoBosWhenOnlyTheTemplateEmitsOne() {
    GgufTokenizer tokenizer = tokenizer("hunyuan-dense", null, TEMPLATE_WITH_BOS);
    assertThat(tokenizer.encode("hi")).doesNotContain(BOS);
  }

  @Test
  void aRenderedPromptThatAlreadyOpensWithBosGetsNoSecondOne() {
    GgufTokenizer tokenizer = tokenizer("hunyuan-dense", null, TEMPLATE_WITH_BOS);
    int[] tokens = tokenizer.encodeControl("<bos><|u|>hi<|a|>");
    assertThat(tokens[0]).isEqualTo(BOS);
    assertThat(count(tokens, BOS)).isEqualTo(1);
  }

  @Test
  void aRenderedPromptWithoutTheTemplatesBosGetsOne() {
    GgufTokenizer tokenizer = tokenizer("hunyuan-dense", null, TEMPLATE_WITH_BOS);
    ModelPrompt rendered =
        ModelPrompt.builder().control("<|u|>").text("hi").control("<|a|>").build();
    int[] tokens = tokenizer.encode(rendered);
    assertThat(tokens[0]).isEqualTo(BOS);
    assertThat(count(tokens, BOS)).isEqualTo(1);
  }

  @Test
  void preTokenizersLlamaCppListsAddBosToRawText() {
    for (String pre : List.of("llama-bpe", "llama3", "lfm2", "tekken", "pixtral", "chameleon")) {
      assertThat(tokenizer(pre, null, null).encode("hi")[0]).as(pre).isEqualTo(BOS);
    }
  }

  @Test
  void otherPreTokenizersDoNot() {
    for (String pre : List.of("qwen2", "qwen35", "gpt-4o", "deepseek-llm", "hunyuan-dense")) {
      assertThat(tokenizer(pre, null, null).encode("hi")).as(pre).doesNotContain(BOS);
    }
  }

  @Test
  void anExplicitFlagWinsOverBothRules() {
    assertThat(tokenizer("llama-bpe", false, null).encode("hi")).doesNotContain(BOS);
    assertThat(
            tokenizer("hunyuan-dense", false, TEMPLATE_WITH_BOS)
                .encode(ModelPrompt.builder().control("<|u|>").text("hi").build()))
        .doesNotContain(BOS);
    assertThat(tokenizer("qwen2", true, null).encode("hi")[0]).isEqualTo(BOS);
  }

  private static long count(int[] tokens, int value) {
    return Arrays.stream(tokens).filter(token -> token == value).count();
  }

  private static GgufTokenizer tokenizer(String pre, Boolean addBos, String template) {
    List<String> tokens = List.of("<bos>", "<eos>", "<|u|>", "<|a|>", "h", "i", "hi", "Ġ");
    List<Integer> types = List.of(3, 3, 3, 3, 1, 1, 1, 1);
    Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
    entries.put("tokenizer.ggml.model", new GgufMetadataValue.StringValue("gpt2"));
    entries.put("tokenizer.ggml.pre", new GgufMetadataValue.StringValue(pre));
    entries.put("tokenizer.ggml.tokens", strings(tokens));
    entries.put(
        "tokenizer.ggml.token_type",
        new GgufMetadataValue.ArrayValue(
            GgufValueType.INT32,
            types.stream()
                .map(t -> (GgufMetadataValue) new GgufMetadataValue.Int32Value(t))
                .toList()));
    entries.put("tokenizer.ggml.merges", strings(List.of("h i")));
    entries.put("tokenizer.ggml.bos_token_id", new GgufMetadataValue.Uint32Value(BOS));
    entries.put("tokenizer.ggml.eos_token_id", new GgufMetadataValue.Uint32Value(1));
    if (addBos != null) {
      entries.put("tokenizer.ggml.add_bos_token", new GgufMetadataValue.BoolValue(addBos));
    }
    if (template != null) {
      entries.put("tokenizer.chat_template", new GgufMetadataValue.StringValue(template));
    }
    return GgufTokenizer.fromMetadata(new GgufMetadata(entries));
  }

  private static GgufMetadataValue strings(List<String> values) {
    return new GgufMetadataValue.ArrayValue(
        GgufValueType.STRING,
        values.stream()
            .map(v -> (GgufMetadataValue) new GgufMetadataValue.StringValue(v))
            .toList());
  }
}
