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

import com.integrallis.models.backend.purejava.gguf.GgufMetadata;
import com.integrallis.models.backend.purejava.gguf.GgufMetadataValue;
import com.integrallis.models.backend.purejava.gguf.GgufValueType;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * {@code tokenizer.ggml.pre = inkling2}, which Muse Glimmer 1.5 declares.
 *
 * <p>Two sources, which agree. llama.cpp 627e27c65c9c6aa9f737683cecba7d93dff4b99b ({@code
 * src/llama-vocab.cpp}) maps {@code inkling2} to {@code LLAMA_VOCAB_PRE_TYPE_GPT4O} with {@code
 * ignore_merges = true}; the publisher's own tokenizer.json (meta-models/Muse-Glimmer-1.5-30B @
 * 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) carries the o200k split regex, alternative for
 * alternative the one {@code gpt-4o} selects, and {@code "ignore_merges": true} on its BPE model.
 * So it is the {@code gpt-4o} split with the opposite merge rule, and the merge rule is what would
 * go silently wrong.
 */
@Tag("unit")
class Inkling2PreTokenizerTest {

  @Test
  void isImplementedAndSplitsLikeGpt4o() {
    BpePreTokenizer inkling2 = BpePreTokenizer.forName("inkling2");
    BpePreTokenizer gpt4o = BpePreTokenizer.forName("gpt-4o");
    assertThat(inkling2.isImplemented()).isTrue();
    for (String text :
        List.of("2024 code::foo", "don't STOP", "a//b path/to/x\n\n  y", "ÉCOLE été")) {
      assertThat(inkling2.split(text)).as(text).isEqualTo(gpt4o.split(text));
    }
    assertThat(BpePreTokenizer.unrecognisedNames()).doesNotContain("inkling2");
  }

  @Test
  void ignoresMergesWhereGpt4oKeepsThem() {
    assertThat(BpePreTokenizer.forName("inkling2").ignoresMerges()).isTrue();
    assertThat(BpePreTokenizer.forName("gpt-4o").ignoresMerges()).isFalse();
  }

  @Test
  void aWholePieceInTheVocabularyWinsOverTheMergeLoop() {
    // "hello" is a vocabulary entry no merge sequence builds: merges reach only "he" and "ll".
    // With ignore_merges the pre-tokenized piece is looked up whole first, as llama.cpp does.
    assertThat(tokenizer("inkling2").encode("hello")).containsExactly(7);
    assertThat(tokenizer("gpt-4o").encode("hello")).containsExactly(5, 6, 4);
  }

  private static GgufTokenizer tokenizer(String pre) {
    List<String> tokens = List.of("<bos>", "<eos>", "h", "e", "o", "he", "ll", "hello", "l");
    Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
    entries.put("tokenizer.ggml.model", new GgufMetadataValue.StringValue("gpt2"));
    entries.put("tokenizer.ggml.pre", new GgufMetadataValue.StringValue(pre));
    entries.put("tokenizer.ggml.tokens", strings(tokens));
    entries.put(
        "tokenizer.ggml.token_type",
        new GgufMetadataValue.ArrayValue(
            GgufValueType.INT32,
            List.of(3, 3, 1, 1, 1, 1, 1, 1, 1).stream()
                .map(t -> (GgufMetadataValue) new GgufMetadataValue.Int32Value(t))
                .toList()));
    entries.put("tokenizer.ggml.merges", strings(List.of("h e", "l l")));
    entries.put("tokenizer.ggml.bos_token_id", new GgufMetadataValue.Uint32Value(0));
    entries.put("tokenizer.ggml.eos_token_id", new GgufMetadataValue.Uint32Value(1));
    entries.put("tokenizer.ggml.add_bos_token", new GgufMetadataValue.BoolValue(false));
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
