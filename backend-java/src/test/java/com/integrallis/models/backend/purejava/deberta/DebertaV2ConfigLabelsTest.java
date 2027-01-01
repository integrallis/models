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
package com.integrallis.models.backend.purejava.deberta;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** {@code id2label} becomes the head's labels, in index order, or the configuration is refused. */
@Tag("unit")
class DebertaV2ConfigLabelsTest {

  /** nli-deberta-v3-xsmall's configuration with the label block replaceable. */
  private static String config(String id2label) {
    return """
        {"architectures": ["DebertaV2ForSequenceClassification"], "hidden_act": "gelu",
         "hidden_size": 384, %s "intermediate_size": 1536, "layer_norm_eps": 1e-07,
         "max_position_embeddings": 512, "max_relative_positions": -1, "model_type": "deberta-v2",
         "norm_rel_ebd": "layer_norm", "num_attention_heads": 6, "num_hidden_layers": 12,
         "pad_token_id": 0, "pooler_dropout": 0, "pooler_hidden_act": "gelu",
         "pooler_hidden_size": 384, "pos_att_type": ["p2c", "c2p"], "position_biased_input": false,
         "position_buckets": 256, "relative_attention": true, "share_att_key": true,
         "type_vocab_size": 0, "vocab_size": 128100}
        """
        .formatted(id2label);
  }

  private static Path write(Path directory, String id2label) throws IOException {
    return Files.writeString(directory.resolve("config.json"), config(id2label));
  }

  @Test
  void labelsFollowTheIndicesNotTheOrderTheyAreWrittenIn(@TempDir Path directory)
      throws IOException {
    var config =
        DebertaV2Config.parse(
            write(
                directory,
                "\"id2label\": {\"2\": \"neutral\", \"0\": \"contradiction\", \"1\": \"entailment\"},"));

    assertThat(config.labels()).containsExactly("contradiction", "entailment", "neutral");
    assertThat(config.labelCount()).isEqualTo(3);
  }

  @Test
  void aOneLabelRerankerConfigurationStillHasOneLabel(@TempDir Path directory) throws IOException {
    assertThat(
            DebertaV2Config.parse(write(directory, "\"id2label\": {\"0\": \"LABEL_0\"},")).labels())
        .containsExactly("LABEL_0");
  }

  @Test
  void gapsNonIndicesAndAMissingTableAreRefusedForAClassifier(@TempDir Path directory)
      throws IOException {
    for (String bad :
        new String[] {
          "\"id2label\": {\"0\": \"a\", \"2\": \"c\"},",
          "\"id2label\": {\"zero\": \"a\"},",
          "\"id2label\": {\"-1\": \"a\"},",
          "\"id2label\": {},",
          ""
        }) {
      Path file = write(directory, bad);
      assertThatThrownBy(() -> DebertaV2Config.parse(file))
          .as(bad.isEmpty() ? "no id2label" : bad)
          .isInstanceOf(IllegalArgumentException.class);
    }
  }

  @Test
  void anEncoderConfigurationNeedsNoLabels(@TempDir Path directory) throws IOException {
    assertThat(DebertaV2Config.parseEncoder(write(directory, "")).labels())
        .containsExactly("LABEL_0");
  }
}
