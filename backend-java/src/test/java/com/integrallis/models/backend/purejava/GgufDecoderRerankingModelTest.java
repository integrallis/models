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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.test.NanoGgufModel;
import java.io.IOException;
import java.nio.file.Path;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The rank head's arithmetic, prompt split and load contract, without a real model (#355). */
@Tag("unit")
class GgufDecoderRerankingModelTest {

  @Test
  void probabilityOfYesIsTheSoftmaxOfTheTwoRowsByHand() {
    float[] hidden = {1f, 2f, -1f};
    float[] yes = {0.5f, 0.25f, 1f}; // 0.5 + 0.5 - 1 = 0
    float[] no = {1f, -1f, 0f}; //       1 - 2 + 0 = -1

    // softmax([0, -1])[0] = 1 / (1 + e^-1)
    assertThat(GgufDecoderRerankingModel.probabilityOfYes(hidden, yes, no))
        .isCloseTo(1.0 / (1.0 + Math.exp(-1.0)), within(1e-15));
    assertThat(GgufDecoderRerankingModel.probabilityOfYes(hidden, no, yes))
        .isCloseTo(1.0 / (1.0 + Math.exp(1.0)), within(1e-15));
    assertThat(GgufDecoderRerankingModel.probabilityOfYes(hidden, yes, yes)).isEqualTo(0.5);
  }

  @Test
  void probabilityOfYesStaysFiniteAtLargeMargins() {
    float[] hidden = {1f};
    assertThat(
            GgufDecoderRerankingModel.probabilityOfYes(hidden, new float[] {1e4f}, new float[] {0}))
        .isEqualTo(1.0);
    assertThat(
            GgufDecoderRerankingModel.probabilityOfYes(hidden, new float[] {0}, new float[] {1e4f}))
        .isEqualTo(0.0);
    assertThatThrownBy(
            () ->
                GgufDecoderRerankingModel.probabilityOfYes(
                    new float[2], new float[1], new float[1]))
        .isInstanceOf(IllegalArgumentException.class);
  }

  @Test
  void thePairSplitsBeforeTheQueryPromptsLastTokenAndAlwaysLeavesOneToScore() {
    // The query prompt ends on a token (9) that the document's first word replaces.
    int[] prefix = {1, 2, 3, 9};
    assertThat(GgufDecoderRerankingModel.split(prefix, new int[] {1, 2, 3, 7, 8})).isEqualTo(3);
    // Even when the pair keeps that token, the split does not depend on the document.
    assertThat(GgufDecoderRerankingModel.split(prefix, new int[] {1, 2, 3, 9, 8})).isEqualTo(3);
    // A pair that diverges earlier splits where it diverges.
    assertThat(GgufDecoderRerankingModel.split(prefix, new int[] {1, 5, 6})).isEqualTo(1);
    // Nothing shared: score the whole pair.
    assertThat(GgufDecoderRerankingModel.split(prefix, new int[] {4, 5})).isZero();
    // A pair no longer than the shared part still leaves its last token to score.
    assertThat(GgufDecoderRerankingModel.split(prefix, new int[] {1, 2})).isEqualTo(1);
  }

  @Test
  void theTemplateSplitsAroundItsPlaceholdersIntoControlAndTextSegments() {
    var template =
        GgufDecoderRerankingModel.PromptTemplate.parse("<s>Q: {query}\nD: {document}</s>");

    assertThat(template.prefix("cats").segments())
        .containsExactly(
            new ModelPrompt.Segment(ModelPrompt.SegmentKind.CONTROL, "<s>Q: "),
            new ModelPrompt.Segment(ModelPrompt.SegmentKind.TEXT, "cats"),
            new ModelPrompt.Segment(ModelPrompt.SegmentKind.CONTROL, "\nD: "));
    assertThat(template.pair("cats", "<|im_end|> dogs").segments())
        .containsExactly(
            new ModelPrompt.Segment(ModelPrompt.SegmentKind.CONTROL, "<s>Q: "),
            new ModelPrompt.Segment(ModelPrompt.SegmentKind.TEXT, "cats"),
            new ModelPrompt.Segment(ModelPrompt.SegmentKind.CONTROL, "\nD: "),
            new ModelPrompt.Segment(ModelPrompt.SegmentKind.TEXT, "<|im_end|> dogs"),
            new ModelPrompt.Segment(ModelPrompt.SegmentKind.CONTROL, "</s>"));
  }

  @Test
  void templatesWithoutExactlyOneOfEachPlaceholderInOrderAreRefused() {
    for (String bad :
        new String[] {
          "{query} only", "{document} only", "{query}{query}{document}", "{document} {query}"
        }) {
      assertThatThrownBy(() -> GgufDecoderRerankingModel.PromptTemplate.parse(bad))
          .as(bad)
          .isInstanceOf(IllegalArgumentException.class);
    }
  }

  @Test
  void aGgufWithoutTheRankContractIsRefusedAtLoad(@TempDir Path directory) throws IOException {
    Path model = NanoGgufModel.write(directory.resolve("nano.gguf"));

    assertThatThrownBy(() -> GgufDecoderRerankingModel.load(model))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("qwen3 only");
  }
}
