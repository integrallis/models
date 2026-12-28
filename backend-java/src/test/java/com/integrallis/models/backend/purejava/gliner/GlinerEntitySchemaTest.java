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
package com.integrallis.models.backend.purejava.gliner;

import static org.assertj.core.api.Assertions.*;

import com.integrallis.models.api.EntityExtractionModel.EntityType;
import com.integrallis.models.api.EntityExtractionModel.Request;
import com.integrallis.models.api.InputTooLongException;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class GlinerEntitySchemaTest {
  /** Two tokens for "york", none for "zz", one for every other piece. */
  private static int[] tokens(String piece, List<String> seen) {
    seen.add(piece);
    return switch (piece) {
      case "york" -> new int[] {7, 8};
      case "zz" -> new int[0];
      default -> new int[] {Math.abs(piece.hashCode() % 1000) + 10};
    };
  }

  @Test
  void entitySchemaFollowsThePublisherLayoutAndRecordsSlots() {
    List<String> seen = new ArrayList<>();
    var compiler = new GlinerSchemaCompiler(piece -> tokens(piece, seen), 100);
    var request =
        new Request(
            "New York", List.of(new EntityType("city", "a town"), new EntityType("person")), .5);
    var encoded = compiler.compileEntities(request);
    // ( [P] prompt ( [E] city [E] person ) ) [SEP_TEXT] new york(2 tokens) .
    assertThat(seen)
        .containsExactly(
            "(",
            "[P]",
            "entities [DESCRIPTION] city: a town",
            "[E]",
            "city",
            "person",
            ")",
            "[SEP_TEXT]",
            "new",
            "york",
            ".");
    assertThat(encoded.tokenIds()).hasSize(15);
    assertThat(encoded.promptPosition()).isEqualTo(1);
    assertThat(encoded.labelPositions()).containsExactly(4, 6);
    assertThat(encoded.wordPositions()).containsExactly(11, 12, 14);
    // The appended period starts at the caller's text end and its end is clamped there.
    assertThat(encoded.wordStarts()).containsExactly(0, 4, 8);
    assertThat(encoded.wordEnds()).containsExactly(3, 8, 8);
  }

  @Test
  void wordsWithoutTokensKeepAPlaceholderAtTheNextSubword() {
    var compiler = new GlinerSchemaCompiler(piece -> tokens(piece, new ArrayList<>()), 100);
    var encoded =
        compiler.compileEntities(new Request("a zz b.", List.of(new EntityType("x")), .5));
    // ( [P] entities ( [E] x ) ) [SEP_TEXT] are tokens 0..8; a=9, zz -> none, b=10, .=11
    assertThat(encoded.wordPositions()).containsExactly(9, 10, 10, 11);
    assertThat(encoded.wordStarts()).containsExactly(0, 2, 5, 6);
    // A final word without tokens has no next subword to stand in for it.
    var silentPeriod =
        new GlinerSchemaCompiler(piece -> piece.equals(".") ? new int[0] : new int[] {1}, 100);
    assertThatThrownBy(
            () -> silentPeriod.compileEntities(new Request("a", List.of(new EntityType("x")), .5)))
        .isInstanceOfSatisfying(
            IllegalArgumentException.class, e -> assertThat(e).hasMessageContaining("no tokens"));
  }

  @Test
  void offsetsIndexTheCallerStringInCharUnits() {
    var compiler = new GlinerSchemaCompiler(piece -> new int[] {1}, 100);
    String text = "\uD83D\uDE00 Ann!";
    var encoded = compiler.compileEntities(new Request(text, List.of(new EntityType("x")), .5));
    assertThat(encoded.wordStarts()).containsExactly(0, 3, 6);
    assertThat(encoded.wordEnds()).containsExactly(2, 6, 7);
    assertThat(text.substring(3, 6)).isEqualTo("Ann");
  }

  @Test
  void overflowIsRejectedWithoutTruncation() {
    var compiler = new GlinerSchemaCompiler(piece -> new int[] {1}, 10);
    assertThatThrownBy(
            () ->
                compiler.compileEntities(
                    new Request("one two three", List.of(new EntityType("x")), .5)))
        .isInstanceOfSatisfying(
            InputTooLongException.class,
            refused -> {
              // ( [P] entities ( [E] x ) ) [SEP_TEXT] one two three .
              assertThat(refused.inputTokens()).isEqualTo(13);
              assertThat(refused.maxInputTokens()).isEqualTo(10);
            })
        .hasMessageContaining("no truncation");
  }
}
