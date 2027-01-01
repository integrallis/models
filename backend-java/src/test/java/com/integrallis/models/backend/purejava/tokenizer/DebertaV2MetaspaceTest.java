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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * The Metaspace spellings accepted, each matching what tokenizers 0.20.3 does with it (#355;
 * benchmark-results/nli/nli-deberta-v3-xsmall/metaspace_check.txt).
 */
@Tag("unit")
class DebertaV2MetaspaceTest {

  private static boolean supported(Boolean addPrefixSpace, Boolean split) {
    return DebertaV2Tokenizer.metaspaceSupported("Metaspace", "▁", "always", addPrefixSpace, split);
  }

  @Test
  void bothSpellingsOfPrependAlwaysThenSplitAreAccepted() {
    assertThat(supported(true, null)).as("mxbai: add_prefix_space, no split").isTrue();
    assertThat(supported(null, true)).as("nli: split, no add_prefix_space").isTrue();
    assertThat(supported(null, null)).as("neither: split defaults to true").isTrue();
    assertThat(supported(true, true)).isTrue();
  }

  @Test
  void configurationsThatPreTokenizeDifferentlyOrAreRefusedUpstreamAreRefused() {
    assertThat(supported(null, false)).as("split false does not split").isFalse();
    assertThat(supported(false, null)).as("tokenizers refuses it").isFalse();
    assertThat(DebertaV2Tokenizer.metaspaceSupported("Metaspace", "▁", "first", null, true))
        .isFalse();
    assertThat(DebertaV2Tokenizer.metaspaceSupported("Metaspace", "_", "always", null, true))
        .isFalse();
    assertThat(DebertaV2Tokenizer.metaspaceSupported("Whitespace", "▁", "always", null, true))
        .isFalse();
  }
}
