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
package com.integrallis.models.backend.purejava.lfm2;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.api.InputTooLongException;
import com.integrallis.models.backend.purejava.gguf.GgufFile;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("unit")
class Lfm2SequenceEncoderTest {

  @Test
  void refusesASequenceOverTheContextByType() {
    GgufFile file = Lfm2ToyModel.encoderFile();
    Lfm2Config config = Lfm2Config.fromMetadata(file.metadata());
    Lfm2SequenceEncoder encoder = Lfm2SequenceEncoder.fromGgufFile(file, config);
    int limit = config.contextLength();

    assertThatThrownBy(() -> encoder.encode(new int[limit + 1]))
        .isInstanceOfSatisfying(
            InputTooLongException.class,
            refused -> {
              assertThat(refused.inputTokens()).isEqualTo(limit + 1);
              assertThat(refused.maxInputTokens()).isEqualTo(limit);
            });
  }
}
