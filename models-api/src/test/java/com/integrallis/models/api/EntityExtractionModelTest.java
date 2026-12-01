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
package com.integrallis.models.api;

import static org.assertj.core.api.Assertions.*;

import com.integrallis.models.api.EntityExtractionModel.*;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;

class EntityExtractionModelTest {
  @Test
  void ownsRequestTypesAndPreservesOrderAndDescriptions() {
    var types =
        new ArrayList<>(List.of(new EntityType("person", "A named human"), new EntityType("city")));
    var request = new Request("Ada lives in Paris.", types, .5);
    types.clear();
    assertThat(request.entityTypes())
        .extracting(EntityType::name)
        .containsExactly("person", "city");
    assertThat(request.entityTypes().getFirst().description()).isEqualTo("A named human");
    assertThat(request.entityTypes().get(1).description()).isEmpty();
    assertThatThrownBy(() -> request.entityTypes().clear())
        .isInstanceOf(UnsupportedOperationException.class);
    assertThat(new Request("", List.of(new EntityType("x")), 0).text()).isEmpty();
  }

  @Test
  void rejectsAmbiguousTypesAndInvalidLimits() {
    assertThatThrownBy(() -> new EntityType(" ")).isInstanceOf(IllegalArgumentException.class);
    assertThatThrownBy(() -> new EntityType("x", null)).isInstanceOf(NullPointerException.class);
    assertThatThrownBy(() -> new Request(null, List.of(new EntityType("x")), .5))
        .isInstanceOf(NullPointerException.class);
    assertThatThrownBy(() -> new Request("t", List.of(), .5))
        .isInstanceOf(IllegalArgumentException.class);
    assertThatThrownBy(
            () -> new Request("t", List.of(new EntityType("x"), new EntityType("x", "other")), .5))
        .isInstanceOf(IllegalArgumentException.class);
    var tooMany = IntStream.range(0, 257).mapToObj(i -> new EntityType("type" + i)).toList();
    assertThatThrownBy(() -> new Request("t", tooMany, .5))
        .isInstanceOf(IllegalArgumentException.class);
    for (double invalid : new double[] {-.01, 1.01, Double.NaN, Double.POSITIVE_INFINITY}) {
      assertThatThrownBy(() -> new Request("t", List.of(new EntityType("x")), invalid))
          .isInstanceOf(IllegalArgumentException.class);
    }
    for (double boundary : new double[] {0, 1}) {
      assertThat(new Request("t", List.of(new EntityType("x")), boundary).threshold())
          .isEqualTo(boundary);
    }
  }

  @Test
  void validatesEntityOffsetsAndScores() {
    var entity = new Entity("city", "Paris", 13, 18, .97);
    assertThat(entity.label()).isEqualTo("city");
    assertThat(entity.end() - entity.start()).isEqualTo(5);
    assertThatThrownBy(() -> new Entity("city", "Paris", -1, 4, .5))
        .isInstanceOf(IllegalArgumentException.class);
    assertThatThrownBy(() -> new Entity("city", "Paris", 4, 4, .5))
        .isInstanceOf(IllegalArgumentException.class);
    assertThatThrownBy(() -> new Entity(null, "Paris", 0, 5, .5))
        .isInstanceOf(NullPointerException.class);
    assertThatThrownBy(() -> new Entity("city", null, 0, 5, .5))
        .isInstanceOf(NullPointerException.class);
    for (double invalid : new double[] {-.01, 1.01, Double.NaN}) {
      assertThatThrownBy(() -> new Entity("city", "Paris", 0, 5, invalid))
          .isInstanceOf(IllegalArgumentException.class);
    }
  }
}
