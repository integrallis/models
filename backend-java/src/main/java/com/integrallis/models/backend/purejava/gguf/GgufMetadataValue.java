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
package com.integrallis.models.backend.purejava.gguf;

import java.util.List;
import java.util.Objects;

/** Sealed hierarchy representing GGUF metadata values. */
public sealed interface GgufMetadataValue
    permits GgufMetadataValue.Uint8Value,
        GgufMetadataValue.Int8Value,
        GgufMetadataValue.Uint16Value,
        GgufMetadataValue.Int16Value,
        GgufMetadataValue.Uint32Value,
        GgufMetadataValue.Int32Value,
        GgufMetadataValue.Float32Value,
        GgufMetadataValue.BoolValue,
        GgufMetadataValue.StringValue,
        GgufMetadataValue.ArrayValue,
        GgufMetadataValue.Uint64Value,
        GgufMetadataValue.Int64Value,
        GgufMetadataValue.Float64Value {

  /** The GGUF value type a value was read as. */
  static GgufValueType typeOf(GgufMetadataValue value) {
    return switch (value) {
      case Uint8Value ignored -> GgufValueType.UINT8;
      case Int8Value ignored -> GgufValueType.INT8;
      case Uint16Value ignored -> GgufValueType.UINT16;
      case Int16Value ignored -> GgufValueType.INT16;
      case Uint32Value ignored -> GgufValueType.UINT32;
      case Int32Value ignored -> GgufValueType.INT32;
      case Float32Value ignored -> GgufValueType.FLOAT32;
      case BoolValue ignored -> GgufValueType.BOOL;
      case StringValue ignored -> GgufValueType.STRING;
      case ArrayValue ignored -> GgufValueType.ARRAY;
      case Uint64Value ignored -> GgufValueType.UINT64;
      case Int64Value ignored -> GgufValueType.INT64;
      case Float64Value ignored -> GgufValueType.FLOAT64;
    };
  }

  record Uint8Value(int value) implements GgufMetadataValue {}

  record Int8Value(byte value) implements GgufMetadataValue {}

  record Uint16Value(int value) implements GgufMetadataValue {}

  record Int16Value(short value) implements GgufMetadataValue {}

  record Uint32Value(int value) implements GgufMetadataValue {}

  record Int32Value(int value) implements GgufMetadataValue {}

  record Float32Value(float value) implements GgufMetadataValue {}

  record BoolValue(boolean value) implements GgufMetadataValue {}

  record StringValue(String value) implements GgufMetadataValue {
    public StringValue {
      Objects.requireNonNull(value, "value");
    }
  }

  record ArrayValue(GgufValueType elementType, List<GgufMetadataValue> elements)
      implements GgufMetadataValue {
    public ArrayValue {
      Objects.requireNonNull(elementType, "elementType");
      // A parsed array arrives compact and already immutable; boxing it here would undo that.
      elements =
          elements instanceof GgufCompactArray compact && compact.elementType() == elementType
              ? compact
              : List.copyOf(elements);
    }
  }

  record Uint64Value(long value) implements GgufMetadataValue {}

  record Int64Value(long value) implements GgufMetadataValue {}

  record Float64Value(double value) implements GgufMetadataValue {}
}
