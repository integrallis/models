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

import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.util.AbstractList;
import java.util.Objects;
import java.util.Optional;
import java.util.RandomAccess;

/**
 * The elements of a metadata array, held as the file's little-endian bytes (numbers and bools) or
 * as a {@code String[]} (strings), and boxed into a {@link GgufMetadataValue} only when one is
 * read. A boxed list costs one record plus one reference per element: about 28 times the file's
 * bytes for a uint8 array, which turned a 16 MiB embedded blob into an {@link OutOfMemoryError}
 * under a small heap. Immutable, like the {@code List.copyOf} it replaces.
 */
final class GgufCompactArray extends AbstractList<GgufMetadataValue> implements RandomAccess {

  private static final VarHandle SHORT =
      MethodHandles.byteArrayViewVarHandle(short[].class, ByteOrder.LITTLE_ENDIAN);
  private static final VarHandle INT =
      MethodHandles.byteArrayViewVarHandle(int[].class, ByteOrder.LITTLE_ENDIAN);
  private static final VarHandle LONG =
      MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);
  private static final VarHandle FLOAT =
      MethodHandles.byteArrayViewVarHandle(float[].class, ByteOrder.LITTLE_ENDIAN);
  private static final VarHandle DOUBLE =
      MethodHandles.byteArrayViewVarHandle(double[].class, ByteOrder.LITTLE_ENDIAN);

  private final GgufValueType elementType;
  private final byte[] raw;
  private final String[] strings;
  private final int size;

  private GgufCompactArray(GgufValueType elementType, byte[] raw, String[] strings, int size) {
    this.elementType = elementType;
    this.raw = raw;
    this.strings = strings;
    this.size = size;
  }

  /** Wraps the raw little-endian bytes of a numeric or bool array; the array is not copied. */
  static GgufCompactArray ofRaw(GgufValueType elementType, byte[] raw) {
    Objects.requireNonNull(raw, "raw");
    int width = width(elementType);
    if (raw.length % width != 0) {
      throw new IllegalArgumentException(
          raw.length + " bytes is not a whole number of " + elementType + " elements");
    }
    return new GgufCompactArray(elementType, raw, null, raw.length / width);
  }

  /** Wraps a string array; the array is not copied. */
  static GgufCompactArray ofStrings(String[] strings) {
    Objects.requireNonNull(strings, "strings");
    return new GgufCompactArray(GgufValueType.STRING, null, strings, strings.length);
  }

  /** Bytes per serialized element of a fixed-width type. */
  static int width(GgufValueType type) {
    return switch (type) {
      case UINT8, INT8, BOOL -> 1;
      case UINT16, INT16 -> 2;
      case UINT32, INT32, FLOAT32 -> 4;
      case UINT64, INT64, FLOAT64 -> 8;
      case STRING, ARRAY ->
          throw new IllegalArgumentException(type + " elements have no fixed width");
    };
  }

  GgufValueType elementType() {
    return elementType;
  }

  /** A copy of a uint8 or int8 array's bytes, without boxing; empty for any other type. */
  static Optional<byte[]> bytesOf(GgufMetadataValue.ArrayValue array) {
    if (array.elementType() != GgufValueType.UINT8 && array.elementType() != GgufValueType.INT8) {
      return Optional.empty();
    }
    if (array.elements() instanceof GgufCompactArray compact) {
      return Optional.of(compact.raw.clone());
    }
    byte[] bytes = new byte[array.elements().size()];
    for (int index = 0; index < bytes.length; index++) {
      GgufMetadataValue element = array.elements().get(index);
      bytes[index] =
          element instanceof GgufMetadataValue.Int8Value signed
              ? signed.value()
              : (byte) ((GgufMetadataValue.Uint8Value) element).value();
    }
    return Optional.of(bytes);
  }

  @Override
  public int size() {
    return size;
  }

  @Override
  public GgufMetadataValue get(int index) {
    Objects.checkIndex(index, size);
    return switch (elementType) {
      case UINT8 -> new GgufMetadataValue.Uint8Value(Byte.toUnsignedInt(raw[index]));
      case INT8 -> new GgufMetadataValue.Int8Value(raw[index]);
      case BOOL -> new GgufMetadataValue.BoolValue(raw[index] != 0);
      case UINT16 ->
          new GgufMetadataValue.Uint16Value(Short.toUnsignedInt((short) SHORT.get(raw, index * 2)));
      case INT16 -> new GgufMetadataValue.Int16Value((short) SHORT.get(raw, index * 2));
      case UINT32 -> new GgufMetadataValue.Uint32Value((int) INT.get(raw, index * 4));
      case INT32 -> new GgufMetadataValue.Int32Value((int) INT.get(raw, index * 4));
      case FLOAT32 -> new GgufMetadataValue.Float32Value((float) FLOAT.get(raw, index * 4));
      case UINT64 -> new GgufMetadataValue.Uint64Value((long) LONG.get(raw, index * 8));
      case INT64 -> new GgufMetadataValue.Int64Value((long) LONG.get(raw, index * 8));
      case FLOAT64 -> new GgufMetadataValue.Float64Value((double) DOUBLE.get(raw, index * 8));
      case STRING -> new GgufMetadataValue.StringValue(strings[index]);
      case ARRAY -> throw new IllegalStateException("nested metadata arrays are not valid");
    };
  }
}
