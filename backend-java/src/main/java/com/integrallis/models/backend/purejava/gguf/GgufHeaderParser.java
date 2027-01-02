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

import java.lang.foreign.MemorySegment;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/**
 * Parses the GGUF header (magic, version, counts) and metadata key-value pairs from a {@link
 * MemorySegment}.
 */
public final class GgufHeaderParser {

  /**
   * System property that sets the metadata heap budget in bytes. When it is absent the budget is
   * half of {@link Runtime#maxMemory()}.
   */
  public static final String METADATA_BUDGET_PROPERTY = "models.gguf.metadataBudgetBytes";

  // Heap estimates for the budget: a String with its backing array, a record, a map entry.
  private static final long STRING_OVERHEAD = 48;
  private static final long ENTRY_OVERHEAD = 64;

  private GgufHeaderParser() {}

  /** Result of parsing the header and metadata from a GGUF file segment. */
  public record ParseResult(GgufHeader header, GgufMetadata metadata, long endOffset) {}

  /** Parses the GGUF header and metadata starting from offset 0 of the given segment. */
  public static ParseResult parse(MemorySegment segment) {
    var cursor = new GgufReader.Cursor(segment, 0);

    int magic = cursor.readU32();
    if (magic != GgufConstants.MAGIC) {
      throw new MalformedGgufException(
          String.format(
              "Invalid GGUF magic: 0x%08X (expected 0x%08X)", magic, GgufConstants.MAGIC));
    }

    // The version comes before the counts, as in llama.cpp (gguf.cpp:475-500): a big-endian or
    // v1 file has counts this parser cannot read, and would otherwise fail on them instead.
    int version = cursor.readU32();
    requireSupportedVersion(version);
    long tensorCount = cursor.readU64();
    long metadataKvCount = cursor.readU64();
    requireCollectionCount("tensor count", tensorCount);
    requireCollectionCount("metadata KV count", metadataKvCount);
    requireSerializedEntriesFit("metadata KV count", metadataKvCount, cursor.remaining(), 13);

    GgufHeader header = new GgufHeader(version, tensorCount, metadataKvCount);

    Budget budget = new Budget(metadataBudgetBytes());
    Map<String, GgufMetadataValue> entries = new LinkedHashMap<>();
    Set<String> seen = new HashSet<>();
    for (long i = 0; i < metadataKvCount; i++) {
      String key = cursor.readStrictString("metadata key " + i);
      // gguf.cpp:553-565
      if (key.isEmpty()) {
        throw new MalformedGgufException("metadata key " + i + " is empty");
      }
      if (key.indexOf('\0') >= 0) {
        throw new MalformedGgufException("metadata key " + i + " contains a NUL byte");
      }
      if (!seen.add(key)) {
        throw new MalformedGgufException("duplicate metadata key '" + key + "' at KV pair " + i);
      }
      budget.charge(key, ENTRY_OVERHEAD + STRING_OVERHEAD + key.length());
      GgufMetadataValue value = readValue(cursor, key, budget);
      entries.put(key, value);
    }

    return new ParseResult(header, new GgufMetadata(entries), cursor.offset());
  }

  private static void requireSupportedVersion(int version) {
    if (GgufConstants.isVersionSupported(version)) {
      return;
    }
    // A little-endian reader sees a big-endian version 3 as 0x03000000 (gguf.cpp:481-491).
    int swapped = Integer.reverseBytes(version);
    if ((version & 0xFFFF) == 0 && swapped >= 1 && swapped <= 3) {
      throw new UnsupportedGgufException(
          String.format(
              "big-endian GGUF is not supported (the version field reads 0x%08X, which is version"
                  + " %d byte-swapped)",
              version, swapped));
    }
    if (version == 1) {
      throw new UnsupportedGgufException(
          "GGUF version 1 is not supported; this parser reads versions 2 and 3");
    }
    throw new UnsupportedGgufException(
        "GGUF version "
            + Integer.toUnsignedString(version)
            + " is not supported; this parser reads versions 2 and 3");
  }

  /** The metadata heap budget: {@value #METADATA_BUDGET_PROPERTY}, or half the maximum heap. */
  static long metadataBudgetBytes() {
    Long configured = Long.getLong(METADATA_BUDGET_PROPERTY);
    if (configured != null && configured > 0) {
      return configured;
    }
    return Runtime.getRuntime().maxMemory() / 2;
  }

  /**
   * Running estimate of the heap the parsed metadata will hold, checked before each allocation so
   * that a file whose metadata cannot fit fails with a {@link MalformedGgufException} naming the
   * key, instead of an {@link OutOfMemoryError} from wherever the heap ran out.
   */
  private static final class Budget {
    private final long limit;
    private long used;

    Budget(long limit) {
      this.limit = limit;
    }

    void charge(String key, long bytes) {
      if (bytes < 0 || bytes > limit - used) {
        throw new MalformedGgufException(
            "metadata key '"
                + key
                + "' needs "
                + bytes
                + " more bytes of heap after "
                + used
                + ", over the metadata budget of "
                + limit
                + " bytes (half the maximum heap unless "
                + METADATA_BUDGET_PROPERTY
                + " is set)");
      }
      used += bytes;
    }
  }

  private static GgufMetadataValue readValue(GgufReader.Cursor cursor, String key, Budget budget) {
    int typeId = cursor.readU32();
    GgufValueType type;
    try {
      type = GgufValueType.fromId(typeId);
    } catch (IllegalArgumentException invalidType) {
      throw new MalformedGgufException("invalid metadata value type " + typeId, invalidType);
    }
    if (type == GgufValueType.ARRAY) {
      return readArray(cursor, key, budget);
    }
    GgufMetadataValue value = readScalar(cursor, type);
    if (value instanceof GgufMetadataValue.StringValue string) {
      budget.charge(key, STRING_OVERHEAD + string.value().length());
    }
    return value;
  }

  private static GgufMetadataValue readScalar(GgufReader.Cursor cursor, GgufValueType type) {
    return switch (type) {
      case UINT8 -> new GgufMetadataValue.Uint8Value(cursor.readU8());
      case INT8 -> new GgufMetadataValue.Int8Value(cursor.readI8());
      case UINT16 -> new GgufMetadataValue.Uint16Value(cursor.readU16());
      case INT16 -> new GgufMetadataValue.Int16Value(cursor.readI16());
      case UINT32 -> new GgufMetadataValue.Uint32Value(cursor.readU32());
      case INT32 -> new GgufMetadataValue.Int32Value(cursor.readI32());
      case FLOAT32 -> new GgufMetadataValue.Float32Value(cursor.readF32());
      case BOOL -> new GgufMetadataValue.BoolValue(cursor.readBool());
      case STRING -> new GgufMetadataValue.StringValue(cursor.readString());
      case UINT64 -> new GgufMetadataValue.Uint64Value(cursor.readU64());
      case INT64 -> new GgufMetadataValue.Int64Value(cursor.readI64());
      case FLOAT64 -> new GgufMetadataValue.Float64Value(cursor.readF64());
      case ARRAY -> throw new MalformedGgufException("nested metadata arrays are not valid");
    };
  }

  private static GgufMetadataValue.ArrayValue readArray(
      GgufReader.Cursor cursor, String key, Budget budget) {
    int elementTypeId = cursor.readU32();
    GgufValueType elementType;
    try {
      elementType = GgufValueType.fromId(elementTypeId);
    } catch (IllegalArgumentException invalidType) {
      throw new MalformedGgufException(
          "invalid metadata array element type " + elementTypeId, invalidType);
    }
    if (elementType == GgufValueType.ARRAY) {
      throw new MalformedGgufException("nested metadata arrays are not valid");
    }
    long length = cursor.readU64();
    requireCollectionCount("metadata array length", length);
    requireSerializedEntriesFit(
        "metadata array length", length, cursor.remaining(), minimumSerializedSize(elementType));
    int count = (int) length;
    if (elementType == GgufValueType.STRING) {
      budget.charge(key, Math.multiplyExact(length, (long) Long.BYTES));
      String[] strings = new String[count];
      for (int i = 0; i < count; i++) {
        strings[i] = cursor.readString();
        budget.charge(key, STRING_OVERHEAD + strings[i].length());
      }
      return new GgufMetadataValue.ArrayValue(elementType, GgufCompactArray.ofStrings(strings));
    }
    long bytes = Math.multiplyExact(length, (long) GgufCompactArray.width(elementType));
    if (bytes > Integer.MAX_VALUE) {
      throw new MalformedGgufException(
          "metadata array '"
              + key
              + "' of "
              + length
              + " "
              + elementType
              + " elements is "
              + bytes
              + " bytes, over Java's array limit");
    }
    budget.charge(key, bytes);
    long start = cursor.offset();
    byte[] raw = cursor.readBytes((int) bytes, "metadata array of " + length + " " + elementType);
    if (elementType == GgufValueType.BOOL) {
      for (int i = 0; i < raw.length; i++) {
        if (raw[i] != 0 && raw[i] != 1) {
          throw new MalformedGgufException(
              "bool byte "
                  + Byte.toUnsignedInt(raw[i])
                  + " at offset "
                  + (start + i)
                  + " is neither 0 nor 1");
        }
      }
    }
    return new GgufMetadataValue.ArrayValue(elementType, GgufCompactArray.ofRaw(elementType, raw));
  }

  private static void requireCollectionCount(String description, long count) {
    if (count < 0 || count > Integer.MAX_VALUE) {
      throw new MalformedGgufException(
          description + " " + Long.toUnsignedString(count) + " exceeds Java collection limits");
    }
  }

  private static void requireSerializedEntriesFit(
      String description, long count, long remainingBytes, int minimumEntryBytes) {
    if (count > remainingBytes / minimumEntryBytes) {
      throw new MalformedGgufException(
          description + " " + count + " cannot fit in the remaining " + remainingBytes + " bytes");
    }
  }

  private static int minimumSerializedSize(GgufValueType type) {
    return switch (type) {
      case UINT8, INT8, BOOL -> 1;
      case UINT16, INT16 -> 2;
      case UINT32, INT32, FLOAT32 -> 4;
      case UINT64, INT64, FLOAT64, STRING -> 8;
      case ARRAY -> throw new IllegalArgumentException("nested arrays have no serialized size");
    };
  }
}
