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
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

/** Stateless reader for GGUF little-endian primitives from a {@link MemorySegment}. */
public final class GgufReader {

  private static final ValueLayout.OfInt LE_INT =
      ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
  private static final ValueLayout.OfLong LE_LONG =
      ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
  private static final ValueLayout.OfFloat LE_FLOAT =
      ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
  private static final ValueLayout.OfShort LE_SHORT =
      ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
  private static final ValueLayout.OfDouble LE_DOUBLE =
      ValueLayout.JAVA_DOUBLE_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

  private GgufReader() {}

  /** Mutable cursor that tracks position while reading from a {@link MemorySegment}. */
  public static final class Cursor {
    private final MemorySegment segment;
    private long offset;

    public Cursor(MemorySegment segment, long offset) {
      this.segment = Objects.requireNonNull(segment, "segment");
      if (offset < 0 || offset > segment.byteSize()) {
        throw new MalformedGgufException(
            "initial offset " + offset + " is outside a " + segment.byteSize() + "-byte segment");
      }
      this.offset = offset;
    }

    /** Returns the current byte offset. */
    public long offset() {
      return offset;
    }

    /** Returns the number of unread bytes. */
    public long remaining() {
      return segment.byteSize() - offset;
    }

    /** Reads a little-endian unsigned 32-bit integer (returned as int, interpret as unsigned). */
    public int readU32() {
      requireRemaining(4, "u32");
      int value = segment.get(LE_INT, offset);
      offset += 4;
      return value;
    }

    /** Reads a little-endian signed 32-bit integer. */
    public int readI32() {
      requireRemaining(4, "i32");
      int value = segment.get(LE_INT, offset);
      offset += 4;
      return value;
    }

    /** Reads a little-endian unsigned 64-bit integer (returned as long). */
    public long readU64() {
      requireRemaining(8, "u64");
      long value = segment.get(LE_LONG, offset);
      offset += 8;
      return value;
    }

    /** Reads a little-endian signed 64-bit integer. */
    public long readI64() {
      requireRemaining(8, "i64");
      long value = segment.get(LE_LONG, offset);
      offset += 8;
      return value;
    }

    /** Reads a little-endian 32-bit float. */
    public float readF32() {
      requireRemaining(4, "f32");
      float value = segment.get(LE_FLOAT, offset);
      offset += 4;
      return value;
    }

    /** Reads a little-endian 64-bit double. */
    public double readF64() {
      requireRemaining(8, "f64");
      double value = segment.get(LE_DOUBLE, offset);
      offset += 8;
      return value;
    }

    /** Reads a little-endian unsigned 16-bit integer (returned as int). */
    public int readU16() {
      requireRemaining(2, "u16");
      int value = Short.toUnsignedInt(segment.get(LE_SHORT, offset));
      offset += 2;
      return value;
    }

    /** Reads a little-endian signed 16-bit integer. */
    public short readI16() {
      requireRemaining(2, "i16");
      short value = segment.get(LE_SHORT, offset);
      offset += 2;
      return value;
    }

    /** Reads a single unsigned byte (returned as int 0-255). */
    public int readU8() {
      requireRemaining(1, "u8");
      int value = Byte.toUnsignedInt(segment.get(ValueLayout.JAVA_BYTE, offset));
      offset += 1;
      return value;
    }

    /** Reads a single signed byte. */
    public byte readI8() {
      requireRemaining(1, "i8");
      byte value = segment.get(ValueLayout.JAVA_BYTE, offset);
      offset += 1;
      return value;
    }

    /**
     * Reads a GGUF string: u64 length prefix followed by UTF-8 bytes. Invalid UTF-8 decodes to
     * U+FFFD, as llama.cpp copies string values without validating them (gguf.cpp:325-340) and
     * byte-level vocabularies store token pieces that are not whole UTF-8 sequences. Keys and
     * tensor names go through {@link #readStrictString} instead.
     */
    public String readString() {
      return new String(readStringBytes(), StandardCharsets.UTF_8);
    }

    /**
     * Reads a GGUF string that must be valid UTF-8, such as a metadata key or a tensor name, where
     * a lossy decode could make two different byte strings compare equal.
     *
     * @param description what the string is, for the error message
     */
    String readStrictString(String description) {
      byte[] bytes = readStringBytes();
      try {
        return StandardCharsets.UTF_8
            .newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
            .decode(ByteBuffer.wrap(bytes))
            .toString();
      } catch (CharacterCodingException invalid) {
        throw new MalformedGgufException(description + " is not valid UTF-8", invalid);
      }
    }

    private byte[] readStringBytes() {
      long length = readU64();
      if (length == 0) {
        return new byte[0];
      }
      if (length < 0 || length > Integer.MAX_VALUE) {
        throw new MalformedGgufException(
            "string length " + Long.toUnsignedString(length) + " cannot be represented in Java");
      }
      return readBytes((int) length, "string payload");
    }

    /** Copies the next {@code length} bytes out of the segment. */
    byte[] readBytes(int length, String valueType) {
      requireRemaining(length, valueType);
      byte[] bytes = new byte[length];
      MemorySegment.copy(segment, ValueLayout.JAVA_BYTE, offset, bytes, 0, length);
      offset += length;
      return bytes;
    }

    /**
     * Reads a boolean: one byte that must be 0 or 1. llama.cpp reads any non-zero byte as true
     * (gguf.cpp:316-323); this parser refuses the other 254 values, which no writer produces.
     */
    public boolean readBool() {
      long at = offset;
      int value = readU8();
      if (value > 1) {
        throw new MalformedGgufException(
            "bool byte " + value + " at offset " + at + " is neither 0 nor 1");
      }
      return value == 1;
    }

    private void requireRemaining(long byteCount, String valueType) {
      if (byteCount < 0 || byteCount > remaining()) {
        throw new MalformedGgufException(
            "cannot read "
                + byteCount
                + " bytes for "
                + valueType
                + " at offset "
                + offset
                + " from a "
                + segment.byteSize()
                + "-byte segment");
      }
    }
  }
}
