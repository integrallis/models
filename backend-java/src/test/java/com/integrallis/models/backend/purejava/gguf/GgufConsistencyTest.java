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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.ByteArrayOutputStream;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * The consistency checks llama.cpp's GGUF reader makes ({@code ggml/src/gguf.cpp}), each driven
 * through {@link GgufParser#parseSegment} with bytes written by hand, so a test can say exactly
 * what the file holds, including what no well-behaved writer would produce.
 */
@Tag("unit")
class GgufConsistencyTest {

  private static final int UINT8 = 0;
  private static final int UINT32 = 4;
  private static final int BOOL = 7;
  private static final int STRING = 8;
  private static final int ARRAY = 9;
  private static final int UINT64 = 10;

  // D1: general.alignment must be a uint32 (gguf.cpp:608-615).

  @Test
  void alignmentDeclaredAsUint64IsRejectedInsteadOfIgnored() {
    float[] values = {1, 2, 3, 4, 5, 6, 7, 8};
    Gguf file = new Gguf().kv("general.alignment", UINT64, le64(64));
    file.tensor("t", GgufTensorType.F32, new long[] {8}, 0);
    byte[] bytes = file.build(64, f32(values));

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("general.alignment")
        .hasMessageContaining("UINT32")
        .hasMessageContaining("UINT64");
  }

  @Test
  void alignmentLargerThanTheFileIsRejected() {
    byte[] bytes = new Gguf().kv("general.alignment", UINT32, le32(1 << 30)).build(0, new byte[0]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("general.alignment " + (1 << 30))
        .hasMessageContaining("larger than the file");
  }

  @Test
  void alignmentDeclaredAsUint32StillPlacesTensorData() {
    float[] values = {1, 2, 3, 4, 5, 6, 7, 8};
    Gguf file = new Gguf().kv("general.alignment", UINT32, le32(64));
    file.tensor("t", GgufTensorType.F32, new long[] {8}, 0);
    GgufFile parsed = parse(file.build(64, f32(values)));

    assertThat(parsed.tensorDataOffset() % 64).isZero();
    assertThat(GgufTensorValues.toFloatArray(parsed.getTensor("t"))).containsExactly(values);
  }

  // D2: duplicate tensor names (gguf.cpp:655-660).

  @Test
  void duplicateTensorNameIsRejected() {
    Gguf file = new Gguf();
    file.tensor("w", GgufTensorType.F32, new long[] {8}, 0);
    file.tensor("w", GgufTensorType.F32, new long[] {8}, 32);
    byte[] bytes = file.build(32, new byte[64]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("duplicate tensor name 'w'");
  }

  // D3: metadata keys (gguf.cpp:553-565) and strict UTF-8 for keys and tensor names.

  @Test
  void duplicateMetadataKeyIsRejected() {
    byte[] bytes =
        new Gguf()
            .kv("general.name", STRING, str("first"))
            .kv("general.name", STRING, str("second"))
            .build(0, new byte[0]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("duplicate metadata key 'general.name'");
  }

  @Test
  void emptyMetadataKeyIsRejected() {
    byte[] bytes = new Gguf().kv("", UINT32, le32(1)).build(0, new byte[0]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("metadata key 0 is empty");
  }

  @Test
  void metadataKeyWithNulIsRejected() {
    byte[] bytes = new Gguf().kv("a\0b", UINT32, le32(1)).build(0, new byte[0]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("metadata key 0 contains a NUL byte");
  }

  @Test
  void metadataKeyThatIsNotUtf8IsRejectedInsteadOfReplaced() {
    byte[] bytes =
        new Gguf().kvRawKey(new byte[] {(byte) 0xC3, 0x28}, UINT32, le32(1)).build(0, new byte[0]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("metadata key 0 is not valid UTF-8");
  }

  @Test
  void tensorNameThatIsNotUtf8IsRejected() {
    Gguf file = new Gguf();
    file.tensorRawName(new byte[] {'w', (byte) 0xFF}, GgufTensorType.F32, new long[] {8}, 0);
    byte[] bytes = file.build(32, new byte[32]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("tensor name 0 is not valid UTF-8");
  }

  /**
   * String values keep llama.cpp's behaviour: its reader copies the bytes without validating them
   * (gguf.cpp:325-340), and byte-level vocabularies store token pieces that are not whole UTF-8
   * sequences. They decode as before, with U+FFFD for the invalid bytes.
   */
  @Test
  void stringValueThatIsNotUtf8StillParses() {
    byte[] raw = {'a', (byte) 0xC3, 0x28};
    byte[] bytes = new Gguf().kv("k", STRING, rawStr(raw)).build(0, new byte[0]);

    assertThat(parse(bytes).metadata().getString("k")).hasValue("a�(");
  }

  // D4: the row, not the whole tensor, must be a whole number of blocks (gguf.cpp:733-741).

  @Test
  void rowThatIsNotAWholeNumberOfBlocksIsRejected() {
    Gguf file = new Gguf();
    file.tensor("q", GgufTensorType.Q8_0, new long[] {16, 2}, 0);
    byte[] bytes = file.build(32, new byte[34]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("tensor 'q' (Q8_0) has 16 elements per row")
        .hasMessageContaining("block size 32");
  }

  /** The same rule guards every size computed from a tensor info, not only parsed ones. */
  @Test
  void byteSizeRefusesARowThatIsNotAWholeNumberOfBlocks() {
    var info = new GgufTensorInfo("q", 2, new long[] {16, 2}, GgufTensorType.Q8_0, 0);

    assertThatThrownBy(info::byteSize)
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("row of 16 elements is not a multiple of Q8_0 block size 32");
  }

  // D6: upstream tensor types parse; removed ids are unsupported, not malformed.

  @Test
  void iqTensorParsesWithUpstreamBlockLayout() {
    Gguf file = new Gguf();
    file.tensor("iq", GgufTensorType.fromId(16), new long[] {256, 2}, 0);
    GgufFile parsed = parse(file.build(32, new byte[132]));

    GgufTensorInfo info = parsed.tensorInfos().getFirst();
    assertThat(info.type().name()).isEqualTo("IQ2_XXS");
    assertThat(info.byteSize()).isEqualTo(132);
  }

  @Test
  void typeWithoutADequantizerFailsAtUseNotAtParse() {
    Gguf file = new Gguf();
    file.tensor("iq", GgufTensorType.fromId(23), new long[] {256}, 0);
    GgufFile parsed = parse(file.build(32, new byte[136]));

    assertThatThrownBy(() -> GgufTensorValues.toFloatArray(parsed.getTensor("iq")))
        .isInstanceOf(UnsupportedOperationException.class)
        .hasMessageContaining("unsupported tensor type IQ4_XS");
  }

  @Test
  void idRemovedUpstreamIsUnsupportedNotMalformed() {
    Gguf file = new Gguf();
    file.tensorRawType("old", 31, new long[] {32}, 0);
    byte[] bytes = file.build(32, new byte[18]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(UnsupportedGgufException.class)
        .isNotInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("tensor 'old' has tensor type 31 (Q4_0_4_4)")
        .hasMessageContaining("removed");
  }

  @Test
  void idNobodyAssignedIsStillMalformed() {
    Gguf file = new Gguf();
    file.tensorRawType("odd", 100, new long[] {32}, 0);
    byte[] bytes = file.build(32, new byte[32]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("tensor 'odd' has invalid type 100");
  }

  // D7: version first, with byte-order detection (gguf.cpp:475-500).

  @Test
  void bigEndianFileIsNamedAsSuch() {
    byte[] bytes = new Gguf().build(0, new byte[0]);
    ByteBuffer header = ByteBuffer.wrap(bytes);
    header.order(ByteOrder.BIG_ENDIAN).putInt(4, 3).putLong(8, 0).putLong(16, 0);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(UnsupportedGgufException.class)
        .hasMessageContaining("big-endian GGUF is not supported");
  }

  @Test
  void versionOneIsNamedAsUnsupported() {
    byte[] bytes = new Gguf().build(0, new byte[0]);
    // A v1 header has 32-bit counts, so the 64-bit counts read as garbage if version is skipped.
    ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).putInt(4, 1).putLong(8, -1L);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(UnsupportedGgufException.class)
        .hasMessageContaining("GGUF version 1 is not supported");
  }

  // D8: bool bytes, tensor-name length and NUL (gguf.cpp:644-652).

  @Test
  void boolByteOtherThanZeroOrOneIsRejected() {
    byte[] bytes = new Gguf().kv("flag", BOOL, new byte[] {2}).build(0, new byte[0]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("bool byte 2");
  }

  @Test
  void boolArrayByteOtherThanZeroOrOneIsRejected() {
    byte[] array = concat(le32(BOOL), le64(2), new byte[] {1, (byte) 0xFF});
    byte[] bytes = new Gguf().kv("flags", ARRAY, array).build(0, new byte[0]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("bool byte 255");
  }

  @Test
  void tensorNameOfSixtyFourBytesIsRejected() {
    Gguf file = new Gguf();
    file.tensor("n".repeat(64), GgufTensorType.F32, new long[] {8}, 0);
    byte[] bytes = file.build(32, new byte[32]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("tensor name 0 is 64 bytes")
        .hasMessageContaining("at most 63");
  }

  @Test
  void tensorNameOfSixtyThreeBytesIsAccepted() {
    Gguf file = new Gguf();
    file.tensor("n".repeat(63), GgufTensorType.F32, new long[] {8}, 0);

    assertThat(parse(file.build(32, new byte[32])).hasTensor("n".repeat(63))).isTrue();
  }

  @Test
  void tensorNameWithNulIsRejected() {
    Gguf file = new Gguf();
    file.tensor("a\0b", GgufTensorType.F32, new long[] {8}, 0);
    byte[] bytes = file.build(32, new byte[32]);

    assertThatThrownBy(() -> parse(bytes))
        .isInstanceOf(MalformedGgufException.class)
        .hasMessageContaining("tensor name 0 contains a NUL byte");
  }

  // D5: compact arrays keep their values and equality.

  @Test
  void compactArraysReadBackThroughEveryAccessor() {
    byte[] u8 = concat(le32(UINT8), le64(3), new byte[] {1, (byte) 200, 3});
    byte[] u64 = concat(le32(UINT64), le64(2), le64(7), le64(-1));
    byte[] bools = concat(le32(BOOL), le64(2), new byte[] {1, 0});
    byte[] strings = concat(le32(STRING), le64(2), str("x"), str("yz"));
    byte[] bytes =
        new Gguf()
            .kv("u8", ARRAY, u8)
            .kv("u64", ARRAY, u64)
            .kv("b", ARRAY, bools)
            .kv("s", ARRAY, strings)
            .build(0, new byte[0]);

    GgufMetadata metadata = parse(bytes).metadata();
    assertThat(metadata.getByteArray("u8"))
        .hasValueSatisfying(value -> assertThat(value).containsExactly(1, (byte) 200, 3));
    assertThat(metadata.getArraySize("u8")).hasValue(3);
    assertThat(metadata.getBoolArray("b")).hasValue(java.util.List.of(true, false));
    assertThat(metadata.getStringArray("s")).hasValue(java.util.List.of("x", "yz"));
    var array = (GgufMetadataValue.ArrayValue) metadata.get("u64").orElseThrow();
    assertThat(array.elements())
        .containsExactly(
            new GgufMetadataValue.Uint64Value(7), new GgufMetadataValue.Uint64Value(-1));
    assertThat(array)
        .isEqualTo(
            new GgufMetadataValue.ArrayValue(
                GgufValueType.UINT64,
                java.util.List.of(
                    new GgufMetadataValue.Uint64Value(7), new GgufMetadataValue.Uint64Value(-1))));
    var u8Array = (GgufMetadataValue.ArrayValue) metadata.get("u8").orElseThrow();
    assertThat(u8Array.elements().get(1)).isEqualTo(new GgufMetadataValue.Uint8Value(200));
  }

  // --- helpers ---

  private static GgufFile parse(byte[] bytes) {
    return GgufParser.parseSegment(MemorySegment.ofArray(bytes));
  }

  /** Writes GGUF v3 bytes field by field, so a test controls every byte. */
  private static final class Gguf {
    private final ByteArrayOutputStream kvs = new ByteArrayOutputStream();
    private final ByteArrayOutputStream tensors = new ByteArrayOutputStream();
    private int kvCount;
    private int tensorCount;

    Gguf kv(String key, int type, byte[] value) {
      return kvRawKey(key.getBytes(StandardCharsets.UTF_8), type, value);
    }

    Gguf kvRawKey(byte[] key, int type, byte[] value) {
      kvs.writeBytes(rawStr(key));
      kvs.writeBytes(le32(type));
      kvs.writeBytes(value);
      kvCount++;
      return this;
    }

    void tensor(String name, GgufTensorType type, long[] shape, long offset) {
      tensorRawName(name.getBytes(StandardCharsets.UTF_8), type, shape, offset);
    }

    void tensorRawName(byte[] name, GgufTensorType type, long[] shape, long offset) {
      writeTensor(name, type.id(), shape, offset);
    }

    void tensorRawType(String name, int typeId, long[] shape, long offset) {
      writeTensor(name.getBytes(StandardCharsets.UTF_8), typeId, shape, offset);
    }

    private void writeTensor(byte[] name, int typeId, long[] shape, long offset) {
      tensors.writeBytes(rawStr(name));
      tensors.writeBytes(le32(shape.length));
      for (long dimension : shape) {
        tensors.writeBytes(le64(dimension));
      }
      tensors.writeBytes(le32(typeId));
      tensors.writeBytes(le64(offset));
      tensorCount++;
    }

    /** Header, KVs and tensor infos, padded to {@code alignment} when non-zero, then data. */
    byte[] build(int alignment, byte[] data) {
      ByteArrayOutputStream out = new ByteArrayOutputStream();
      out.writeBytes(le32(GgufConstants.MAGIC));
      out.writeBytes(le32(3));
      out.writeBytes(le64(tensorCount));
      out.writeBytes(le64(kvCount));
      out.writeBytes(kvs.toByteArray());
      out.writeBytes(tensors.toByteArray());
      if (alignment > 0) {
        while (out.size() % alignment != 0) {
          out.write(0);
        }
      }
      out.writeBytes(data);
      return out.toByteArray();
    }
  }

  static byte[] le32(int value) {
    return ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(value).array();
  }

  static byte[] le64(long value) {
    return ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(value).array();
  }

  static byte[] str(String value) {
    return rawStr(value.getBytes(StandardCharsets.UTF_8));
  }

  static byte[] rawStr(byte[] value) {
    return concat(le64(value.length), value);
  }

  private static byte[] f32(float[] values) {
    ByteBuffer buffer = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
    for (float value : values) {
      buffer.putFloat(value);
    }
    return buffer.array();
  }

  static byte[] concat(byte[]... parts) {
    int length = Arrays.stream(parts).mapToInt(part -> part.length).sum();
    byte[] out = new byte[length];
    int position = 0;
    for (byte[] part : parts) {
      System.arraycopy(part, 0, out, position, part.length);
      position += part.length;
    }
    return out;
  }
}
