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

import java.util.HashMap;
import java.util.Map;
import java.util.Optional;

/**
 * GGUF tensor types with their block sizes and byte sizes per block.
 *
 * <p>Ids, block sizes and byte sizes follow llama.cpp: the {@code ggml_type} enum in {@code
 * ggml/include/ggml.h} and the {@code type_traits} table in {@code ggml/src/ggml.c}, whose byte
 * sizes are the {@code sizeof} of the block structs in {@code ggml/src/ggml-common.h}. A type in
 * this table parses and sizes correctly; whether it can be read or multiplied is a separate
 * question, answered where the data is used (see {@link GgufTensorValues}), which fails with
 * "unsupported tensor type" for a type with no kernel.
 */
public enum GgufTensorType {
  F32(0, 1, 4),
  F16(1, 1, 2),
  Q4_0(2, 32, 18),
  Q4_1(3, 32, 20),
  Q5_0(6, 32, 22),
  Q5_1(7, 32, 24),
  Q8_0(8, 32, 34),
  Q8_1(9, 32, 36),
  Q2_K(10, 256, 84),
  Q3_K(11, 256, 110),
  Q4_K(12, 256, 144),
  Q5_K(13, 256, 176),
  Q6_K(14, 256, 210),
  Q8_K(15, 256, 292),
  BF16(30, 1, 2),
  MXFP4(39, 32, 17),

  /**
   * Upstream ternary, 1.6875 bpw: 48 bytes of base-3 trits (5 per byte), 4 bytes of 4-per-byte
   * trits, one fp16 scale, per 256 weights.
   */
  TQ1_0(34, 256, 54),

  /** Upstream ternary, 2.0625 bpw: 64 bytes at 2 bits per element plus one fp16 scale, per 256. */
  TQ2_0(35, 256, 66),

  /**
   * PrismML-private 2-bit at group 128, 2.125 bpw. Not ternary despite living beside the ternary
   * types: the four codes map to -1, 0, +1 and <b>+2</b>. The fp16 scale is the <b>first</b> field,
   * where upstream's equivalent puts it last. Id 142 is not assigned upstream, but it lies inside
   * upstream's id range ({@code GGML_TYPE_COUNT} is 144) and beside its {@code PTQ1_0 = 143}.
   */
  PQ2_0(142, 128, 34),

  /**
   * Ternary at group 128, 1.75 bpw. The same base-3 trit packing as {@link #TQ1_0} with one fp16
   * scale per 128 weights instead of per 256, which is what makes it lossless for checkpoints
   * already ternary at group 128 -- a 256-wide scale has to discard one of the two group scales it
   * straddles. Upstream now assigns the same id with the same block and byte size ({@code
   * GGML_TYPE_PTQ1_0 = 143}, {@code block_ptq1_0}).
   */
  PTQ1_0(143, 128, 28),

  // Upstream types this build parses and sizes. Appended so existing ordinals do not move.
  IQ2_XXS(16, 256, 66),
  IQ2_XS(17, 256, 74),
  IQ3_XXS(18, 256, 98),
  IQ1_S(19, 256, 50),
  IQ4_NL(20, 32, 18),
  IQ3_S(21, 256, 110),
  IQ2_S(22, 256, 82),
  IQ4_XS(23, 256, 136),
  I8(24, 1, 1),
  I16(25, 1, 2),
  I32(26, 1, 4),
  I64(27, 1, 8),
  F64(28, 1, 8),
  IQ1_M(29, 256, 56),
  NVFP4(40, 64, 36),
  Q1_0(41, 128, 18),
  Q2_0(42, 64, 18),
  F8_E4M3(43, 1, 1);

  /**
   * Ids llama.cpp assigned and then removed from GGUF files ({@code ggml.h}, the commented-out
   * enum entries), with their former names.
   */
  private static final Map<Integer, String> REMOVED_UPSTREAM =
      Map.of(
          4, "Q4_2",
          5, "Q4_3",
          31, "Q4_0_4_4",
          32, "Q4_0_4_8",
          33, "Q4_0_8_8",
          36, "IQ4_NL_4_4",
          37, "IQ4_NL_4_8",
          38, "IQ4_NL_8_8");

  private static final Map<Integer, GgufTensorType> BY_ID = new HashMap<>();

  static {
    for (GgufTensorType type : values()) {
      BY_ID.put(type.id, type);
    }
  }

  private final int id;
  private final int blockSize;
  private final int typeSize;

  GgufTensorType(int id, int blockSize, int typeSize) {
    this.id = id;
    this.blockSize = blockSize;
    this.typeSize = typeSize;
  }

  /** Returns the numeric id for this tensor type in the GGUF spec. */
  public int id() {
    return id;
  }

  /** Returns the number of elements per quantization block. */
  public int blockSize() {
    return blockSize;
  }

  /** Returns the byte size per block (or per element for unquantized types). */
  public int typeSize() {
    return typeSize;
  }

  /**
   * The former name of an id llama.cpp assigned and later removed from GGUF files, or empty for
   * any other id.
   */
  static Optional<String> removedUpstream(int id) {
    return Optional.ofNullable(REMOVED_UPSTREAM.get(id));
  }

  /** Looks up a tensor type by its numeric id. */
  public static GgufTensorType fromId(int id) {
    GgufTensorType type = BY_ID.get(id);
    if (type == null) {
      throw new IllegalArgumentException("Unknown GGUF tensor type id: " + id);
    }
    return type;
  }
}
