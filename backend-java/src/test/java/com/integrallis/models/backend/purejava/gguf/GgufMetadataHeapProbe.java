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

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryMXBean;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * Forked-JVM probe for metadata heap cost. {@code write <file> <bytes>} writes a GGUF holding one
 * uint8 array of that many bytes; {@code parse <file>} maps and parses it, then prints the heap
 * retained by the parsed metadata (used heap after a full collection, minus the same before the
 * parse) or the exception that stopped it. It uses only the public parser API, so the same source
 * compiles against an earlier build for a before/after comparison.
 */
public final class GgufMetadataHeapProbe {

  private GgufMetadataHeapProbe() {}

  public static void main(String[] args) throws IOException {
    Path file = Path.of(args[1]);
    switch (args[0]) {
      case "write" -> write(file, Long.parseLong(args[2]));
      case "parse" -> parse(file);
      default -> throw new IllegalArgumentException("mode must be write or parse: " + args[0]);
    }
  }

  static void write(Path file, long length) throws IOException {
    byte[] key = "test.blob".getBytes(StandardCharsets.UTF_8);
    ByteBuffer header = ByteBuffer.allocate(4 + 4 + 8 + 8 + 8 + key.length + 4 + 4 + 8);
    header.order(ByteOrder.LITTLE_ENDIAN);
    header.putInt(GgufConstants.MAGIC).putInt(3).putLong(0).putLong(1);
    header.putLong(key.length).put(key).putInt(9).putInt(0).putLong(length);
    header.flip();
    try (FileChannel channel =
        FileChannel.open(
            file,
            StandardOpenOption.CREATE,
            StandardOpenOption.WRITE,
            StandardOpenOption.TRUNCATE_EXISTING)) {
      channel.write(header);
      ByteBuffer chunk = ByteBuffer.allocate(1 << 20);
      for (int index = 0; index < chunk.capacity(); index++) {
        chunk.put(index, (byte) index);
      }
      long written = 0;
      while (written < length) {
        chunk.clear().limit((int) Math.min(chunk.capacity(), length - written));
        written += channel.write(chunk);
      }
    }
  }

  static void parse(Path file) throws IOException {
    MemoryMXBean memory = ManagementFactory.getMemoryMXBean();
    long before = usedAfterGc(memory);
    try (Arena arena = Arena.ofConfined()) {
      GgufFile parsed;
      try {
        parsed = GgufParser.parse(file, arena);
      } catch (RuntimeException | OutOfMemoryError failure) {
        System.out.println("FAILED " + failure);
        return;
      }
      long after = usedAfterGc(memory);
      int length = parsed.metadata().getArraySize("test.blob").orElse(-1);
      System.out.println("maxHeap " + Runtime.getRuntime().maxMemory());
      System.out.println("fileBytes " + java.nio.file.Files.size(file));
      System.out.println("arrayLength " + length);
      System.out.println("retainedHeapBytes " + (after - before));
      System.out.println("PARSED " + (parsed.metadata().entries().size() == 1));
    }
  }

  private static long usedAfterGc(MemoryMXBean memory) {
    for (int round = 0; round < 3; round++) {
      System.gc();
    }
    return memory.getHeapMemoryUsage().getUsed();
  }
}
