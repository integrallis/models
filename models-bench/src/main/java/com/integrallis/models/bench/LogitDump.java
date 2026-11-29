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
package com.integrallis.models.bench;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * An engine-neutral dump of next-token logits (#477).
 *
 * <p>A dump is a directory of three files, the layout Splash's {@code logit_compare.py} reads, so a
 * dump written here is readable there and the other way round:
 *
 * <ul>
 *   <li>{@code sequences.txt}: one token sequence per line, its ids separated by spaces;
 *   <li>{@code records.txt}: one scored prefix per line, the index of its sequence and the prefix's
 *       length in tokens, separated by a space;
 *   <li>{@code logits.f32}: per record, in record order, the logits after that prefix over the
 *       whole vocabulary as little-endian IEEE-754 binary32 values.
 * </ul>
 *
 * <p>Every prefix is proper: the sequence goes on after it, and the token it goes on with is the
 * token whose negative log likelihood a comparison reports. Rows are read on demand, so a dump of a
 * large vocabulary does not have to fit in the heap.
 */
final class LogitDump implements AutoCloseable {

  static final String SEQUENCES = "sequences.txt";
  static final String RECORDS = "records.txt";
  static final String LOGITS = "logits.f32";

  private final Path directory;
  private final List<int[]> sequences;
  private final int[] recordSequences;
  private final int[] recordPrefixes;
  private final int vocabularySize;
  private final FileChannel logits;

  private LogitDump(
      Path directory,
      List<int[]> sequences,
      int[] recordSequences,
      int[] recordPrefixes,
      int vocabularySize,
      FileChannel logits) {
    this.directory = directory;
    this.sequences = sequences;
    this.recordSequences = recordSequences;
    this.recordPrefixes = recordPrefixes;
    this.vocabularySize = vocabularySize;
    this.logits = logits;
  }

  /** Opens and validates the dump in {@code directory}. */
  static LogitDump open(Path directory) throws IOException {
    List<int[]> sequences = new ArrayList<>();
    for (String line : Files.readAllLines(directory.resolve(SEQUENCES), StandardCharsets.UTF_8)) {
      sequences.add(parseIds(line));
    }
    List<int[]> records = new ArrayList<>();
    for (String line : Files.readAllLines(directory.resolve(RECORDS), StandardCharsets.UTF_8)) {
      if (line.isBlank()) {
        continue;
      }
      int[] fields = parseIds(line);
      if (fields.length != 2) {
        throw new IllegalArgumentException(
            directory + ": record line is not '<sequence> <prefix>': " + line);
      }
      records.add(fields);
    }
    if (records.isEmpty()) {
      throw new IllegalArgumentException(directory + ": the dump holds no records");
    }
    int[] recordSequences = new int[records.size()];
    int[] recordPrefixes = new int[records.size()];
    for (int index = 0; index < records.size(); index++) {
      int sequence = records.get(index)[0];
      int prefix = records.get(index)[1];
      if (sequence < 0 || sequence >= sequences.size()) {
        throw new IllegalArgumentException(
            directory + ": record " + index + " names no sequence: " + sequence);
      }
      if (prefix <= 0 || prefix >= sequences.get(sequence).length) {
        throw new IllegalArgumentException(
            directory + ": record " + index + " is no proper prefix of sequence " + sequence);
      }
      recordSequences[index] = sequence;
      recordPrefixes[index] = prefix;
    }
    Path logitsFile = directory.resolve(LOGITS);
    long bytes = Files.size(logitsFile);
    long rowBytes = bytes / records.size();
    if (bytes == 0 || bytes % records.size() != 0 || rowBytes % Float.BYTES != 0) {
      throw new IllegalArgumentException(
          directory + ": " + LOGITS + " does not hold one row per record");
    }
    long vocabulary = rowBytes / Float.BYTES;
    if (vocabulary < 2 || vocabulary > Integer.MAX_VALUE) {
      throw new IllegalArgumentException(directory + ": implausible vocabulary size " + vocabulary);
    }
    FileChannel channel = FileChannel.open(logitsFile, StandardOpenOption.READ);
    return new LogitDump(
        directory,
        List.copyOf(sequences),
        recordSequences,
        recordPrefixes,
        (int) vocabulary,
        channel);
  }

  Path directory() {
    return directory;
  }

  int records() {
    return recordSequences.length;
  }

  int sequenceCount() {
    return sequences.size();
  }

  int[] sequence(int index) {
    return sequences.get(index).clone();
  }

  int vocabularySize() {
    return vocabularySize;
  }

  int recordSequence(int record) {
    return recordSequences[record];
  }

  int recordPrefixLength(int record) {
    return recordPrefixes[record];
  }

  /** The tokens of the record's prefix. */
  List<Integer> prefixKey(int record) {
    int[] tokens = sequences.get(recordSequences[record]);
    List<Integer> key = new ArrayList<>(recordPrefixes[record]);
    for (int index = 0; index < recordPrefixes[record]; index++) {
      key.add(tokens[index]);
    }
    return key;
  }

  /** The token the record's sequence goes on with after its prefix. */
  int nextToken(int record) {
    return sequences.get(recordSequences[record])[recordPrefixes[record]];
  }

  /** The record's logits row. */
  float[] row(int record) {
    ByteBuffer buffer =
        ByteBuffer.allocate(vocabularySize * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
    long offset = (long) record * vocabularySize * Float.BYTES;
    try {
      while (buffer.hasRemaining()) {
        int read = logits.read(buffer, offset + buffer.position());
        if (read < 0) {
          throw new IllegalStateException(directory + ": " + LOGITS + " ended inside a row");
        }
      }
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
    buffer.flip();
    float[] row = new float[vocabularySize];
    buffer.asFloatBuffer().get(row);
    return row;
  }

  @Override
  public void close() throws IOException {
    logits.close();
  }

  /** Starts a dump in {@code directory} over the given sequences. */
  static Writer create(Path directory, List<int[]> sequences) throws IOException {
    return new Writer(directory, sequences);
  }

  /** Appends records to a new dump. Rows must all have the same length. */
  static final class Writer implements AutoCloseable {
    private final List<int[]> sequences;
    private final BufferedWriter records;
    private final FileChannel logits;
    private int vocabularySize = -1;
    private int written;

    private Writer(Path directory, List<int[]> sequences) throws IOException {
      Files.createDirectories(directory);
      this.sequences = List.copyOf(sequences);
      StringBuilder text = new StringBuilder();
      for (int[] sequence : this.sequences) {
        if (sequence.length < 2) {
          throw new IllegalArgumentException("a dumped sequence needs at least two tokens");
        }
        for (int index = 0; index < sequence.length; index++) {
          text.append(index == 0 ? "" : " ").append(sequence[index]);
        }
        text.append('\n');
      }
      Files.writeString(directory.resolve(SEQUENCES), text, StandardCharsets.UTF_8);
      this.records = Files.newBufferedWriter(directory.resolve(RECORDS), StandardCharsets.UTF_8);
      this.logits =
          FileChannel.open(
              directory.resolve(LOGITS),
              StandardOpenOption.CREATE,
              StandardOpenOption.TRUNCATE_EXISTING,
              StandardOpenOption.WRITE);
    }

    /** Writes the logits after the first {@code prefix} tokens of {@code sequence}. */
    void append(int sequence, int prefix, float[] row) throws IOException {
      if (sequence < 0 || sequence >= sequences.size()) {
        throw new IllegalArgumentException("unknown sequence: " + sequence);
      }
      if (prefix <= 0 || prefix >= sequences.get(sequence).length) {
        throw new IllegalArgumentException("prefix " + prefix + " is not proper");
      }
      if (vocabularySize < 0) {
        vocabularySize = row.length;
      } else if (row.length != vocabularySize) {
        throw new IllegalArgumentException(
            "row has " + row.length + " logits; earlier rows had " + vocabularySize);
      }
      ByteBuffer buffer =
          ByteBuffer.allocate(row.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
      buffer.asFloatBuffer().put(row);
      while (buffer.hasRemaining()) {
        logits.write(buffer);
      }
      records.write(sequence + " " + prefix + "\n");
      written++;
    }

    int written() {
      return written;
    }

    @Override
    public void close() throws IOException {
      try (records;
          logits) {
        records.flush();
      }
    }
  }

  private static int[] parseIds(String line) {
    String trimmed = line.trim();
    if (trimmed.isEmpty()) {
      return new int[0];
    }
    return Arrays.stream(trimmed.split("\\s+")).mapToInt(Integer::parseInt).toArray();
  }
}
