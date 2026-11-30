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
package com.integrallis.models.router.cache;

import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.Objects;

/**
 * Deterministic chained keys for the full token blocks of a rendered prompt.
 *
 * <p>Block {@code i}'s key is the SHA-256 of the compatibility fingerprint, block {@code i - 1}'s
 * key, the block's token IDs and the content digest of every media item whose placeholder tokens
 * overlap the block. Chaining makes a key name the whole prefix up to its block, so a shared key is
 * a shared prefix. The keys are a pure function of their inputs, never of a process-randomized
 * hash, so two processes derive the same key for the same prefix. Equal placeholder tokens for
 * different images produce different keys. A trailing partial block has no key.
 */
public final class PrefixBlockKeys {
  private PrefixBlockKeys() {}

  /** One key, the hex SHA-256 of its chained block. */
  public record BlockKey(String sha256) {
    public BlockKey {
      Objects.requireNonNull(sha256, "sha256");
      if (sha256.length() != 64) {
        throw new IllegalArgumentException("a block key is a 64-character SHA-256: " + sha256);
      }
    }
  }

  /**
   * A media item's placeholder tokens and the digest of its content.
   *
   * @param start index of the first placeholder token
   * @param length number of placeholder tokens
   * @param contentSha256 SHA-256 of the media content (not of its placeholder tokens)
   */
  public record MediaSpan(int start, int length, String contentSha256) {
    public MediaSpan {
      if (start < 0 || length < 1) {
        throw new IllegalArgumentException("a media span needs start >= 0 and length >= 1");
      }
      Objects.requireNonNull(contentSha256, "contentSha256");
      if (contentSha256.isBlank()) {
        throw new IllegalArgumentException("contentSha256 must not be blank");
      }
    }

    /** Returns the index after the last placeholder token. */
    public int end() {
      return start + length;
    }
  }

  /**
   * Returns the chained keys of every full block of {@code tokens}.
   *
   * @param compatibility the identity every key is scoped to
   * @param tokens the rendered prompt's token IDs
   * @param media media placeholder spans within {@code tokens}; empty for text
   * @param blockTokens tokens per block
   */
  public static List<BlockKey> chain(
      CacheCompatibility compatibility, int[] tokens, List<MediaSpan> media, int blockTokens) {
    Objects.requireNonNull(compatibility, "compatibility");
    Objects.requireNonNull(tokens, "tokens");
    List<MediaSpan> spans = List.copyOf(Objects.requireNonNull(media, "media"));
    if (blockTokens < 1) {
      throw new IllegalArgumentException("blockTokens must be positive");
    }
    for (MediaSpan span : spans) {
      if (span.end() > tokens.length) {
        throw new IllegalArgumentException("media span ends past the prompt: " + span);
      }
    }
    String scope = compatibility.fingerprint();
    List<BlockKey> keys = new ArrayList<>(tokens.length / blockTokens);
    String previous = "";
    for (int start = 0; start + blockTokens <= tokens.length; start += blockTokens) {
      int end = start + blockTokens;
      MessageDigest digest = CacheCompatibility.sha256();
      CacheCompatibility.update(digest, "kv-prefix-block/v1");
      CacheCompatibility.update(digest, scope);
      CacheCompatibility.update(digest, previous);
      CacheCompatibility.update(digest, Integer.toString(blockTokens));
      for (int index = start; index < end; index++) {
        int token = tokens[index];
        digest.update(
            new byte[] {
              (byte) (token >>> 24), (byte) (token >>> 16), (byte) (token >>> 8), (byte) token
            });
      }
      for (MediaSpan span : spans) {
        if (span.start() < end && span.end() > start) {
          CacheCompatibility.update(digest, span.start() + ":" + span.length());
          CacheCompatibility.update(digest, span.contentSha256());
        }
      }
      previous = HexFormat.of().formatHex(digest.digest());
      keys.add(new BlockKey(previous));
    }
    return List.copyOf(keys);
  }

  /** Returns how many leading keys two chains share. */
  public static int commonPrefix(List<BlockKey> left, List<BlockKey> right) {
    int limit = Math.min(left.size(), right.size());
    int index = 0;
    while (index < limit && left.get(index).equals(right.get(index))) {
      index++;
    }
    return index;
  }
}
