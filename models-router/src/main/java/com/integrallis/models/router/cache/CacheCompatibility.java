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

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.Objects;

/**
 * Everything that must match before one replica's resident KV blocks can serve another request.
 *
 * <p>The fields follow the {@code KVCacheEnvelopeV1} proposal in {@code
 * docs/proposals/model-intake-formats-and-kv-research.md}: the exact model artifact, the tokenizer
 * and chat template that produced the tokens, any adapters, the positional configuration, the cache
 * codec and layout, and the tenant boundary. A mismatch in any field is a cache miss, never a
 * conversion. The worker epoch is not part of compatibility; it travels on every {@link CacheEvent}
 * and decides whether an event is current.
 *
 * @param modelSha256 SHA-256 of the exact model artifact
 * @param tokenizer tokenizer identity, including special tokens
 * @param template chat-template renderer identity and revision
 * @param adapters adapter identities in application order; empty when none
 * @param positions positional configuration (RoPE base and scaling, context, sliding window)
 * @param cacheLayout KV codec and layout (dtype, quantizer, block geometry)
 * @param tenant the isolation boundary; blocks never cross it, whatever their contents
 */
public record CacheCompatibility(
    String modelSha256,
    String tokenizer,
    String template,
    List<String> adapters,
    String positions,
    String cacheLayout,
    String tenant) {
  public CacheCompatibility {
    modelSha256 = requireText(modelSha256, "modelSha256");
    tokenizer = requireText(tokenizer, "tokenizer");
    template = requireText(template, "template");
    adapters = List.copyOf(Objects.requireNonNull(adapters, "adapters"));
    positions = requireText(positions, "positions");
    cacheLayout = requireText(cacheLayout, "cacheLayout");
    tenant = requireText(tenant, "tenant");
  }

  /** Returns the same identity for another tenant. */
  public CacheCompatibility withTenant(String value) {
    return new CacheCompatibility(
        modelSha256, tokenizer, template, adapters, positions, cacheLayout, value);
  }

  /**
   * Returns a deterministic SHA-256 of every field, length-prefixed so that no two different
   * identities share an encoding. It is stable across processes and JVMs, unlike {@link
   * #hashCode()}, so it can key a distributed index.
   */
  public String fingerprint() {
    MessageDigest digest = sha256();
    update(digest, "kv-cache-compatibility/v1");
    update(digest, modelSha256);
    update(digest, tokenizer);
    update(digest, template);
    update(digest, Integer.toString(adapters.size()));
    adapters.forEach(adapter -> update(digest, adapter));
    update(digest, positions);
    update(digest, cacheLayout);
    update(digest, tenant);
    return HexFormat.of().formatHex(digest.digest());
  }

  static MessageDigest sha256() {
    try {
      return MessageDigest.getInstance("SHA-256");
    } catch (NoSuchAlgorithmException impossible) {
      throw new IllegalStateException("SHA-256 is unavailable", impossible);
    }
  }

  static void update(MessageDigest digest, String value) {
    byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
    digest.update(
        new byte[] {
          (byte) (bytes.length >>> 24),
          (byte) (bytes.length >>> 16),
          (byte) (bytes.length >>> 8),
          (byte) bytes.length
        });
    digest.update(bytes);
  }

  private static String requireText(String value, String name) {
    Objects.requireNonNull(value, name);
    if (value.isBlank()) {
      throw new IllegalArgumentException(name + " must not be blank");
    }
    return value;
  }
}
