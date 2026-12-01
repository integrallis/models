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

import com.integrallis.models.router.cache.PrefixBlockKeys.BlockKey;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * A replica's cache lifecycle event.
 *
 * <p>Every event names its replica and the worker epoch that emitted it; a restarted worker must
 * use a larger epoch ({@link ReplicaCacheIndex} describes how it treats a reused one). Within an
 * epoch, {@link Stored}, {@link Removed} and {@link Cleared} carry consecutive sequence numbers
 * starting at 1, so a receiver can tell a duplicate, a reordering and a loss apart. {@link
 * Heartbeat} and {@link Snapshot} carry the last sequence number they reflect and do not consume
 * one.
 */
public sealed interface CacheEvent {
  /** Returns the replica that emitted the event. */
  String replicaId();

  /** Returns the emitting worker's epoch. */
  long epoch();

  /** Returns the event's sequence number, or the last one it reflects. */
  long sequence();

  /** Whether the event consumes a sequence number. */
  default boolean sequenced() {
    return true;
  }

  /**
   * Blocks became resident under one compatibility.
   *
   * @param compatibility the {@link CacheCompatibility#fingerprint()} the keys are scoped to
   * @param keys the block keys, in chain order
   */
  record Stored(
      String replicaId, long epoch, long sequence, String compatibility, List<BlockKey> keys)
      implements CacheEvent {
    public Stored {
      requireHeader(replicaId, epoch, sequence, 1);
      Objects.requireNonNull(compatibility, "compatibility");
      keys = List.copyOf(keys);
    }
  }

  /** Blocks stopped being resident (evicted, rewound or released). */
  record Removed(
      String replicaId, long epoch, long sequence, String compatibility, List<BlockKey> keys)
      implements CacheEvent {
    public Removed {
      requireHeader(replicaId, epoch, sequence, 1);
      Objects.requireNonNull(compatibility, "compatibility");
      keys = List.copyOf(keys);
    }
  }

  /** Every block of the replica stopped being resident. */
  record Cleared(String replicaId, long epoch, long sequence) implements CacheEvent {
    public Cleared {
      requireHeader(replicaId, epoch, sequence, 1);
    }
  }

  /** The replica is alive and has emitted events up to {@code sequence}. */
  record Heartbeat(String replicaId, long epoch, long sequence) implements CacheEvent {
    public Heartbeat {
      requireHeader(replicaId, epoch, sequence, 0);
    }

    @Override
    public boolean sequenced() {
      return false;
    }
  }

  /**
   * The replica's complete resident state as of {@code sequence}, for recovery after a loss or a
   * restart.
   *
   * @param resident block keys by compatibility fingerprint
   */
  record Snapshot(String replicaId, long epoch, long sequence, Map<String, Set<BlockKey>> resident)
      implements CacheEvent {
    public Snapshot {
      requireHeader(replicaId, epoch, sequence, 0);
      Map<String, Set<BlockKey>> copy = new LinkedHashMap<>();
      Objects.requireNonNull(resident, "resident")
          .forEach((scope, keys) -> copy.put(scope, Set.copyOf(keys)));
      resident = Map.copyOf(copy);
    }

    @Override
    public boolean sequenced() {
      return false;
    }
  }

  private static void requireHeader(String replicaId, long epoch, long sequence, long minimum) {
    Objects.requireNonNull(replicaId, "replicaId");
    if (replicaId.isBlank()) {
      throw new IllegalArgumentException("replicaId must not be blank");
    }
    if (epoch < 0 || sequence < minimum) {
      throw new IllegalArgumentException(
          "epoch must be >= 0 and sequence >= " + minimum + ": " + epoch + "/" + sequence);
    }
  }
}
