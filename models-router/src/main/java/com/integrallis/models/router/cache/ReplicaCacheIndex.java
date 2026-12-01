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
import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.OptionalInt;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.function.Consumer;

/**
 * A bounded, event-driven index of which replica holds which prefix blocks (#397).
 *
 * <p>It stores locations and metadata only, never KV tensors. Replicas report through {@link
 * #accept(CacheEvent)}; placement asks {@link #match} how much of a request's block chain each
 * replica holds. Only state the index can vouch for earns credit:
 *
 * <ul>
 *   <li>an event from an older epoch than the replica's current one is ignored; a newer epoch is a
 *       restart and discards everything known about the replica;
 *   <li>a restarted worker must announce a larger epoch than its previous incarnation. An
 *       announcement ({@link CacheEvent.Snapshot} with sequence 0) at the current epoch after
 *       sequenced events were applied reveals a reused epoch: everything known about the replica is
 *       discarded and it stays {@link Status#STALE} until a snapshot at or past the previous
 *       incarnation's sequence, or a larger epoch, arrives. Any other snapshot older than the
 *       applied sequence is a duplicate;
 *   <li>a duplicate sequence number is ignored, and a gap holds later events in a reorder buffer
 *       bounded by {@code reorderWindow} events and by {@code maxEntries} keys; while a gap is
 *       open, or once the buffer overflows, the replica is {@link Status#STALE} until the missing
 *       events or a {@link CacheEvent.Snapshot} arrive;
 *   <li>a {@link CacheEvent.Heartbeat} ahead of the applied sequence reveals lost events and opens
 *       a gap; silence longer than the expiry makes the replica {@link Status#EXPIRED}. An expired
 *       replica that holds no block locations is forgotten entirely; if it reports again it starts
 *       as a replica never heard from;
 *   <li>when more than {@code maxEntries} block locations are held, the least recently stored or
 *       matched are forgotten. A stored chain and a matched prefix are refreshed head last, so a
 *       chain loses its tail before its head. Forgetting can only under-credit a replica.
 * </ul>
 *
 * <p>A replica that is not {@link Status#LIVE} gets an empty match, never zero: unknown is not
 * cold. The index is advisory. The worker that executes a placed request validates and pins the
 * state it actually reuses, so a stale index costs recomputation, never a wrong answer.
 */
public final class ReplicaCacheIndex implements Consumer<CacheEvent> {

  /** What the index can say about one replica. */
  public enum Status {
    /** Every event up to the latest one heard has been applied and the replica is not silent. */
    LIVE,
    /** Events are missing; credit resumes when they or a snapshot arrive. */
    STALE,
    /** Nothing has been heard within the expiry. */
    EXPIRED,
    /** The replica has never reported. */
    UNKNOWN
  }

  /**
   * How much of a request's chain one replica holds.
   *
   * @param matchedBlocks leading blocks of the chain the replica holds; 0 unless {@code LIVE}
   * @param matchedTokens {@code matchedBlocks} times the block size, empty unless {@code LIVE}
   */
  public record PrefixMatch(
      String replicaId, Status status, int matchedBlocks, OptionalInt matchedTokens) {
    public PrefixMatch {
      Objects.requireNonNull(replicaId, "replicaId");
      Objects.requireNonNull(status, "status");
      Objects.requireNonNull(matchedTokens, "matchedTokens");
    }

    /** Whether the match is backed by current, complete state. */
    public boolean known() {
      return status == Status.LIVE;
    }
  }

  /**
   * Counters for diagnostics and tests.
   *
   * @param epochReuses announcements that reused the current epoch after events were applied
   */
  public record Counters(
      long applied,
      long duplicates,
      long staleEpochs,
      long restarts,
      long reordered,
      long gaps,
      long snapshots,
      long overflows,
      long forgottenEntries,
      long epochReuses) {}

  private record Location(String replicaId, String compatibility, BlockKey key) {}

  private static final class Replica {
    long epoch = -1;
    long applied;
    long highestSeen;
    boolean overflowed;
    Instant lastHeard = Instant.EPOCH;
    final Map<String, Set<BlockKey>> resident = new HashMap<>();
    final TreeMap<Long, CacheEvent> pending = new TreeMap<>();

    boolean gapped() {
      return overflowed || highestSeen > applied;
    }
  }

  private final Map<String, Replica> replicas = new HashMap<>();
  private final LinkedHashMap<Location, Boolean> entries = new LinkedHashMap<>();
  private final int maxEntries;
  private final int reorderWindow;
  private final Duration expiry;
  private final Clock clock;
  private long applied;
  private long duplicates;
  private long staleEpochs;
  private long restarts;
  private long reordered;
  private long gaps;
  private long snapshots;
  private long overflows;
  private long forgotten;
  private long epochReuses;
  private Instant nextSweep = Instant.MIN;

  /**
   * Creates an index.
   *
   * @param maxEntries block locations held at most, across all replicas
   * @param reorderWindow out-of-order events held per replica while waiting for a gap to fill; the
   *     keys they carry are also bounded by {@code maxEntries}
   * @param expiry silence after which a replica's state earns no credit
   * @param clock time source for expiry
   */
  public ReplicaCacheIndex(int maxEntries, int reorderWindow, Duration expiry, Clock clock) {
    if (maxEntries < 1 || reorderWindow < 0) {
      throw new IllegalArgumentException("maxEntries must be positive, reorderWindow >= 0");
    }
    Objects.requireNonNull(expiry, "expiry");
    if (expiry.isNegative() || expiry.isZero()) {
      throw new IllegalArgumentException("expiry must be positive");
    }
    this.maxEntries = maxEntries;
    this.reorderWindow = reorderWindow;
    this.expiry = expiry;
    this.clock = Objects.requireNonNull(clock, "clock");
  }

  /** Applies one event; see the class description for duplicates, gaps and epochs. */
  @Override
  public synchronized void accept(CacheEvent event) {
    Objects.requireNonNull(event, "event");
    sweepExpired();
    Replica replica = replicas.computeIfAbsent(event.replicaId(), ignored -> new Replica());
    if (event.epoch() < replica.epoch) {
      staleEpochs++;
      return;
    }
    if (event.epoch() > replica.epoch) {
      if (replica.epoch >= 0) {
        restarts++;
      }
      forgetAll(event.replicaId(), replica);
      replica.epoch = event.epoch();
      replica.applied = 0;
      replica.highestSeen = 0;
      replica.overflowed = false;
      replica.pending.clear();
    }
    replica.lastHeard = clock.instant();
    switch (event) {
      case CacheEvent.Snapshot snapshot -> restore(snapshot, replica);
      case CacheEvent.Heartbeat heartbeat -> {
        if (heartbeat.sequence() > replica.highestSeen) {
          replica.highestSeen = heartbeat.sequence();
          if (replica.gapped()) {
            gaps++;
          }
        }
      }
      default -> sequenced(event, replica);
    }
  }

  /**
   * Returns, for each replica, how many leading blocks of {@code chain} it holds under {@code
   * compatibility}; replicas that are not {@link Status#LIVE} get an empty match. The matched
   * blocks count as recently used for eviction.
   */
  public synchronized Map<String, PrefixMatch> match(
      CacheCompatibility compatibility,
      List<BlockKey> chain,
      int blockTokens,
      Collection<String> replicaIds) {
    String scope = Objects.requireNonNull(compatibility, "compatibility").fingerprint();
    Map<String, PrefixMatch> matches = new LinkedHashMap<>();
    for (String id : replicaIds) {
      Status status = status(id);
      if (status != Status.LIVE) {
        matches.put(id, new PrefixMatch(id, status, 0, OptionalInt.empty()));
        continue;
      }
      Set<BlockKey> held = replicas.get(id).resident.getOrDefault(scope, Set.of());
      int blocks = 0;
      while (blocks < chain.size() && held.contains(chain.get(blocks))) {
        blocks++;
      }
      for (int block = blocks - 1; block >= 0; block--) {
        touch(new Location(id, scope, chain.get(block)));
      }
      matches.put(id, new PrefixMatch(id, status, blocks, OptionalInt.of(blocks * blockTokens)));
    }
    return matches;
  }

  /** Returns what the index can currently say about a replica. */
  public synchronized Status status(String replicaId) {
    Replica replica = replicas.get(replicaId);
    if (replica == null || replica.epoch < 0) {
      return Status.UNKNOWN;
    }
    if (Duration.between(replica.lastHeard, clock.instant()).compareTo(expiry) > 0) {
      return Status.EXPIRED;
    }
    return replica.gapped() ? Status.STALE : Status.LIVE;
  }

  /** Returns replicas whose state is incomplete until they send a snapshot. */
  public synchronized Set<String> replicasNeedingSnapshot() {
    Set<String> ids = new TreeSet<>();
    replicas.forEach(
        (id, replica) -> {
          if (replica.epoch >= 0 && replica.gapped()) {
            ids.add(id);
          }
        });
    return ids;
  }

  /** Returns the number of block locations held. */
  public synchronized int size() {
    return entries.size();
  }

  /** Returns event-handling counters. */
  public synchronized Counters counters() {
    return new Counters(
        applied,
        duplicates,
        staleEpochs,
        restarts,
        reordered,
        gaps,
        snapshots,
        overflows,
        forgotten,
        epochReuses);
  }

  /** Returns the number of replicas the index keeps state for. */
  synchronized int trackedReplicas() {
    return replicas.size();
  }

  /** Returns the number of (replica, compatibility) scopes the index keeps a key set for. */
  synchronized int trackedScopes() {
    return replicas.values().stream().mapToInt(replica -> replica.resident.size()).sum();
  }

  private void sequenced(CacheEvent event, Replica replica) {
    long sequence = event.sequence();
    replica.highestSeen = Math.max(replica.highestSeen, sequence);
    if (sequence <= replica.applied || replica.pending.containsKey(sequence)) {
      duplicates++;
      return;
    }
    if (sequence != replica.applied + 1) {
      if (replica.pending.isEmpty()) {
        gaps++;
      }
      reordered++;
      replica.pending.put(sequence, event);
      if (replica.pending.size() > reorderWindow || bufferedKeys(replica) > maxEntries) {
        overflows++;
        replica.pending.clear();
        replica.overflowed = true;
      }
      return;
    }
    apply(event, replica);
    drain(replica);
  }

  private void drain(Replica replica) {
    while (!replica.pending.isEmpty() && replica.pending.firstKey() <= replica.applied + 1) {
      CacheEvent next = replica.pending.pollFirstEntry().getValue();
      if (next.sequence() == replica.applied + 1) {
        apply(next, replica);
      }
    }
  }

  private static long bufferedKeys(Replica replica) {
    long keys = 0;
    for (CacheEvent event : replica.pending.values()) {
      keys +=
          switch (event) {
            case CacheEvent.Stored stored -> stored.keys().size();
            case CacheEvent.Removed removed -> removed.keys().size();
            default -> 0;
          };
    }
    return keys;
  }

  private void restore(CacheEvent.Snapshot snapshot, Replica replica) {
    if (snapshot.sequence() == 0 && replica.applied > 0) {
      // Only a worker that has emitted nothing announces sequence 0: this is a new incarnation
      // that reused the epoch. Its state is empty, but its sequence numbers collide with the old
      // incarnation's, so nothing it reports can be trusted until it catches up or restarts with a
      // larger epoch.
      epochReuses++;
      forgetAll(snapshot.replicaId(), replica);
      replica.pending.clear();
      replica.overflowed = true;
      return;
    }
    if (snapshot.sequence() < replica.applied) {
      duplicates++;
      return;
    }
    snapshots++;
    forgetAll(snapshot.replicaId(), replica);
    snapshot
        .resident()
        .forEach(
            (scope, keys) -> {
              for (BlockKey key : keys) {
                store(snapshot.replicaId(), replica, scope, key);
              }
            });
    replica.applied = snapshot.sequence();
    replica.overflowed = false;
    replica.pending.headMap(replica.applied, true).clear();
    replica.highestSeen = Math.max(replica.applied, replica.highestSeen);
    // A heartbeat that reported more than the snapshot reflects keeps the replica stale until the
    // events after the snapshot arrive or a newer snapshot does.
    drain(replica);
  }

  private void apply(CacheEvent event, Replica replica) {
    String id = event.replicaId();
    switch (event) {
      case CacheEvent.Stored stored -> {
        // Tail first, so the chain's head is the most recently used and is forgotten last.
        for (BlockKey key : stored.keys().reversed()) {
          store(id, replica, stored.compatibility(), key);
        }
      }
      case CacheEvent.Removed removed -> {
        Set<BlockKey> held = replica.resident.get(removed.compatibility());
        for (BlockKey key : removed.keys()) {
          if (held != null && held.remove(key)) {
            entries.remove(new Location(id, removed.compatibility(), key));
          }
        }
        if (held != null && held.isEmpty()) {
          replica.resident.remove(removed.compatibility());
        }
      }
      case CacheEvent.Cleared ignored -> forgetAll(id, replica);
      default -> throw new IllegalStateException("not a sequenced event: " + event);
    }
    replica.applied = event.sequence();
    applied++;
  }

  private void store(String id, Replica replica, String scope, BlockKey key) {
    replica.resident.computeIfAbsent(scope, ignored -> new LinkedHashSet<>()).add(key);
    touch(new Location(id, scope, key));
    Iterator<Location> oldest = entries.keySet().iterator();
    while (entries.size() > maxEntries && oldest.hasNext()) {
      Location evicted = oldest.next();
      oldest.remove();
      Replica owner = replicas.get(evicted.replicaId());
      Set<BlockKey> held = owner == null ? null : owner.resident.get(evicted.compatibility());
      if (held != null) {
        held.remove(evicted.key());
        if (held.isEmpty()) {
          owner.resident.remove(evicted.compatibility());
        }
      }
      forgotten++;
    }
  }

  /** Moves a location to the most recently used end. */
  private void touch(Location location) {
    entries.remove(location);
    entries.put(location, Boolean.TRUE);
  }

  /**
   * Forgets replicas that are expired and hold no block locations, at most once per expiry period.
   * An expired replica's locations earn no credit and are never refreshed by a match, so the bound
   * forgets them first; the replica's record goes with its last location.
   */
  private void sweepExpired() {
    Instant now = clock.instant();
    if (now.isBefore(nextSweep)) {
      return;
    }
    nextSweep = now.plus(expiry);
    replicas
        .values()
        .removeIf(
            replica ->
                replica.resident.isEmpty()
                    && Duration.between(replica.lastHeard, now).compareTo(expiry) > 0);
  }

  private void forgetAll(String id, Replica replica) {
    List<Location> owned = new ArrayList<>();
    replica.resident.forEach(
        (scope, keys) -> keys.forEach(key -> owned.add(new Location(id, scope, key))));
    owned.forEach(entries::remove);
    replica.resident.clear();
  }
}
