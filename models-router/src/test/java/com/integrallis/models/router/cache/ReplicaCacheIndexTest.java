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

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.models.router.cache.PrefixBlockKeys.BlockKey;
import com.integrallis.models.router.cache.PrefixBlockKeys.MediaSpan;
import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.time.ZoneId;
import java.time.ZoneOffset;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;

/** Chained block keys, the event-driven replica index and pending-work placement. */
class ReplicaCacheIndexTest {
  static final CacheCompatibility QWEN =
      new CacheCompatibility(
          "a".repeat(64),
          "qwen3-bpe",
          "chatml-no-think@1",
          List.of(),
          "rope=1e6;ctx=32768",
          "f32;block=4",
          "tenant-a");
  private static final int[] PROMPT = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

  @Test
  void keysAreDeterministicChainedAndScopedToEveryCompatibilityField() {
    List<BlockKey> keys = PrefixBlockKeys.chain(QWEN, PROMPT, List.of(), 4);
    assertThat(keys)
        .hasSize(2)
        .isEqualTo(PrefixBlockKeys.chain(QWEN, PROMPT.clone(), List.of(), 4));
    assertThat(QWEN.fingerprint()).isEqualTo(QWEN.withTenant("tenant-a").fingerprint());

    int[] earlyEdit = PROMPT.clone();
    earlyEdit[0] = 99;
    List<BlockKey> edited = PrefixBlockKeys.chain(QWEN, earlyEdit, List.of(), 4);
    assertThat(PrefixBlockKeys.commonPrefix(keys, edited)).isZero();
    int[] lateEdit = PROMPT.clone();
    lateEdit[5] = 99;
    assertThat(
            PrefixBlockKeys.commonPrefix(keys, PrefixBlockKeys.chain(QWEN, lateEdit, List.of(), 4)))
        .isOne();

    for (CacheCompatibility other :
        List.of(
            QWEN.withTenant("tenant-b"),
            new CacheCompatibility(
                "b".repeat(64),
                "qwen3-bpe",
                "chatml-no-think@1",
                List.of(),
                "rope=1e6;ctx=32768",
                "f32;block=4",
                "tenant-a"),
            new CacheCompatibility(
                "a".repeat(64),
                "qwen3-bpe",
                "chatml-no-think@1",
                List.of(),
                "rope=1e6;ctx=32768",
                "q8;block=4",
                "tenant-a"),
            new CacheCompatibility(
                "a".repeat(64),
                "qwen3-bpe",
                "chatml-no-think@1",
                List.of("lora:x"),
                "rope=1e6;ctx=32768",
                "f32;block=4",
                "tenant-a"))) {
      assertThat(PrefixBlockKeys.chain(other, PROMPT, List.of(), 4))
          .doesNotContainAnyElementsOf(keys);
    }
  }

  @Test
  void equalPlaceholderTokensForDifferentImagesAreDifferentBlocks() {
    List<BlockKey> catImage =
        PrefixBlockKeys.chain(QWEN, PROMPT, List.of(new MediaSpan(4, 4, "cat")), 4);
    List<BlockKey> dogImage =
        PrefixBlockKeys.chain(QWEN, PROMPT, List.of(new MediaSpan(4, 4, "dog")), 4);
    List<BlockKey> sameCat =
        PrefixBlockKeys.chain(QWEN, PROMPT, List.of(new MediaSpan(4, 4, "cat")), 4);

    assertThat(PrefixBlockKeys.commonPrefix(catImage, dogImage)).isOne();
    assertThat(catImage).isEqualTo(sameCat);
  }

  @Test
  void duplicatesAreIgnoredAndOutOfOrderEventsWaitForTheirGap() {
    ReplicaCacheIndex index = index(new MutableClock());
    List<BlockKey> keys = PrefixBlockKeys.chain(QWEN, PROMPT, List.of(), 4);
    String scope = QWEN.fingerprint();

    index.accept(new CacheEvent.Stored("r", 1, 1, scope, keys.subList(0, 1)));
    index.accept(new CacheEvent.Removed("r", 1, 3, scope, keys.subList(0, 1)));
    assertThat(index.status("r")).isEqualTo(ReplicaCacheIndex.Status.STALE);
    assertThat(match(index, keys).matchedTokens()).isEmpty();
    index.accept(new CacheEvent.Stored("r", 1, 2, scope, keys.subList(1, 2)));
    index.accept(new CacheEvent.Stored("r", 1, 2, scope, keys.subList(1, 2)));
    index.accept(new CacheEvent.Stored("r", 1, 4, scope, keys.subList(0, 1)));

    assertThat(index.status("r")).isEqualTo(ReplicaCacheIndex.Status.LIVE);
    assertThat(match(index, keys).matchedBlocks()).isEqualTo(2);
    assertThat(index.counters().duplicates()).isOne();
    assertThat(index.counters().reordered()).isOne();
  }

  @Test
  void aLostEventEarnsNoCreditUntilASnapshotArrives() {
    ReplicaCacheIndex index = index(new MutableClock());
    List<BlockKey> keys = PrefixBlockKeys.chain(QWEN, PROMPT, List.of(), 4);
    String scope = QWEN.fingerprint();
    index.accept(new CacheEvent.Stored("r", 1, 1, scope, keys));
    // Event 2 is lost; the heartbeat says it happened.
    index.accept(new CacheEvent.Heartbeat("r", 1, 2));

    assertThat(index.status("r")).isEqualTo(ReplicaCacheIndex.Status.STALE);
    assertThat(match(index, keys).known()).isFalse();
    assertThat(index.replicasNeedingSnapshot()).containsExactly("r");

    index.accept(new CacheEvent.Snapshot("r", 1, 2, Map.of(scope, Set.of(keys.get(0)))));
    assertThat(index.status("r")).isEqualTo(ReplicaCacheIndex.Status.LIVE);
    assertThat(match(index, keys).matchedBlocks()).isOne();
    assertThat(index.replicasNeedingSnapshot()).isEmpty();
  }

  @Test
  void anOverflowingReorderWindowNeedsASnapshot() {
    ReplicaCacheIndex index =
        new ReplicaCacheIndex(100, 2, Duration.ofMinutes(1), new MutableClock());
    String scope = QWEN.fingerprint();
    List<BlockKey> keys = PrefixBlockKeys.chain(QWEN, PROMPT, List.of(), 4);
    for (long sequence = 3; sequence <= 6; sequence++) {
      index.accept(new CacheEvent.Stored("r", 1, sequence, scope, keys));
    }
    index.accept(new CacheEvent.Stored("r", 1, 1, scope, keys));
    index.accept(new CacheEvent.Stored("r", 1, 2, scope, keys));

    assertThat(index.status("r")).isEqualTo(ReplicaCacheIndex.Status.STALE);
    assertThat(index.counters().overflows()).isOne();
    index.accept(new CacheEvent.Snapshot("r", 1, 6, Map.of(scope, Set.copyOf(keys))));
    assertThat(index.status("r")).isEqualTo(ReplicaCacheIndex.Status.LIVE);
  }

  @Test
  void aRestartDiscardsTheOldEpochAndIgnoresItsLateEvents() {
    ReplicaCacheIndex index = index(new MutableClock());
    String scope = QWEN.fingerprint();
    List<BlockKey> keys = PrefixBlockKeys.chain(QWEN, PROMPT, List.of(), 4);
    index.accept(new CacheEvent.Stored("r", 1, 1, scope, keys));
    index.accept(new CacheEvent.Snapshot("r", 2, 0, Map.of()));
    index.accept(new CacheEvent.Stored("r", 1, 2, scope, keys));

    assertThat(match(index, keys).matchedBlocks()).isZero();
    assertThat(match(index, keys).known()).isTrue();
    assertThat(index.size()).isZero();
    assertThat(index.counters().restarts()).isOne();
    assertThat(index.counters().staleEpochs()).isOne();
  }

  @Test
  void silenceExpiresCreditAndUnknownReplicasAreNotCold() {
    MutableClock clock = new MutableClock();
    ReplicaCacheIndex index = index(clock);
    String scope = QWEN.fingerprint();
    List<BlockKey> keys = PrefixBlockKeys.chain(QWEN, PROMPT, List.of(), 4);
    index.accept(new CacheEvent.Stored("r", 1, 1, scope, keys));
    clock.advance(Duration.ofMinutes(2));

    assertThat(index.status("r")).isEqualTo(ReplicaCacheIndex.Status.EXPIRED);
    assertThat(match(index, keys).matchedTokens()).isEmpty();
    index.accept(new CacheEvent.Heartbeat("r", 1, 1));
    assertThat(match(index, keys).matchedTokens()).hasValue(8);
    assertThat(index.match(QWEN, keys, 4, List.of("never")).get("never").status())
        .isEqualTo(ReplicaCacheIndex.Status.UNKNOWN);
  }

  @Test
  void theIndexIsBoundedAndForgettingOnlyUnderCredits() {
    ReplicaCacheIndex index =
        new ReplicaCacheIndex(3, 8, Duration.ofMinutes(1), new MutableClock());
    String scope = QWEN.fingerprint();
    int[] long16 = new int[16];
    for (int i = 0; i < long16.length; i++) {
      long16[i] = i + 1;
    }
    List<BlockKey> keys = PrefixBlockKeys.chain(QWEN, long16, List.of(), 4);
    index.accept(new CacheEvent.Stored("r", 1, 1, scope, keys));

    assertThat(index.size()).isEqualTo(3);
    assertThat(index.counters().forgottenEntries()).isOne();
    // The chain is forgotten from its tail, so its leading blocks still earn credit.
    assertThat(match(index, keys).matchedBlocks()).isEqualTo(3);
    // A missing block ends the match rather than being skipped.
    index.accept(new CacheEvent.Removed("r", 1, 2, scope, keys.subList(1, 2)));
    assertThat(match(index, keys).matchedBlocks()).isOne();
  }

  @Test
  void evictionForgetsTheLeastRecentlyMatchedPrefixFirst() {
    ReplicaCacheIndex index =
        new ReplicaCacheIndex(4, 8, Duration.ofMinutes(1), new MutableClock());
    String scope = QWEN.fingerprint();
    List<BlockKey> shared =
        PrefixBlockKeys.chain(QWEN, new int[] {1, 2, 3, 4, 5, 6, 7, 8}, List.of(), 4);
    List<BlockKey> oneOff =
        PrefixBlockKeys.chain(QWEN, new int[] {11, 12, 13, 14, 15, 16, 17, 18}, List.of(), 4);
    List<BlockKey> next =
        PrefixBlockKeys.chain(QWEN, new int[] {21, 22, 23, 24, 25, 26, 27, 28}, List.of(), 4);
    index.accept(new CacheEvent.Stored("r", 1, 1, scope, shared));
    index.accept(new CacheEvent.Stored("r", 1, 2, scope, oneOff));
    // The shared prefix is stored once and afterwards only matched, as a resident system prompt is.
    assertThat(match(index, shared).matchedBlocks()).isEqualTo(2);

    index.accept(new CacheEvent.Stored("r", 1, 3, scope, next));

    assertThat(index.size()).isEqualTo(4);
    assertThat(match(index, shared).matchedBlocks()).isEqualTo(2);
    assertThat(match(index, next).matchedBlocks()).isEqualTo(2);
    assertThat(match(index, oneOff).matchedBlocks()).isZero();
  }

  @Test
  void bookkeepingForEmptyScopesAndSilentReplicasIsDropped() {
    MutableClock clock = new MutableClock();
    ReplicaCacheIndex index = new ReplicaCacheIndex(2, 8, Duration.ofMinutes(1), clock);
    List<BlockKey> keys = PrefixBlockKeys.chain(QWEN, PROMPT, List.of(), 4);
    String tenantA = QWEN.fingerprint();
    CacheCompatibility tenantB = QWEN.withTenant("tenant-b");
    index.accept(new CacheEvent.Stored("gone", 1, 1, tenantA, keys));
    index.accept(new CacheEvent.Removed("gone", 1, 2, tenantA, keys));
    assertThat(index.trackedScopes()).isZero();

    index.accept(new CacheEvent.Stored("r", 1, 1, tenantA, keys.subList(0, 1)));
    List<BlockKey> other = PrefixBlockKeys.chain(tenantB, PROMPT, List.of(), 4);
    index.accept(new CacheEvent.Stored("r", 1, 2, tenantB.fingerprint(), other));
    // Tenant A's only block was pushed out by the bound, and its empty scope went with it.
    assertThat(index.trackedScopes()).isOne();
    assertThat(index.trackedReplicas()).isEqualTo(2);

    clock.advance(Duration.ofMinutes(2));
    index.accept(new CacheEvent.Heartbeat("r", 1, 2));
    // "gone" holds nothing and has been silent past the expiry; "r" still holds blocks.
    assertThat(index.trackedReplicas()).isOne();
    assertThat(index.status("gone")).isEqualTo(ReplicaCacheIndex.Status.UNKNOWN);

    // Buffered out-of-order events are bounded by the keys they carry as well as by their count.
    index.accept(new CacheEvent.Stored("r", 1, 4, tenantB.fingerprint(), other));
    assertThat(index.counters().overflows()).isZero();
    index.accept(new CacheEvent.Stored("r", 1, 5, tenantB.fingerprint(), other.subList(0, 1)));
    assertThat(index.counters().overflows()).isOne();
    assertThat(index.status("r")).isEqualTo(ReplicaCacheIndex.Status.STALE);
  }

  @Test
  void anAnnouncementThatRestartsTheSequenceWithinAnEpochWithdrawsCredit() {
    ReplicaCacheIndex index = index(new MutableClock());
    String scope = QWEN.fingerprint();
    List<BlockKey> keys = PrefixBlockKeys.chain(QWEN, PROMPT, List.of(), 4);
    index.accept(new CacheEvent.Snapshot("r", 1, 0, Map.of()));
    index.accept(new CacheEvent.Stored("r", 1, 1, scope, keys));
    index.accept(new CacheEvent.Stored("r", 1, 2, scope, List.of()));
    // A delayed older snapshot from the same incarnation is a duplicate.
    index.accept(new CacheEvent.Snapshot("r", 1, 1, Map.of(scope, Set.copyOf(keys))));
    assertThat(match(index, keys).matchedBlocks()).isEqualTo(2);

    // An announcement at the same epoch: a restarted worker reused it and holds nothing.
    index.accept(new CacheEvent.Snapshot("r", 1, 0, Map.of()));
    index.accept(new CacheEvent.Heartbeat("r", 1, 0));
    assertThat(match(index, keys).known()).isFalse();
    assertThat(index.size()).isZero();
    assertThat(index.replicasNeedingSnapshot()).containsExactly("r");
    assertThat(index.counters().epochReuses()).isOne();

    // Announcing a larger epoch restores credit.
    index.accept(new CacheEvent.Snapshot("r", 2, 0, Map.of()));
    assertThat(match(index, keys).known()).isTrue();
  }

  @Test
  void anUnreleasedPlacementStopsChargingAfterTheTimeout() {
    MutableClock clock = new MutableClock();
    ReplicaCacheIndex index = index(clock);
    ReplicaPlacement placement = new ReplicaPlacement(index, Duration.ofMinutes(5), clock);
    List<ReplicaPlacement.Replica> replicas =
        List.of(
            new ReplicaPlacement.Replica("a", 1.0, 10), new ReplicaPlacement.Replica("b", 1.0, 10));
    List<BlockKey> chain = PrefixBlockKeys.chain(QWEN, PROMPT, List.of(), 4);

    ReplicaPlacement.Placement leaked = placement.place(QWEN, chain, 10, 4, replicas);
    clock.advance(Duration.ofMinutes(4));
    ReplicaPlacement.Placement released = placement.place(QWEN, chain, 10, 4, replicas);
    assertThat(released.replicaId()).isNotEqualTo(leaked.replicaId());
    assertThat(placement.pendingMillis(leaked.replicaId())).isEqualTo(20.0);
    released.release();
    assertThat(placement.trackedReplicas()).isOne();

    clock.advance(Duration.ofMinutes(1));
    assertThat(placement.pendingMillis(leaked.replicaId())).isZero();
    assertThat(placement.trackedReplicas()).isZero();
    // Releasing after the timeout neither credits the replica nor brings its entry back.
    leaked.release();
    assertThat(placement.pendingMillis(leaked.replicaId())).isZero();
    assertThat(placement.trackedReplicas()).isZero();
  }

  @Test
  void placementPrefersTheWarmReplicaUntilItsPendingWorkOutweighsTheSavedPrefill() {
    ReplicaCacheIndex index = index(new MutableClock());
    String scope = QWEN.fingerprint();
    int[] prompt = new int[1_000];
    for (int i = 0; i < prompt.length; i++) {
      prompt[i] = i;
    }
    List<BlockKey> chain = PrefixBlockKeys.chain(QWEN, prompt, List.of(), 4);
    index.accept(new CacheEvent.Stored("warm", 1, 1, scope, chain.subList(0, 225)));
    index.accept(new CacheEvent.Snapshot("cold", 1, 0, Map.of()));
    ReplicaPlacement placement = new ReplicaPlacement(index);
    List<ReplicaPlacement.Replica> replicas =
        List.of(
            new ReplicaPlacement.Replica("warm", 1.0, 2_000),
            new ReplicaPlacement.Replica("cold", 1.0, 2_000),
            new ReplicaPlacement.Replica("unknown", 1.0, 2_000));

    ReplicaPlacement.Placement first = placement.place(QWEN, chain, 1_000, 4, replicas);
    assertThat(first.replicaId()).isEqualTo("warm");
    assertThat(first.estimates().get(0).estimatedMillis()).isEqualTo(100.0);
    assertThat(first.estimates().get(2).status()).isEqualTo(ReplicaCacheIndex.Status.UNKNOWN);
    assertThat(first.estimates().get(2).matchedTokens()).isZero();
    assertThat(placement.pendingMillis("warm")).isEqualTo(2_100.0);

    ReplicaPlacement.Placement second = placement.place(QWEN, chain, 1_000, 4, replicas);
    assertThat(second.replicaId()).isEqualTo("cold");

    first.release();
    first.release();
    assertThat(placement.pendingMillis("warm")).isZero();
    // Another tenant's request finds nothing warm anywhere.
    ReplicaPlacement.Placement other =
        placement.place(QWEN.withTenant("tenant-b"), chain, 1_000, 4, replicas);
    assertThat(other.estimates()).allMatch(estimate -> estimate.matchedTokens() == 0);
  }

  private static ReplicaCacheIndex index(Clock clock) {
    return new ReplicaCacheIndex(1_000, 8, Duration.ofMinutes(1), clock);
  }

  private static ReplicaCacheIndex.PrefixMatch match(ReplicaCacheIndex index, List<BlockKey> keys) {
    return index.match(QWEN, keys, 4, List.of("r")).get("r");
  }

  static final class MutableClock extends Clock {
    private Instant now = Instant.parse("2026-11-30T00:00:00Z");

    void advance(Duration duration) {
      now = now.plus(duration);
    }

    @Override
    public ZoneId getZone() {
      return ZoneOffset.UTC;
    }

    @Override
    public Clock withZone(ZoneId zone) {
      return this;
    }

    @Override
    public Instant instant() {
      return now;
    }
  }
}
