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
    // The first block was forgotten, so the prefix match stops before it rather than skipping it.
    assertThat(match(index, keys).matchedBlocks()).isZero();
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
