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
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Chooses which replica of an already chosen model serves a request, from resident-prefix evidence
 * and the work already assigned to each replica (#397).
 *
 * <p>It runs after eligibility filtering and after model choice: every replica passed to {@link
 * #place} must serve the same {@link CacheCompatibility}. It never picks a model and never moves KV
 * state. Each replica is charged its estimated time to first token, {@code pending + uncached
 * tokens x its measured prefill milliseconds per token}, where {@code uncached} is the whole prompt
 * unless the index vouches for a match ({@link ReplicaCacheIndex.PrefixMatch#known()}). The chosen
 * replica is charged immediately, so concurrent arrivals spread instead of herding onto one warm
 * replica; {@link Placement#release()} returns the charge when the request finishes.
 *
 * <p>Opt-in and unused by the default router; whether it pays for itself is a measurement for the
 * fleet phase of #398.
 */
public final class ReplicaPlacement {

  /**
   * One eligible replica and its measured cost.
   *
   * @param prefillMillisPerToken measured prefill time per uncached token on this replica
   * @param decodeMillis measured decode time a request adds to the replica's queue
   */
  public record Replica(String id, double prefillMillisPerToken, double decodeMillis) {
    public Replica {
      Objects.requireNonNull(id, "id");
      if (!(prefillMillisPerToken > 0) || !Double.isFinite(prefillMillisPerToken)) {
        throw new IllegalArgumentException("prefillMillisPerToken must be positive and finite");
      }
      if (!(decodeMillis >= 0) || !Double.isFinite(decodeMillis)) {
        throw new IllegalArgumentException("decodeMillis must be non-negative and finite");
      }
    }
  }

  /** One replica's estimate at decision time. */
  public record Estimate(
      String replicaId,
      ReplicaCacheIndex.Status status,
      int matchedTokens,
      double pendingMillis,
      double estimatedMillis) {}

  /** The chosen replica and the charge to release when the request finishes. */
  public final class Placement {
    private final String replicaId;
    private final double charge;
    private final List<Estimate> estimates;
    private final AtomicBoolean released = new AtomicBoolean();

    private Placement(String replicaId, double charge, List<Estimate> estimates) {
      this.replicaId = replicaId;
      this.charge = charge;
      this.estimates = List.copyOf(estimates);
    }

    public String replicaId() {
      return replicaId;
    }

    /** Returns every eligible replica's estimate, in the order given. */
    public List<Estimate> estimates() {
      return estimates;
    }

    /** Returns the charge's work to the replica's queue; idempotent. */
    public void release() {
      if (released.compareAndSet(false, true)) {
        synchronized (ReplicaPlacement.this) {
          pending.merge(replicaId, -charge, Double::sum);
        }
      }
    }
  }

  private final ReplicaCacheIndex index;
  private final Map<String, Double> pending = new HashMap<>();

  public ReplicaPlacement(ReplicaCacheIndex index) {
    this.index = Objects.requireNonNull(index, "index");
  }

  /**
   * Places a request whose prompt is {@code promptTokens} long and whose full blocks chain to
   * {@code chain}.
   */
  public synchronized Placement place(
      CacheCompatibility compatibility,
      List<BlockKey> chain,
      int promptTokens,
      int blockTokens,
      List<Replica> eligible) {
    if (eligible.isEmpty()) {
      throw new IllegalArgumentException("no eligible replica");
    }
    if (promptTokens < 0) {
      throw new IllegalArgumentException("promptTokens must not be negative");
    }
    Map<String, ReplicaCacheIndex.PrefixMatch> matches =
        index.match(compatibility, chain, blockTokens, eligible.stream().map(Replica::id).toList());
    List<Estimate> estimates = new ArrayList<>();
    for (Replica replica : eligible) {
      ReplicaCacheIndex.PrefixMatch match = matches.get(replica.id());
      int matched = Math.min(promptTokens, match.matchedTokens().orElse(0));
      double queued = Math.max(0.0, pending.getOrDefault(replica.id(), 0.0));
      double estimate = queued + (promptTokens - matched) * replica.prefillMillisPerToken();
      estimates.add(new Estimate(replica.id(), match.status(), matched, queued, estimate));
    }
    Estimate best =
        estimates.stream()
            .min(
                Comparator.comparingDouble(Estimate::estimatedMillis)
                    .thenComparingDouble(Estimate::pendingMillis)
                    .thenComparing(Estimate::replicaId))
            .orElseThrow();
    Replica chosen =
        eligible.stream().filter(r -> r.id().equals(best.replicaId())).findFirst().orElseThrow();
    double charge = best.estimatedMillis() - best.pendingMillis() + chosen.decodeMillis();
    pending.merge(chosen.id(), charge, Double::sum);
    return new Placement(chosen.id(), charge, estimates);
  }

  /** Returns the work currently charged to a replica, in milliseconds. */
  public synchronized double pendingMillis(String replicaId) {
    return Math.max(0.0, pending.getOrDefault(replicaId, 0.0));
  }
}
