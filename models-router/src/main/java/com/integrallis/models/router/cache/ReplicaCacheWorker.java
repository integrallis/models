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

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.TokenStream;
import com.integrallis.models.router.cache.PrefixBlockKeys.BlockKey;
import com.integrallis.models.router.cache.PrefixBlockKeys.MediaSpan;
import com.integrallis.models.runtime.GenerationMetrics;
import com.integrallis.models.runtime.InferencePipeline;
import com.integrallis.models.runtime.PreparedPrompt;
import com.integrallis.models.runtime.TextGenerationSession;
import com.integrallis.models.runtime.TokenConstraint;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;

/**
 * One replica's execution side of KV-aware placement (#397): it serves requests from a bounded pool
 * of generation sessions over one loaded model, validates and pins the state each request actually
 * reuses, and publishes what became resident or stopped being resident as {@link CacheEvent}s.
 *
 * <p>Validation does not trust the index, the placement decision or a previous turn. For each
 * request the worker considers only sessions of the request's exact {@link CacheCompatibility} (so
 * never another tenant's), asks each for a read-only reuse observation of the current prompt, and
 * limits the reusable length to what the chained block keys prove when media are involved: a
 * session's token-prefix check cannot tell two images with equal placeholder tokens apart, so a
 * session whose reuse would reach past the proven blocks into a media span is reset and the prompt
 * is recomputed. The chosen session is pinned for the whole generation; eviction and {@link
 * #reset()} never release a pinned session, they mark it to close when its request finishes. A race
 * therefore costs recomputation, never a wrong answer or a use after release.
 *
 * <p>Events are emitted in sequence order to the sink under the worker's lock. The constructor
 * announces the epoch with an empty {@link CacheEvent.Snapshot}, so an index drops what a previous
 * incarnation of the replica reported. A sink that throws loses that event; the index then sees a
 * sequence gap and gives the replica no credit until {@link #snapshot()} is delivered.
 *
 * <p>Opt-in: nothing in the default routing path creates one.
 */
public final class ReplicaCacheWorker implements AutoCloseable {

  /**
   * One served request.
   *
   * @param predictedReusableTokens the chosen session's observation before any safety reset
   * @param provenTokens tokens the block-key chains of request and session prove shared
   * @param recomputedForSafety whether the session was reset because reuse was not provable
   * @param reusedTokens tokens execution restored, from its metrics
   */
  public record Result(
      String output,
      GenerationMetrics metrics,
      int promptTokens,
      int predictedReusableTokens,
      int provenTokens,
      boolean recomputedForSafety,
      int reusedTokens,
      List<BlockKey> chain) {
    public Result {
      chain = List.copyOf(chain);
    }
  }

  private static final class Slot {
    final TextGenerationSession session;
    final String scope;
    List<BlockKey> chain = List.of();
    List<MediaSpan> media = List.of();
    int pins;
    boolean doomed;
    long lastUsed;

    Slot(TextGenerationSession session, String scope) {
      this.session = session;
      this.scope = scope;
    }
  }

  private final String replicaId;
  private final long epoch;
  private final InferencePipeline pipeline;
  private final CacheCompatibility identity;
  private final int blockTokens;
  private final int maxSessions;
  private final Consumer<CacheEvent> sink;
  private final List<Slot> slots = new ArrayList<>();
  private final Map<String, Map<BlockKey, Integer>> references = new HashMap<>();
  private long sequence;
  private long tick;
  private long publishFailures;
  private boolean closed;

  /**
   * Creates a worker and announces its epoch.
   *
   * @param identity the replica's compatibility; its tenant is replaced by each request's
   * @param blockTokens tokens per indexed block
   * @param maxSessions sessions kept resident; a request beyond it evicts the least recently used
   *     unpinned session (when every session is pinned, the pool grows past the bound until one is
   *     released)
   */
  public ReplicaCacheWorker(
      String replicaId,
      long epoch,
      InferencePipeline pipeline,
      CacheCompatibility identity,
      int blockTokens,
      int maxSessions,
      Consumer<CacheEvent> sink) {
    this.replicaId = Objects.requireNonNull(replicaId, "replicaId");
    if (epoch < 0 || blockTokens < 1 || maxSessions < 1) {
      throw new IllegalArgumentException("epoch >= 0, blockTokens and maxSessions positive");
    }
    this.epoch = epoch;
    this.pipeline = Objects.requireNonNull(pipeline, "pipeline");
    this.identity = Objects.requireNonNull(identity, "identity");
    this.blockTokens = blockTokens;
    this.maxSessions = maxSessions;
    this.sink = Objects.requireNonNull(sink, "sink");
    synchronized (this) {
      publish(new CacheEvent.Snapshot(replicaId, epoch, 0, Map.of()));
    }
  }

  /** Serves a text request for {@code tenant}. */
  public Result generate(String tenant, ModelPrompt prompt, SamplingOptions options) {
    return generate(tenant, prompt, List.of(), options, null);
  }

  /**
   * Serves a request whose prompt contains the given media placeholder spans, optionally streaming
   * tokens to {@code stream} as they are produced.
   */
  public Result generate(
      String tenant,
      ModelPrompt prompt,
      List<MediaSpan> media,
      SamplingOptions options,
      TokenStream stream) {
    Objects.requireNonNull(prompt, "prompt");
    Objects.requireNonNull(options, "options");
    List<MediaSpan> spans = List.copyOf(Objects.requireNonNull(media, "media"));
    CacheCompatibility compatibility = identity.withTenant(tenant);
    String scope = compatibility.fingerprint();
    Slot slot;
    PreparedPrompt prepared;
    List<BlockKey> chain;
    int predicted;
    int proven;
    boolean recomputed = false;
    synchronized (this) {
      requireOpen();
      Slot best = null;
      PreparedPrompt bestPrepared = null;
      int bestSafe = -1;
      int bestObserved = 0;
      int bestProven = 0;
      List<BlockKey> requestChain = null;
      for (Slot candidate : slots) {
        if (!candidate.scope.equals(scope) || candidate.pins > 0 || candidate.doomed) {
          continue;
        }
        PreparedPrompt candidatePrepared = candidate.session.preparePrompt(prompt);
        if (requestChain == null) {
          requestChain =
              PrefixBlockKeys.chain(
                  compatibility, candidatePrepared.tokenIds(), spans, blockTokens);
        }
        int observed = candidatePrepared.observation().reusableTokens().orElse(0);
        int candidateProven =
            PrefixBlockKeys.commonPrefix(candidate.chain, requestChain) * blockTokens;
        int safe =
            mediaAtRisk(spans, candidate.media, observed, candidateProven)
                ? Math.min(observed, candidateProven)
                : observed;
        if (safe > bestSafe
            || (safe == bestSafe && best != null && candidate.lastUsed > best.lastUsed)) {
          best = candidate;
          bestPrepared = candidatePrepared;
          bestSafe = safe;
          bestObserved = observed;
          bestProven = candidateProven;
        }
      }
      if (best == null || (bestSafe == 0 && hasRoom())) {
        best = openSlot(scope);
        bestPrepared = best.session.preparePrompt(prompt);
        bestObserved = 0;
        bestProven = 0;
        bestSafe = 0;
      }
      if (requestChain == null) {
        requestChain =
            PrefixBlockKeys.chain(compatibility, bestPrepared.tokenIds(), spans, blockTokens);
      }
      slot = best;
      predicted = bestObserved;
      proven = bestProven;
      if (bestObserved > bestSafe) {
        // The session would restore tokens no block key vouches for: recompute instead.
        slot.session.resetContext();
        bestPrepared = slot.session.preparePrompt(prompt);
        recomputed = true;
        retire(slot);
      }
      prepared = bestPrepared;
      chain = requestChain;
      slot.pins++;
      slot.lastUsed = ++tick;
    }

    String output;
    try {
      output = execute(slot.session, prepared, options, stream);
    } catch (RuntimeException | Error failure) {
      synchronized (this) {
        slot.pins--;
        // What the failed execution left resident is unknown: retire it and recompute next time.
        retire(slot);
        discard(slot);
      }
      throw failure;
    }
    synchronized (this) {
      slot.pins--;
      GenerationMetrics metrics = slot.session.lastGenerationMetrics();
      if (slot.doomed) {
        discard(slot);
      } else {
        replaceChain(slot, chain, spans);
      }
      return new Result(
          output,
          metrics,
          prepared.tokenCount(),
          predicted,
          proven,
          recomputed,
          metrics.available() ? metrics.promptCache().cacheReadInputTokens() : 0,
          chain);
    }
  }

  /**
   * Drops every resident session and publishes {@link CacheEvent.Cleared}; a session serving a
   * request closes when that request finishes.
   */
  public synchronized void reset() {
    requireOpen();
    publish(new CacheEvent.Cleared(replicaId, epoch, ++sequence));
    references.clear();
    for (Slot slot : List.copyOf(slots)) {
      slot.chain = List.of();
      if (slot.pins > 0) {
        slot.doomed = true;
      } else {
        discard(slot);
      }
    }
  }

  /** Evicts the least recently used unpinned session, if any; returns whether one was evicted. */
  public synchronized boolean evictLeastRecentlyUsed() {
    requireOpen();
    Slot victim = null;
    for (Slot slot : slots) {
      if (slot.pins == 0 && !slot.doomed && (victim == null || slot.lastUsed < victim.lastUsed)) {
        victim = slot;
      }
    }
    if (victim == null) {
      return false;
    }
    retire(victim);
    discard(victim);
    return true;
  }

  /** Publishes and returns the complete resident state, for an index that lost events. */
  public synchronized CacheEvent.Snapshot snapshot() {
    requireOpen();
    Map<String, Set<BlockKey>> resident = new LinkedHashMap<>();
    references.forEach(
        (scope, counts) -> resident.put(scope, new LinkedHashSet<>(counts.keySet())));
    CacheEvent.Snapshot snapshot = new CacheEvent.Snapshot(replicaId, epoch, sequence, resident);
    publish(snapshot);
    return snapshot;
  }

  /** Publishes a heartbeat carrying the last sequence number emitted. */
  public synchronized void heartbeat() {
    requireOpen();
    publish(new CacheEvent.Heartbeat(replicaId, epoch, sequence));
  }

  /** Returns the number of resident sessions, pinned ones included. */
  public synchronized int sessions() {
    return slots.size();
  }

  /** Returns how many events the sink refused. */
  public synchronized long publishFailures() {
    return publishFailures;
  }

  public String replicaId() {
    return replicaId;
  }

  public long epoch() {
    return epoch;
  }

  /** Closes every session and publishes {@link CacheEvent.Cleared}; not while serving. */
  @Override
  public synchronized void close() {
    if (closed) {
      return;
    }
    publish(new CacheEvent.Cleared(replicaId, epoch, ++sequence));
    references.clear();
    closed = true;
    for (Slot slot : List.copyOf(slots)) {
      discard(slot);
    }
  }

  private static String execute(
      TextGenerationSession session,
      PreparedPrompt prepared,
      SamplingOptions options,
      TokenStream stream) {
    if (stream == null) {
      return session.generate(prepared, options);
    }
    StringBuilder text = new StringBuilder();
    AtomicReference<Throwable> error = new AtomicReference<>();
    session.generate(
        prepared,
        options,
        new TokenStream() {
          @Override
          public void onToken(String token) {
            text.append(token);
            stream.onToken(token);
          }

          @Override
          public void onComplete() {
            stream.onComplete();
          }

          @Override
          public void onError(Throwable failure) {
            error.set(failure);
            stream.onError(failure);
          }
        },
        TokenConstraint.unrestricted());
    Throwable failure = error.get();
    if (failure instanceof RuntimeException runtime) {
      throw runtime;
    }
    if (failure instanceof Error fatal) {
      throw fatal;
    }
    if (failure != null) {
      throw new IllegalStateException(failure);
    }
    return text.toString();
  }

  private static boolean mediaAtRisk(
      List<MediaSpan> request, List<MediaSpan> resident, int observed, int proven) {
    for (List<MediaSpan> spans : List.of(request, resident)) {
      for (MediaSpan span : spans) {
        if (span.start() < observed && span.end() > proven) {
          return true;
        }
      }
    }
    return false;
  }

  private boolean hasRoom() {
    return slots.size() < maxSessions;
  }

  private Slot openSlot(String scope) {
    if (!hasRoom()) {
      evictLeastRecentlyUsed();
    }
    Slot slot = new Slot(pipeline.openGenerationSession(), scope);
    slots.add(slot);
    return slot;
  }

  private void replaceChain(Slot slot, List<BlockKey> chain, List<MediaSpan> media) {
    Map<BlockKey, Integer> counts =
        references.computeIfAbsent(slot.scope, ignored -> new HashMap<>());
    Set<BlockKey> before = new LinkedHashSet<>(slot.chain);
    Set<BlockKey> after = new LinkedHashSet<>(chain);
    List<BlockKey> removed = new ArrayList<>();
    for (BlockKey key : before) {
      if (!after.contains(key) && release(counts, key)) {
        removed.add(key);
      }
    }
    List<BlockKey> stored = new ArrayList<>();
    for (BlockKey key : after) {
      if (!before.contains(key) && counts.merge(key, 1, Integer::sum) == 1) {
        stored.add(key);
      }
    }
    slot.chain = List.copyOf(chain);
    slot.media = List.copyOf(media);
    if (!removed.isEmpty()) {
      publish(new CacheEvent.Removed(replicaId, epoch, ++sequence, slot.scope, removed));
    }
    if (!stored.isEmpty()) {
      publish(new CacheEvent.Stored(replicaId, epoch, ++sequence, slot.scope, stored));
    }
  }

  /** Forgets a slot's published blocks, publishing those no other session holds. */
  private void retire(Slot slot) {
    if (slot.chain.isEmpty()) {
      return;
    }
    Map<BlockKey, Integer> counts = references.getOrDefault(slot.scope, new HashMap<>());
    List<BlockKey> removed = new ArrayList<>();
    for (BlockKey key : new LinkedHashSet<>(slot.chain)) {
      if (release(counts, key)) {
        removed.add(key);
      }
    }
    slot.chain = List.of();
    slot.media = List.of();
    if (!removed.isEmpty()) {
      publish(new CacheEvent.Removed(replicaId, epoch, ++sequence, slot.scope, removed));
    }
  }

  private static boolean release(Map<BlockKey, Integer> counts, BlockKey key) {
    Integer count = counts.get(key);
    if (count == null) {
      return false;
    }
    if (count <= 1) {
      counts.remove(key);
      return true;
    }
    counts.put(key, count - 1);
    return false;
  }

  private void discard(Slot slot) {
    slots.remove(slot);
    if (!slot.session.isClosed()) {
      slot.session.close();
    }
  }

  private void publish(CacheEvent event) {
    try {
      sink.accept(event);
    } catch (RuntimeException failure) {
      publishFailures++;
    }
  }

  private void requireOpen() {
    if (closed) {
      throw new IllegalStateException("replica worker " + replicaId + " is closed");
    }
  }
}
