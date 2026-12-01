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
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.TokenStream;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.router.cache.PrefixBlockKeys.MediaSpan;
import com.integrallis.models.runtime.InferencePipeline;
import com.integrallis.models.test.NanoGgufModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;

/**
 * The replica worker on the nano llama GGUF through the real pure-Java backend: two replicas of the
 * same model, one shared index, real generation sessions. Timings are not asserted; the same-model
 * two-replica latency comparison #397 asks for is a dedicated-host measurement (#398 fleet phase).
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class ReplicaCacheWorkerTest {
  private static final int BLOCK = 2;
  private static final SamplingOptions GREEDY =
      SamplingOptions.builder().temperature(0.0f).maxTokens(2).build();

  private Path model;
  private CacheCompatibility identity;
  private final List<AutoCloseable> resources = new ArrayList<>();

  @BeforeAll
  void writeModel() throws Exception {
    model = NanoGgufModel.write(Files.createTempDirectory("replica-cache-").resolve("nano.gguf"));
    String sha =
        HexFormat.of()
            .formatHex(MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(model)));
    identity =
        new CacheCompatibility(sha, "nano-gguf", "raw", List.of(), "nano-ctx-64", "f32", "none");
  }

  @AfterEach
  void close() throws Exception {
    for (AutoCloseable resource : resources.reversed()) {
      resource.close();
    }
    resources.clear();
  }

  @Test
  void theWarmReplicaIsPlacedAndReusesAtLeastWhatTheIndexPredicted() throws Exception {
    ReplicaCacheIndex index = index();
    ReplicaCacheWorker a = worker("replica-a", 1, index);
    ReplicaCacheWorker b = worker("replica-b", 1, index);
    ReplicaPlacement placement = new ReplicaPlacement(index);
    CacheCompatibility tenant = identity.withTenant("tenant-a");

    a.generate("tenant-a", prompt(10, 18), GREEDY);
    ReplicaCacheWorker.Result cold =
        worker("reference", 1, ignored -> {}).generate("tenant-a", prompt(10, 22), GREEDY);
    List<PrefixBlockKeys.BlockKey> chain = cold.chain();
    ReplicaPlacement.Placement placed =
        placement.place(
            tenant,
            chain,
            cold.promptTokens(),
            BLOCK,
            List.of(replica("replica-a"), replica("replica-b")));
    int predicted = placed.estimates().get(0).matchedTokens();
    ReplicaCacheWorker.Result served =
        (placed.replicaId().equals("replica-a") ? a : b)
            .generate("tenant-a", prompt(10, 22), GREEDY);
    placed.release();

    assertThat(placed.replicaId()).isEqualTo("replica-a");
    assertThat(predicted).isEqualTo(8);
    assertThat(served.reusedTokens()).isGreaterThanOrEqualTo(predicted);
    assertThat(served.recomputedForSafety()).isFalse();
    assertThat(served.output()).isEqualTo(cold.output());
    assertThat(cold.reusedTokens()).isZero();
  }

  @Test
  void anotherTenantNeverReceivesCreditOrStateForTheSamePrompt() throws Exception {
    ReplicaCacheIndex index = index();
    ReplicaCacheWorker a = worker("replica-a", 1, index);
    ReplicaCacheWorker.Result first = a.generate("tenant-a", prompt(10, 18), GREEDY);

    List<PrefixBlockKeys.BlockKey> otherChain =
        PrefixBlockKeys.chain(identity.withTenant("tenant-b"), tokens(10, 18), List.of(), BLOCK);
    assertThat(
            index
                .match(identity.withTenant("tenant-b"), otherChain, BLOCK, List.of("replica-a"))
                .get("replica-a")
                .matchedBlocks())
        .isZero();
    ReplicaCacheWorker.Result other = a.generate("tenant-b", prompt(10, 18), GREEDY);

    assertThat(other.reusedTokens()).isZero();
    assertThat(other.output()).isEqualTo(first.output());
    assertThat(a.sessions()).isEqualTo(2);
  }

  @Test
  void anIncompatibleModelOrLayoutFindsNothingResident() throws Exception {
    ReplicaCacheIndex index = index();
    worker("replica-a", 1, index).generate("tenant-a", prompt(10, 18), GREEDY);
    for (CacheCompatibility other :
        List.of(
            new CacheCompatibility(
                "0".repeat(64), "nano-gguf", "raw", List.of(), "nano-ctx-64", "f32", "tenant-a"),
            new CacheCompatibility(
                identity.modelSha256(),
                "nano-gguf",
                "raw",
                List.of(),
                "nano-ctx-64",
                "q8",
                "tenant-a"))) {
      List<PrefixBlockKeys.BlockKey> chain =
          PrefixBlockKeys.chain(other, tokens(10, 18), List.of(), BLOCK);
      assertThat(index.match(other, chain, BLOCK, List.of("replica-a")).get("replica-a"))
          .satisfies(match -> assertThat(match.matchedBlocks()).isZero());
    }
  }

  @Test
  void aDifferentImageBehindEqualPlaceholderTokensIsRecomputedNotReused() throws Exception {
    ReplicaCacheWorker a = worker("replica-a", 1, index());
    List<MediaSpan> cat = List.of(new MediaSpan(2, 2, "cat"));
    List<MediaSpan> dog = List.of(new MediaSpan(2, 2, "dog"));
    a.generate("tenant-a", prompt(10, 18), cat, GREEDY, null);

    ReplicaCacheWorker.Result changed = a.generate("tenant-a", prompt(10, 18), dog, GREEDY, null);
    ReplicaCacheWorker.Result same = a.generate("tenant-a", prompt(10, 18), dog, GREEDY, null);
    ReplicaCacheWorker.Result reference =
        worker("reference", 1, ignored -> {})
            .generate("tenant-a", prompt(10, 18), dog, GREEDY, null);

    assertThat(changed.predictedReusableTokens()).isGreaterThan(changed.provenTokens());
    assertThat(changed.provenTokens()).isEqualTo(2);
    assertThat(changed.recomputedForSafety()).isTrue();
    assertThat(changed.reusedTokens()).isZero();
    assertThat(same.recomputedForSafety()).isFalse();
    assertThat(same.reusedTokens()).isPositive();
    assertThat(changed.output()).isEqualTo(reference.output());
  }

  @Test
  void evictionAndResetWhileInUseNeverReleaseTheSessionUnderTheRequest() throws Exception {
    ReplicaCacheIndex index = index();
    ReplicaCacheWorker a = worker("replica-a", 1, index);
    String undisturbed =
        worker("reference", 1, ignored -> {}).generate("tenant-a", prompt(10, 18), GREEDY).output();
    AtomicBoolean evicted = new AtomicBoolean(true);
    AtomicInteger sessionsDuring = new AtomicInteger(-1);
    AtomicBoolean disturbed = new AtomicBoolean();
    TokenStream interfering =
        new TokenStream() {
          @Override
          public void onToken(String token) {
            if (disturbed.compareAndSet(false, true)) {
              evicted.set(a.evictLeastRecentlyUsed());
              a.reset();
              sessionsDuring.set(a.sessions());
            }
          }

          @Override
          public void onComplete() {}

          @Override
          public void onError(Throwable failure) {}
        };

    ReplicaCacheWorker.Result served =
        a.generate("tenant-a", prompt(10, 18), List.of(), GREEDY, interfering);

    assertThat(disturbed).isTrue();
    assertThat(evicted).isFalse();
    assertThat(sessionsDuring).hasValue(1);
    assertThat(served.output()).isEqualTo(undisturbed);
    assertThat(a.sessions()).isZero();
    List<PrefixBlockKeys.BlockKey> chain = served.chain();
    assertThat(
            index
                .match(identity.withTenant("tenant-a"), chain, BLOCK, List.of("replica-a"))
                .get("replica-a")
                .matchedBlocks())
        .isZero();
    assertThat(a.generate("tenant-a", prompt(10, 18), GREEDY).reusedTokens()).isZero();
  }

  @Test
  void missedEventsAndRestartsAreRecoveredWithoutCreditForUnknownState() throws Exception {
    ReplicaCacheIndex index = index();
    AtomicInteger delivered = new AtomicInteger();
    Consumer<CacheEvent> lossy =
        event -> {
          // Drop the first Stored event in transit.
          if (event instanceof CacheEvent.Stored && delivered.getAndIncrement() == 0) {
            return;
          }
          index.accept(event);
        };
    ReplicaCacheWorker a = worker("replica-a", 1, lossy);
    CacheCompatibility tenant = identity.withTenant("tenant-a");
    ReplicaCacheWorker.Result first = a.generate("tenant-a", prompt(10, 18), GREEDY);
    a.heartbeat();

    assertThat(index.status("replica-a")).isEqualTo(ReplicaCacheIndex.Status.STALE);
    assertThat(
            index
                .match(tenant, first.chain(), BLOCK, List.of("replica-a"))
                .get("replica-a")
                .known())
        .isFalse();

    CacheEvent.Snapshot snapshot = a.snapshot();
    assertThat(index.status("replica-a")).isEqualTo(ReplicaCacheIndex.Status.LIVE);
    assertThat(
            index
                .match(tenant, first.chain(), BLOCK, List.of("replica-a"))
                .get("replica-a")
                .matchedBlocks())
        .isEqualTo(first.chain().size());
    assertThat(snapshot.resident().get(tenant.fingerprint()))
        .containsExactlyInAnyOrderElementsOf(first.chain());

    // The process restarts: the new incarnation announces epoch 2 and knows nothing.
    ReplicaCacheWorker restarted = worker("replica-a", 2, index);
    assertThat(
            index
                .match(tenant, first.chain(), BLOCK, List.of("replica-a"))
                .get("replica-a")
                .matchedBlocks())
        .isZero();
    a.generate("tenant-a", prompt(10, 20), GREEDY);
    assertThat(index.counters().staleEpochs()).isPositive();
    assertThat(
            index
                .match(tenant, first.chain(), BLOCK, List.of("replica-a"))
                .get("replica-a")
                .matchedBlocks())
        .isZero();
    ReplicaCacheWorker.Result afterRestart = restarted.generate("tenant-a", prompt(10, 18), GREEDY);
    assertThat(afterRestart.reusedTokens()).isZero();
    assertThat(afterRestart.output()).isEqualTo(first.output());
  }

  @Test
  void theSessionPoolIsBoundedAndEvictionIsPublished() throws Exception {
    ReplicaCacheIndex index = index();
    ReplicaCacheWorker a = worker("replica-a", 1, index, 1);
    ReplicaCacheWorker.Result first = a.generate("tenant-a", prompt(10, 18), GREEDY);
    a.generate("tenant-b", prompt(20, 28), GREEDY);

    assertThat(a.sessions()).isOne();
    assertThat(
            index
                .match(identity.withTenant("tenant-a"), first.chain(), BLOCK, List.of("replica-a"))
                .get("replica-a")
                .matchedBlocks())
        .isZero();
    assertThat(index.size()).isEqualTo(4);
  }

  @Test
  void aGenerationInProgressNeverStallsHeartbeatsOrSnapshots() throws Exception {
    ReplicaCacheWorker a = worker("replica-a", 1, index());
    CountDownLatch inStream = new CountDownLatch(1);
    CountDownLatch proceed = new CountDownLatch(1);
    TokenStream blocking =
        onToken(
            token -> {
              inStream.countDown();
              await(proceed);
            });
    ExecutorService pool = daemonPool();
    try {
      Future<ReplicaCacheWorker.Result> first =
          pool.submit(() -> a.generate("tenant-a", prompt(10, 18), List.of(), GREEDY, blocking));
      assertThat(inStream.await(60, TimeUnit.SECONDS)).isTrue();
      // A second request needs a new session, which waits for the backend the first one holds.
      AtomicReference<Thread> secondThread = new AtomicReference<>();
      Future<ReplicaCacheWorker.Result> second =
          pool.submit(
              recording(secondThread, () -> a.generate("tenant-b", prompt(20, 28), GREEDY)));
      awaitBlocked(secondThread);

      Future<?> bookkeeping =
          pool.submit(
              () -> {
                a.heartbeat();
                a.snapshot();
                return a.sessions();
              });
      try {
        bookkeeping.get(10, TimeUnit.SECONDS);
      } finally {
        proceed.countDown();
      }
      assertThat(first.get(60, TimeUnit.SECONDS).output()).isNotNull();
      assertThat(second.get(60, TimeUnit.SECONDS).output()).isNotNull();
    } finally {
      proceed.countDown();
      pool.shutdownNow();
    }
  }

  @Test
  void aStreamCallbackThatCallsTheWorkerDoesNotDeadlockWithAConcurrentRequest() throws Exception {
    ReplicaCacheWorker a = worker("replica-a", 1, index());
    AtomicReference<Thread> secondThread = new AtomicReference<>();
    CountDownLatch inStream = new CountDownLatch(1);
    AtomicBoolean called = new AtomicBoolean();
    TokenStream reentrant =
        onToken(
            token -> {
              inStream.countDown();
              if (called.compareAndSet(false, true)) {
                awaitBlocked(secondThread);
                a.heartbeat();
                a.snapshot();
              }
            });
    ExecutorService pool = daemonPool();
    try {
      Future<ReplicaCacheWorker.Result> first =
          pool.submit(() -> a.generate("tenant-a", prompt(10, 18), List.of(), GREEDY, reentrant));
      assertThat(inStream.await(60, TimeUnit.SECONDS)).isTrue();
      Future<ReplicaCacheWorker.Result> second =
          pool.submit(
              recording(secondThread, () -> a.generate("tenant-b", prompt(20, 28), GREEDY)));
      try {
        first.get(30, TimeUnit.SECONDS);
        second.get(30, TimeUnit.SECONDS);
      } catch (TimeoutException deadlocked) {
        // The threads cannot be released; closing the worker or pipeline would block on them too.
        resources.clear();
        throw deadlocked;
      }
      assertThat(called).isTrue();
    } finally {
      pool.shutdownNow();
    }
  }

  @Test
  void closeWhileARequestIsInFlightLetsTheRequestFinishAndClosesItsSessionAfter() throws Exception {
    List<CacheEvent> events = new CopyOnWriteArrayList<>();
    ReplicaCacheIndex index = index();
    ReplicaCacheWorker a =
        worker(
            "replica-a",
            1,
            event -> {
              events.add(event);
              index.accept(event);
            });
    String undisturbed =
        worker("reference", 1, ignored -> {}).generate("tenant-a", prompt(10, 18), GREEDY).output();
    CountDownLatch inStream = new CountDownLatch(1);
    CountDownLatch proceed = new CountDownLatch(1);
    TokenStream blocking =
        onToken(
            token -> {
              inStream.countDown();
              await(proceed);
            });
    ExecutorService pool = daemonPool();
    try {
      Future<ReplicaCacheWorker.Result> served =
          pool.submit(() -> a.generate("tenant-a", prompt(10, 18), List.of(), GREEDY, blocking));
      assertThat(inStream.await(60, TimeUnit.SECONDS)).isTrue();
      AtomicReference<Thread> closerThread = new AtomicReference<>();
      Future<Object> closer =
          pool.submit(
              recording(
                  closerThread,
                  () -> {
                    a.close();
                    return null;
                  }));
      awaitBlockedOrDone(closerThread, closer);
      proceed.countDown();

      ReplicaCacheWorker.Result result = served.get(60, TimeUnit.SECONDS);
      closer.get(60, TimeUnit.SECONDS);
      assertThat(result.output()).isEqualTo(undisturbed);
      assertThat(a.sessions()).isZero();
      assertThat(events.getLast()).isInstanceOf(CacheEvent.Cleared.class);
      assertThat(index.size()).isZero();
      assertThatThrownBy(() -> a.generate("tenant-a", prompt(10, 18), GREEDY))
          .isInstanceOf(IllegalStateException.class);
    } finally {
      proceed.countDown();
      pool.shutdownNow();
    }
  }

  @Test
  void perTenantBookkeepingIsDroppedWhenTheTenantHasNothingResident() throws Exception {
    ReplicaCacheWorker a = worker("replica-a", 1, index(), 1);
    a.generate("tenant-a", prompt(10, 18), GREEDY);
    a.generate("tenant-b", prompt(20, 28), GREEDY);
    a.generate("tenant-c", prompt(30, 38), GREEDY);
    assertThat(a.referencedScopes()).isOne();

    assertThat(a.evictLeastRecentlyUsed()).isTrue();
    assertThat(a.referencedScopes()).isZero();
    assertThat(a.snapshot().resident()).isEmpty();
  }

  @Test
  void aWorkerReusingTheEpochOfAPreviousIncarnationEarnsNoCreditForTheDeadOne() throws Exception {
    ReplicaCacheIndex index = index();
    CacheCompatibility tenant = identity.withTenant("tenant-a");
    ReplicaCacheWorker first = worker("replica-a", 1, index);
    ReplicaCacheWorker.Result served = first.generate("tenant-a", prompt(10, 18), GREEDY);
    assertThat(
            index
                .match(tenant, served.chain(), BLOCK, List.of("replica-a"))
                .get("replica-a")
                .matchedBlocks())
        .isEqualTo(served.chain().size());

    // The process restarts with the same epoch: the new incarnation holds nothing.
    ReplicaCacheWorker restarted = worker("replica-a", 1, index);
    restarted.heartbeat();
    assertThat(
            index
                .match(tenant, served.chain(), BLOCK, List.of("replica-a"))
                .get("replica-a")
                .matchedTokens()
                .orElse(0))
        .isZero();
    assertThat(index.counters().epochReuses()).isOne();
  }

  private static TokenStream onToken(Consumer<String> action) {
    return new TokenStream() {
      @Override
      public void onToken(String token) {
        action.accept(token);
      }

      @Override
      public void onComplete() {}

      @Override
      public void onError(Throwable failure) {}
    };
  }

  private static <T> Callable<T> recording(AtomicReference<Thread> thread, Callable<T> task) {
    return () -> {
      thread.set(Thread.currentThread());
      return task.call();
    };
  }

  private static ExecutorService daemonPool() {
    return Executors.newCachedThreadPool(
        runnable -> {
          Thread thread = new Thread(runnable, "replica-cache-test");
          thread.setDaemon(true);
          return thread;
        });
  }

  private static void await(CountDownLatch latch) {
    try {
      if (!latch.await(60, TimeUnit.SECONDS)) {
        throw new IllegalStateException("latch not released");
      }
    } catch (InterruptedException interrupted) {
      Thread.currentThread().interrupt();
      throw new IllegalStateException(interrupted);
    }
  }

  /** Polls until the recorded thread is parked on a monitor or lock. */
  private static void awaitBlocked(AtomicReference<Thread> thread) {
    awaitBlockedOrDone(thread, null);
  }

  private static void awaitBlockedOrDone(AtomicReference<Thread> thread, Future<?> task) {
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);
    while (System.nanoTime() < deadline) {
      if (task != null && task.isDone()) {
        return;
      }
      Thread recorded = thread.get();
      if (recorded != null) {
        Thread.State state = recorded.getState();
        if (state == Thread.State.BLOCKED || state == Thread.State.WAITING) {
          return;
        }
      }
      Thread.onSpinWait();
    }
    throw new IllegalStateException("thread never blocked: " + thread.get());
  }

  private ReplicaCacheIndex index() {
    return new ReplicaCacheIndex(10_000, 16, Duration.ofMinutes(5), java.time.Clock.systemUTC());
  }

  private ReplicaCacheWorker worker(String id, long epoch, Consumer<CacheEvent> sink)
      throws IOException {
    return worker(id, epoch, sink, 4);
  }

  private ReplicaCacheWorker worker(
      String id, long epoch, Consumer<CacheEvent> sink, int maxSessions) {
    PureJavaBackend backend = PureJavaBackend.load(model);
    InferencePipeline pipeline = new InferencePipeline(backend);
    resources.add(pipeline);
    ReplicaCacheWorker worker =
        new ReplicaCacheWorker(id, epoch, pipeline, identity, BLOCK, maxSessions, sink);
    resources.add(worker);
    return worker;
  }

  private static ReplicaPlacement.Replica replica(String id) {
    return new ReplicaPlacement.Replica(id, 1.0, 1.0);
  }

  /** Nano vocabulary pieces t{from}..t{to-1}, which encode as one token each. */
  private static ModelPrompt prompt(int from, int to) {
    return ModelPrompt.text(
        IntStream.range(from, to).mapToObj(index -> "t" + index).collect(Collectors.joining()));
  }

  private int[] tokens(int from, int to) throws IOException {
    try (PureJavaBackend backend = PureJavaBackend.load(model)) {
      return backend.tokenizer().encode(prompt(from, to));
    }
  }
}
