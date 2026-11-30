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
package com.integrallis.models.runtime;

import com.integrallis.models.api.BackendDiagnostics;
import com.integrallis.models.api.BatchInferenceBackend;
import com.integrallis.models.api.HiddenStateInferenceBackend;
import com.integrallis.models.api.InferenceContextWindow;
import com.integrallis.models.api.InferenceSession;
import com.integrallis.models.api.ModelMetadata;
import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.RewindableInferenceBackend;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.SharedInferencePrefix;
import com.integrallis.models.api.SharedPrefixInferenceBackend;
import com.integrallis.models.api.TokenStream;
import com.integrallis.models.api.Tokenizer;
import java.time.Duration;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * One explicit high-level generation lineage over a loaded model.
 *
 * <p>Each session owns independent backend state and its own exact prompt-prefix history. Multiple
 * sessions share the loaded model weights. The ordinary pipeline serializes their execution;
 * pipelines configured with {@link ContinuousBatchingOptions} may advance compatible sessions in
 * one physical-model call. Closing a session releases only its request-specific state; closing the
 * owning pipeline closes every remaining session and the model.
 *
 * <p>Continuous-batching callbacks may read session metrics and state. They must not synchronously
 * generate, prefill, reset or close a session or its pipeline: those operations require the same
 * scheduler to make progress and throw {@link IllegalStateException} from its callback thread. Use
 * {@link TokenStream#isCancelled()} to request cancellation during generation.
 */
public final class TextGenerationSession implements ConstrainedTextGenerationModel, AutoCloseable {
  private final Object executionLock;
  private final Object operationLock = new Object();
  private final SessionBackend backend;
  private final GenerationLoop generationLoop;
  private final ContinuousBatchingScheduler continuousBatching;
  private final ContinuousBatchingScheduler.SessionState continuousBatchingState;
  private final int[] preparedPrefixTokens;
  private final SharedPromptPrefix origin;
  private final Runnable closeListener;
  private final AtomicBoolean closed = new AtomicBoolean();
  private final AtomicReference<PromptStateLifecycle> lifecycle =
      new AtomicReference<>(PromptStateLifecycle.none());

  TextGenerationSession(
      BatchInferenceBackend backend,
      InferenceSession session,
      Object executionLock,
      Runnable closeListener) {
    this(backend, session, executionLock, closeListener, null);
  }

  TextGenerationSession(
      BatchInferenceBackend backend,
      InferenceSession session,
      Object executionLock,
      Runnable closeListener,
      ContinuousBatchingScheduler continuousBatching) {
    this(backend, session, executionLock, closeListener, continuousBatching, null);
  }

  TextGenerationSession(
      BatchInferenceBackend backend,
      InferenceSession session,
      Object executionLock,
      Runnable closeListener,
      ContinuousBatchingScheduler continuousBatching,
      int[] preparedPromptTokens) {
    this(
        backend,
        session,
        executionLock,
        closeListener,
        continuousBatching,
        preparedPromptTokens,
        null);
  }

  TextGenerationSession(
      BatchInferenceBackend backend,
      InferenceSession session,
      Object executionLock,
      Runnable closeListener,
      ContinuousBatchingScheduler continuousBatching,
      int[] preparedPromptTokens,
      SharedPromptPrefix origin) {
    this.origin = origin;
    this.executionLock = Objects.requireNonNull(executionLock, "executionLock");
    this.backend = new SessionBackend(backend, session);
    this.generationLoop =
        new GenerationLoop(
            this.backend, SpeculativeGenerationOptions.disabled(), System::nanoTime, executionLock);
    this.closeListener = Objects.requireNonNull(closeListener, "closeListener");
    this.continuousBatching = continuousBatching;
    this.continuousBatchingState =
        continuousBatching == null ? null : continuousBatching.session(session);
    this.preparedPrefixTokens = preparedPromptTokens == null ? null : preparedPromptTokens.clone();
    if (preparedPromptTokens != null) {
      generationLoop.restorePromptCache(preparedPromptTokens);
      if (continuousBatchingState != null) {
        continuousBatchingState.restorePromptCache(preparedPromptTokens);
      }
    }
  }

  /** Returns the active context capacity and next token position for this session. */
  public InferenceContextWindow contextWindow() {
    synchronized (executionLock) {
      requireOpen();
      return new InferenceContextWindow(
          backend.contextCapacity(), java.util.OptionalInt.of(backend.checkpoint()));
    }
  }

  /** Returns phase, token-usage, and prompt-cache measurements for this session's latest call. */
  public GenerationMetrics lastGenerationMetrics() {
    requireOpen();
    return continuousBatching == null
        ? generationLoop.lastGenerationMetrics()
        : continuousBatchingState.lastGenerationMetrics();
  }

  /**
   * Returns the cumulative resets and discards of this session's retained prompt state (#395).
   *
   * <p>Reading it takes no lock and never waits for an operation in progress, and it stays readable
   * after the session closes. Subtract an earlier snapshot ({@link PromptStateLifecycle#since}) to
   * find the events between two points.
   */
  public PromptStateLifecycle promptStateLifecycle() {
    return lifecycle.get();
  }

  /**
   * Returns the bytes of the immutable shared prefix this session was forked from, or zero for a
   * session not forked from one.
   *
   * <p>{@link #allocatedInferenceStateBytes()} includes this storage, and every other open fork of
   * the same prefix references it too, so it is owned by the prefix rather than by any one session.
   * {@link #residentStateBytes(java.util.Collection)} counts it once.
   */
  public long sharedPrefixStorageBytes() {
    return origin == null ? 0 : origin.sharedBytes();
  }

  /** Returns the physical bytes allocated for this session's backend state, when measurable. */
  public OptionalLong allocatedInferenceStateBytes() {
    synchronized (executionLock) {
      requireOpen();
      return backend.allocatedStateBytes();
    }
  }

  /**
   * Tokenizes a prompt with this session's tokenizer and observes, read-only, how much of it the
   * session could restore from the prompt state it retains now.
   *
   * <p>Preparation never advances, rewinds, resets or allocates backend state and never generates a
   * token; it waits only for this session's own in-progress operation. Pass the result to {@link
   * #generate(PreparedPrompt, SamplingOptions)} to execute it without tokenizing again. Execution
   * recomputes reuse from the state it then holds, so a prediction that went stale in between costs
   * recomputation and never changes the output.
   *
   * @param prompt the complete prompt, already rendered through this model's chat template
   * @return the tokenized prompt and its reuse observation
   */
  public PreparedPrompt preparePrompt(ModelPrompt prompt) {
    Objects.requireNonNull(prompt, "prompt");
    if (prompt.isEmpty()) {
      throw new IllegalArgumentException("prompt must not be empty");
    }
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      long started = System.nanoTime();
      int[] tokens = backend.tokenizer().encode(prompt);
      Duration tokenization = Duration.ofNanos(Math.max(0, System.nanoTime() - started));
      if (tokens.length == 0) {
        throw new IllegalArgumentException("prompt produced no tokens");
      }
      PromptReuseObservation observation =
          continuousBatching == null
              ? generationLoop.observePromptReuse(tokens, tokenization)
              : continuousBatchingState.observePromptReuse(tokens, tokenization);
      Duration elapsed = Duration.ofNanos(Math.max(0, System.nanoTime() - started));
      return new PreparedPrompt(
          this, prompt, tokens, observation.withAdditionalCost(elapsed.minus(tokenization)));
    }
  }

  /**
   * Generates from a prompt this session prepared, reusing its token IDs.
   *
   * <p>Phase timings keep counting the preparation's tokenization, so time-to-first-token and total
   * time remain comparable with a call that tokenizes inline. Queue delay is the wait for this
   * session's execution owner after the call began.
   *
   * @throws IllegalArgumentException when another session prepared the prompt
   */
  public String generate(PreparedPrompt prepared, SamplingOptions options) {
    Objects.requireNonNull(options, "options");
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      requirePreparedHere(prepared);
      // Same failure contract as generate(ModelPrompt, SamplingOptions) on each session kind.
      if (continuousBatching == null) {
        return generateSequentially(prepared, options, TokenConstraint.unrestricted());
      }
      return collect(
          stream -> generatePrepared(prepared, options, stream, TokenConstraint.unrestricted()));
    }
  }

  /**
   * Generates from a prompt this session prepared while enforcing a token-level constraint.
   *
   * <p>A failure reaches the caller unchanged on every session kind, exactly as {@link
   * ConstrainedTextGenerationModel#generate(ModelPrompt, SamplingOptions, TokenConstraint)} reports
   * it.
   */
  public String generate(
      PreparedPrompt prepared, SamplingOptions options, TokenConstraint constraint) {
    Objects.requireNonNull(options, "options");
    Objects.requireNonNull(constraint, "constraint");
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      requirePreparedHere(prepared);
      return collect(stream -> generatePrepared(prepared, options, stream, constraint));
    }
  }

  /** Streams generation from a prompt this session prepared. */
  public void generate(
      PreparedPrompt prepared,
      SamplingOptions options,
      TokenStream stream,
      TokenConstraint constraint) {
    Objects.requireNonNull(options, "options");
    Objects.requireNonNull(stream, "stream");
    Objects.requireNonNull(constraint, "constraint");
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      requirePreparedHere(prepared);
      generatePrepared(prepared, options, stream, constraint);
    }
  }

  /** Returns the version of the prompt lineage the execution path currently retains. */
  long promptLineageEpoch() {
    return continuousBatching == null
        ? generationLoop.promptLineageEpoch()
        : continuousBatchingState.promptLineageEpoch();
  }

  /**
   * Returns the physical state bytes a group of sessions holds, counting each shared immutable
   * prefix once.
   *
   * <p>Each session's {@link #allocatedInferenceStateBytes()} includes the storage of the shared
   * prefix it forked from. Summing those values counts that storage once per fork; this method
   * subtracts the duplicate for every additional open fork of the same physical prefix. The result
   * is empty when any session's backend cannot measure its state, rather than a partial sum.
   *
   * @param sessions the open sessions to account for; duplicates are counted once
   * @return the deduplicated physical bytes, when every session is measurable
   */
  public static OptionalLong residentStateBytes(
      java.util.Collection<TextGenerationSession> sessions) {
    Objects.requireNonNull(sessions, "sessions");
    java.util.Set<TextGenerationSession> distinct =
        java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
    distinct.addAll(sessions);
    java.util.Map<Object, Long> forksPerPrefix = new java.util.IdentityHashMap<>();
    java.util.Map<Object, Long> sharedBytesPerPrefix = new java.util.IdentityHashMap<>();
    long total = 0;
    for (TextGenerationSession session : distinct) {
      OptionalLong allocated = session.allocatedInferenceStateBytes();
      if (allocated.isEmpty()) {
        return OptionalLong.empty();
      }
      total = Math.addExact(total, allocated.getAsLong());
      if (session.origin != null) {
        forksPerPrefix.merge(session.origin.backendPrefix, 1L, Long::sum);
        sharedBytesPerPrefix.put(session.origin.backendPrefix, session.origin.sharedBytes());
      }
    }
    for (var entry : forksPerPrefix.entrySet()) {
      total -= sharedBytesPerPrefix.get(entry.getKey()) * (entry.getValue() - 1);
    }
    return OptionalLong.of(total);
  }

  /**
   * Prefills this session's own prompt/KV lineage without decoding output tokens.
   *
   * <p>Use this to catch up an inactive routed model before a possible handoff. A prepared prefix
   * belongs only to this model and session; it cannot be transferred to another model.
   */
  public PromptPrefillMetrics prefillPrompt(ModelPrompt prompt) {
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      return recordingDiscards(
          () -> {
            if (continuousBatching != null) {
              return continuousBatching.prefill(continuousBatchingState, prompt);
            }
            synchronized (executionLock) {
              return generationLoop.prefillPrompt(prompt);
            }
          });
    }
  }

  /** Prefills trusted token IDs while preserving this session's exact cache lineage. */
  PromptPrefillMetrics prefillTokenPrefix(int[] promptTokens) {
    Objects.requireNonNull(promptTokens, "promptTokens");
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      if (continuousBatching != null) {
        throw new UnsupportedOperationException(
            "prefilling trusted token IDs is not supported by continuous batching");
      }
      synchronized (executionLock) {
        return recordingDiscards(() -> generationLoop.prefillTokens(promptTokens));
      }
    }
  }

  float[] nextTokenLogits(ModelPrompt prompt) {
    Objects.requireNonNull(prompt, "prompt");
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      if (continuousBatching != null) {
        throw new UnsupportedOperationException(
            "next-token scoring is not supported by continuous batching");
      }
      synchronized (executionLock) {
        return recordingDiscards(() -> generationLoop.nextTokenLogits(prompt));
      }
    }
  }

  float[] nextTokenHiddenState(ModelPrompt prompt) {
    Objects.requireNonNull(prompt, "prompt");
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      if (continuousBatching != null) {
        throw new UnsupportedOperationException(
            "next-token hidden-state scoring is not supported by continuous batching");
      }
      synchronized (executionLock) {
        return recordingDiscards(() -> generationLoop.nextTokenHiddenState(prompt));
      }
    }
  }

  /**
   * Clears this session's mutable context and exact prompt history.
   *
   * <p>A session forked from an immutable physical prefix returns to that prepared baseline; an
   * ordinary session returns to an empty context.
   */
  public void resetContext() {
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      synchronized (executionLock) {
        int retainedBefore = retainedPromptTokenCount();
        generationLoop.invalidatePromptCache();
        if (continuousBatchingState != null) {
          continuousBatchingState.invalidatePromptCache();
        }
        int keptPrefix = preparedPrefixTokens == null ? 0 : preparedPrefixTokens.length;
        lifecycle.updateAndGet(
            current -> current.plusReset(Math.max(0, retainedBefore - keptPrefix)));
        if (preparedPrefixTokens == null) {
          backend.reset();
        } else {
          backend.rewind(preparedPrefixTokens.length);
        }
        if (preparedPrefixTokens != null) {
          generationLoop.restorePromptCache(preparedPrefixTokens);
          if (continuousBatchingState != null) {
            continuousBatchingState.restorePromptCache(preparedPrefixTokens);
          }
        }
      }
    }
  }

  /** Returns whether this session has released its backend-owned state. */
  public boolean isClosed() {
    return closed.get();
  }

  /**
   * Returns whether this session and another reference the same physical immutable KV prefix.
   *
   * <p>False means no shared prefix; it never means that equivalent KV state was copied.
   */
  public boolean sharesPrefixStorageWith(TextGenerationSession other) {
    Objects.requireNonNull(other, "other");
    requireOpen();
    other.requireOpen();
    if (executionLock != other.executionLock) {
      return false;
    }
    synchronized (executionLock) {
      return backend.sharesPrefixStorageWith(other.backend);
    }
  }

  SharedInferencePrefix extendAndFreezeSharedPrefix(
      SharedPrefixInferenceBackend owner, int[] promptTokens) {
    Objects.requireNonNull(owner, "owner");
    Objects.requireNonNull(promptTokens, "promptTokens");
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      if (continuousBatching != null) {
        throw new UnsupportedOperationException(
            "extending a physical shared prefix is not supported by continuous batching");
      }
      synchronized (executionLock) {
        generationLoop.requireStrictPromptExtension(promptTokens);
        generationLoop.prefillTokens(promptTokens);
        SharedInferencePrefix prefix = backend.freezeSharedPrefix(owner);
        if (!closed.compareAndSet(false, true)) {
          throw new IllegalStateException("text generation session closed while freezing prefix");
        }
        generationLoop.invalidatePromptCache();
        closeListener.run();
        return prefix;
      }
    }
  }

  SharedInferencePrefix reconcileAndFreezeSharedPrefix(
      SharedPrefixInferenceBackend owner, int[] promptTokens) {
    Objects.requireNonNull(owner, "owner");
    Objects.requireNonNull(promptTokens, "promptTokens");
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      if (continuousBatching != null) {
        throw new UnsupportedOperationException(
            "reconciling a physical shared prefix is not supported by continuous batching");
      }
      if (preparedPrefixTokens == null) {
        throw new IllegalStateException(
            "only a session forked from an immutable prefix can reconcile its prompt");
      }
      requireRetainedPreparedPrefix(promptTokens);
      synchronized (executionLock) {
        generationLoop.prefillTokens(promptTokens);
        SharedInferencePrefix prefix = backend.freezeSharedPrefix(owner);
        if (!closed.compareAndSet(false, true)) {
          throw new IllegalStateException("text generation session closed while freezing prefix");
        }
        generationLoop.invalidatePromptCache();
        closeListener.run();
        return prefix;
      }
    }
  }

  @Override
  public String modelName() {
    synchronized (executionLock) {
      requireOpen();
      return backend.metadata().modelName();
    }
  }

  @Override
  public BackendDiagnostics diagnostics() {
    synchronized (executionLock) {
      requireOpen();
      return backend.diagnostics();
    }
  }

  @Override
  public Tokenizer tokenizer() {
    synchronized (executionLock) {
      requireOpen();
      return backend.tokenizer();
    }
  }

  @Override
  public String generate(String prompt, SamplingOptions options) {
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      return continuousBatching == null
          ? generateSequentially(
              ModelPrompt.text(Objects.requireNonNull(prompt, "prompt")), options)
          : ConstrainedTextGenerationModel.super.generate(
              ModelPrompt.text(Objects.requireNonNull(prompt, "prompt")),
              options,
              TokenConstraint.unrestricted());
    }
  }

  @Override
  public String generate(ModelPrompt prompt, SamplingOptions options) {
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      return continuousBatching == null
          ? generateSequentially(prompt, options)
          : ConstrainedTextGenerationModel.super.generate(
              prompt, options, TokenConstraint.unrestricted());
    }
  }

  @Override
  public void generate(String prompt, SamplingOptions options, TokenStream stream) {
    generate(ModelPrompt.text(Objects.requireNonNull(prompt, "prompt")), options, stream);
  }

  @Override
  public void generate(ModelPrompt prompt, SamplingOptions options, TokenStream stream) {
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      generateScheduledOrSequential(prompt, options, stream, TokenConstraint.unrestricted());
    }
  }

  @Override
  public void generate(
      ModelPrompt prompt, SamplingOptions options, TokenStream stream, TokenConstraint constraint) {
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      requireOpen();
      generateScheduledOrSequential(prompt, options, stream, constraint);
    }
  }

  @Override
  public void close() {
    requireOutsideSchedulerCallback();
    synchronized (operationLock) {
      synchronized (executionLock) {
        if (closed.compareAndSet(false, true)) {
          generationLoop.invalidatePromptCache();
          if (continuousBatchingState != null) {
            continuousBatchingState.invalidatePromptCache();
          }
          backend.close();
          closeListener.run();
        }
      }
    }
  }

  private String generateSequentially(ModelPrompt prompt, SamplingOptions options) {
    Objects.requireNonNull(options, "options");
    return generateSequentially(preparePrompt(prompt), options, TokenConstraint.unrestricted());
  }

  private String generateSequentially(
      PreparedPrompt prepared, SamplingOptions options, TokenConstraint constraint) {
    StringBuilder result = new StringBuilder();
    generatePrepared(
        prepared,
        options,
        new TokenStream() {
          @Override
          public void onToken(String token) {
            result.append(token);
          }

          @Override
          public void onComplete() {}

          @Override
          public void onError(Throwable failure) {
            throw new RuntimeException("Generation error", failure);
          }
        },
        constraint);
    return result.toString();
  }

  private void generateScheduledOrSequential(
      ModelPrompt prompt, SamplingOptions options, TokenStream stream, TokenConstraint constraint) {
    generatePrepared(preparePrompt(prompt), options, stream, constraint);
  }

  /** The single execution path every generation entry point reaches. */
  private void generatePrepared(
      PreparedPrompt prepared,
      SamplingOptions options,
      TokenStream stream,
      TokenConstraint constraint) {
    recordingDiscards(
        () -> {
          executePrepared(prepared, options, stream, constraint);
          return null;
        });
  }

  private void executePrepared(
      PreparedPrompt prepared,
      SamplingOptions options,
      TokenStream stream,
      TokenConstraint constraint) {
    if (continuousBatching == null) {
      long submitted = System.nanoTime();
      synchronized (executionLock) {
        long acquired = System.nanoTime();
        long tokenizationNanos = prepared.tokenization().toNanos();
        generationLoop.generateTokens(
            prepared.tokens(),
            acquired - tokenizationNanos,
            tokenizationNanos,
            Optional.of(Duration.ofNanos(Math.max(0, acquired - submitted))),
            options,
            stream,
            constraint);
      }
      return;
    }
    continuousBatching.generate(
        continuousBatchingState,
        prepared.tokens(),
        prepared.tokenization(),
        options,
        stream,
        constraint);
  }

  /**
   * Runs one operation on the retained lineage and records a discard when it ends, normally or not,
   * with a lineage it began without: a failed or cancelled call drops the whole retained state.
   */
  private <T> T recordingDiscards(java.util.function.Supplier<T> operation) {
    int retainedBefore = retainedPromptTokenCount();
    try {
      return operation.get();
    } finally {
      if (retainedBefore > 0 && retainedPromptTokenCount() == 0) {
        lifecycle.updateAndGet(current -> current.plusDiscard(retainedBefore));
      }
    }
  }

  private int retainedPromptTokenCount() {
    return continuousBatching == null
        ? generationLoop.retainedPromptTokenCount()
        : continuousBatchingState.retainedPromptTokenCount();
  }

  private void requirePreparedHere(PreparedPrompt prepared) {
    Objects.requireNonNull(prepared, "prepared");
    if (!prepared.preparedBy(this)) {
      throw new IllegalArgumentException(
          "prepared prompt belongs to a different generation session");
    }
  }

  private static String collect(java.util.function.Consumer<TokenStream> generation) {
    StringBuilder output = new StringBuilder();
    AtomicReference<Throwable> failure = new AtomicReference<>();
    generation.accept(
        new TokenStream() {
          @Override
          public void onToken(String token) {
            output.append(token);
          }

          @Override
          public void onComplete() {}

          @Override
          public void onError(Throwable throwable) {
            failure.compareAndSet(null, throwable);
          }
        });
    Throwable generationFailure = failure.get();
    if (generationFailure instanceof RuntimeException runtimeFailure) {
      throw runtimeFailure;
    }
    if (generationFailure instanceof Error error) {
      throw error;
    }
    if (generationFailure != null) {
      throw new IllegalStateException("constrained generation failed", generationFailure);
    }
    return output.toString();
  }

  private void requireOutsideSchedulerCallback() {
    if (continuousBatching != null) {
      continuousBatching.requireOutsideCallback();
    }
  }

  private void requireOpen() {
    if (closed.get()) {
      throw new IllegalStateException("text generation session is closed");
    }
  }

  private void requireRetainedPreparedPrefix(int[] promptTokens) {
    if (promptTokens.length <= preparedPrefixTokens.length) {
      throw new IllegalArgumentException(
          "reconciled prompt must retain the immutable shared prefix and add a suffix");
    }
    for (int index = 0; index < preparedPrefixTokens.length; index++) {
      if (promptTokens[index] != preparedPrefixTokens[index]) {
        throw new IllegalArgumentException(
            "reconciled prompt must retain the immutable shared prefix and add a suffix");
      }
    }
  }

  private static final class SessionBackend
      implements RewindableInferenceBackend, HiddenStateInferenceBackend {
    private final BatchInferenceBackend backend;
    private final InferenceSession session;

    private SessionBackend(BatchInferenceBackend backend, InferenceSession session) {
      this.backend = Objects.requireNonNull(backend, "backend");
      this.session = Objects.requireNonNull(session, "session");
    }

    @Override
    public String name() {
      return backend.name();
    }

    @Override
    public ModelMetadata metadata() {
      return backend.metadata();
    }

    @Override
    public int contextCapacity() {
      return backend.contextCapacity();
    }

    @Override
    public BackendDiagnostics diagnostics() {
      return backend.diagnostics();
    }

    @Override
    public Tokenizer tokenizer() {
      return backend.tokenizer();
    }

    @Override
    public float[] forward(int token, int position) {
      return backend.forward(session, token, position);
    }

    @Override
    public float[] forwardTransient(int token, int position) {
      return backend.forwardTransient(session, token, position);
    }

    @Override
    public float[] prefill(int[] tokens, int startPosition) {
      return backend.prefill(session, tokens, startPosition);
    }

    @Override
    public boolean supportsHiddenState() {
      return backend.supportsHiddenState();
    }

    @Override
    public float[] forwardHiddenState(int token, int position) {
      return backend.forwardHiddenState(session, token, position);
    }

    @Override
    public float[] forwardHiddenStateTransient(int token, int position) {
      return backend.forwardHiddenStateTransient(session, token, position);
    }

    @Override
    public float[] prefillHiddenState(int[] tokens, int startPosition) {
      return backend.prefillHiddenState(session, tokens, startPosition);
    }

    @Override
    public void reset() {
      backend.reset(session);
    }

    @Override
    public int checkpoint() {
      return session.checkpoint();
    }

    @Override
    public void rewind(int checkpoint) {
      backend.rewind(session, checkpoint);
    }

    @Override
    public void close() {
      session.close();
    }

    private boolean sharesPrefixStorageWith(SessionBackend other) {
      if (backend != other.backend || !(backend instanceof SharedPrefixInferenceBackend sharing)) {
        return false;
      }
      return sharing.sharesPrefixStorage(session, other.session);
    }

    private SharedInferencePrefix freezeSharedPrefix(SharedPrefixInferenceBackend owner) {
      if (backend != owner) {
        throw new IllegalArgumentException("shared-prefix backend does not own this session");
      }
      return owner.freezePrefix(session);
    }

    private OptionalLong allocatedStateBytes() {
      return session.allocatedStateBytes();
    }
  }
}
