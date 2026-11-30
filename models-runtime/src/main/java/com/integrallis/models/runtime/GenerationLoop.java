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

import com.integrallis.models.api.GenerationUsage;
import com.integrallis.models.api.HiddenStateInferenceBackend;
import com.integrallis.models.api.InferenceBackend;
import com.integrallis.models.api.LogitBatch;
import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.RewindableInferenceBackend;
import com.integrallis.models.api.SamplingOptions;
import com.integrallis.models.api.SpeculativeInferenceBackend;
import com.integrallis.models.api.StopReason;
import com.integrallis.models.api.TokenStream;
import com.integrallis.models.api.Tokenizer;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.LongSupplier;

/**
 * Autoregressive generation loop that drives an inference backend to generate text.
 *
 * <p>Calls that share the same backend instance are serialized because stateful backends may own a
 * single key-value cache. Rewindable backends retain the longest exact token prefix between
 * sequential requests and prefill only the changed suffix.
 */
public final class GenerationLoop {

  private final InferenceBackend backend;
  private final Object executionLock;
  private final SpeculativeGenerationOptions speculativeOptions;
  private final LongSupplier nanoTime;
  private volatile SpeculativeGenerationMetrics lastSpeculativeMetrics =
      SpeculativeGenerationMetrics.inactive();
  private volatile PromptCacheMetrics lastPromptCacheMetrics = PromptCacheMetrics.unavailable();
  private volatile GenerationMetrics lastGenerationMetrics = GenerationMetrics.unavailable();
  private final AtomicLong repetitionLoopStops = new AtomicLong();
  private volatile int[] cachedPromptTokens;
  private volatile int[] retainedPromptPrefix;
  private final java.util.concurrent.atomic.AtomicLong promptLineageEpoch =
      new java.util.concurrent.atomic.AtomicLong();

  public GenerationLoop(InferenceBackend backend) {
    this(backend, SpeculativeGenerationOptions.disabled(), System::nanoTime);
  }

  public GenerationLoop(InferenceBackend backend, SpeculativeGenerationOptions speculativeOptions) {
    this(backend, speculativeOptions, System::nanoTime);
  }

  GenerationLoop(
      InferenceBackend backend,
      SpeculativeGenerationOptions speculativeOptions,
      LongSupplier nanoTime) {
    this(backend, speculativeOptions, nanoTime, backend);
  }

  GenerationLoop(
      InferenceBackend backend,
      SpeculativeGenerationOptions speculativeOptions,
      LongSupplier nanoTime,
      Object executionLock) {
    this.backend = Objects.requireNonNull(backend, "backend");
    this.speculativeOptions = Objects.requireNonNull(speculativeOptions, "speculativeOptions");
    this.nanoTime = Objects.requireNonNull(nanoTime, "nanoTime");
    this.executionLock = Objects.requireNonNull(executionLock, "executionLock");
  }

  /** Returns the measurements captured by the most recently completed request. */
  public SpeculativeGenerationMetrics lastSpeculativeMetrics() {
    return lastSpeculativeMetrics;
  }

  /** Returns prompt-prefix cache measurements for the most recently completed request. */
  public PromptCacheMetrics lastPromptCacheMetrics() {
    return lastPromptCacheMetrics;
  }

  /**
   * Returns how many requests on this loop the repetition-loop detector has stopped.
   *
   * <p>The count is cumulative for the loop's lifetime and only moves when a request enables
   * detection through {@link SamplingOptions#repetitionLoopDetection()}. Each such request also
   * reports {@link StopReason#REPETITION_LOOP} to its stream and in {@link
   * #lastGenerationMetrics()}.
   *
   * @return lifetime repetition-loop stops
   */
  public long repetitionLoopStops() {
    return repetitionLoopStops.get();
  }

  /** Returns phase timings and token usage for the most recently completed request. */
  public GenerationMetrics lastGenerationMetrics() {
    return lastGenerationMetrics;
  }

  /**
   * Forgets the prompt-token view retained by the high-level generation path.
   *
   * <p>Package-level pipeline operations invoke this before changing backend context directly so a
   * later generation never reuses a prefix that no longer describes the backend state.
   */
  void invalidatePromptCache() {
    retainPromptTokens(null);
  }

  /**
   * Returns the version of the retained prompt lineage.
   *
   * <p>Every change to the retained token view, including invalidation, advances it, so an
   * observation taken at one version is stale at any other.
   */
  long promptLineageEpoch() {
    return promptLineageEpoch.get();
  }

  /**
   * Observes, without touching backend state, how much of a tokenized prompt execution would
   * restore. The caller serializes this with the loop's own mutations.
   */
  PromptReuseObservation observePromptReuse(int[] promptTokens, Duration tokenization) {
    return PromptLineage.observe(
        promptTokens,
        cachedPromptTokens,
        retainedPromptPrefix,
        promptLineageEpoch.get(),
        backend instanceof RewindableInferenceBackend,
        tokenization,
        tokenization);
  }

  /** Returns how many prompt tokens the retained lineage holds; zero when none is retained. */
  int retainedPromptTokenCount() {
    int[] retained = cachedPromptTokens;
    return retained == null ? 0 : retained.length;
  }

  private void retainPromptTokens(int[] promptTokens) {
    cachedPromptTokens = promptTokens;
    promptLineageEpoch.incrementAndGet();
  }

  /** Restores the exact prompt-token view for backend state prepared outside this loop. */
  void restorePromptCache(int[] promptTokens) {
    Objects.requireNonNull(promptTokens, "promptTokens");
    if (promptTokens.length == 0) {
      throw new IllegalArgumentException("prepared prompt tokens must not be empty");
    }
    if (!(backend instanceof RewindableInferenceBackend rewindable)) {
      throw new IllegalArgumentException("prepared prompt state requires a rewindable backend");
    }
    if (rewindable.checkpoint() != promptTokens.length) {
      throw new IllegalArgumentException(
          "prepared prompt token count does not match backend checkpoint: "
              + promptTokens.length
              + " != "
              + rewindable.checkpoint());
    }
    retainPromptTokens(promptTokens.clone());
    if (retainedPromptPrefix == null) {
      retainedPromptPrefix = promptTokens.clone();
    }
  }

  /** Rejects a replacement prompt where a physical-prefix extension was promised. */
  void requireStrictPromptExtension(int[] promptTokens) {
    Objects.requireNonNull(promptTokens, "promptTokens");
    int[] cachedPromptTokens = this.cachedPromptTokens;
    if (cachedPromptTokens == null || promptTokens.length <= cachedPromptTokens.length) {
      throw new IllegalArgumentException(
          "shared-prefix prompt must strictly extend the session's prepared prompt");
    }
    for (int index = 0; index < cachedPromptTokens.length; index++) {
      if (promptTokens[index] != cachedPromptTokens[index]) {
        throw new IllegalArgumentException(
            "shared-prefix prompt must strictly extend the session's prepared prompt");
      }
    }
  }

  /**
   * Prefills a rewindable backend without decoding output and retains the resulting prompt prefix.
   *
   * <p>This is intended for asynchronously catching up an inactive model-specific session before a
   * possible routing handoff. It never makes KV state portable between different backends.
   */
  public PromptPrefillMetrics prefillPrompt(ModelPrompt prompt) {
    requirePrompt(prompt);
    synchronized (executionLock) {
      long started = nanoTime.getAsLong();
      long phaseStarted = started;
      int[] promptTokens = backend.tokenizer().encode(prompt);
      long phaseCompleted = nanoTime.getAsLong();
      long tokenizationNanos = elapsed(phaseStarted, phaseCompleted);
      return prefillTokens(promptTokens, started, tokenizationNanos);
    }
  }

  /** Prefills already-tokenized trusted input while preserving the exact prompt-cache lineage. */
  PromptPrefillMetrics prefillTokens(int[] promptTokens) {
    Objects.requireNonNull(promptTokens, "promptTokens");
    synchronized (executionLock) {
      long started = nanoTime.getAsLong();
      return prefillTokens(promptTokens.clone(), started, 0);
    }
  }

  /** Returns stable next-token logits after prefilling an exact prompt into this lineage. */
  float[] nextTokenLogits(ModelPrompt prompt) {
    requirePrompt(prompt);
    synchronized (executionLock) {
      int[] promptTokens = backend.tokenizer().encode(prompt);
      if (!(backend instanceof RewindableInferenceBackend)) {
        throw new UnsupportedOperationException(
            "Backend " + backend.name() + " cannot retain a prepared prompt prefix");
      }
      if (promptTokens.length == 0) {
        throw new IllegalArgumentException("prompt produced no tokens");
      }
      PromptPrefill promptPrefill = preparePromptTokens(promptTokens);
      try {
        float[] logits =
            backend
                .prefill(promptPrefill.tokensToEvaluate(), promptPrefill.startPosition())
                .clone();
        retainPromptTokens(promptTokens.clone());
        lastPromptCacheMetrics = promptPrefill.metrics();
        return logits;
      } catch (RuntimeException | Error failure) {
        retainPromptTokens(null);
        try {
          backend.reset();
        } catch (RuntimeException | Error resetFailure) {
          failure.addSuppressed(resetFailure);
        }
        throw failure;
      }
    }
  }

  /** Returns a stable final hidden state after prefilling an exact prompt into this lineage. */
  float[] nextTokenHiddenState(ModelPrompt prompt) {
    requirePrompt(prompt);
    synchronized (executionLock) {
      int[] promptTokens = backend.tokenizer().encode(prompt);
      if (!(backend instanceof RewindableInferenceBackend)) {
        throw new UnsupportedOperationException(
            "Backend " + backend.name() + " cannot retain a prepared prompt prefix");
      }
      if (!(backend instanceof HiddenStateInferenceBackend hiddenBackend)
          || !hiddenBackend.supportsHiddenState()) {
        throw new UnsupportedOperationException(
            "Backend " + backend.name() + " does not expose hidden states");
      }
      if (promptTokens.length == 0) {
        throw new IllegalArgumentException("prompt produced no tokens");
      }
      PromptPrefill promptPrefill = preparePromptTokens(promptTokens);
      try {
        float[] hidden =
            hiddenBackend
                .prefillHiddenState(promptPrefill.tokensToEvaluate(), promptPrefill.startPosition())
                .clone();
        retainPromptTokens(promptTokens.clone());
        lastPromptCacheMetrics = promptPrefill.metrics();
        return hidden;
      } catch (RuntimeException | Error failure) {
        retainPromptTokens(null);
        try {
          backend.reset();
        } catch (RuntimeException | Error resetFailure) {
          failure.addSuppressed(resetFailure);
        }
        throw failure;
      }
    }
  }

  private PromptPrefillMetrics prefillTokens(
      int[] promptTokens, long started, long tokenizationNanos) {
    if (!(backend instanceof RewindableInferenceBackend)) {
      throw new UnsupportedOperationException(
          "Backend " + backend.name() + " cannot retain a prepared prompt prefix");
    }
    if (promptTokens.length == 0) {
      throw new IllegalArgumentException("prompt produced no tokens");
    }
    long phaseStarted = nanoTime.getAsLong();
    PromptPrefill promptPrefill = preparePromptTokens(promptTokens);
    long phaseCompleted = nanoTime.getAsLong();
    long cachePreparationNanos = elapsed(phaseStarted, phaseCompleted);
    long prefillStarted = phaseCompleted;
    try {
      backend.prefill(promptPrefill.tokensToEvaluate(), promptPrefill.startPosition());
      retainPromptTokens(promptTokens.clone());
      lastPromptCacheMetrics = promptPrefill.metrics();
      long completed = nanoTime.getAsLong();
      return new PromptPrefillMetrics(
          java.time.Duration.ofNanos(tokenizationNanos),
          java.time.Duration.ofNanos(cachePreparationNanos),
          java.time.Duration.ofNanos(elapsed(prefillStarted, completed)),
          java.time.Duration.ofNanos(elapsed(started, completed)),
          promptPrefill.metrics());
    } catch (RuntimeException | Error failure) {
      retainPromptTokens(null);
      try {
        backend.reset();
      } catch (RuntimeException | Error resetFailure) {
        failure.addSuppressed(resetFailure);
      }
      throw failure;
    }
  }

  /** Generates text from a prompt, returning the complete generated string. */
  public String generate(String prompt, SamplingOptions options) {
    return generate(ModelPrompt.text(Objects.requireNonNull(prompt, "prompt")), options);
  }

  /** Generates text from a prompt while enforcing a token-level constraint. */
  public String generate(String prompt, SamplingOptions options, TokenConstraint constraint) {
    return generate(
        ModelPrompt.text(Objects.requireNonNull(prompt, "prompt")), options, constraint);
  }

  /** Generates text from a segmented prompt, returning the complete generated string. */
  public String generate(ModelPrompt prompt, SamplingOptions options) {
    return generate(prompt, options, TokenConstraint.unrestricted());
  }

  /** Generates text from a segmented prompt while enforcing a token-level constraint. */
  public String generate(ModelPrompt prompt, SamplingOptions options, TokenConstraint constraint) {
    requirePrompt(prompt);
    Objects.requireNonNull(options, "options");
    Objects.requireNonNull(constraint, "constraint");

    StringBuilder result = new StringBuilder();
    generate(
        prompt,
        options,
        new TokenStream() {
          @Override
          public void onToken(String token) {
            result.append(token);
          }

          @Override
          public void onComplete() {}

          @Override
          public void onError(Throwable t) {
            throw new RuntimeException("Generation error", t);
          }
        },
        constraint);
    return result.toString();
  }

  /** Generates text with streaming output via a TokenStream callback. */
  public void generate(String prompt, SamplingOptions options, TokenStream stream) {
    generate(ModelPrompt.text(Objects.requireNonNull(prompt, "prompt")), options, stream);
  }

  /** Generates text with streaming output while enforcing a token-level constraint. */
  public void generate(
      String prompt, SamplingOptions options, TokenStream stream, TokenConstraint constraint) {
    generate(
        ModelPrompt.text(Objects.requireNonNull(prompt, "prompt")), options, stream, constraint);
  }

  /** Generates text from a segmented prompt with streaming output via a callback. */
  public void generate(ModelPrompt prompt, SamplingOptions options, TokenStream stream) {
    generate(prompt, options, stream, TokenConstraint.unrestricted());
  }

  /** Generates text from a segmented prompt with streaming output and a token-level constraint. */
  public void generate(
      ModelPrompt prompt, SamplingOptions options, TokenStream stream, TokenConstraint constraint) {
    requirePrompt(prompt);
    Objects.requireNonNull(options, "options");
    Objects.requireNonNull(stream, "stream");
    Objects.requireNonNull(constraint, "constraint");

    synchronized (executionLock) {
      long requestStarted = nanoTime.getAsLong();
      int[] promptTokens = backend.tokenizer().encode(prompt);
      long tokenizationNanos = elapsed(requestStarted, nanoTime.getAsLong());
      generateTokens(
          promptTokens,
          requestStarted,
          tokenizationNanos,
          Optional.empty(),
          options,
          stream,
          constraint);
    }
  }

  /**
   * Generates from token IDs the caller already produced with this backend's tokenizer.
   *
   * @param promptTokens trusted prompt token IDs
   * @param requestStarted when the request's measured interval began
   * @param tokenizationNanos tokenization time already spent on these tokens
   * @param queueDelay time the request waited for this loop's execution lock, when measured
   */
  void generateTokens(
      int[] promptTokens,
      long requestStarted,
      long tokenizationNanos,
      Optional<java.time.Duration> queueDelay,
      SamplingOptions options,
      TokenStream stream,
      TokenConstraint constraint) {
    Objects.requireNonNull(options, "options");
    Objects.requireNonNull(stream, "stream");
    Objects.requireNonNull(constraint, "constraint");
    synchronized (executionLock) {
      Tokenizer tokenizer = backend.tokenizer();
      if (promptTokens.length == 0) {
        throw new IllegalArgumentException("prompt produced no tokens");
      }
      long phaseStarted = nanoTime.getAsLong();
      PromptPrefill promptPrefill = preparePromptTokens(promptTokens);
      long phaseCompleted = nanoTime.getAsLong();
      long promptPreparationNanos = elapsed(phaseStarted, phaseCompleted);

      Sampler sampler = new Sampler(options);
      StopSequenceEmitter emitter = new StopSequenceEmitter(stream, options.stopSequences());
      RepetitionLoopDetector loopDetector =
          new RepetitionLoopDetector(options.repetitionLoopDetection());
      List<Integer> allTokens = new ArrayList<>();
      boolean speculativeActive =
          constraint == TokenConstraint.unrestricted()
              && speculativeOptions.enabled()
              && backend instanceof SpeculativeInferenceBackend;
      MutableSpeculativeMetrics speculativeMetrics =
          new MutableSpeculativeMetrics(speculativeActive, speculativeOptions.maximumDraftTokens());
      MutableGenerationMetrics generationMetrics =
          new MutableGenerationMetrics(
              requestStarted, tokenizationNanos, promptPreparationNanos, queueDelay, nanoTime);
      boolean successful = false;
      StopReason stopReason = null;

      try {
        long prefillStarted = nanoTime.getAsLong();
        float[] logits;
        try {
          logits = backend.prefill(promptPrefill.tokensToEvaluate(), promptPrefill.startPosition());
        } finally {
          generationMetrics.prefillNanos = elapsed(prefillStarted, nanoTime.getAsLong());
        }
        for (int token : promptTokens) {
          allTokens.add(token);
        }
        int position = promptTokens.length;

        if (speculativeActive) {
          stopReason =
              generateSpeculatively(
                  (SpeculativeInferenceBackend) backend,
                  tokenizer,
                  sampler,
                  emitter,
                  stream,
                  loopDetector,
                  allTokens,
                  logits,
                  position,
                  options.maxTokens(),
                  speculativeMetrics,
                  generationMetrics);
        } else {
          stopReason =
              generateSequentially(
                  tokenizer,
                  sampler,
                  emitter,
                  stream,
                  loopDetector,
                  allTokens,
                  logits,
                  position,
                  options.maxTokens(),
                  constraint,
                  generationMetrics);
        }
        if (stopReason == StopReason.REPETITION_LOOP) {
          repetitionLoopStops.incrementAndGet();
        }

        emitter.finish();
        retainPromptTokens(
            backend instanceof RewindableInferenceBackend ? promptTokens.clone() : null);
        stream.onComplete(
            new GenerationUsage(promptTokens.length, allTokens.size() - promptTokens.length),
            stopReason);
        successful = true;
      } catch (Exception e) {
        retainPromptTokens(null);
        stream.onError(e);
      } finally {
        lastSpeculativeMetrics = speculativeMetrics.snapshot();
        lastPromptCacheMetrics = promptPrefill.metrics();
        lastGenerationMetrics =
            generationMetrics.snapshot(
                successful,
                new GenerationUsage(
                    promptTokens.length, Math.max(0, allTokens.size() - promptTokens.length)),
                promptPrefill.metrics(),
                nanoTime.getAsLong(),
                successful ? Optional.of(stopReason) : Optional.empty());
      }
    }
  }

  private static void requirePrompt(ModelPrompt prompt) {
    Objects.requireNonNull(prompt, "prompt");
    if (prompt.isEmpty()) {
      throw new IllegalArgumentException("prompt must not be empty");
    }
  }

  private PromptPrefill preparePromptTokens(int[] promptTokens) {
    requireRetainedPromptPrefix(promptTokens);
    if (!(backend instanceof RewindableInferenceBackend rewindableBackend)) {
      backend.reset();
      return new PromptPrefill(
          0, promptTokens, new PromptCacheMetrics(false, promptTokens.length, 0, 0));
    }

    int reusableTokens = reusablePrefixLength(promptTokens);
    if (reusableTokens == 0 || rewindableBackend.checkpoint() < reusableTokens) {
      backend.reset();
      reusableTokens = 0;
    } else {
      rewindableBackend.rewind(reusableTokens);
    }
    return new PromptPrefill(
        reusableTokens,
        Arrays.copyOfRange(promptTokens, reusableTokens, promptTokens.length),
        new PromptCacheMetrics(
            true, promptTokens.length, reusableTokens, promptTokens.length - reusableTokens));
  }

  private void requireRetainedPromptPrefix(int[] promptTokens) {
    if (!PromptLineage.retainsPreparedPrefix(retainedPromptPrefix, promptTokens)) {
      throw new IllegalArgumentException(
          "prompt must retain its prepared prefix and add at least one token");
    }
  }

  private int reusablePrefixLength(int[] promptTokens) {
    return PromptLineage.reusablePrefixLength(cachedPromptTokens, promptTokens);
  }

  /** Decodes one token per forward pass and returns why decoding ended. */
  private StopReason generateSequentially(
      Tokenizer tokenizer,
      Sampler sampler,
      StopSequenceEmitter emitter,
      TokenStream stream,
      RepetitionLoopDetector loopDetector,
      List<Integer> allTokens,
      float[] initialLogits,
      int initialPosition,
      int maxTokens,
      TokenConstraint constraint,
      MutableGenerationMetrics metrics) {
    float[] logits = initialLogits;
    int position = initialPosition;
    for (int generated = 0; generated < maxTokens; generated++) {
      int nextToken = sampler.sample(logits, allTokens, constraint::allows);
      if (tokenizer.isEndOfGeneration(nextToken)) {
        return StopReason.EOS;
      }
      if (emit(tokenizer, emitter, allTokens, nextToken, metrics)) {
        return StopReason.STOP_SEQUENCE;
      }
      constraint.accept(nextToken);
      if (constraint.isComplete()) {
        return StopReason.CONSTRAINT_COMPLETE;
      }
      if (loopDetector.accept(nextToken)) {
        return StopReason.REPETITION_LOOP;
      }
      if (stream.isCancelled()) {
        return StopReason.CANCELLED;
      }
      if (generated + 1 == maxTokens) {
        return StopReason.MAX_TOKENS;
      }
      logits = backend.forwardTransient(nextToken, position);
      position++;
    }
    return StopReason.MAX_TOKENS;
  }

  /** Decodes with n-gram drafts verified in batches and returns why decoding ended. */
  private StopReason generateSpeculatively(
      SpeculativeInferenceBackend speculativeBackend,
      Tokenizer tokenizer,
      Sampler sampler,
      StopSequenceEmitter emitter,
      TokenStream stream,
      RepetitionLoopDetector loopDetector,
      List<Integer> allTokens,
      float[] initialLogits,
      int initialPosition,
      int maxTokens,
      MutableSpeculativeMetrics metrics,
      MutableGenerationMetrics generationMetrics) {
    NgramDraftStrategy strategy = new NgramDraftStrategy(speculativeOptions);
    float[] logits = initialLogits;
    LogitBatch carriedLogits = null;
    int carriedLogitRow = -1;
    Integer carriedToken = null;
    int position = initialPosition;
    int generated = 0;

    while (generated < maxTokens) {
      int nextToken;
      if (carriedToken != null) {
        nextToken = carriedToken;
      } else if (carriedLogits != null) {
        nextToken = sampler.sample(carriedLogits, carriedLogitRow, allTokens);
      } else {
        nextToken = sampler.sample(logits, allTokens);
      }
      carriedToken = null;
      carriedLogits = null;
      carriedLogitRow = -1;
      if (tokenizer.isEndOfGeneration(nextToken)) {
        return StopReason.EOS;
      }

      int remainingAfterPending = maxTokens - generated - 1;
      int[] draft;
      if (strategy.isSuppressed(generated)) {
        metrics.suppressedSteps++;
        draft = new int[0];
      } else {
        long searchStart = System.nanoTime();
        draft = strategy.propose(allTokens, nextToken, remainingAfterPending);
        metrics.draftSearchNanos += System.nanoTime() - searchStart;
      }

      if (emit(tokenizer, emitter, allTokens, nextToken, generationMetrics)) {
        return StopReason.STOP_SEQUENCE;
      }
      generated++;
      if (loopDetector.accept(nextToken)) {
        return StopReason.REPETITION_LOOP;
      }
      if (stream.isCancelled()) {
        return StopReason.CANCELLED;
      }
      if (generated == maxTokens) {
        return StopReason.MAX_TOKENS;
      }

      if (draft.length == 0) {
        long forwardStart = System.nanoTime();
        logits = speculativeBackend.forwardTransient(nextToken, position);
        metrics.ordinaryForwardNanos += System.nanoTime() - forwardStart;
        metrics.ordinaryForwardCalls++;
        position++;
        continue;
      }

      int checkpoint = speculativeBackend.checkpoint();
      if (checkpoint != position) {
        throw new IllegalStateException(
            "speculative checkpoint does not match generation position: "
                + checkpoint
                + " != "
                + position);
      }
      int[] verificationTokens = new int[draft.length + 1];
      verificationTokens[0] = nextToken;
      System.arraycopy(draft, 0, verificationTokens, 1, draft.length);

      long verificationStart = System.nanoTime();
      LogitBatch verification = speculativeBackend.verifyTransient(verificationTokens, checkpoint);
      metrics.verificationNanos += System.nanoTime() - verificationStart;
      metrics.draftAttempts++;
      metrics.proposedTokens += draft.length;
      metrics.verificationBatchHistogram[verificationTokens.length]++;
      for (int draftPosition = 0; draftPosition < draft.length; draftPosition++) {
        metrics.proposedByPosition[draftPosition]++;
      }

      int accepted = 0;
      boolean reachedEos = false;
      boolean reachedStopSequence = false;
      boolean cancelled = false;
      boolean loopDetected = false;
      while (accepted < draft.length && generated < maxTokens) {
        int targetToken = sampler.sample(verification, accepted, allTokens);
        if (tokenizer.isEndOfGeneration(targetToken)) {
          reachedEos = true;
          break;
        }
        if (targetToken != draft[accepted]) {
          carriedToken = targetToken;
          break;
        }
        reachedStopSequence = emit(tokenizer, emitter, allTokens, targetToken, generationMetrics);
        accepted++;
        generated++;
        if (reachedStopSequence) {
          break;
        }
        if (loopDetector.accept(targetToken)) {
          loopDetected = true;
          break;
        }
        if (stream.isCancelled()) {
          cancelled = true;
          break;
        }
      }
      metrics.acceptedTokens += accepted;
      for (int acceptedPosition = 0; acceptedPosition < accepted; acceptedPosition++) {
        metrics.acceptedByPosition[acceptedPosition]++;
      }
      strategy.recordVerification(draft.length, accepted, generated);

      int retainedCheckpoint = checkpoint + 1 + accepted;
      if (accepted < draft.length) {
        speculativeBackend.rewind(retainedCheckpoint);
        metrics.rollbacks++;
      }
      position = retainedCheckpoint;

      if (reachedEos) {
        return StopReason.EOS;
      }
      if (reachedStopSequence) {
        return StopReason.STOP_SEQUENCE;
      }
      if (loopDetected) {
        return StopReason.REPETITION_LOOP;
      }
      if (cancelled) {
        return StopReason.CANCELLED;
      }
      if (generated == maxTokens) {
        return StopReason.MAX_TOKENS;
      }
      if (accepted == draft.length) {
        carriedLogits = verification;
        carriedLogitRow = draft.length;
      }
    }
    return StopReason.MAX_TOKENS;
  }

  private static boolean emit(
      Tokenizer tokenizer,
      StopSequenceEmitter emitter,
      List<Integer> allTokens,
      int token,
      MutableGenerationMetrics metrics) {
    metrics.tokenGenerated();
    boolean stopped = emitter.emit(tokenizer.decode(token));
    allTokens.add(token);
    return stopped;
  }

  private record PromptPrefill(
      int startPosition, int[] tokensToEvaluate, PromptCacheMetrics metrics) {}

  private static long elapsed(long started, long completed) {
    return Math.max(0, completed - started);
  }

  private static final class MutableGenerationMetrics {
    private final long requestStarted;
    private final long tokenizationNanos;
    private final long promptPreparationNanos;
    private final Optional<java.time.Duration> queueDelay;
    private final LongSupplier nanoTime;
    private long prefillNanos;
    private long firstTokenAt = -1;

    private MutableGenerationMetrics(
        long requestStarted,
        long tokenizationNanos,
        long promptPreparationNanos,
        Optional<java.time.Duration> queueDelay,
        LongSupplier nanoTime) {
      this.requestStarted = requestStarted;
      this.tokenizationNanos = tokenizationNanos;
      this.promptPreparationNanos = promptPreparationNanos;
      this.queueDelay = queueDelay;
      this.nanoTime = nanoTime;
    }

    private void tokenGenerated() {
      if (firstTokenAt < 0) {
        firstTokenAt = nanoTime.getAsLong();
      }
    }

    private GenerationMetrics snapshot(
        boolean successful,
        GenerationUsage usage,
        PromptCacheMetrics promptCache,
        long completedAt,
        Optional<StopReason> stopReason) {
      long totalNanos = elapsed(requestStarted, completedAt);
      Optional<java.time.Duration> timeToFirstToken =
          firstTokenAt < 0
              ? Optional.empty()
              : Optional.of(java.time.Duration.ofNanos(elapsed(requestStarted, firstTokenAt)));
      long decodeNanos = firstTokenAt < 0 ? 0 : elapsed(firstTokenAt, completedAt);
      return new GenerationMetrics(
          true,
          successful,
          java.time.Duration.ofNanos(tokenizationNanos),
          java.time.Duration.ofNanos(promptPreparationNanos),
          java.time.Duration.ofNanos(prefillNanos),
          timeToFirstToken,
          java.time.Duration.ofNanos(decodeNanos),
          java.time.Duration.ofNanos(totalNanos),
          usage,
          promptCache,
          stopReason,
          queueDelay);
    }
  }

  private static final class MutableSpeculativeMetrics {
    private final boolean active;
    private int draftAttempts;
    private int proposedTokens;
    private int acceptedTokens;
    private int rollbacks;
    private int suppressedSteps;
    private int ordinaryForwardCalls;
    private final int[] proposedByPosition;
    private final int[] acceptedByPosition;
    private final int[] verificationBatchHistogram;
    private long draftSearchNanos;
    private long verificationNanos;
    private long ordinaryForwardNanos;

    private MutableSpeculativeMetrics(boolean active, int maximumDraftTokens) {
      this.active = active;
      proposedByPosition = new int[maximumDraftTokens];
      acceptedByPosition = new int[maximumDraftTokens];
      verificationBatchHistogram = new int[maximumDraftTokens + 2];
    }

    private SpeculativeGenerationMetrics snapshot() {
      return new SpeculativeGenerationMetrics(
          active,
          draftAttempts,
          proposedTokens,
          acceptedTokens,
          rollbacks,
          suppressedSteps,
          ordinaryForwardCalls,
          toList(proposedByPosition),
          toList(acceptedByPosition),
          toList(verificationBatchHistogram),
          draftSearchNanos,
          verificationNanos,
          ordinaryForwardNanos);
    }

    private static List<Integer> toList(int[] values) {
      List<Integer> result = new ArrayList<>(values.length);
      for (int value : values) {
        result.add(value);
      }
      return List.copyOf(result);
    }
  }
}
