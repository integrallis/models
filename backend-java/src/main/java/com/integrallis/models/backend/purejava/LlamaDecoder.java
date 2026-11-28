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
package com.integrallis.models.backend.purejava;

import com.integrallis.models.api.ActivatedAdapterMetadata;
import com.integrallis.models.api.LogitBatch;
import com.integrallis.models.backend.purejava.llama.LlamaForwardPass;
import java.util.Arrays;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalLong;

/** Adapts the Llama-family graph to the backend's architecture-neutral decoder contract. */
final class LlamaDecoder implements PureJavaDecoder {

  private final class LlamaPrefix implements SharedPrefix {
    private final LlamaForwardPass.SessionPrefix delegate;

    private LlamaPrefix(LlamaForwardPass.SessionPrefix delegate) {
      this.delegate = delegate;
    }

    @Override
    public int checkpoint() {
      return delegate.length();
    }

    @Override
    public long sharedBytes() {
      return delegate.sharedBytes();
    }
  }

  private final class LlamaSession implements Session {
    private final LlamaForwardPass.Session delegate;

    private LlamaSession(LlamaForwardPass.Session delegate) {
      this.delegate = delegate;
    }

    @Override
    public int checkpoint() {
      return delegate.checkpoint();
    }

    @Override
    public OptionalLong allocatedStateBytes() {
      return OptionalLong.of(delegate.allocatedStateBytes());
    }
  }

  private final LlamaForwardPass forwardPass;
  private LlamaForwardPass.Session[] sessionBatch = new LlamaForwardPass.Session[0];

  LlamaDecoder(LlamaForwardPass forwardPass) {
    this.forwardPass = Objects.requireNonNull(forwardPass, "forwardPass");
  }

  /** The graph's resolved configuration, for architecture diagnostics. */
  com.integrallis.models.backend.purejava.llama.LlamaConfig config() {
    return forwardPass.config();
  }

  @Override
  public int maxBatchSize() {
    return forwardPass.maxSessionBatchSize();
  }

  @Override
  public float[] forward(int token, int position) {
    return forwardPass.forward(token, position);
  }

  @Override
  public float[] forwardTransient(int token, int position) {
    return forwardPass.forwardTransient(token, position);
  }

  float[] prefillEmbeddings(float[] embeddings, int startPosition) {
    return forwardPass.prefillEmbeddings(embeddings, startPosition);
  }

  float[] prefillEmbeddings(Session session, float[] embeddings, int startPosition) {
    return forwardPass.prefillEmbeddings(requireSession(session), embeddings, startPosition);
  }

  @Override
  public float[] prefill(int[] tokens, int startPosition) {
    return forwardPass.prefill(tokens, startPosition);
  }

  @Override
  public float[] prefillHiddenState(int[] tokens, int startPosition) {
    return forwardPass.prefillHiddenState(tokens, startPosition);
  }

  @Override
  public float[] hiddenState(int token, int position) {
    return forwardPass.hiddenState(token, position);
  }

  @Override
  public boolean supportsHiddenState() {
    return true;
  }

  @Override
  public Session openSession() {
    return new LlamaSession(forwardPass.openSession());
  }

  @Override
  public boolean supportsSharedPrefixes() {
    return true;
  }

  @Override
  public boolean supportsActivatedBranch() {
    return forwardPass.supportsActivatedBranch();
  }

  @Override
  public Optional<ActivatedAdapterMetadata> activatedAdapter() {
    return forwardPass.activatedAdapterMetadata();
  }

  @Override
  public void activateAdapter(Session session) {
    forwardPass.activateAdapter(requireSession(session));
  }

  @Override
  public SharedPrefix freezePrefix(Session source) {
    return new LlamaPrefix(forwardPass.freezePrefix(requireSession(source)));
  }

  @Override
  public String portablePrefixConfiguration() {
    return forwardPass.portablePrefixConfiguration();
  }

  @Override
  public int numLayers() {
    return forwardPass.config().numLayers();
  }

  @Override
  public int contextCapacity() {
    return forwardPass.config().contextLength();
  }

  @Override
  public int keyDim() {
    return forwardPass.config().keyDim();
  }

  @Override
  public int valueDim() {
    return forwardPass.config().valueDim();
  }

  @Override
  public com.integrallis.models.api.PortablePrefixCapabilities.Truncation
      portablePrefixTruncation() {
    return com.integrallis.models.api.PortablePrefixCapabilities.Truncation.ANY_PREFIX;
  }

  @Override
  public long portablePrefixBytes(int tokenCount) {
    return forwardPass.portablePrefixBytes(tokenCount);
  }

  @Override
  public SharedPrefix truncatePrefix(SharedPrefix prefix, int tokenCount) {
    return new LlamaPrefix(requirePrefix(prefix).truncate(tokenCount));
  }

  @Override
  public void writePrefix(SharedPrefix prefix, int tokenCount, java.io.DataOutput output)
      throws java.io.IOException {
    requirePrefix(prefix).writeTo(output, tokenCount);
  }

  @Override
  public void writePrefixBlock(
      SharedPrefix prefix, int startToken, int endToken, java.io.DataOutput output)
      throws java.io.IOException {
    requirePrefix(prefix).writeBlockTo(output, startToken, endToken);
  }

  @Override
  public SharedPrefix readPrefix(java.io.DataInput input, int tokenCount, long maxBytes)
      throws java.io.IOException {
    return new LlamaPrefix(forwardPass.readPrefix(input, tokenCount, maxBytes));
  }

  @Override
  public Session fork(SharedPrefix prefix, boolean activated) {
    LlamaForwardPass.SessionPrefix llamaPrefix = requirePrefix(prefix);
    return new LlamaSession(activated ? llamaPrefix.forkActivated() : llamaPrefix.fork());
  }

  @Override
  public boolean sharesPrefixStorage(Session first, Session second) {
    return forwardPass.sharesPrefixStorage(requireSession(first), requireSession(second));
  }

  @Override
  public float[] forward(Session session, int token, int position) {
    return forwardPass.forward(requireSession(session), token, position);
  }

  @Override
  public float[] forwardTransient(Session session, int token, int position) {
    return forwardPass.forwardTransient(requireSession(session), token, position);
  }

  @Override
  public float[] prefill(Session session, int[] tokens, int startPosition) {
    return forwardPass.prefill(requireSession(session), tokens, startPosition);
  }

  @Override
  public float[] hiddenState(Session session, int token, int position) {
    return forwardPass.hiddenState(requireSession(session), token, position);
  }

  @Override
  public float[] hiddenStateTransient(Session session, int token, int position) {
    return forwardPass.hiddenStateTransient(requireSession(session), token, position);
  }

  @Override
  public float[] prefillHiddenState(Session session, int[] tokens, int startPosition) {
    return forwardPass.prefillHiddenState(requireSession(session), tokens, startPosition);
  }

  @Override
  public boolean supportsRaggedPrefillBatch() {
    return true;
  }

  @Override
  public LogitBatch prefillBatch(Session[] sessions, int[][] tokenBatches) {
    try {
      return forwardPass.prefillBatch(unwrapSessions(sessions), tokenBatches);
    } finally {
      // Scratch borrows session state only for this call, including validation failures.
      Arrays.fill(sessionBatch, null);
    }
  }

  @Override
  public float[][] prefillBatchHiddenStates(Session[] sessions, int[][] tokenBatches) {
    try {
      return forwardPass.prefillBatchHiddenStates(unwrapSessions(sessions), tokenBatches);
    } finally {
      // Scratch borrows session state only for this call, including validation failures.
      Arrays.fill(sessionBatch, null);
    }
  }

  @Override
  public boolean supportsBatchedHiddenStates() {
    return true;
  }

  @Override
  public LogitBatch prefillBatchTransient(Session[] sessions, int[][] tokenBatches) {
    try {
      return forwardPass.prefillBatchTransient(unwrapSessions(sessions), tokenBatches);
    } finally {
      // Scratch borrows session state only for this call, including validation failures.
      Arrays.fill(sessionBatch, null);
    }
  }

  @Override
  public LogitBatch forwardBatch(Session[] sessions, int[] tokens) {
    try {
      return forwardPass.forwardBatch(unwrapSessions(sessions), tokens);
    } finally {
      // Scratch borrows session state only for this call, including validation failures.
      Arrays.fill(sessionBatch, null);
    }
  }

  @Override
  public LogitBatch forwardBatchTransient(Session[] sessions, int[] tokens) {
    try {
      return forwardPass.forwardBatchTransient(unwrapSessions(sessions), tokens);
    } finally {
      // Scratch borrows session state only for this call, including validation failures.
      Arrays.fill(sessionBatch, null);
    }
  }

  @Override
  public void rewind(Session session, int checkpoint) {
    forwardPass.rewind(requireSession(session), checkpoint);
  }

  @Override
  public void reset(Session session) {
    forwardPass.reset(requireSession(session));
  }

  @Override
  public int checkpoint() {
    return forwardPass.checkpoint();
  }

  @Override
  public LogitBatch verify(int[] tokens, int startPosition) {
    return forwardPass.verify(tokens, startPosition);
  }

  @Override
  public LogitBatch verifyTransient(int[] tokens, int startPosition) {
    return forwardPass.verifyTransient(tokens, startPosition);
  }

  @Override
  public void rewind(int checkpoint) {
    forwardPass.rewind(checkpoint);
  }

  @Override
  public void reset() {
    forwardPass.reset();
  }

  @Override
  public void close() {}

  private LlamaForwardPass.Session[] unwrapSessions(Session[] sessions) {
    Objects.requireNonNull(sessions, "sessions");
    if (sessionBatch.length != sessions.length) {
      sessionBatch = new LlamaForwardPass.Session[sessions.length];
    }
    for (int index = 0; index < sessions.length; index++) {
      sessionBatch[index] = requireSession(sessions[index]);
    }
    return sessionBatch;
  }

  private LlamaForwardPass.Session requireSession(Session session) {
    Objects.requireNonNull(session, "session");
    if (!(session instanceof LlamaDecoder.LlamaSession llamaSession)) {
      throw new IllegalArgumentException("session belongs to a different decoder");
    }
    return llamaSession.delegate;
  }

  private LlamaForwardPass.SessionPrefix requirePrefix(SharedPrefix prefix) {
    Objects.requireNonNull(prefix, "prefix");
    if (!(prefix instanceof LlamaDecoder.LlamaPrefix llamaPrefix)) {
      throw new IllegalArgumentException("prefix belongs to a different decoder");
    }
    return llamaPrefix.delegate;
  }
}
