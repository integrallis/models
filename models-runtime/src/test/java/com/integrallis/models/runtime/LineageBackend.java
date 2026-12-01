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

import com.integrallis.models.api.InferenceSession;
import com.integrallis.models.api.LogitBatch;
import com.integrallis.models.api.ModelMetadata;
import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.SharedInferencePrefix;
import com.integrallis.models.api.SharedPrefixInferenceBackend;
import com.integrallis.models.api.Tokenizer;
import java.util.ArrayList;
import java.util.List;
import java.util.OptionalLong;

/** Answers from the exact token history held in KV state, and counts evaluated prompt tokens. */
public final class LineageBackend implements SharedPrefixInferenceBackend {
  private static final int VOCABULARY = 128;
  private static final long BYTES_PER_TOKEN = 64;
  int mutations;
  int evaluatedPromptTokens;
  int encodedPrompts;
  boolean measuresState = true;

  /** Returns every backend call that could change session or default state. */
  public int mutations() {
    return mutations;
  }

  /** Returns prompt tokens the backend was asked to evaluate across all prefill calls. */
  public int evaluatedPromptTokens() {
    return evaluatedPromptTokens;
  }

  /** Makes every session report its state as unmeasurable, as a backend without the probe does. */
  public LineageBackend withoutStateMeasurement() {
    measuresState = false;
    return this;
  }

  /** Returns how many segmented prompts were tokenized. */
  public int encodedPrompts() {
    return encodedPrompts;
  }

  @Override
  public String name() {
    return "lineage";
  }

  @Override
  public ModelMetadata metadata() {
    return new ModelMetadata("fixture", "lineage", 512, VOCABULARY, 8, 1, 1, 1);
  }

  @Override
  public Tokenizer tokenizer() {
    return new Tokenizer() {
      @Override
      public int[] encode(ModelPrompt prompt) {
        encodedPrompts++;
        return encode(prompt.text());
      }

      @Override
      public int[] encode(String text) {
        return text.chars().map(value -> 1 + Math.floorMod(value, VOCABULARY - 1)).toArray();
      }

      @Override
      public String decode(int[] tokens) {
        StringBuilder text = new StringBuilder();
        for (int token : tokens) {
          text.append(decode(token));
        }
        return text.toString();
      }

      @Override
      public String decode(int token) {
        return token == 0 ? "" : Character.toString('a' + (token - 1) % 26);
      }

      @Override
      public int vocabSize() {
        return VOCABULARY;
      }

      @Override
      public int bosToken() {
        return 1;
      }

      @Override
      public int eosToken() {
        return 0;
      }
    };
  }

  private State defaultState;

  @Override
  public float[] forward(int token, int position) {
    if (defaultState == null) {
      defaultState = new State(new ArrayList<>(), 0);
    }
    return forward(defaultState, token, position);
  }

  @Override
  public void reset() {
    defaultState = null;
  }

  @Override
  public int maxBatchSize() {
    return 4;
  }

  @Override
  public InferenceSession openSession() {
    mutations++;
    return new State(new ArrayList<>(), 0);
  }

  @Override
  public float[] prefill(InferenceSession session, int[] tokens, int startPosition) {
    State state = state(session);
    mutations++;
    evaluatedPromptTokens += tokens.length;
    state.truncate(startPosition);
    for (int token : tokens) {
      state.history.add(token);
    }
    return state.logits();
  }

  @Override
  public float[] forward(InferenceSession session, int token, int position) {
    State state = state(session);
    mutations++;
    state.truncate(position);
    state.history.add(token);
    return state.logits();
  }

  @Override
  public LogitBatch forwardBatch(InferenceSession[] sessions, int[] tokens) {
    float[] values = new float[sessions.length * VOCABULARY];
    for (int row = 0; row < sessions.length; row++) {
      State state = state(sessions[row]);
      float[] logits = forward(state, tokens[row], state.history.size());
      System.arraycopy(logits, 0, values, row * VOCABULARY, VOCABULARY);
    }
    return new LogitBatch(sessions.length, VOCABULARY, values);
  }

  @Override
  public void rewind(InferenceSession session, int checkpoint) {
    mutations++;
    state(session).truncate(checkpoint);
  }

  @Override
  public void reset(InferenceSession session) {
    mutations++;
    State state = state(session);
    state.truncate(state.prefixLength);
  }

  @Override
  public boolean supportsActivatedBranch() {
    return false;
  }

  @Override
  public SharedInferencePrefix freezePrefix(InferenceSession source) {
    mutations++;
    State state = state(source);
    state.closed = true;
    return new Prefix(List.copyOf(state.history));
  }

  @Override
  public InferenceSession fork(SharedInferencePrefix prefix, Branch branch) {
    mutations++;
    Prefix shared = (Prefix) prefix;
    return new State(new ArrayList<>(shared.history()), shared.history().size(), shared);
  }

  @Override
  public boolean sharesPrefixStorage(InferenceSession first, InferenceSession second) {
    return state(first).prefix != null && state(first).prefix == state(second).prefix;
  }

  @Override
  public void close() {}

  private State state(InferenceSession session) {
    State state = (State) session;
    if (state.closed) {
      throw new IllegalStateException("session is closed");
    }
    return state;
  }

  private record Prefix(List<Integer> history) implements SharedInferencePrefix {
    @Override
    public int checkpoint() {
      return history.size();
    }

    @Override
    public long sharedBytes() {
      return history.size() * BYTES_PER_TOKEN;
    }
  }

  private final class State implements InferenceSession {
    private final List<Integer> history;
    private final int prefixLength;
    private final Prefix prefix;
    private boolean closed;

    private State(List<Integer> history, int prefixLength) {
      this(history, prefixLength, null);
    }

    private State(List<Integer> history, int prefixLength, Prefix prefix) {
      this.history = history;
      this.prefixLength = prefixLength;
      this.prefix = prefix;
    }

    private void truncate(int length) {
      if (length < prefixLength || length > history.size()) {
        throw new IllegalStateException("invalid checkpoint " + length);
      }
      history.subList(length, history.size()).clear();
    }

    private float[] logits() {
      int hash = 17;
      for (int index = 0; index < history.size(); index++) {
        hash = 31 * hash + history.get(index) * (index + 1);
      }
      float[] logits = new float[VOCABULARY];
      logits[1 + Math.floorMod(hash, 26)] = 100;
      return logits;
    }

    @Override
    public int checkpoint() {
      return history.size();
    }

    @Override
    public boolean isClosed() {
      return closed;
    }

    @Override
    public void close() {
      closed = true;
    }

    @Override
    public OptionalLong allocatedStateBytes() {
      return measuresState
          ? OptionalLong.of(history.size() * BYTES_PER_TOKEN)
          : OptionalLong.empty();
    }
  }
}
