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

import com.integrallis.models.api.ModelPrompt;
import java.time.Duration;
import java.util.Objects;

/**
 * One prompt rendered for, and tokenized by, a specific generation session, together with the
 * read-only reuse observation taken when it was prepared.
 *
 * <p>Preparation is the routing-time half of a generation: a router can prepare a prompt for each
 * eligible session, compare the observations, and then execute the chosen one with {@link
 * TextGenerationSession#generate(PreparedPrompt, com.integrallis.models.api.SamplingOptions)}
 * without tokenizing it again. The token IDs are a pure function of the prompt and the session's
 * tokenizer, so they never go stale; only the reuse prediction can. Execution recomputes the reuse
 * from the state the session actually holds and never trusts the prediction.
 */
public final class PreparedPrompt {
  private final TextGenerationSession owner;
  private final ModelPrompt prompt;
  private final int[] tokens;
  private final PromptReuseObservation observation;

  PreparedPrompt(
      TextGenerationSession owner,
      ModelPrompt prompt,
      int[] tokens,
      PromptReuseObservation observation) {
    this.owner = Objects.requireNonNull(owner, "owner");
    this.prompt = Objects.requireNonNull(prompt, "prompt");
    this.tokens = Objects.requireNonNull(tokens, "tokens");
    this.observation = Objects.requireNonNull(observation, "observation");
  }

  /** Returns the prompt this preparation tokenized. */
  public ModelPrompt prompt() {
    return prompt;
  }

  /** Returns the number of token IDs the session's tokenizer produced. */
  public int tokenCount() {
    return tokens.length;
  }

  /**
   * Returns a copy of the token IDs the session's tokenizer produced, for callers that derive cache
   * identities from the exact tokens execution will evaluate.
   */
  public int[] tokenIds() {
    return tokens.clone();
  }

  /** Returns the reuse observation taken when this prompt was prepared. */
  public PromptReuseObservation observation() {
    return observation;
  }

  /** Returns the time spent tokenizing this prompt. */
  public Duration tokenization() {
    return observation.tokenization();
  }

  /**
   * Returns whether the owning session's retained prompt lineage is unchanged since preparation.
   *
   * <p>False means the reuse prediction is stale: the session generated, prefilled, reset or was
   * closed in between. The tokens remain valid for execution.
   */
  public boolean isCurrent() {
    return !owner.isClosed() && owner.promptLineageEpoch() == observation.lineageEpoch();
  }

  boolean preparedBy(TextGenerationSession session) {
    return owner == session;
  }

  int[] tokens() {
    return tokens;
  }
}
