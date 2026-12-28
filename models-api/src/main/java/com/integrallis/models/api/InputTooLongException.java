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
package com.integrallis.models.api;

/**
 * An input holds more tokens than the model accepts in one sequence.
 *
 * <p>The input is at fault, not the model: a shorter or split input succeeds. It extends {@link
 * IllegalArgumentException} because that is what these refusals threw before they had a type.
 */
public final class InputTooLongException extends IllegalArgumentException {

  private static final long serialVersionUID = 1L;

  private final int inputTokens;
  private final int maxInputTokens;

  public InputTooLongException(int inputTokens, int maxInputTokens) {
    this(
        "sequence of "
            + inputTokens
            + " tokens exceeds the model's context length of "
            + maxInputTokens,
        inputTokens,
        maxInputTokens);
  }

  public InputTooLongException(String message, int inputTokens, int maxInputTokens) {
    super(message);
    this.inputTokens = inputTokens;
    this.maxInputTokens = maxInputTokens;
  }

  /** Tokens in the refused input, including those the tokenizer adds. */
  public int inputTokens() {
    return inputTokens;
  }

  /** The most tokens one input may hold. */
  public int maxInputTokens() {
    return maxInputTokens;
  }
}
