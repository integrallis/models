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
package com.integrallis.models.decisions;

import com.integrallis.models.api.InferenceSession;
import com.integrallis.models.api.SharedInferencePrefix;
import com.integrallis.models.api.SharedPrefixInferenceBackend;
import com.integrallis.models.api.Tokenizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Answers typed questions about one state by showing the model each question's options as a
 * lettered list and reading the distribution over the answer letters.
 *
 * <p>This is the path for questions that are not known in advance: the option text is read from the
 * prompt, so any set of options is handled, which a head fitted over a hidden state is not (see
 * {@link LetterLogitScorer}). Nothing is generated; each question costs one read of its own suffix.
 *
 * <p>With more than one question and a backend that supports it, the state is read once, frozen,
 * and every question forks that prefix. Each question still reads exactly the tokens of its whole
 * prompt: where the tokenizer merges the state's last token with the suffix, the shared prefix
 * stops before that token, so a question's answer does not depend on what else was asked. Otherwise
 * the state is read once per question, and the result says which happened rather than leaving it to
 * be inferred from timing.
 *
 * <p>The prompt is the state followed by {@link #questionSuffix(AnswerSpace)}. That layout is the
 * arrangement {@link LetterLogitScorer#renderCriteria} records as measured best, and it is one
 * definition on purpose: every caller that scores letters builds its prompt here, so the same
 * question cannot be worded two ways through two entry points.
 *
 * <p><b>Fitted questions.</b> A question that has a fitted {@link DecisionArtifact} can be answered
 * by that artifact instead of by the letters: the prompt is the same, the state followed by the
 * same suffix, but the artifact reads the base's final hidden state at the suffix's last token and
 * answers with its own head and its own temperature, so the probabilities are the ones its
 * calibration measured. The artifact must have been fitted on hidden states taken from exactly that
 * prompt, {@code state + questionSuffix(artifact.space())}; a head fed the hidden state of any
 * other wording reads a distribution it was never fitted on. Fitted and letter questions share one
 * read of the state.
 *
 * <p>Not thread-safe. The backend is stateful; a caller that shares it must serialise calls.
 */
public final class LetterDecisionEvaluator {

  private final SharedPrefixInferenceBackend backend;
  private final LetterLogitScorer scorer;

  /**
   * Creates an evaluator over a loaded backend.
   *
   * @param backend the backend whose sessions the questions are asked in
   * @param temperature positive, finite calibration temperature applied across the letters
   */
  public LetterDecisionEvaluator(SharedPrefixInferenceBackend backend, double temperature) {
    this.backend = Objects.requireNonNull(backend, "backend");
    this.scorer = new LetterLogitScorer(temperature);
  }

  /**
   * Answers every question about {@code state}.
   *
   * @param state the text all questions are asked about
   * @param spaces the questions, each with its answer space
   * @return one verdict per space, in order, with the cost and sharing evidence
   * @throws IllegalArgumentException if the state encodes to no tokens or there are no questions
   */
  public LetterDecisionBatch evaluate(String state, List<? extends AnswerSpace> spaces) {
    return evaluate(state, spaces, Map.of());
  }

  /**
   * Answers every question about {@code state}, the ones in {@code fitted} by their artifact and
   * the rest by the letters.
   *
   * @param state the text all questions are asked about
   * @param spaces the questions, each with its answer space
   * @param fitted artifacts by the index of the question they answer; each artifact's space must
   *     equal that question's space, rubric included, because the artifact was fitted on the prompt
   *     that space renders
   * @return one verdict per space, in order, with the cost and sharing evidence
   * @throws IllegalArgumentException if the state encodes to no tokens, there are no questions, an
   *     index is out of range, or an artifact was fitted for a different question
   * @throws IllegalStateException if an artifact is given and the backend exposes no hidden states
   */
  public LetterDecisionBatch evaluate(
      String state, List<? extends AnswerSpace> spaces, Map<Integer, DecisionArtifact> fitted) {
    Objects.requireNonNull(state, "state");
    Objects.requireNonNull(spaces, "spaces");
    Objects.requireNonNull(fitted, "fitted");
    if (spaces.isEmpty()) {
      throw new IllegalArgumentException("at least one question is required");
    }
    DecisionArtifact[] artifacts = artifactsByIndex(spaces, fitted);
    Tokenizer tokenizer = backend.tokenizer();
    int[] stateTokens = tokenizer.encode(state);
    if (stateTokens.length == 0) {
      throw new IllegalArgumentException("the state encoded to no tokens");
    }
    // Every question reads exactly the tokens of its whole prompt, shared or not. A tokenizer can
    // merge the state's last token with the suffix's first (Qwen3 encodes " ?" alone and " ?\n" in
    // a prompt), so the state's own encoding is not always a prefix of the prompt's; reading it
    // and then the suffix would show the model a sequence it never reads alone, and an answer
    // would depend on what else was asked. What is shared is the longest prefix of the state's
    // tokens that every prompt starts with.
    int[][] promptTokens = new int[spaces.size()][];
    int sharedLength = stateTokens.length;
    for (int index = 0; index < spaces.size(); index++) {
      promptTokens[index] = tokenizer.encode(state + questionSuffix(spaces.get(index)));
      sharedLength =
          Math.min(
              sharedLength,
              Math.min(
                  commonPrefix(stateTokens, promptTokens[index]), promptTokens[index].length - 1));
    }
    List<Verdict> verdicts = new ArrayList<>(spaces.size());
    int inputTokens = stateTokens.length;
    int statePrefills = 0;
    boolean sharedPrefixProven = false;

    if (spaces.size() > 1 && backend.supportsSharedPrefixes() && sharedLength > 0) {
      SharedInferencePrefix prefix;
      try (InferenceSession source = backend.openSession()) {
        backend.prefill(source, Arrays.copyOf(stateTokens, sharedLength), 0);
        statePrefills = 1;
        prefix = backend.freezePrefix(source);
      }
      inputTokens = sharedLength;
      boolean allShared = true;
      try (InferenceSession witness = backend.fork(prefix)) {
        for (int index = 0; index < spaces.size(); index++) {
          int[] rest =
              Arrays.copyOfRange(promptTokens[index], sharedLength, promptTokens[index].length);
          inputTokens += rest.length;
          try (InferenceSession branch = backend.fork(prefix)) {
            allShared &= backend.sharesPrefixStorage(witness, branch);
            verdicts.add(
                answer(tokenizer, spaces.get(index), artifacts[index], branch, rest, sharedLength));
          }
        }
      }
      sharedPrefixProven = allShared;
    } else {
      for (int index = 0; index < spaces.size(); index++) {
        inputTokens += Math.max(0, promptTokens[index].length - stateTokens.length);
        try (InferenceSession session = backend.openSession()) {
          verdicts.add(
              answer(
                  tokenizer, spaces.get(index), artifacts[index], session, promptTokens[index], 0));
          statePrefills++;
        }
      }
    }
    return new LetterDecisionBatch(verdicts, inputTokens, statePrefills, sharedPrefixProven);
  }

  /**
   * The text appended to the state to ask one question: the rubric if there is one, then the
   * question, then the lettered options and the answer cue.
   *
   * @param space the question and its answer space
   * @return the suffix, starting with a newline
   */
  public static String questionSuffix(AnswerSpace space) {
    Objects.requireNonNull(space, "space");
    List<String> labels = space.labels();
    String criteriaBlock = LetterLogitScorer.renderCriteria(labels, space.criteria());
    StringBuilder suffix = new StringBuilder();
    if (!criteriaBlock.isEmpty()) {
      suffix.append('\n').append(criteriaBlock);
    }
    return suffix
        .append('\n')
        .append(space.question())
        .append('\n')
        .append(LetterLogitScorer.renderOptions(labels))
        .toString();
  }

  /**
   * The token id of each answer letter, {@code A} first: the last token of the letter preceded by a
   * space, which is how it appears after the answer cue.
   *
   * @param tokenizer the loaded model's tokenizer
   * @param count how many letters
   * @return one token id per letter
   * @throws IllegalStateException if the tokenizer produces no token for a letter
   */
  public static int[] letterTokens(Tokenizer tokenizer, int count) {
    Objects.requireNonNull(tokenizer, "tokenizer");
    int[] letterTokens = new int[count];
    for (int slot = 0; slot < count; slot++) {
      int[] encoded = tokenizer.encode(" " + (char) ('A' + slot));
      if (encoded.length == 0) {
        throw new IllegalStateException("Tokenizer produced no token for option letter " + slot);
      }
      letterTokens[slot] = encoded[encoded.length - 1];
    }
    return letterTokens;
  }

  /**
   * Reads {@code tokens} into {@code session} and answers: through the artifact's head from the
   * final hidden state when there is one, otherwise from the letters' logits.
   */
  private Verdict answer(
      Tokenizer tokenizer,
      AnswerSpace space,
      DecisionArtifact artifact,
      InferenceSession session,
      int[] tokens,
      int startPosition) {
    if (artifact != null) {
      return artifact.decide(backend.prefillHiddenState(session, tokens, startPosition));
    }
    float[] logits = backend.prefill(session, tokens, startPosition);
    return scorer.score(space, logits, letterTokens(tokenizer, space.size()));
  }

  private static int commonPrefix(int[] first, int[] second) {
    int length = Math.min(first.length, second.length);
    int index = 0;
    while (index < length && first[index] == second[index]) {
      index++;
    }
    return index;
  }

  private DecisionArtifact[] artifactsByIndex(
      List<? extends AnswerSpace> spaces, Map<Integer, DecisionArtifact> fitted) {
    DecisionArtifact[] artifacts = new DecisionArtifact[spaces.size()];
    for (Map.Entry<Integer, DecisionArtifact> entry : fitted.entrySet()) {
      int index = Objects.requireNonNull(entry.getKey(), "fitted index");
      DecisionArtifact artifact = Objects.requireNonNull(entry.getValue(), "fitted artifact");
      if (index < 0 || index >= spaces.size()) {
        throw new IllegalArgumentException(
            "fitted artifact for question " + index + ", but there are " + spaces.size());
      }
      if (!artifact.space().equals(spaces.get(index))) {
        throw new IllegalArgumentException(
            "question "
                + index
                + " asks "
                + spaces.get(index)
                + " but its artifact was fitted for "
                + artifact.space()
                + "; a head reads the hidden state of the prompt it was fitted on");
      }
      artifacts[index] = artifact;
    }
    if (!fitted.isEmpty() && !backend.supportsHiddenState()) {
      throw new IllegalStateException(
          "backend "
              + backend.name()
              + " does not expose hidden states, which a fitted artifact"
              + " reads");
    }
    return artifacts;
  }
}
