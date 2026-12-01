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
package com.integrallis.models.backend.purejava.tokenizer;

import com.integrallis.models.api.ModelPrompt;
import com.integrallis.models.api.Tokenizer;
import com.integrallis.models.backend.purejava.gguf.GgufMetadata;
import com.integrallis.models.backend.purejava.gguf.GgufMetadataValue;
import com.integrallis.models.backend.purejava.gguf.GgufValueType;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.PriorityQueue;
import java.util.Set;

/**
 * Tokenizer loaded from GGUF metadata. Supports GPT-2 byte-level BPE, Llama SentencePiece-style
 * score-ordered merges, and the legacy plain-BPE fallback.
 */
public final class GgufTokenizer implements Tokenizer {

  /**
   * BERT sentence-pair tokens and their matching segment ids. Arrays are caller-owned.
   *
   * <p>{@code droppedTokens} is how many tokens longest-first truncation removed to fit the window.
   * Truncation was previously silent, so a caller scoring a long pair could not tell it had been
   * scored on a prefix: on conversational memory about one candidate in eight is, per #362. Zero
   * means the pair fit.
   */
  public record TokenizedPair(int[] tokens, int[] tokenTypes, int droppedTokens) {

    /** A pair that fit its window, so nothing was dropped. */
    public TokenizedPair(int[] tokens, int[] tokenTypes) {
      this(tokens, tokenTypes, 0);
    }

    public TokenizedPair {
      if (droppedTokens < 0) {
        throw new IllegalArgumentException("droppedTokens must be >= 0: " + droppedTokens);
      }
    }
  }

  /**
   * Resizable primitive int array to avoid {@code List<Integer>} autoboxing in hot tokenization
   * paths. Uses the same growth factor as {@code ArrayList} (1.5x) but keeps values unboxed.
   */
  static final class IntArrayBuilder {
    private int[] data;
    private int size;

    IntArrayBuilder(int initialCapacity) {
      this.data = new int[Math.max(initialCapacity, 8)];
    }

    void add(int value) {
      if (size == data.length) {
        data = java.util.Arrays.copyOf(data, data.length + (data.length >>> 1));
      }
      data[size++] = value;
    }

    void removeLast(int count) {
      size = Math.max(0, size - count);
    }

    int size() {
      return size;
    }

    int[] toArray() {
      return java.util.Arrays.copyOf(data, size);
    }
  }

  private static final Set<String> END_OF_GENERATION_TOKEN_TEXTS =
      Set.of(
          "<|eot_id|>",
          "<|im_end|>",
          "<|end|>",
          "<|return|>",
          "<|call|>",
          "<|flush|>",
          "<|calls|>",
          "<end_of_turn>",
          "<|endoftext|>",
          "</s>",
          "<|eom_id|>",
          "<EOT>",
          "_<EOT>",
          "[EOT]",
          "[EOS]",
          "<|end_of_text|>",
          "<end_of_utterance>",
          "<eos>",
          "<turn|>",
          "<|tool_response>",
          "<｜end▁of▁sentence｜>");

  /** Texts llama.cpp sets to USER_DEFINED whatever the file declares (src/llama-vocab.cpp:3320). */
  private static final Set<String> LLAMA_CPP_RAW_USER_DEFINED_TEXTS =
      Set.of("<|channel|>", "<|message|>", "<|start|>", "<|constrain|>");

  /**
   * Token texts llama.cpp forces to CONTROL whatever type the file declares, so that parse_special
   * splits them out of template text: its end-of-turn, end-of-message, fill-in-the-middle and
   * end-of-generation text lists (src/llama-vocab.cpp:3066-3318 at 7dfa2410). Gemma 1.1 types
   * {@code <end_of_turn>} NORMAL and llama.cpp still emits it as one token.
   *
   * <p>Approximation: for the end-of-turn, end-of-message and fill-in-the-middle categories
   * llama.cpp forces only the first match it meets while iterating an unordered map, or none when
   * the id is declared in metadata. A vocabulary carrying two spellings of one category is not
   * reproduced exactly; no published artifact in the parity table does.
   */
  private static final Set<String> LLAMA_CPP_FORCED_CONTROL_TEXTS =
      Set.of(
          "</s>",
          "<EOT>",
          "<MID>",
          "<PAD>",
          "<PRE>",
          "<REPO>",
          "<SUF>",
          "<end_of_turn>",
          "<end_of_utterance>",
          "<eos>",
          "<fim-middle>",
          "<fim-pad>",
          "<fim-prefix>",
          "<fim-repo>",
          "<fim-suffix>",
          "<fim_middle>",
          "<fim_pad>",
          "<fim_prefix>",
          "<fim_suffix>",
          "<reponame>",
          "<turn|>",
          "<|calls|>",
          "<|call|>",
          "<|code_middle|>",
          "<|code_prefix|>",
          "<|code_suffix|>",
          "<|end_of_text|>",
          "<|endoftext|>",
          "<|end|>",
          "<|eom_id|>",
          "<|eot_id|>",
          "<|eot|>",
          "<|file_sep|>",
          "<|fim_middle|>",
          "<|fim_pad|>",
          "<|fim_prefix|>",
          "<|fim_repo|>",
          "<|fim_suffix|>",
          "<|flush|>",
          "<|ifm|im_end|>",
          "<|im_end|>",
          "<|middle|>",
          "<|plamo:file_separator|>",
          "<|plamo:fim_middle|>",
          "<|plamo:fim_prefix|>",
          "<|plamo:fim_suffix|>",
          "<|prefix|>",
          "<|repo_name|>",
          "<|return|>",
          "<|suffix|>",
          "<|tool_response>",
          "<\uFF5Cend\u2581of\u2581sentence\uFF5C>",
          "<\uFF5Cfim\u2581begin\uFF5C>",
          "<\uFF5Cfim\u2581end\uFF5C>",
          "<\uFF5Cfim\u2581hole\uFF5C>",
          "[EOS]",
          "[EOT]",
          "[PAD]",
          "[e~[",
          "_<EOT>",
          "\u2581<MID>",
          "\u2581<PRE>",
          "\u2581<SUF>");

  /**
   * Vocabulary entries whose presence makes llama.cpp demote {@code </s>} to NORMAL (gemma4, plamo,
   * beam; src/llama-vocab.cpp:3394-3424 at 7dfa2410).
   */
  private static final List<String> NORMAL_CLOSING_S_MARKERS =
      List.of("<rfl:parameter name=\"", "<|tool_response>", "<|plamo:eos|>");

  /** Provenance of a terminator matched by its vocabulary text. */
  public static final String SOURCE_VOCABULARY_TEXT = "vocabulary-text";

  /** Provenance of a terminator resolved from the GGUF chat template's assistant end of turn. */
  public static final String SOURCE_CHAT_TEMPLATE = "chat-template-end-of-turn";

  /** Provenance of the fallback end-of-sequence id used when a GGUF declares none. */
  public static final String SOURCE_DEFAULT_EOS = "default-eos";

  /** Provenance of an end-of-sequence id taken from a GGUF separator token id. */
  public static final String SOURCE_SEPARATOR_EOS = "separator-token-id";

  /** Provenance of the end-of-sequence id passed to a tokenizer.json tokenizer. */
  public static final String SOURCE_EOS_TOKEN = "eos-token";

  /** Provenance of an id a checkpoint declares beside a tokenizer.json vocabulary. */
  public static final String SOURCE_DECLARED = "declared";

  private static final int TOKEN_TYPE_UNKNOWN = -1;
  private static final int TOKEN_TYPE_NORMAL = 1;
  private static final int TOKEN_TYPE_CONTROL = 3;
  private static final String CLOSING_STRIKETHROUGH_TAG = "</s>";

  private static final List<String> END_OF_GENERATION_METADATA_KEYS =
      List.of(
          "tokenizer.ggml.eos_token_id",
          "tokenizer.ggml.eot_token_id",
          "tokenizer.ggml.eom_token_id",
          "tokenizer.ggml.fim_pad_token_id",
          "tokenizer.ggml.fim_rep_token_id",
          "tokenizer.ggml.fim_sep_token_id");

  private final String[] vocab;
  private final float[] scores;
  private final Map<String, Integer> tokenToId;

  /**
   * The id of {@code <0xNN>} for every byte value, resolved once.
   *
   * <p>Three byte-fallback sites each built that name with {@code String.format} and then looked it
   * up, so every character the vocabulary could not match parsed a format string, allocated a
   * nine-character {@code String} and hashed it. There are exactly 256 possible answers and they
   * cannot change after construction.
   *
   * <p>A value of {@code -1} means the vocabulary has no byte token for that value, which is
   * distinct from "not looked up yet" and is what the unknown-token fallback tests.
   */
  private final int[] byteFallbackIds = new int[256];

  /**
   * The longest vocabulary entry in UTF-8 bytes.
   *
   * <p>The greedy longest-match loop probed downwards from a hardcoded 64 bytes, allocating a
   * decoded {@code String} per length per position just to miss the map. Nothing longer than the
   * longest token can ever match, so every probe above this bound was guaranteed to fail.
   *
   * <p>Clamped to the old 64 rather than used raw. A vocabulary with an entry longer than 64 bytes
   * would otherwise start matching tokens the previous code could not reach, which would change how
   * text tokenises -- a different output, not a faster one. This is an optimisation, so it only
   * ever skips probes that were certain to miss.
   */
  private final int longestTokenBytes;

  private final Map<String, Integer> mergeRanks;
  private final int bosTokenId;

  /**
   * The id every decode path drops as the beginning-of-sequence marker, or {@code -1} when none is
   * dropped. It equals {@link #bosTokenId} only when that token is not an ordinary vocabulary
   * entry: llama.cpp's detokenizer drops control and unknown tokens, never a normal one, and
   * Qwen3.5's GGUF has a bare double quote at the id older files used for {@code <s>}.
   */
  private final int decodeDroppedBosId;

  private final int eosTokenId;
  private final boolean[] endOfGenerationTokens;
  private final Map<Integer, List<String>> endOfGenerationSources;
  private final String chatTemplateEndOfTurnResolution;
  private final List<SpecialToken> specialTokens;
  // The subset llama.cpp also splits out of ordinary text, longest first; empty for most files.
  private final List<SpecialToken> rawTextSpecialTokens;
  private final boolean useByteLevel;
  private final boolean useSentencePiece;
  private final boolean useGemma4Bpe;
  private final boolean useWordPiece;
  private final UnigramTokenizer unigramTokenizer;
  private final boolean addBosToken;
  private final boolean templateOwnsBos;

  /**
   * Byte-level BPE pre-tokenizer types for which llama.cpp sets add_bos when no flag is declared.
   */
  private static final java.util.Set<String> LLAMA_CPP_BOS_PRE_TOKENIZERS =
      java.util.Set.of(
          "llama3",
          "llama-v3",
          "llama-bpe",
          "falcon3",
          "falcon-h1",
          "midm-2.0",
          "jina-v5-nano",
          "lfm2",
          "tekken",
          "pixtral",
          "tekken-num3",
          "chameleon",
          "nemotron-3.5-embed");

  private final boolean addEosToken;
  private final boolean addSpacePrefix;
  private final BpePreTokenizer bpePreTokenizer;

  /**
   * The {@code tokenizer.ggml.pre} value this model declared, or empty when it declared none.
   *
   * @return the declared pre-tokenizer name
   */
  public String declaredPreTokenizer() {
    return bpePreTokenizer.declaredName();
  }

  /**
   * Whether the declared byte-level pre-tokenizer is one this build implements.
   *
   * <p>False means the model asked for a word-boundary split we do not have and got none, which
   * changes the token stream and shows up as slightly worse output rather than as an error. A
   * qualification run should record this beside its scores: the alternative is attributing the loss
   * to the model.
   *
   * @return true when the model declared no pre-tokenizer or declared one we implement
   */
  public boolean preTokenizerImplemented() {
    // Only byte-level BPE consults the pre-tokenizer at all, so a declared name is irrelevant for
    // every other vocabulary type. Without this guard the answer is a false alarm on a large share
    // of
    // real models: 11 of the 80 GGUFs in this catalogue declare pre = "default" while carrying a
    // SentencePiece vocabulary (tokenizer.ggml.model = llama), where BpePreTokenizer is never
    // called.
    return !useByteLevel || bpePreTokenizer.isImplemented();
  }

  private final int unknownTokenId;
  private final char[] byteToChar;
  private final int[] charToByte;
  private final boolean normalizeNfc;

  private GgufTokenizer(
      String[] vocab,
      float[] scores,
      Map<String, Integer> tokenToId,
      Map<String, Integer> mergeRanks,
      int bosTokenId,
      int decodeDroppedBosId,
      int eosTokenId,
      Terminators terminators,
      List<SpecialToken> specialTokens,
      boolean useByteLevel,
      boolean useSentencePiece,
      boolean useGemma4Bpe,
      boolean useWordPiece,
      UnigramTokenizer unigramTokenizer,
      boolean addBosToken,
      boolean addEosToken,
      boolean addSpacePrefix,
      BpePreTokenizer bpePreTokenizer,
      int unknownTokenId,
      boolean normalizeNfc,
      boolean templateOwnsBos) {
    this.vocab = vocab;
    this.scores = scores;
    this.tokenToId = tokenToId;
    int longest = 1;
    for (String entry : tokenToId.keySet()) {
      int length = entry.getBytes(StandardCharsets.UTF_8).length;
      if (length > longest) {
        longest = length;
      }
    }
    this.longestTokenBytes = Math.min(longest, 64);
    for (int value = 0; value < byteFallbackIds.length; value++) {
      Integer resolved = tokenToId.get(String.format("<0x%02X>", value));
      byteFallbackIds[value] = resolved == null ? -1 : resolved;
    }
    this.mergeRanks = mergeRanks;
    this.bosTokenId = bosTokenId;
    this.decodeDroppedBosId = decodeDroppedBosId;
    this.eosTokenId = eosTokenId;
    this.endOfGenerationTokens = terminators.ids;
    this.endOfGenerationSources =
        java.util.Collections.unmodifiableMap(new java.util.LinkedHashMap<>(terminators.sources()));
    this.chatTemplateEndOfTurnResolution = terminators.chatTemplateResolution;
    this.specialTokens = specialTokens;
    this.rawTextSpecialTokens = specialTokens.stream().filter(SpecialToken::rawText).toList();
    this.useByteLevel = useByteLevel;
    this.useSentencePiece = useSentencePiece;
    this.useGemma4Bpe = useGemma4Bpe;
    this.useWordPiece = useWordPiece;
    this.unigramTokenizer = unigramTokenizer;
    this.addBosToken = addBosToken;
    this.templateOwnsBos = templateOwnsBos;
    this.addEosToken = addEosToken;
    this.addSpacePrefix = addSpacePrefix;
    this.bpePreTokenizer = bpePreTokenizer;
    this.unknownTokenId = unknownTokenId;
    this.normalizeNfc = normalizeNfc;
    this.byteToChar = buildBytesToUnicode();
    this.charToByte = buildUnicodeToBytes(byteToChar);
  }

  /**
   * Builds the GPT-2 bytes_to_unicode mapping. Printable bytes (33-126, 161-172, 174-255) map to
   * themselves as Unicode chars; remaining bytes (0-32, 127-160, 173) map to chars starting at
   * U+0100.
   */
  private static char[] buildBytesToUnicode() {
    char[] mapping = new char[256];
    int n = 0;
    for (int b = 0; b < 256; b++) {
      if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
        mapping[b] = (char) b;
      } else {
        mapping[b] = (char) (256 + n);
        n++;
      }
    }
    return mapping;
  }

  /** Builds inverse mapping: Unicode char → byte value. */
  private static int[] buildUnicodeToBytes(char[] byteToChar) {
    // Find max char value to size the array
    int maxChar = 0;
    for (char c : byteToChar) {
      if (c > maxChar) maxChar = c;
    }
    int[] inverse = new int[maxChar + 1];
    java.util.Arrays.fill(inverse, -1);
    for (int b = 0; b < 256; b++) {
      inverse[byteToChar[b]] = b;
    }
    return inverse;
  }

  /** Creates a tokenizer from GGUF metadata. */
  public static GgufTokenizer fromMetadata(GgufMetadata metadata) {
    Objects.requireNonNull(metadata, "metadata");

    List<String> tokenList =
        metadata
            .getStringArray("tokenizer.ggml.tokens")
            .orElseThrow(() -> new IllegalArgumentException("Missing tokenizer.ggml.tokens"));

    String[] vocab = tokenList.toArray(new String[0]);

    float[] scores = new float[vocab.length];
    metadata
        .getFloat32Array("tokenizer.ggml.scores")
        .ifPresent(
            s -> {
              for (int i = 0; i < Math.min(s.size(), scores.length); i++) {
                scores[i] = s.get(i);
              }
            });

    Map<String, Integer> tokenToId = new HashMap<>(vocab.length * 2);
    for (int i = 0; i < vocab.length; i++) {
      tokenToId.put(vocab[i], i);
    }

    Map<String, Integer> mergeRanks = new HashMap<>();
    metadata
        .getStringArray("tokenizer.ggml.merges")
        .ifPresent(
            merges -> {
              for (int i = 0; i < merges.size(); i++) {
                mergeRanks.put(merges.get(i), i);
              }
            });

    // A file that declares neither id has no BOS unless token 1 is a control token, as <s> is in
    // SentencePiece vocabularies. Qwen3.5's GGUF declares neither and has an ordinary double quote
    // at id 1; assuming 1 there made every decode path drop that quote (#493).
    // Decoded once per load and shared by every reader below. Each getInt32Array call materializes
    // a boxed list of the whole vocabulary; the 0.5.24 BOS rule added a fourth such copy, which the
    // reranker canary read as a 2.7% cold-load regression against 0.5.23.
    int[] declaredTokenTypes = tokenTypes(metadata);
    int bosTokenId =
        metadata
            .getUint32("tokenizer.ggml.bos_token_id")
            .orElseGet(
                () ->
                    metadata
                        .getUint32("tokenizer.ggml.cls_token_id")
                        .orElseGet(
                            () ->
                                vocab.length > 1
                                        && !isOrdinaryTokenType(tokenType(declaredTokenTypes, 1))
                                    ? 1
                                    : -1));
    int decodeDroppedBosId =
        bosTokenId >= 0
                && bosTokenId < vocab.length
                && !isOrdinaryTokenType(tokenType(declaredTokenTypes, bosTokenId))
            ? bosTokenId
            : -1;
    int eosTokenId =
        metadata
            .getUint32("tokenizer.ggml.eos_token_id")
            .orElse(
                metadata
                    .getUint32("tokenizer.ggml.seperator_token_id")
                    .orElse(metadata.getUint32("tokenizer.ggml.separator_token_id").orElse(2)));
    boolean eosDeclared =
        metadata.getUint32("tokenizer.ggml.eos_token_id").isPresent()
            || metadata.getUint32("tokenizer.ggml.seperator_token_id").isPresent()
            || metadata.getUint32("tokenizer.ggml.separator_token_id").isPresent();
    Terminators endOfGenerationTokens =
        buildEndOfGenerationTokens(
            metadata, vocab, tokenToId, eosTokenId, eosDeclared, declaredTokenTypes);
    List<SpecialToken> specialTokens =
        buildSpecialTokens(metadata, vocab, tokenToId, declaredTokenTypes);

    // Detect GPT-2 style byte-level BPE: check if the model uses "gpt2" or "bpe" tokenizer type,
    // or if the vocabulary contains the characteristic Ġ (U+0120) characters that indicate
    // the bytes_to_unicode mapping is in use
    String tokenizerModel = metadata.getString("tokenizer.ggml.model").orElse("");
    boolean useSentencePiece = "llama".equals(tokenizerModel);
    boolean useGemma4Bpe = "gemma4".equals(tokenizerModel);
    boolean useWordPiece = "bert".equals(tokenizerModel);
    boolean useUnigram = "t5".equals(tokenizerModel);
    boolean useByteLevel =
        !useSentencePiece
            && !useGemma4Bpe
            && !useWordPiece
            && !useUnigram
            && detectByteLevel(tokenizerModel, vocab, tokenToId);
    // Raw text takes llama.cpp's BOS rule (src/llama-vocab.cpp, llama_vocab::impl::load): a
    // declared
    // tokenizer.ggml.add_bos_token wins; otherwise SentencePiece and WordPiece add one, and
    // byte-level BPE adds one only for the pre-tokenizer types listed below (and Gemma 4, which
    // llama.cpp forces on). The architecture parity run of 2026-11-30 found the earlier rule, which
    // also added a BOS whenever the chat template mentions bos_token, encoding every raw Hunyuan
    // prompt with a BOS llama.cpp does not add.
    //
    // The template rule still holds for what it was measured on, a prompt rendered from the
    // model's envelope: lfm2moe's template opens with {{- bos_token -}}, and without that BOS a
    // qualification ran one input token short on all nine cases (2026-11-01). Models' chat
    // templates do not emit BOS themselves, so templateOwnsBos adds it to template-rendered
    // prompts (those with control segments), and never a second one when the rendered text
    // already opens with it.
    String preTokenizer = metadata.getString("tokenizer.ggml.pre").orElse("");
    boolean preTokenizerAddsBos =
        LLAMA_CPP_BOS_PRE_TOKENIZERS.contains(preTokenizer) || useGemma4Bpe;
    String declaredChatTemplate = metadata.getString("tokenizer.chat_template").orElse(null);
    boolean templateEmitsBos =
        declaredChatTemplate != null && declaredChatTemplate.contains("bos_token");
    var declaredAddBos = metadata.getBool("tokenizer.ggml.add_bos_token");
    boolean addBosToken =
        declaredAddBos.orElse(useSentencePiece || useWordPiece || preTokenizerAddsBos);
    boolean templateOwnsBos = declaredAddBos.isEmpty() && !addBosToken && templateEmitsBos;
    boolean addEosToken =
        metadata.getBool("tokenizer.ggml.add_eos_token").orElse(useWordPiece || useUnigram);
    boolean addSpacePrefix =
        metadata.getBool("tokenizer.ggml.add_space_prefix").orElse(useSentencePiece);
    int unknownTokenId = metadata.getUint32("tokenizer.ggml.unknown_token_id").orElse(0);
    UnigramTokenizer unigramTokenizer =
        useUnigram
            ? new UnigramTokenizer(
                vocab,
                scores,
                metadata.getInt32Array("tokenizer.ggml.token_type").orElse(List.of()),
                metadata.getByteArray("tokenizer.ggml.precompiled_charsmap").orElse(new byte[0]),
                addSpacePrefix,
                metadata.getBool("tokenizer.ggml.remove_extra_whitespaces").orElse(false),
                unknownTokenId)
            : null;
    BpePreTokenizer bpePreTokenizer = BpePreTokenizer.forName(preTokenizer);

    return new GgufTokenizer(
        vocab,
        scores,
        tokenToId,
        mergeRanks,
        bosTokenId,
        decodeDroppedBosId,
        eosTokenId,
        endOfGenerationTokens,
        specialTokens,
        useByteLevel,
        useSentencePiece,
        useGemma4Bpe,
        useWordPiece,
        unigramTokenizer,
        addBosToken,
        addEosToken,
        addSpacePrefix,
        bpePreTokenizer,
        unknownTokenId,
        false,
        templateOwnsBos);
  }

  static GgufTokenizer fromByteLevelBpe(
      String[] vocab,
      List<String> merges,
      Set<Integer> controlTokenIds,
      int bosTokenId,
      int eosTokenId,
      boolean addBosToken,
      boolean addEosToken,
      int unknownTokenId,
      boolean normalizeNfc) {
    return fromByteLevelBpe(
        vocab,
        merges,
        controlTokenIds,
        bosTokenId,
        eosTokenId,
        addBosToken,
        addEosToken,
        unknownTokenId,
        normalizeNfc,
        "qwen2");
  }

  static GgufTokenizer fromByteLevelBpe(
      String[] vocab,
      List<String> merges,
      Set<Integer> controlTokenIds,
      int bosTokenId,
      int eosTokenId,
      boolean addBosToken,
      boolean addEosToken,
      int unknownTokenId,
      boolean normalizeNfc,
      String preTokenizerName) {
    return fromByteLevelBpe(
        vocab,
        merges,
        controlTokenIds,
        bosTokenId,
        eosTokenId,
        addBosToken,
        addEosToken,
        unknownTokenId,
        normalizeNfc,
        preTokenizerName,
        Set.of());
  }

  /**
   * Builds a byte-level BPE tokenizer that also ends generation on explicitly declared IDs.
   *
   * <p>Declared IDs are applied after the vocabulary heuristics, including the Harmony and Solar
   * message-boundary exclusions, because a checkpoint's own declaration is authoritative.
   */
  static GgufTokenizer fromByteLevelBpe(
      String[] vocab,
      List<String> merges,
      Set<Integer> controlTokenIds,
      int bosTokenId,
      int eosTokenId,
      boolean addBosToken,
      boolean addEosToken,
      int unknownTokenId,
      boolean normalizeNfc,
      String preTokenizerName,
      Set<Integer> declaredEndOfGenerationTokenIds) {
    Objects.requireNonNull(vocab, "vocab");
    Objects.requireNonNull(declaredEndOfGenerationTokenIds, "declaredEndOfGenerationTokenIds");
    Objects.requireNonNull(merges, "merges");
    Objects.requireNonNull(controlTokenIds, "controlTokenIds");
    String[] copiedVocab = vocab.clone();
    Map<String, Integer> tokenToId = new HashMap<>(copiedVocab.length * 2);
    for (int token = 0; token < copiedVocab.length; token++) {
      String text = Objects.requireNonNull(copiedVocab[token], "vocabulary token " + token);
      if (text.isEmpty()) {
        continue;
      }
      Integer previous = tokenToId.put(text, token);
      if (previous != null) {
        throw new IllegalArgumentException(
            "duplicate vocabulary token " + text + " at ids " + previous + " and " + token);
      }
    }
    Map<String, Integer> mergeRanks = new HashMap<>(merges.size() * 2);
    for (int rank = 0; rank < merges.size(); rank++) {
      mergeRanks.put(merges.get(rank), rank);
    }
    Terminators endOfGenerationTokens = new Terminators(copiedVocab.length);
    endOfGenerationTokens.mark(eosTokenId, SOURCE_EOS_TOKEN);
    // A tokenizer.json vocabulary has no token types; its added tokens are the control set. When
    // there are added tokens, an entry outside them is ordinary BPE text (Qwen2's "</s>").
    for (int token = 0; token < copiedVocab.length; token++) {
      int tokenType =
          controlTokenIds.isEmpty()
              ? TOKEN_TYPE_UNKNOWN
              : controlTokenIds.contains(token) ? TOKEN_TYPE_CONTROL : TOKEN_TYPE_NORMAL;
      if (isVocabularyTerminator(copiedVocab[token], tokenType)) {
        endOfGenerationTokens.mark(token, SOURCE_VOCABULARY_TEXT);
      }
    }
    clearMessageBoundaryEndTokens(endOfGenerationTokens, tokenToId);
    for (int token : declaredEndOfGenerationTokenIds) {
      if (token < 0 || token >= copiedVocab.length) {
        throw new IllegalArgumentException(
            "declared end-of-generation token id is outside vocabulary of size "
                + copiedVocab.length
                + ": "
                + token);
      }
      endOfGenerationTokens.mark(token, SOURCE_DECLARED);
    }
    List<SpecialToken> controlTokens =
        controlTokenIds.stream()
            .map(
                token -> {
                  if (token < 0 || token >= copiedVocab.length) {
                    throw new IllegalArgumentException(
                        "control token id is outside vocabulary: " + token);
                  }
                  if (copiedVocab[token].isEmpty()) {
                    throw new IllegalArgumentException(
                        "control token has no vocabulary text: " + token);
                  }
                  return new SpecialToken(copiedVocab[token], token);
                })
            .sorted(
                Comparator.comparingInt((SpecialToken token) -> token.text().length()).reversed())
            .toList();
    return new GgufTokenizer(
        copiedVocab,
        new float[copiedVocab.length],
        tokenToId,
        mergeRanks,
        bosTokenId,
        bosTokenId,
        eosTokenId,
        endOfGenerationTokens,
        controlTokens,
        true,
        false,
        false,
        false,
        null,
        addBosToken,
        addEosToken,
        false,
        BpePreTokenizer.forName(Objects.requireNonNull(preTokenizerName, "preTokenizerName")),
        unknownTokenId,
        normalizeNfc,
        false);
  }

  private static Terminators buildEndOfGenerationTokens(
      GgufMetadata metadata,
      String[] vocab,
      Map<String, Integer> tokenToId,
      int eosTokenId,
      boolean eosDeclared,
      int[] tokenTypes) {
    Terminators result = new Terminators(vocab.length);
    if (!eosDeclared) {
      result.mark(eosTokenId, SOURCE_DEFAULT_EOS);
    }
    for (String key : END_OF_GENERATION_METADATA_KEYS) {
      metadata.getUint32(key).ifPresent(token -> result.mark(token, key));
    }
    if (eosDeclared && metadata.getUint32("tokenizer.ggml.eos_token_id").isEmpty()) {
      result.mark(eosTokenId, SOURCE_SEPARATOR_EOS);
    }
    for (int token = 0; token < vocab.length; token++) {
      if (isVocabularyTerminator(vocab[token], tokenType(tokenTypes, token))) {
        result.mark(token, SOURCE_VOCABULARY_TEXT);
      }
    }
    // Flint ends generation on a transition back to another speaker. These are not
    // universal terminators: the same spellings may be ordinary tokens in other families.
    if (metadata.getString("general.architecture").orElse("").equals("flint")) {
      for (String marker : List.of("<|user|>", "<|observation|>", "<|developer|>")) {
        result.mark(tokenToId.getOrDefault(marker, -1), SOURCE_VOCABULARY_TEXT);
      }
    }
    ChatTemplateEndOfTurn.Resolution endOfTurn =
        ChatTemplateEndOfTurn.resolve(
            metadata.getString("tokenizer.chat_template").orElse(null),
            vocab,
            tokenTypes,
            eosTokenId);
    result.chatTemplateResolution = endOfTurn.description();
    if (endOfTurn.isResolved()) {
      result.mark(endOfTurn.tokenId(), SOURCE_CHAT_TEMPLATE);
    }

    // Exclusions run last so no marking rule, the chat template included, can undo them.
    clearMessageBoundaryEndTokens(result, tokenToId);
    if (tokenToId.containsKey("<|tool_response>")) {
      result.clear(tokenToId.get("</s>"));
    }
    return result;
  }

  private static void clearMessageBoundaryEndTokens(
      Terminators endOfGenerationTokens, Map<String, Integer> tokenToId) {
    boolean harmonyOrSolar =
        (tokenToId.containsKey("<|return|>") && tokenToId.containsKey("<|call|>"))
            || (tokenToId.containsKey("<|calls|>") && tokenToId.containsKey("<|flush|>"));
    if (harmonyOrSolar) {
      endOfGenerationTokens.clear(tokenToId.get("<|end|>"));
    }
  }

  /**
   * Whether a vocabulary entry is a terminator by its text alone, given its GGUF token type ({@link
   * #TOKEN_TYPE_UNKNOWN} when the file declares none).
   *
   * <p>The text list mirrors llama.cpp's. Two guards keep it from promoting ordinary text: an entry
   * the file types NORMAL is never a terminator (Qwen2 vocabularies carry {@code </s>} as an
   * ordinary BPE merge, id 128247), and {@code </s>}, which is also the HTML strikethrough close
   * tag, must be typed CONTROL (Gemma 3 types it USER_DEFINED among {@code <b>}, {@code </code>}
   * and other tags). Ids declared in metadata are not subject to either guard.
   */
  private static boolean isVocabularyTerminator(String text, int tokenType) {
    if (!END_OF_GENERATION_TOKEN_TEXTS.contains(text) || tokenType == TOKEN_TYPE_NORMAL) {
      return false;
    }
    return !CLOSING_STRIKETHROUGH_TAG.equals(text)
        || tokenType == TOKEN_TYPE_UNKNOWN
        || tokenType == TOKEN_TYPE_CONTROL;
  }

  /**
   * Whether a declared GGUF token type is one llama.cpp's detokenizer renders as text: normal (1),
   * user-defined (4), unused (5) or byte (6). An undeclared type is not ordinary, which keeps a
   * file without a type array on the behaviour it always had.
   */
  private static boolean isOrdinaryTokenType(int tokenType) {
    return tokenType == TOKEN_TYPE_NORMAL || tokenType == 4 || tokenType == 5 || tokenType == 6;
  }

  private static int tokenType(int[] tokenTypes, int token) {
    return token >= 0 && token < tokenTypes.length ? tokenTypes[token] : TOKEN_TYPE_UNKNOWN;
  }

  /**
   * {@code tokenizer.ggml.token_type} as a primitive array, without a boxed copy; empty if absent.
   */
  private static int[] tokenTypes(GgufMetadata metadata) {
    return metadata
        .get("tokenizer.ggml.token_type")
        .filter(value -> value instanceof GgufMetadataValue.ArrayValue)
        .map(value -> (GgufMetadataValue.ArrayValue) value)
        .filter(array -> array.elementType() == GgufValueType.INT32)
        .map(
            array -> {
              var elements = array.elements();
              int[] types = new int[elements.size()];
              for (int i = 0; i < types.length; i++) {
                types[i] = ((GgufMetadataValue.Int32Value) elements.get(i)).value();
              }
              return types;
            })
        .orElse(new int[0]);
  }

  private static List<SpecialToken> buildSpecialTokens(
      GgufMetadata metadata, String[] vocab, Map<String, Integer> tokenToId, int[] declaredTypes) {
    // llama.cpp ORs CONTROL into these by text, whatever the declared type, and its parse_special
    // split runs on CONTROL | USER_DEFINED | UNKNOWN (src/llama-vocab.cpp:3430).
    boolean flint =
        metadata.getString("tokenizer.ggml.pre").orElse("").equals("flint")
            || metadata.getString("general.architecture").orElse("").equals("flint");
    // Presence only, so a map lookup per marker answers it; a vocabulary scan here cost cold load.
    boolean normalClosingS = false;
    for (String marker : NORMAL_CLOSING_S_MARKERS) {
      if (tokenToId.containsKey(marker)) {
        normalClosingS = true;
        break;
      }
    }
    // One pass over the vocabulary, applying the rules in the order llama.cpp does: terminator
    // text, declared control/user/unknown types, forced control texts, then the closing-tag
    // exception. Separate passes measured +4.6% on the reranker canary's cold load (#527).
    boolean[] special = new boolean[vocab.length];
    for (int token = 0; token < vocab.length; token++) {
      String text = vocab[token];
      int type = tokenType(declaredTypes, token);
      boolean marked =
          isVocabularyTerminator(text, type)
              || (token < declaredTypes.length && (type == 2 || type == 3 || type == 4))
              || LLAMA_CPP_FORCED_CONTROL_TEXTS.contains(text)
              || (flint && (text.equals("<|user|>") || text.equals("<|observation|>")));
      if (normalClosingS && CLOSING_STRIKETHROUGH_TAG.equals(text)) {
        marked = false;
      }
      special[token] = marked;
    }

    boolean phi3 = isPhi3ModelName(metadata.getString("general.name").orElse(""));
    boolean harmonyOrSolar =
        (tokenToId.containsKey("<|return|>") && tokenToId.containsKey("<|call|>"))
            || (tokenToId.containsKey("<|calls|>") && tokenToId.containsKey("<|flush|>"));
    List<SpecialToken> result = new ArrayList<>();
    for (int token = 0; token < special.length; token++) {
      if (special[token] && !vocab[token].isEmpty()) {
        String text = vocab[token];
        result.add(
            new SpecialToken(
                text,
                token,
                phi3 && phi3StripsAfter(text),
                matchesInRawText(
                    text,
                    tokenType(declaredTypes, token),
                    token,
                    declaredTypes,
                    flint,
                    harmonyOrSolar)));
      }
    }
    result.sort(Comparator.comparingInt((SpecialToken token) -> token.text().length()).reversed());
    return List.copyOf(result);
  }

  /**
   * Whether llama.cpp ends with this token's attribute as USER_DEFINED alone, so that it is split
   * out of ordinary text too. The declared type starts it; every rule that ORs in CONTROL takes it
   * away (end-of-generation and forced control texts, Flint's turn markers); and two rules assign
   * USER_DEFINED outright afterwards: gpt-oss's {@code <|channel|>}, {@code <|message|>}, {@code
   * <|start|>} and {@code <|constrain|>} (src/llama-vocab.cpp:3320-3328 at 7dfa2410), and {@code
   * <|end|>} in a Harmony or Solar vocabulary (src/llama-vocab.cpp:3384-3389).
   */
  private static boolean matchesInRawText(
      String text,
      int type,
      int token,
      int[] declaredTypes,
      boolean flint,
      boolean harmonyOrSolar) {
    if (LLAMA_CPP_RAW_USER_DEFINED_TEXTS.contains(text)
        || (harmonyOrSolar && text.equals("<|end|>"))) {
      return true;
    }
    return token < declaredTypes.length
        && type == 4
        && !END_OF_GENERATION_TOKEN_TEXTS.contains(text)
        && !LLAMA_CPP_FORCED_CONTROL_TEXTS.contains(text)
        && !(flint && (text.equals("<|user|>") || text.equals("<|observation|>")));
  }

  /**
   * Whether llama.cpp gives this file Phi-3's token attributes. It decides by the lowercased {@code
   * general.name} containing "phi-3" or "phi3" (src/llama-vocab.cpp:3510 at 7dfa2410), not by the
   * architecture, so this mirrors that test exactly.
   */
  private static boolean isPhi3ModelName(String name) {
    String lower = name.toLowerCase(Locale.ROOT);
    return lower.contains("phi-3") || lower.contains("phi3");
  }

  /**
   * Phi-3's right-strip rule (src/llama-vocab.cpp:3510-3519 at 7dfa2410): every special token
   * strips the whitespace after it, and so does {@code </s>}, except {@code <unk>}, {@code <s>} and
   * {@code <|endoftext|>}. Without it the chat prompt {@code <|user|>\nWhy} encodes the newline and
   * a dummy-prefix space that llama.cpp, and the model's training, never saw.
   */
  private static boolean phi3StripsAfter(String text) {
    return !text.equals("<unk>") && !text.equals("<s>") && !text.equals("<|endoftext|>");
  }

  /** llama.cpp's {@code isspace} in the C locale, which is what its right-strip tests. */
  private static boolean isCSpace(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == 0x0B || c == '\f' || c == '\r';
  }

  /** The end-of-generation set under construction, with the rules that marked each id. */
  private static final class Terminators {
    private final boolean[] ids;
    private final Map<Integer, java.util.LinkedHashSet<String>> sources = new java.util.TreeMap<>();
    private String chatTemplateResolution = ChatTemplateEndOfTurn.ABSENT;

    private Terminators(int vocabularySize) {
      this.ids = new boolean[vocabularySize];
    }

    private void mark(int token, String source) {
      if (token >= 0 && token < ids.length) {
        ids[token] = true;
        sources.computeIfAbsent(token, ignored -> new java.util.LinkedHashSet<>()).add(source);
      }
    }

    private void clear(Integer token) {
      if (token != null && token >= 0 && token < ids.length) {
        ids[token] = false;
        sources.remove(token);
      }
    }

    private Map<Integer, List<String>> sources() {
      Map<Integer, List<String>> copy = new java.util.LinkedHashMap<>();
      sources.forEach((token, rules) -> copy.put(token, List.copyOf(rules)));
      return java.util.Collections.unmodifiableMap(copy);
    }
  }

  /**
   * Detect if this tokenizer uses GPT-2 byte-level BPE. Indicators:
   *
   * <ul>
   *   <li>tokenizer model is "gpt2"
   *   <li>vocabulary contains 'Ġ' (U+0120) which is the byte-level mapping for space (0x20)
   * </ul>
   */
  private static boolean detectByteLevel(
      String model, String[] vocab, Map<String, Integer> tokenToId) {
    if ("gpt2".equals(model)) {
      return true;
    }
    // Check if vocab contains the characteristic Ġ (bytes_to_unicode mapping for space)
    // This is the most reliable heuristic for byte-level BPE tokenizers
    return tokenToId.containsKey("\u0120");
  }

  @Override
  public int[] encode(String text) {
    return encode(ModelPrompt.text(Objects.requireNonNull(text, "text")));
  }

  @Override
  public int[] encode(ModelPrompt prompt) {
    Objects.requireNonNull(prompt, "prompt");
    List<Integer> encoded = new ArrayList<>();
    StringBuilder ordinaryText = new StringBuilder();
    // Whether the last token emitted strips the whitespace that follows it. llama.cpp sees the
    // prompt as one string, so the strip runs on into the next segment when a control segment ends
    // on such a token.
    boolean stripPending = false;
    for (ModelPrompt.Segment segment : prompt.segments()) {
      if (segment.kind() == ModelPrompt.SegmentKind.CONTROL) {
        stripPending = appendTrustedControl(encoded, ordinaryText, segment.text(), stripPending);
      } else {
        stripPending = appendOrdinarySegment(encoded, ordinaryText, segment.text(), stripPending);
      }
    }
    flushOrdinaryText(encoded, ordinaryText);
    int[] tokens =
        addConfiguredBoundaryTokens(encoded.stream().mapToInt(Integer::intValue).toArray());
    boolean rendered =
        prompt.segments().stream().anyMatch(s -> s.kind() == ModelPrompt.SegmentKind.CONTROL);
    if (templateOwnsBos
        && rendered
        && bosTokenId >= 0
        && (tokens.length == 0 || tokens[0] != bosTokenId)) {
      int[] withBos = new int[tokens.length + 1];
      withBos[0] = bosTokenId;
      System.arraycopy(tokens, 0, withBos, 1, tokens.length);
      return withBos;
    }
    return tokens;
  }

  /**
   * Encodes a BERT cross-encoder pair as {@code [CLS] first [SEP] second [SEP]}.
   *
   * <p>When the pair exceeds {@code maxTokens}, tokens are removed from the longer side first. This
   * is the longest-first truncation used by the model's reference tokenizer. Segment id {@code 0}
   * covers the first sentence and its separator; id {@code 1} covers the second sentence and its
   * separator.
   */
  public TokenizedPair encodePair(String first, String second, int maxTokens) {
    Objects.requireNonNull(first, "first");
    Objects.requireNonNull(second, "second");
    if (!useWordPiece) {
      throw new IllegalStateException(
          "sentence-pair encoding currently requires a WordPiece model");
    }
    if (maxTokens < 3) {
      throw new IllegalArgumentException(
          "maxTokens must leave room for [CLS] and two [SEP] tokens");
    }
    if (bosTokenId < 0) {
      throw new IllegalStateException("sentence-pair encoding requires a declared [CLS] token");
    }

    int[] firstTokens = encodeWordPiece(first);
    int[] secondTokens = encodeWordPiece(second);
    int contentBudget = maxTokens - 3;
    int firstLen = firstTokens.length;
    int secondLen = secondTokens.length;
    int total = firstLen + secondLen;
    int dropped = Math.max(0, total - contentBudget);
    while (total > contentBudget) {
      if (firstLen >= secondLen) {
        firstLen--;
      } else {
        secondLen--;
      }
      total--;
    }

    int length = firstLen + secondLen + 3;
    int[] tokens = new int[length];
    int[] tokenTypes = new int[length];
    int position = 0;
    tokens[position++] = bosTokenId;
    for (int i = 0; i < firstLen; i++) {
      tokens[position++] = firstTokens[i];
    }
    tokens[position++] = eosTokenId;
    for (int i = 0; i < secondLen; i++) {
      tokens[position] = secondTokens[i];
      tokenTypes[position++] = 1;
    }
    tokens[position] = eosTokenId;
    tokenTypes[position] = 1;
    return new TokenizedPair(tokens, tokenTypes, dropped);
  }

  /**
   * Appends {@code text} from {@code start} to the pending ordinary text, first dropping leading
   * whitespace when the preceding token right-strips.
   *
   * @return whether a strip is still pending, which is when the text was all whitespace
   */
  private static boolean appendOrdinary(
      StringBuilder ordinaryText, String text, int start, boolean stripPending) {
    return appendOrdinary(ordinaryText, text, start, text.length(), stripPending);
  }

  private static boolean appendOrdinary(
      StringBuilder ordinaryText, String text, int start, int end, boolean stripPending) {
    int from = start;
    if (stripPending) {
      while (from < end && isCSpace(text.charAt(from))) {
        from++;
      }
      if (from == end) {
        return true;
      }
    }
    ordinaryText.append(text, from, end);
    return false;
  }

  /**
   * Appends ordinary text, first splitting out the tokens llama.cpp matches even when special
   * tokens are not parsed. This is llama.cpp's {@code tokenizer_st_partition} with {@code
   * parse_special} off (src/llama-vocab.cpp:3651 at 7dfa2410): each such token, longest first, is
   * cut out of every remaining text fragment in turn, so a longer token wins over a shorter one
   * that starts earlier. Gemma vocabularies type their runs of 2 to 31 spaces, tabs and newlines
   * USER_DEFINED, which is how llama.cpp encodes a five-space indent as one token.
   */
  private boolean appendOrdinarySegment(
      List<Integer> encoded, StringBuilder ordinaryText, String text, boolean stripPending) {
    if (rawTextSpecialTokens.isEmpty()) {
      return appendOrdinary(ordinaryText, text, 0, stripPending);
    }
    // A fragment is either an int[] {start, end} of unprocessed text or a matched SpecialToken.
    // Each token's pass rebuilds the list in order and searches each fragment only within its own
    // bounds, so a pass costs time linear in the text and the fragment count.
    List<Object> fragments = new ArrayList<>();
    fragments.add(new int[] {0, text.length()});
    for (SpecialToken special : rawTextSpecialTokens) {
      String needle = special.text();
      List<Object> next = null;
      for (int index = 0; index < fragments.size(); index++) {
        Object fragment = fragments.get(index);
        int match =
            fragment instanceof int[] range && range[1] - range[0] >= needle.length()
                ? text.indexOf(needle, range[0], range[1])
                : -1;
        if (match < 0) {
          if (next != null) {
            next.add(fragment);
          }
          continue;
        }
        if (next == null) {
          next = new ArrayList<>(fragments.size() + 8);
          next.addAll(fragments.subList(0, index));
        }
        int[] range = (int[]) fragment;
        int start = range[0];
        int end = range[1];
        while (match >= 0) {
          int rightStart = match + needle.length();
          if (special.rstrip()) {
            while (rightStart < end && isCSpace(text.charAt(rightStart))) {
              rightStart++;
            }
          }
          if (match > start) {
            next.add(new int[] {start, match});
          }
          next.add(special);
          start = rightStart;
          // The right remainder may hold more occurrences.
          match = end - start >= needle.length() ? text.indexOf(needle, start, end) : -1;
        }
        if (start < end) {
          next.add(new int[] {start, end});
        }
      }
      if (next != null) {
        fragments = next;
      }
    }
    for (Object fragment : fragments) {
      if (fragment instanceof int[] range) {
        stripPending = appendOrdinary(ordinaryText, text, range[0], range[1], stripPending);
      } else {
        SpecialToken special = (SpecialToken) fragment;
        flushOrdinaryText(encoded, ordinaryText);
        encoded.add(special.id());
        stripPending = special.rstrip();
      }
    }
    return stripPending;
  }

  private boolean appendTrustedControl(
      List<Integer> encoded, StringBuilder ordinaryText, String controlText, boolean stripPending) {
    int position = 0;
    while (position < controlText.length()) {
      SpecialToken nextSpecial = null;
      int nextSpecialIndex = -1;
      for (SpecialToken candidate : specialTokens) {
        int candidateIndex = controlText.indexOf(candidate.text(), position);
        if (candidateIndex >= 0 && (nextSpecialIndex < 0 || candidateIndex < nextSpecialIndex)) {
          nextSpecial = candidate;
          nextSpecialIndex = candidateIndex;
        }
      }

      if (nextSpecial == null) {
        return appendOrdinary(
            ordinaryText, controlText, position, controlText.length(), stripPending);
      }
      if (nextSpecialIndex > position) {
        // The special token below sets the strip state afresh, so only the text is kept here.
        appendOrdinary(ordinaryText, controlText, position, nextSpecialIndex, stripPending);
      }
      flushOrdinaryText(encoded, ordinaryText);
      encoded.add(nextSpecial.id());
      stripPending = nextSpecial.rstrip();
      position = nextSpecialIndex + nextSpecial.text().length();
    }
    return stripPending;
  }

  private void flushOrdinaryText(List<Integer> encoded, StringBuilder ordinaryText) {
    if (ordinaryText.isEmpty()) {
      return;
    }
    append(encoded, encodeOrdinaryText(ordinaryText.toString()));
    ordinaryText.setLength(0);
  }

  private int[] encodeOrdinaryText(String text) {
    if (text.isEmpty()) {
      return new int[0];
    }
    String normalized = normalizeNfc ? Normalizer.normalize(text, Normalizer.Form.NFC) : text;
    if (useSentencePiece) {
      return encodeSentencePiece(normalized);
    }
    if (useGemma4Bpe) {
      return encodeGemma4Bpe(normalized);
    }
    if (useWordPiece) {
      return encodeWordPiece(normalized);
    }
    if (unigramTokenizer != null) {
      return unigramTokenizer.encode(normalized);
    }
    return useByteLevel ? encodeByteLevelBpe(normalized) : encodePlainBpe(normalized);
  }

  private int[] encodeWordPiece(String text) {
    // Greedy longest-match against the vocabulary, as before #435/#437. The trie those commits
    // introduced bought nothing measurable on the pinned reranker's hot path (pair p50 62.74 ->
    // 62.40 ms) and cost 62 ms on every model load - 31 ms even keyed by code point - so it is
    // gone (#457). Only the token-id builder from that work is kept: an int[] instead of boxing.
    IntArrayBuilder encoded = new IntArrayBuilder(text.length());
    for (String word : wordPieceWords(text)) {
      int before = encoded.size();
      String candidate = "\u2581" + word;
      int[] boundaries =
          candidate.codePoints().map(codePoint -> Character.charCount(codePoint)).toArray();
      int[] offsets = new int[boundaries.length + 1];
      for (int index = 0; index < boundaries.length; index++) {
        offsets[index + 1] = offsets[index] + boundaries[index];
      }
      for (int start = 0; start < boundaries.length; ) {
        Integer token = null;
        int matchedEnd = -1;
        for (int end = boundaries.length; end > start; end--) {
          token = tokenToId.get(candidate.substring(offsets[start], offsets[end]));
          if (token != null) {
            matchedEnd = end;
            break;
          }
        }
        if (matchedEnd < 0) {
          encoded.removeLast(encoded.size() - before);
          encoded.add(unknownTokenId);
          break;
        }
        encoded.add(token);
        start = matchedEnd;
      }
    }
    return encoded.toArray();
  }

  private static List<String> wordPieceWords(String text) {
    String decomposed = Normalizer.normalize(text, Normalizer.Form.NFD).toLowerCase(Locale.ROOT);
    List<String> words = new ArrayList<>();
    StringBuilder word = new StringBuilder();
    decomposed
        .codePoints()
        .forEach(
            codePoint -> {
              int type = Character.getType(codePoint);
              if (isAccentMark(type) || codePoint == 0 || codePoint == 0xfffd || isControl(type)) {
                return;
              }
              if (Character.isWhitespace(codePoint)) {
                finishWord(words, word);
              } else if (isWordPieceBoundary(codePoint, type)) {
                finishWord(words, word);
                words.add(new String(Character.toChars(codePoint)));
              } else {
                word.appendCodePoint(codePoint);
              }
            });
    finishWord(words, word);
    return words;
  }

  private static boolean isAccentMark(int type) {
    return type == Character.NON_SPACING_MARK
        || type == Character.COMBINING_SPACING_MARK
        || type == Character.ENCLOSING_MARK;
  }

  private static boolean isControl(int type) {
    return type == Character.CONTROL || type == Character.FORMAT;
  }

  private static boolean isWordPieceBoundary(int codePoint, int type) {
    boolean punctuation =
        type == Character.CONNECTOR_PUNCTUATION
            || type == Character.DASH_PUNCTUATION
            || type == Character.START_PUNCTUATION
            || type == Character.END_PUNCTUATION
            || type == Character.INITIAL_QUOTE_PUNCTUATION
            || type == Character.FINAL_QUOTE_PUNCTUATION
            || type == Character.OTHER_PUNCTUATION;
    boolean asciiSymbol =
        codePoint < 0x7f
            && (type == Character.MATH_SYMBOL
                || type == Character.CURRENCY_SYMBOL
                || type == Character.MODIFIER_SYMBOL
                || type == Character.OTHER_SYMBOL);
    return punctuation || asciiSymbol || isChineseCharacter(codePoint);
  }

  private static boolean isChineseCharacter(int codePoint) {
    return (codePoint >= 0x4e00 && codePoint <= 0x9fff)
        || (codePoint >= 0x3400 && codePoint <= 0x4dbf)
        || (codePoint >= 0x20000 && codePoint <= 0x2a6df)
        || (codePoint >= 0x2a700 && codePoint <= 0x2b73f)
        || (codePoint >= 0x2b740 && codePoint <= 0x2b81f)
        || (codePoint >= 0x2b920 && codePoint <= 0x2ceaf)
        || (codePoint >= 0xf900 && codePoint <= 0xfaff)
        || (codePoint >= 0x2f800 && codePoint <= 0x2fa1f);
  }

  private static void finishWord(List<String> words, StringBuilder word) {
    if (!word.isEmpty()) {
      words.add(word.toString());
      word.setLength(0);
    }
  }

  private static void append(List<Integer> destination, int[] source) {
    for (int token : source) {
      destination.add(token);
    }
  }

  private int[] addConfiguredBoundaryTokens(int[] encoded) {
    int prefixLength = addBosToken && bosTokenId >= 0 ? 1 : 0;
    int suffixLength = addEosToken ? 1 : 0;
    if (prefixLength == 0 && suffixLength == 0) {
      return encoded;
    }

    int[] tokens = new int[prefixLength + encoded.length + suffixLength];
    if (prefixLength == 1) {
      tokens[0] = bosTokenId;
    }
    System.arraycopy(encoded, 0, tokens, prefixLength, encoded.length);
    if (addEosToken) {
      tokens[tokens.length - 1] = eosTokenId;
    }
    return tokens;
  }

  private int[] encodeSentencePiece(String text) {
    List<Integer> tokens = new ArrayList<>();

    if (!text.isEmpty()) {
      String normalized = (addSpacePrefix ? " " : "") + text;
      normalized = normalized.replace(' ', '\u2581');

      List<String> symbols =
          normalized
              .codePoints()
              .mapToObj(codePoint -> new String(Character.toChars(codePoint)))
              .toList();
      symbols = applySentencePieceMerges(symbols);

      for (String symbol : symbols) {
        Integer token = tokenToId.get(symbol);
        if (token != null) {
          tokens.add(token);
        } else {
          appendByteFallback(tokens, symbol);
        }
      }
    }

    return tokens.stream().mapToInt(Integer::intValue).toArray();
  }

  private List<String> applySentencePieceMerges(List<String> initialSymbols) {
    if (initialSymbols.size() < 2) {
      return initialSymbols;
    }

    List<SentencePieceSymbol> symbols = new ArrayList<>(initialSymbols.size());
    for (int index = 0; index < initialSymbols.size(); index++) {
      symbols.add(
          new SentencePieceSymbol(
              initialSymbols.get(index),
              index - 1,
              index + 1 < initialSymbols.size() ? index + 1 : -1));
    }

    PriorityQueue<SentencePieceBigram> workQueue =
        new PriorityQueue<>(
            Comparator.comparingDouble(SentencePieceBigram::score)
                .reversed()
                .thenComparingInt(SentencePieceBigram::left));
    for (int right = 1; right < symbols.size(); right++) {
      addSentencePieceBigram(workQueue, symbols, right - 1, right);
    }

    while (!workQueue.isEmpty()) {
      SentencePieceBigram bigram = workQueue.remove();
      SentencePieceSymbol left = symbols.get(bigram.left());
      SentencePieceSymbol right = symbols.get(bigram.right());
      if (!left.active
          || !right.active
          || left.next != bigram.right()
          || left.version != bigram.leftVersion()
          || right.version != bigram.rightVersion()) {
        continue;
      }

      left.text += right.text;
      left.version++;
      left.next = right.next;
      right.active = false;
      if (right.next >= 0) {
        symbols.get(right.next).previous = bigram.left();
      }

      addSentencePieceBigram(workQueue, symbols, left.previous, bigram.left());
      addSentencePieceBigram(workQueue, symbols, bigram.left(), left.next);
    }

    List<String> merged = new ArrayList<>();
    for (int index = 0; index >= 0; index = symbols.get(index).next) {
      merged.add(symbols.get(index).text);
    }
    return merged;
  }

  private void addSentencePieceBigram(
      PriorityQueue<SentencePieceBigram> workQueue,
      List<SentencePieceSymbol> symbols,
      int leftIndex,
      int rightIndex) {
    if (leftIndex < 0 || rightIndex < 0) {
      return;
    }
    SentencePieceSymbol left = symbols.get(leftIndex);
    SentencePieceSymbol right = symbols.get(rightIndex);
    Integer token = tokenToId.get(left.text + right.text);
    if (token != null) {
      workQueue.add(
          new SentencePieceBigram(
              leftIndex, rightIndex, scores[token], left.version, right.version));
    }
  }

  private void appendByteFallback(List<Integer> tokens, String symbol) {
    for (byte value : symbol.getBytes(StandardCharsets.UTF_8)) {
      int token = byteFallbackIds[value & 0xFF];
      tokens.add(token >= 0 ? token : unknownTokenId);
    }
  }

  private int[] encodeGemma4Bpe(String text) {
    String normalized = text.replace(' ', '\u2581');
    List<Integer> tokens = new ArrayList<>();
    int pieceStart = 0;
    while (pieceStart < normalized.length()) {
      boolean newlineRun = normalized.charAt(pieceStart) == '\n';
      int pieceEnd = pieceStart + 1;
      while (pieceEnd < normalized.length()
          && (normalized.charAt(pieceEnd) == '\n') == newlineRun) {
        pieceEnd++;
      }
      encodeGemma4Piece(normalized.substring(pieceStart, pieceEnd), newlineRun, tokens);
      pieceStart = pieceEnd;
    }
    return tokens.stream().mapToInt(Integer::intValue).toArray();
  }

  private void encodeGemma4Piece(String piece, boolean newlineRun, List<Integer> output) {
    if (newlineRun) {
      Integer wholeRun = tokenToId.get(piece);
      if (wholeRun != null) {
        output.add(wholeRun);
        return;
      }
    }

    List<RawBpeSymbol> symbols = new ArrayList<>();
    piece
        .codePoints()
        .forEach(
            codePoint -> {
              int index = symbols.size();
              symbols.add(
                  new RawBpeSymbol(new String(Character.toChars(codePoint)), index - 1, -1));
              if (index > 0) {
                symbols.get(index - 1).next = index;
              }
            });
    if (symbols.isEmpty()) {
      return;
    }

    PriorityQueue<RawBpeMerge> workQueue =
        new PriorityQueue<>(
            Comparator.comparingInt(RawBpeMerge::rank).thenComparingInt(RawBpeMerge::left));
    for (int right = 1; right < symbols.size(); right++) {
      addRawBpeMerge(workQueue, symbols, right - 1, right);
    }

    while (!workQueue.isEmpty()) {
      RawBpeMerge merge = workQueue.remove();
      RawBpeSymbol left = symbols.get(merge.left());
      RawBpeSymbol right = symbols.get(merge.right());
      if (!left.active
          || !right.active
          || left.next != merge.right()
          || left.version != merge.leftVersion()
          || right.version != merge.rightVersion()) {
        continue;
      }

      left.text += right.text;
      left.version++;
      left.next = right.next;
      right.active = false;
      if (right.next >= 0) {
        symbols.get(right.next).previous = merge.left();
      }
      addRawBpeMerge(workQueue, symbols, left.previous, merge.left());
      addRawBpeMerge(workQueue, symbols, merge.left(), left.next);
    }

    for (int index = 0; index >= 0; index = symbols.get(index).next) {
      String symbol = symbols.get(index).text;
      Integer token = tokenToId.get(symbol);
      if (token != null) {
        output.add(token);
      } else {
        appendByteFallback(output, symbol);
      }
    }
  }

  private void addRawBpeMerge(
      PriorityQueue<RawBpeMerge> workQueue,
      List<RawBpeSymbol> symbols,
      int leftIndex,
      int rightIndex) {
    if (leftIndex < 0 || rightIndex < 0) {
      return;
    }
    RawBpeSymbol left = symbols.get(leftIndex);
    RawBpeSymbol right = symbols.get(rightIndex);
    Integer rank = mergeRanks.get(left.text + " " + right.text);
    if (rank != null) {
      workQueue.add(new RawBpeMerge(leftIndex, rightIndex, rank, left.version, right.version));
    }
  }

  /**
   * GPT-2 style byte-level BPE encoding. Each byte of the UTF-8 input is mapped through
   * bytes_to_unicode to produce a Unicode string that the BPE vocabulary operates on.
   */
  private int[] encodeByteLevelBpe(String text) {
    IntArrayBuilder tokens = new IntArrayBuilder(text.length());
    for (String piece : bpePreTokenizer.split(text)) {
      for (int token : encodeByteLevelBpePiece(piece)) {
        tokens.add(token);
      }
    }
    return tokens.toArray();
  }

  private int[] encodeByteLevelBpePiece(String text) {
    byte[] textBytes = text.getBytes(StandardCharsets.UTF_8);

    // Map each byte to its Unicode character representation
    StringBuilder mapped = new StringBuilder(textBytes.length);
    for (byte b : textBytes) {
      mapped.append(byteToChar[b & 0xFF]);
    }
    String unicodeText = mapped.toString();

    if (bpePreTokenizer.ignoresMerges()) {
      Integer token = tokenToId.get(unicodeText);
      if (token != null) {
        return new int[] {token};
      }
    }

    // Initial tokenization: each character is a separate token
    IntArrayBuilder tokens = new IntArrayBuilder(unicodeText.length());
    for (int i = 0; i < unicodeText.length(); i++) {
      String ch = unicodeText.substring(i, i + 1);
      Integer id = tokenToId.get(ch);
      if (id != null) {
        tokens.add(id);
      } else {
        // Fallback: the <0xNN> byte token for the original byte, resolved at construction.
        int byteId = byteFallbackIds[textBytes[i] & 0xFF];
        tokens.add(byteId >= 0 ? byteId : unknownTokenId);
      }
    }

    // Apply BPE merges
    if (!mergeRanks.isEmpty()) {
      return applyMerges(tokens.toArray());
    }

    return tokens.toArray();
  }

  /**
   * Plain BPE encoding (non byte-level). Greedy longest-match against vocabulary, with byte token
   * fallback.
   */
  private int[] encodePlainBpe(String text) {
    byte[] textBytes = text.getBytes(StandardCharsets.UTF_8);
    IntArrayBuilder tokens = new IntArrayBuilder(textBytes.length);

    // Try to match longest tokens first (greedy), falling back to byte tokens
    int i = 0;
    while (i < textBytes.length) {
      int bestLen = 0;
      int bestId = -1;

      // Try matching substrings of decreasing length
      for (int len = Math.min(textBytes.length - i, longestTokenBytes); len >= 1; len--) {
        String candidate = new String(textBytes, i, len, StandardCharsets.UTF_8);
        Integer id = tokenToId.get(candidate);
        if (id != null) {
          bestLen = len;
          bestId = id;
          break;
        }
      }

      if (bestId >= 0) {
        tokens.add(bestId);
        i += bestLen;
      } else {
        // Fall back to the byte-level token <0xNN>, resolved at construction.
        int id = byteFallbackIds[textBytes[i] & 0xFF];
        tokens.add(id >= 0 ? id : unknownTokenId);
        i += 1;
      }
    }

    // Apply BPE merges
    if (!mergeRanks.isEmpty()) {
      return applyMerges(tokens.toArray());
    }

    return tokens.toArray();
  }

  private int[] applyMerges(int[] tokens) {
    if (tokens.length < 2) {
      return tokens;
    }

    List<BpeSymbol> symbols = new ArrayList<>(tokens.length);
    for (int index = 0; index < tokens.length; index++) {
      symbols.add(
          new BpeSymbol(tokens[index], index - 1, index + 1 < tokens.length ? index + 1 : -1));
    }
    PriorityQueue<BpeMerge> workQueue =
        new PriorityQueue<>(
            Comparator.comparingInt(BpeMerge::rank).thenComparingInt(BpeMerge::left));
    for (int right = 1; right < symbols.size(); right++) {
      addBpeMerge(workQueue, symbols, right - 1, right);
    }

    while (!workQueue.isEmpty()) {
      BpeMerge merge = workQueue.remove();
      BpeSymbol left = symbols.get(merge.left());
      BpeSymbol right = symbols.get(merge.right());
      if (!left.active
          || !right.active
          || left.next != merge.right()
          || left.version != merge.leftVersion()
          || right.version != merge.rightVersion()) {
        continue;
      }

      left.token = merge.mergedToken();
      left.version++;
      left.next = right.next;
      right.active = false;
      if (right.next >= 0) {
        symbols.get(right.next).previous = merge.left();
      }

      addBpeMerge(workQueue, symbols, left.previous, merge.left());
      addBpeMerge(workQueue, symbols, merge.left(), left.next);
    }

    IntArrayBuilder result = new IntArrayBuilder(tokens.length);
    for (int index = 0; index >= 0; index = symbols.get(index).next) {
      result.add(symbols.get(index).token);
    }
    return result.toArray();
  }

  private void addBpeMerge(
      PriorityQueue<BpeMerge> workQueue, List<BpeSymbol> symbols, int leftIndex, int rightIndex) {
    if (leftIndex < 0 || rightIndex < 0) {
      return;
    }
    BpeSymbol left = symbols.get(leftIndex);
    BpeSymbol right = symbols.get(rightIndex);
    String leftText = vocab[left.token];
    String rightText = vocab[right.token];
    Integer rank = mergeRanks.get(leftText + " " + rightText);
    Integer mergedToken = tokenToId.get(leftText + rightText);
    if (rank != null && mergedToken != null) {
      workQueue.add(
          new BpeMerge(leftIndex, rightIndex, rank, mergedToken, left.version, right.version));
    }
  }

  @Override
  public String decode(int[] tokens) {
    if (useWordPiece) {
      return decodeWordPiece(tokens);
    }
    if (useSentencePiece) {
      return decodeSentencePiece(tokens);
    }
    if (unigramTokenizer != null) {
      return decodeSentencePiece(tokens);
    }
    if (useGemma4Bpe) {
      return decodeGemma4Bpe(tokens);
    }
    if (!useByteLevel) {
      StringBuilder sb = new StringBuilder();
      for (int token : tokens) {
        if (token != decodeDroppedBosId && !isEndOfGeneration(token)) {
          sb.append(decode(token));
        }
      }
      return sb.toString();
    }

    // For byte-level BPE, we need to collect all bytes first and then decode as UTF-8
    List<Byte> byteList = new ArrayList<>();
    for (int token : tokens) {
      if (token < 0
          || token >= vocab.length
          || token == decodeDroppedBosId
          || isEndOfGeneration(token)) {
        continue;
      }
      String piece = vocab[token];

      // Handle <0xNN> byte tokens
      if (piece.startsWith("<0x") && piece.endsWith(">") && piece.length() == 6) {
        try {
          int byteVal = Integer.parseInt(piece.substring(3, 5), 16);
          byteList.add((byte) byteVal);
          continue;
        } catch (NumberFormatException e) {
          // fall through to normal processing
        }
      }

      // Map each character back through unicode_to_bytes
      for (int i = 0; i < piece.length(); i++) {
        char c = piece.charAt(i);
        if (c < charToByte.length && charToByte[c] >= 0) {
          byteList.add((byte) charToByte[c]);
        } else {
          // Unknown char — encode it as UTF-8 directly
          byte[] charBytes = String.valueOf(c).getBytes(StandardCharsets.UTF_8);
          for (byte b : charBytes) {
            byteList.add(b);
          }
        }
      }
    }

    byte[] bytes = new byte[byteList.size()];
    for (int i = 0; i < byteList.size(); i++) {
      bytes[i] = byteList.get(i);
    }
    return new String(bytes, StandardCharsets.UTF_8);
  }

  private String decodeWordPiece(int[] tokens) {
    StringBuilder decoded = new StringBuilder();
    for (int token : tokens) {
      if (token < 0
          || token >= vocab.length
          || token == decodeDroppedBosId
          || isEndOfGeneration(token)) {
        continue;
      }
      decoded.append(vocab[token].replace('\u2581', ' '));
    }
    return !decoded.isEmpty() && decoded.charAt(0) == ' '
        ? decoded.substring(1)
        : decoded.toString();
  }

  private String decodeSentencePiece(int[] tokens) {
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    for (int token : tokens) {
      if (token < 0
          || token >= vocab.length
          || token == decodeDroppedBosId
          || isEndOfGeneration(token)) {
        continue;
      }
      String piece = vocab[token];
      Integer byteValue = explicitByteValue(piece);
      if (byteValue != null) {
        bytes.write(byteValue);
      } else {
        bytes.writeBytes(piece.replace('\u2581', ' ').getBytes(StandardCharsets.UTF_8));
      }
    }

    String decoded = bytes.toString(StandardCharsets.UTF_8);
    if (addSpacePrefix && decoded.startsWith(" ")) {
      return decoded.substring(1);
    }
    return decoded;
  }

  private String decodeGemma4Bpe(int[] tokens) {
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    for (int token : tokens) {
      if (token < 0
          || token >= vocab.length
          || token == decodeDroppedBosId
          || isEndOfGeneration(token)) {
        continue;
      }
      String piece = vocab[token];
      Integer byteValue = explicitByteValue(piece);
      if (byteValue != null) {
        bytes.write(byteValue);
      } else {
        bytes.writeBytes(piece.replace('\u2581', ' ').getBytes(StandardCharsets.UTF_8));
      }
    }
    return bytes.toString(StandardCharsets.UTF_8);
  }

  @Override
  public String decode(int token) {
    if (token < 0
        || token >= vocab.length
        || token == decodeDroppedBosId
        || isEndOfGeneration(token)) {
      return "";
    }
    String piece = vocab[token];

    // Handle byte-level fallback tokens like <0xNN>
    Integer byteValue = explicitByteValue(piece);
    if (byteValue != null) {
      return new String(new byte[] {byteValue.byteValue()}, StandardCharsets.UTF_8);
    }

    if (useByteLevel) {
      // Map characters back through unicode_to_bytes
      List<Byte> byteList = new ArrayList<>();
      for (int i = 0; i < piece.length(); i++) {
        char c = piece.charAt(i);
        if (c < charToByte.length && charToByte[c] >= 0) {
          byteList.add((byte) charToByte[c]);
        } else {
          byte[] charBytes = String.valueOf(c).getBytes(StandardCharsets.UTF_8);
          for (byte b : charBytes) {
            byteList.add(b);
          }
        }
      }
      byte[] bytes = new byte[byteList.size()];
      for (int i = 0; i < byteList.size(); i++) {
        bytes[i] = byteList.get(i);
      }
      return new String(bytes, StandardCharsets.UTF_8);
    }

    if (useSentencePiece || useGemma4Bpe || useWordPiece || unigramTokenizer != null) {
      return piece.replace('\u2581', ' ');
    }

    return piece;
  }

  private static Integer explicitByteValue(String piece) {
    if (!piece.startsWith("<0x") || !piece.endsWith(">") || piece.length() != 6) {
      return null;
    }
    try {
      return Integer.parseInt(piece.substring(3, 5), 16);
    } catch (NumberFormatException e) {
      return null;
    }
  }

  private static final class SentencePieceSymbol {
    private String text;
    private int previous;
    private int next;
    private int version;
    private boolean active = true;

    private SentencePieceSymbol(String text, int previous, int next) {
      this.text = text;
      this.previous = previous;
      this.next = next;
    }
  }

  private record SentencePieceBigram(
      int left, int right, float score, int leftVersion, int rightVersion) {}

  private static final class RawBpeSymbol {
    private String text;
    private int previous;
    private int next;
    private int version;
    private boolean active = true;

    private RawBpeSymbol(String text, int previous, int next) {
      this.text = text;
      this.previous = previous;
      this.next = next;
    }
  }

  private record RawBpeMerge(int left, int right, int rank, int leftVersion, int rightVersion) {}

  private static final class BpeSymbol {
    private int token;
    private int previous;
    private int next;
    private int version;
    private boolean active = true;

    private BpeSymbol(int token, int previous, int next) {
      this.token = token;
      this.previous = previous;
      this.next = next;
    }
  }

  private record BpeMerge(
      int left, int right, int rank, int mergedToken, int leftVersion, int rightVersion) {}

  /**
   * A token recognized in control text.
   *
   * @param rstrip whether whitespace after the token is dropped before the following text is
   *     tokenized, as llama.cpp's {@code LLAMA_TOKEN_ATTR_RSTRIP} does
   * @param rawText whether llama.cpp also matches the token in ordinary text: its final attribute
   *     is USER_DEFINED without CONTROL or UNKNOWN, which {@code tokenizer_st_partition} does not
   *     skip when {@code parse_special} is off (src/llama-vocab.cpp:3657 at 7dfa2410)
   */
  private record SpecialToken(String text, int id, boolean rstrip, boolean rawText) {
    SpecialToken(String text, int id) {
      this(text, id, false, false);
    }
  }

  @Override
  public int tokenId(String text) {
    if (text == null) {
      return -1;
    }
    Integer id = tokenToId.get(text);
    return id == null ? -1 : id;
  }

  @Override
  public int vocabSize() {
    return vocab.length;
  }

  @Override
  public int bosToken() {
    return bosTokenId;
  }

  @Override
  public int eosToken() {
    return eosTokenId;
  }

  @Override
  public boolean isEndOfGeneration(int token) {
    return token >= 0 && token < endOfGenerationTokens.length && endOfGenerationTokens[token];
  }

  /**
   * Returns, for every end-of-generation id in ascending order, the rules that marked it: a
   * metadata key such as {@code tokenizer.ggml.eos_token_id}, {@value #SOURCE_VOCABULARY_TEXT},
   * {@value #SOURCE_CHAT_TEMPLATE}, {@value #SOURCE_DEFAULT_EOS} or {@value #SOURCE_DECLARED}, in
   * the order they were applied.
   *
   * @return immutable provenance per terminator
   */
  public Map<Integer, List<String>> endOfGenerationSources() {
    return endOfGenerationSources;
  }

  /**
   * Describes how the GGUF chat template's assistant end-of-turn marker was resolved: {@code
   * resolved:<id>}, {@code unresolved:<reason>}, or {@code absent} when there is no template.
   */
  public String chatTemplateEndOfTurnResolution() {
    return chatTemplateEndOfTurnResolution;
  }

  @Override
  public int[] endOfGenerationTokenIds() {
    int count = 0;
    for (boolean terminal : endOfGenerationTokens) {
      if (terminal) {
        count++;
      }
    }
    int[] ids = new int[count];
    int next = 0;
    for (int token = 0; token < endOfGenerationTokens.length; token++) {
      if (endOfGenerationTokens[token]) {
        ids[next++] = token;
      }
    }
    return ids;
  }
}
