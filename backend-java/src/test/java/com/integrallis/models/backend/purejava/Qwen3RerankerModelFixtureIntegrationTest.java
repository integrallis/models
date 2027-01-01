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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import com.integrallis.models.api.InferenceSession;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRegistry;
import com.integrallis.models.backend.purejava.fixture.ModelFixtureRequirement;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;

/**
 * Qwen3-Reranker-0.6B Q8_0 against upstream {@code llama-server --rerank} on the same GGUF (#355).
 *
 * <p>The protocol, the fixed set and the tolerance were committed before any score was collected:
 * {@code benchmark-results/reranking/qwen3-reranker-0.6b-q8_0/README.md}. The oracle's responses
 * are that directory's raw {@code llama-server-*.json} files. Setting {@code
 * -Dmodels.qwen3Reranker.report=FILE} writes this run's scores and differences as JSON.
 */
@Tag("model-fixture")
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class Qwen3RerankerModelFixtureIntegrationTest {

  private static final Path EVIDENCE =
      Path.of("..", "benchmark-results", "reranking", "qwen3-reranker-0.6b-q8_0");
  private static final double SCORE_TOLERANCE = 0.02;
  private static final ModelFixtureRequirement RERANKER =
      ModelFixtureRequirement.of("hf://ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF")
          .version("[3.0.0,4.0.0)")
          .variant("q8_0")
          .backend("pure-java")
          .capability("reranking");

  private GgufDecoderRerankingModel model;
  private List<Query> queries;
  private Map<String, double[]> oracleScores;
  private Map<String, List<int[]>> oracleTokens;

  private record Query(String query, List<String> documents) {}

  @BeforeAll
  void load() throws IOException {
    Path path =
        ModelFixtureRegistry.fromClasspath()
            .resolve(RERANKER)
            .orElseThrow()
            .localPath()
            .orElseThrow();
    model = GgufDecoderRerankingModel.load(path);
    queries = new ArrayList<>();
    for (Object entry : list(map(read(EVIDENCE.resolve("pairs.json"))).get("queries"))) {
      Map<String, Object> query = map(entry);
      List<String> documents = new ArrayList<>();
      for (Object document : list(query.get("documents"))) {
        documents.add((String) document);
      }
      queries.add(new Query((String) query.get("query"), List.copyOf(documents)));
    }
    oracleScores = new LinkedHashMap<>();
    for (Object entry :
        list(map(read(EVIDENCE.resolve("llama-server-rerank.json"))).get("queries"))) {
      Map<String, Object> exchange = map(entry);
      String query = (String) map(exchange.get("request")).get("query");
      List<Object> results = list(map(exchange.get("response")).get("results"));
      double[] scores = new double[results.size()];
      for (Object result : results) {
        Map<String, Object> row = map(result);
        scores[((Number) row.get("index")).intValue()] =
            ((Number) row.get("relevance_score")).doubleValue();
      }
      oracleScores.put(query, scores);
    }
    oracleTokens = new LinkedHashMap<>();
    for (Object entry :
        list(map(read(EVIDENCE.resolve("llama-server-tokens.json"))).get("pairs"))) {
      Map<String, Object> pair = map(entry);
      List<Object> ids = list(pair.get("tokens"));
      int[] tokens = new int[ids.size()];
      for (int index = 0; index < tokens.length; index++) {
        tokens[index] = ((Number) ids.get(index)).intValue();
      }
      oracleTokens
          .computeIfAbsent((String) pair.get("query"), key -> new ArrayList<>())
          .add(tokens);
    }
    assertThat(oracleScores.keySet())
        .containsExactlyElementsOf(queries.stream().map(Query::query).toList());
  }

  @AfterAll
  void close() {
    if (model != null) {
      model.close();
    }
  }

  @Test
  void everyPairsPromptTokensEqualTheServers() {
    var template = templateOf(model);
    for (Query query : queries) {
      for (int index = 0; index < query.documents().size(); index++) {
        int[] ours =
            backend(model)
                .tokenizer()
                .encode(template.pair(query.query(), query.documents().get(index)));
        assertThat(ours)
            .as("%s / document %d", query.query(), index)
            .containsExactly(oracleTokens.get(query.query()).get(index));
      }
    }
  }

  @Test
  void everyScoreIsWithinTheFrozenToleranceAndEveryRankOrderIsTheServers() throws IOException {
    StringBuilder report =
        new StringBuilder("{\"tolerance\":" + SCORE_TOLERANCE + ",\"queries\":[");
    double maximum = 0;
    double total = 0;
    int pairs = 0;
    for (Query query : queries) {
      List<Double> ours = model.scoreAll(query.query(), query.documents());
      double[] oracle = oracleScores.get(query.query());
      report.append(pairs == 0 ? "" : ",").append("{\"query\":").append(quote(query.query()));
      report.append(",\"ours\":").append(ours).append(",\"llamaCpp\":[");
      for (int index = 0; index < oracle.length; index++) {
        double difference = Math.abs(ours.get(index) - oracle[index]);
        maximum = Math.max(maximum, difference);
        total += difference;
        pairs++;
        report.append(index == 0 ? "" : ",").append(oracle[index]);
      }
      report.append("],\"oursOrder\":").append(order(ours)).append(",\"llamaCppOrder\":");
      report.append(order(boxed(oracle))).append('}');
    }
    report.append(
        String.format(
            Locale.ROOT,
            "],\"pairs\":%d,\"maxAbsDiff\":%.9f,\"meanAbsDiff\":%.9f",
            pairs,
            maximum,
            total / pairs));
    report.append(",\"oneShotVersusSplit\":").append(oneShotVersusSplit()).append("}\n");
    String output = System.getProperty("models.qwen3Reranker.report");
    if (output != null) {
      Files.writeString(Path.of(output), report.toString(), StandardCharsets.UTF_8);
    }

    for (Query query : queries) {
      List<Double> ours = model.scoreAll(query.query(), query.documents());
      double[] oracle = oracleScores.get(query.query());
      for (int index = 0; index < oracle.length; index++) {
        assertThat(Math.abs(ours.get(index) - oracle[index]))
            .as(
                "%s / document %d: ours %s, llama.cpp %s",
                query.query(), index, ours.get(index), oracle[index])
            .isLessThanOrEqualTo(SCORE_TOLERANCE);
      }
      assertThat(order(ours)).as(query.query()).isEqualTo(order(boxed(oracle)));
    }
  }

  @Test
  void resumingFromTheQueryPrefixGivesTheBitsOfAFreshSession() {
    for (Query query : queries) {
      List<Double> batched = model.scoreBatch(query.query(), query.documents());
      List<String> reversed = new ArrayList<>(query.documents());
      Collections.reverse(reversed);
      List<Double> reversedScores = model.scoreBatch(query.query(), reversed);
      // Longest document first, so every later resume starts from a session that held more
      // positions than it needs.
      List<Integer> longestFirst = new ArrayList<>();
      for (int index = 0; index < query.documents().size(); index++) {
        longestFirst.add(index);
      }
      longestFirst.sort(
          Comparator.comparingInt((Integer index) -> query.documents().get(index).length())
              .reversed());
      List<Double> longestFirstScores =
          model.scoreBatch(
              query.query(), longestFirst.stream().map(query.documents()::get).toList());

      for (int index = 0; index < query.documents().size(); index++) {
        double fresh = model.score(query.query(), query.documents().get(index));
        long bits = Double.doubleToRawLongBits(fresh);
        int position = index;
        assertThat(Double.doubleToRawLongBits(batched.get(index)))
            .as("batched %d", index)
            .isEqualTo(bits);
        assertThat(
                Double.doubleToRawLongBits(
                    reversedScores.get(query.documents().size() - 1 - index)))
            .as("reversed %d", index)
            .isEqualTo(bits);
        assertThat(
                Double.doubleToRawLongBits(longestFirstScores.get(longestFirst.indexOf(position))))
            .as("longest first %d", index)
            .isEqualTo(bits);
      }
    }
    assertThat(model.unsharedPairs()).as("pairs scored without the shared prefix").isZero();
  }

  /** The frozen set and the two post-hoc probe sets of the #583 review, by name. */
  private static Map<String, Path[]> pairSets() {
    Map<String, Path[]> sets = new LinkedHashMap<>();
    sets.put(
        "frozen",
        new Path[] {EVIDENCE.resolve("pairs.json"), EVIDENCE.resolve("llama-server-tokens.json")});
    for (String probe : List.of("probe", "probe2")) {
      Path directory = EVIDENCE.resolve("posthoc-probe").resolve(probe);
      sets.put(
          probe,
          new Path[] {
            directory.resolve("candidates.json"), directory.resolve("llama-server-tokens.json")
          });
    }
    return sets;
  }

  private static List<Query> queriesOf(Path file) throws IOException {
    List<Query> result = new ArrayList<>();
    for (Object entry : list(map(read(file)).get("queries"))) {
      Map<String, Object> query = map(entry);
      List<String> documents = new ArrayList<>();
      for (Object document : list(query.get("documents"))) {
        documents.add((String) document);
      }
      result.add(new Query((String) query.get("query"), List.copyOf(documents)));
    }
    return result;
  }

  /**
   * The unquantized-reference comparison scores llama-server's token IDs on every arm, which is
   * sound only if ours are the same IDs on the probe sets too.
   */
  @Test
  void theProbeSetsTokenizeExactlyAsTheServerDid() throws IOException {
    var template = templateOf(model);
    for (Map.Entry<String, Path[]> set : pairSets().entrySet()) {
      List<Object> served = list(map(read(set.getValue()[1])).get("pairs"));
      int row = 0;
      for (Query query : queriesOf(set.getValue()[0])) {
        for (String document : query.documents()) {
          Map<String, Object> pair = map(served.get(row++));
          int[] expected =
              list(pair.get("tokens")).stream().mapToInt(t -> ((Number) t).intValue()).toArray();
          assertThat(backend(model).tokenizer().encode(template.pair(query.query(), document)))
              .as("%s: %s", set.getKey(), query.query())
              .containsExactly(expected);
        }
      }
      assertThat(row).as(set.getKey()).isEqualTo(served.size());
    }
  }

  /**
   * The largest |m_ours - m_llama.cpp| this gate accepts on any pair, in logits. Set after the #583
   * review had measured -0.20 to +0.31 on the same comparison, so it is a regression tripwire, not
   * evidence of parity (f32-reference/README.md, rule 3).
   */
  private static final double MARGIN_TRIPWIRE = 0.5;

  /**
   * llama.cpp's margin per pair of one set, {@code ln(P / (1 - P))} from its float32 {@code
   * relevance_score}, keyed by query and document index. A P of exactly 0 or 1 has no finite margin
   * and is left out.
   */
  private static Map<String, Double> llamaMargins(Path rerank) throws IOException {
    Map<String, Double> margins = new LinkedHashMap<>();
    for (Object entry : list(map(read(rerank)).get("queries"))) {
      Map<String, Object> exchange = map(entry);
      String query = (String) map(exchange.get("request")).get("query");
      for (Object result : list(map(exchange.get("response")).get("results"))) {
        Map<String, Object> row = map(result);
        double p = ((Number) row.get("relevance_score")).doubleValue();
        if (p > 0.0 && p < 1.0) {
          margins.put(
              query + "#" + ((Number) row.get("index")).intValue(), Math.log(p / (1.0 - p)));
        }
      }
    }
    return margins;
  }

  /**
   * The yes/no margin of every pair in all three sets, on {@link GgufDecoderRerankingModel#score}'s
   * path: its logistic is the score. Each must be within {@link #MARGIN_TRIPWIRE} of llama.cpp's
   * margin for the same pair. {@code -Dmodels.qwen3Reranker.margins=FILE} writes them, for the
   * unquantized-reference comparison in {@code f32-reference/}.
   */
  @Test
  void everyMarginIsTheLogitOfItsScoreAndWithinTheTripwireOfLlamaCpp() throws IOException {
    StringBuilder report = new StringBuilder("{\"pairs\":[");
    int rows = 0;
    int compared = 0;
    List<String> tripped = new ArrayList<>();
    for (Map.Entry<String, Path[]> set : pairSets().entrySet()) {
      Map<String, Double> llama =
          llamaMargins(set.getValue()[1].resolveSibling("llama-server-rerank.json"));
      for (Query query : queriesOf(set.getValue()[0])) {
        for (int index = 0; index < query.documents().size(); index++) {
          String document = query.documents().get(index);
          double margin = model.margin(query.query(), document);
          double score = 1.0 / (1.0 + Math.exp(-margin));
          Double theirs = llama.get(query.query() + "#" + index);
          if (theirs != null) {
            compared++;
            if (Math.abs(margin - theirs) > MARGIN_TRIPWIRE) {
              tripped.add(
                  String.format(
                      Locale.ROOT,
                      "%s / %s / %d: ours %.4f, llama.cpp %.4f",
                      set.getKey(),
                      query.query(),
                      index,
                      margin,
                      theirs));
            }
          }
          if (set.getKey().equals("frozen")) {
            // Scoring every pair twice doubles the cost; the frozen set is enough to pin that the
            // margin is read on score()'s own path.
            assertThat(score)
                .as("%s %d", query.query(), index)
                .isCloseTo(
                    model.score(query.query(), document),
                    org.assertj.core.api.Assertions.within(1e-12));
          }
          report
              .append(rows++ == 0 ? "" : ",")
              .append("{\"set\":")
              .append(quote(set.getKey()))
              .append(",\"query\":")
              .append(quote(query.query()))
              .append(",\"index\":")
              .append(index)
              .append(",\"margin\":")
              .append(Double.toString(margin))
              .append(",\"score\":")
              .append(Double.toString(score))
              .append('}');
        }
      }
    }
    report.append("]}\n");
    assertThat(rows).isEqualTo(72);
    String output = System.getProperty("models.qwen3Reranker.margins");
    if (output != null) {
      Files.writeString(Path.of(output), report.toString(), StandardCharsets.UTF_8);
    }
    // Every committed llama.cpp score is strictly between 0 and 1, so every pair is compared.
    assertThat(compared).as("pairs with a finite llama.cpp margin").isEqualTo(72);
    assertThat(tripped).as("pairs beyond the %s-logit tripwire", MARGIN_TRIPWIRE).isEmpty();
  }

  @Test
  void realGgufsWithoutTheRankContractAreRefusedAtLoad() {
    Path generator =
        fixture(ModelFixtureRequirement.of("hf://ggml-org/Qwen3-0.6B-GGUF").variant("q4_0"));
    Path embedding =
        fixture(ModelFixtureRequirement.of("hf://Qwen/Qwen3-Embedding-0.6B-GGUF").variant("q8_0"));
    Path bert =
        fixture(
            ModelFixtureRequirement.of("hf://cstr/ms-marco-MiniLM-L-6-v2-GGUF")
                .variant("q4_k_imatrix_g7c_f7"));

    assertThatThrownBy(() -> GgufDecoderRerankingModel.load(generator))
        .as("a qwen3 generator declares no pooling type")
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("no pooling type");
    assertThatThrownBy(() -> GgufDecoderRerankingModel.load(embedding))
        .as("a qwen3 embedder pools by last token (3), not rank (4)")
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("pooling_type must be 4 (rank): 3");
    assertThatThrownBy(() -> GgufDecoderRerankingModel.load(bert))
        .as("a BERT cross-encoder")
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("qwen3 only, not bert");
  }

  @Test
  void aPairLongerThanTheContextIsRefusedAndLeavesTheModelUsable() {
    String query = queries.get(0).query();
    String document = queries.get(0).documents().get(0);
    double before = model.score(query, document);
    int window = backend(model).contextCapacity();
    String huge = "word ".repeat(window + 1024);
    assertThat(backend(model).tokenizer().encode(templateOf(model).pair(query, huge)).length)
        .isGreaterThan(window);

    assertThatThrownBy(() -> model.score(query, huge))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("exceeds context length");
    assertThatThrownBy(() -> model.scoreBatch(query, List.of(document, huge)))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("exceeds context length");

    assertThat(Double.doubleToRawLongBits(model.score(query, document)))
        .isEqualTo(Double.doubleToRawLongBits(before));
    assertThat(model.scoreBatch(query, List.of(document, document)))
        .allSatisfy(
            score ->
                assertThat(Double.doubleToRawLongBits(score))
                    .isEqualTo(Double.doubleToRawLongBits(before)));
  }

  private static Path fixture(ModelFixtureRequirement requirement) {
    return ModelFixtureRegistry.fromClasspath()
        .resolve(requirement)
        .orElseThrow()
        .localPath()
        .orElseThrow();
  }

  /**
   * Whether prefilling the shared part first changes the last hidden state against one prefill of
   * the whole prompt: reported, not asserted.
   */
  private String oneShotVersusSplit() {
    var template = templateOf(model);
    PureJavaBackend backend = backend(model);
    int identical = 0;
    int pairs = 0;
    double maximum = 0;
    for (Query query : queries) {
      int[] prefix = backend.tokenizer().encode(template.prefix(query.query()));
      for (String document : query.documents()) {
        int[] tokens = backend.tokenizer().encode(template.pair(query.query(), document));
        double oneShot;
        try (InferenceSession session = backend.openSession()) {
          oneShot = model.probabilityOfYes(backend.prefillHiddenState(session, tokens, 0));
        }
        double split = model.score(query.query(), document);
        pairs++;
        if (Double.doubleToRawLongBits(oneShot) == Double.doubleToRawLongBits(split)) {
          identical++;
        }
        maximum = Math.max(maximum, Math.abs(oneShot - split));
        assertThat(GgufDecoderRerankingModel.split(prefix, tokens)).isEqualTo(prefix.length - 1);
      }
    }
    return String.format(
        Locale.ROOT,
        "{\"pairs\":%d,\"bitIdentical\":%d,\"maxAbsDiff\":%s}",
        pairs,
        identical,
        Double.toString(maximum));
  }

  private static GgufDecoderRerankingModel.PromptTemplate templateOf(GgufDecoderRerankingModel m) {
    return m.template();
  }

  private static PureJavaBackend backend(GgufDecoderRerankingModel m) {
    return m.backend();
  }

  private static List<Integer> order(List<Double> scores) {
    List<Integer> order = new ArrayList<>();
    for (int index = 0; index < scores.size(); index++) {
      order.add(index);
    }
    order.sort(
        Comparator.comparingDouble((Integer index) -> scores.get(index))
            .reversed()
            .thenComparingInt(index -> index));
    return order;
  }

  private static List<Double> boxed(double[] values) {
    List<Double> boxed = new ArrayList<>();
    for (double value : values) {
      boxed.add(value);
    }
    return boxed;
  }

  private static String quote(String text) {
    return "\"" + text.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
  }

  @SuppressWarnings("unchecked")
  private static Map<String, Object> map(Object value) {
    return (Map<String, Object>) value;
  }

  @SuppressWarnings("unchecked")
  private static List<Object> list(Object value) {
    return (List<Object>) value;
  }

  private static Object read(Path file) throws IOException {
    try (JsonParser parser = new JsonFactory().createParser(file.toFile())) {
      parser.nextToken();
      return value(parser);
    }
  }

  private static Object value(JsonParser parser) throws IOException {
    JsonToken token = parser.currentToken();
    switch (token) {
      case START_OBJECT -> {
        Map<String, Object> object = new LinkedHashMap<>();
        while (parser.nextToken() != JsonToken.END_OBJECT) {
          String name = parser.currentName();
          parser.nextToken();
          object.put(name, value(parser));
        }
        return object;
      }
      case START_ARRAY -> {
        List<Object> array = new ArrayList<>();
        while (parser.nextToken() != JsonToken.END_ARRAY) {
          array.add(value(parser));
        }
        return array;
      }
      case VALUE_STRING -> {
        return parser.getText();
      }
      case VALUE_NUMBER_INT -> {
        return parser.getLongValue();
      }
      case VALUE_NUMBER_FLOAT -> {
        return parser.getDoubleValue();
      }
      case VALUE_TRUE, VALUE_FALSE -> {
        return parser.getBooleanValue();
      }
      case VALUE_NULL -> {
        return null;
      }
      default -> throw new IOException("unexpected JSON token " + token);
    }
  }
}
