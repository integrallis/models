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
package com.integrallis.models.bench.pools;

import com.integrallis.models.backend.purejava.SafetensorsRerankingModel;
import java.util.List;
import java.util.concurrent.TimeUnit;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Warmup;

/**
 * Pair and six-document batch scoring through the pure-Java DeBERTa-v2 reranker, whose pool {@code
 * models.deberta.threads} sizes (#481). The fixture texts are the mxbai qualification's.
 */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 5)
@Measurement(iterations = 5, time = 10)
@Fork(3)
@State(Scope.Benchmark)
public class DebertaRerankerPoolBenchmark {

  static final String QUERY = "What is the population of Berlin?";
  static final List<String> DOCUMENTS =
      List.of(
          "Berlin has a population of about 3.7 million people.",
          "The Eiffel Tower is located in Paris.",
          "Berlin is well known for its museums and its metropolitan area of about six million"
              + " people.",
          "Domestic cats sleep for a large part of the day.",
          "New York City had an estimated population of 8,804,190 in 2020.",
          "The Berlin Wall divided the city from 1961 until 1989.");

  @Param({PoolArm.DEFAULT, PoolArm.LEGACY})
  public String arm;

  private SafetensorsRerankingModel model;

  @Setup(Level.Trial)
  public void load() {
    PoolArm.apply("deberta-reranker", "models.deberta.threads", arm, PoolArm.legacyLeaveTwo());
    model = SafetensorsRerankingModel.load(PoolArm.requiredPath("models.bench.rerankerDirectory"));
  }

  @TearDown(Level.Trial)
  public void close() {
    model.close();
  }

  @Benchmark
  public double pair() {
    return model.score(QUERY, DOCUMENTS.get(0));
  }

  @Benchmark
  public List<Double> batchOfSix() {
    return model.scoreAll(QUERY, DOCUMENTS);
  }
}
