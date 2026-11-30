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

import com.integrallis.models.api.SchemaClassificationModel;
import com.integrallis.models.backend.nativekernel.RustGlinerClassificationModel;
import java.io.IOException;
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
 * One schema classification through GLiNER's native DeBERTa kernels, whose pool {@code
 * models.deberta.threads} sizes (#481). The request is the one in the GLiNER guide.
 */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 5)
@Measurement(iterations = 5, time = 10)
@Fork(3)
@State(Scope.Benchmark)
public class GlinerPoolBenchmark {

  private static final SchemaClassificationModel.Request REQUEST =
      new SchemaClassificationModel.Request(
          "My package never arrived. Where is it?",
          List.of(
              new SchemaClassificationModel.Task(
                  "intent",
                  List.of(
                      new SchemaClassificationModel.Label("refund request"),
                      new SchemaClassificationModel.Label("shipping question"),
                      new SchemaClassificationModel.Label("other")),
                  false,
                  0.5)));

  @Param({PoolArm.DEFAULT, PoolArm.LEGACY})
  public String arm;

  private RustGlinerClassificationModel model;

  @Setup(Level.Trial)
  public void load() throws IOException {
    PoolArm.apply("gliner", "models.deberta.threads", arm, PoolArm.legacyLeaveTwo());
    model =
        RustGlinerClassificationModel.load(
            PoolArm.requiredPath("models.bench.glinerSnapshot"),
            PoolArm.requiredPath("models.native.kernels.library"));
  }

  @TearDown(Level.Trial)
  public void close() {
    model.close();
  }

  @Benchmark
  public List<SchemaClassificationModel.Result> classify() {
    return model.classify(REQUEST);
  }
}
