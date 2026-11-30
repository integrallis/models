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

import com.integrallis.models.backend.nativekernel.RustGgufBatchedMatrixKernel;
import com.integrallis.models.backend.purejava.GgufEmbeddingBackend;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import java.io.IOException;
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
 * One embedding through the bidirectional encoder pass ({@code EncoderForwardPass}), whose pool
 * {@code models.encoder.threads} sizes (#481).
 *
 * <p>Only bidirectional GGUF embedders reach that pass -- EmbeddingGemma does, a causal last-token
 * embedder such as Qwen3-Embedding does not -- so the model must be one of the former. The native
 * matrix kernel is opened exactly as {@code openBundled()} opens it, from an explicit library path,
 * so both arms share the same kernel pool.
 */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 5)
@Measurement(iterations = 5, time = 10)
@Fork(3)
@State(Scope.Benchmark)
public class EmbeddingEncoderPoolBenchmark {

  private static final String SENTENCE =
      "Embedding throughput depends on how many positions run at once in each layer. ";

  @Param({PoolArm.DEFAULT, PoolArm.LEGACY})
  public String arm;

  /** Repetitions of a fourteen-word sentence: short, medium and long inputs. */
  @Param({"2", "8", "32"})
  public int sentences;

  private RustGgufBatchedMatrixKernel kernel;
  private PureJavaBackend backend;
  private GgufEmbeddingBackend embedding;
  private String text;

  @Setup(Level.Trial)
  public void load() throws IOException {
    PoolArm.apply("encoder", "models.encoder.threads", arm, PoolArm.legacyProcessorCount());
    kernel =
        RustGgufBatchedMatrixKernel.open(PoolArm.requiredPath("models.native.kernels.library"));
    backend = PureJavaBackend.load(PoolArm.requiredPath("models.bench.embeddingModel"), kernel);
    if (!backend.supportsSequenceEmbedding()) {
      throw new IllegalStateException(
          "models.bench.embeddingModel must be a bidirectional embedder (EncoderForwardPass)");
    }
    embedding = GgufEmbeddingBackend.builder(backend).normalize(true).build();
    text = SENTENCE.repeat(sentences);
  }

  @TearDown(Level.Trial)
  public void close() throws Exception {
    embedding.close();
    backend.close();
    kernel.close();
  }

  @Benchmark
  public float[] embedOne() {
    return embedding.embed(text);
  }
}
