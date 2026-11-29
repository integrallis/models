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
package com.integrallis.models.bench;

import java.util.List;

/** Machine-readable comparison of backends using identical model bytes and controls. */
public record ComparisonReport(
    int schemaVersion,
    String createdAt,
    String modelId,
    String artifactSha256,
    long artifactSizeBytes,
    BenchmarkRun run,
    BenchmarkEnvironment environment,
    List<BackendComparison> backends,
    LogitParity logitParity) {

  /**
   * The Models row's next-token logit parity against llama.cpp, from {@code logit-compare} (#477):
   * reported beside the SHA-256 output match, with a size for every row. Null when not supplied.
   */
  public record LogitParity(
      int records,
      int sequences,
      double top1Agreement,
      double exactSequenceRate,
      double klMean,
      double klMedian,
      double klP99,
      double klMax,
      double nllChangeMean,
      List<String> failures) {
    public LogitParity {
      failures = List.copyOf(failures);
    }
  }

  public ComparisonReport {
    backends = List.copyOf(backends);
  }

  @Override
  public List<BackendComparison> backends() {
    return List.copyOf(backends);
  }
}
