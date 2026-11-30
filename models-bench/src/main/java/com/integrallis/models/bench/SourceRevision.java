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

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.TimeUnit;

/**
 * The source tree a report was produced from: commit and whether the tree had local changes.
 *
 * <p>Recorded in the report body: the session-replay and decode-churn reports carry it so a number
 * can be traced to its code from the report alone. Enforcement is not here: both commands refuse a
 * dirty tree and write the full {@link RunProvenance} meta record beside the report (#477).
 *
 * @param gitCommit {@code git rev-parse HEAD} in the working directory, or null outside git
 * @param dirty whether {@code git status --porcelain} reported changes, or null outside git
 */
record SourceRevision(String gitCommit, Boolean dirty) {

  static SourceRevision capture() {
    String commit = git(List.of("git", "rev-parse", "HEAD"));
    if (commit == null) {
      return new SourceRevision(null, null);
    }
    String status = git(List.of("git", "status", "--porcelain"));
    return new SourceRevision(commit.strip(), status == null ? null : !status.isBlank());
  }

  private static String git(List<String> command) {
    try {
      Process process =
          new ProcessBuilder(command).redirectError(ProcessBuilder.Redirect.DISCARD).start();
      byte[] output = process.getInputStream().readAllBytes();
      if (!process.waitFor(30, TimeUnit.SECONDS) || process.exitValue() != 0) {
        return null;
      }
      return new String(output, StandardCharsets.UTF_8);
    } catch (IOException unavailable) {
      return null;
    } catch (InterruptedException interrupted) {
      Thread.currentThread().interrupt();
      return null;
    }
  }
}
