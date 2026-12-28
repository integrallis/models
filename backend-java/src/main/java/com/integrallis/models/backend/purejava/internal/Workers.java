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
package com.integrallis.models.backend.purejava.internal;

import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;

/**
 * Waits for the workers of one split computation.
 *
 * <p>The workers write into buffers that the next call uses again, so the caller must not leave
 * before the last of them has finished: neither when it is interrupted nor when one worker fails.
 * An interrupt is kept in the thread's interrupt status, as the vectors GGUF executor does.
 *
 * <p>Internal backend infrastructure; not a public API.
 */
public final class Workers {

  private Workers() {}

  /** Waits until every thread has ended. */
  public static void join(Thread[] threads) {
    boolean interrupted = false;
    for (Thread thread : threads) {
      while (thread.isAlive()) {
        try {
          thread.join();
        } catch (InterruptedException e) {
          interrupted = true;
        }
      }
    }
    if (interrupted) {
      Thread.currentThread().interrupt();
    }
  }

  /** Waits until every task has ended, then throws what the first failed one threw. */
  public static void join(List<Future<?>> tasks) {
    boolean interrupted = false;
    Throwable failure = null;
    for (Future<?> task : tasks) {
      boolean ended = false;
      while (!ended) {
        try {
          task.get();
          ended = true;
        } catch (InterruptedException e) {
          interrupted = true;
        } catch (ExecutionException e) {
          failure = failure == null ? e.getCause() : failure;
          ended = true;
        }
      }
    }
    if (interrupted) {
      Thread.currentThread().interrupt();
    }
    if (failure instanceof RuntimeException runtime) {
      throw runtime;
    }
    if (failure instanceof Error error) {
      throw error;
    }
    if (failure != null) {
      throw new IllegalStateException("A worker failed", failure);
    }
  }
}
