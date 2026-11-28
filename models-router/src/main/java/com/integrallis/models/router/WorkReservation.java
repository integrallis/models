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
package com.integrallis.models.router;

import java.time.Instant;
import java.util.Objects;
import java.util.OptionalDouble;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Work charged to a destination the moment it was chosen, so concurrent decisions see it.
 *
 * <p>Release it when the routed call completes, fails or is cancelled. Releasing is idempotent. A
 * reservation nobody releases stops counting after {@link
 * AdaptiveRoutingOptions#reservationTimeout()}.
 */
public final class WorkReservation implements AutoCloseable {
  private final String modelId;
  private final OptionalDouble estimatedMillis;
  private final Instant created;
  private final Runnable onRelease;
  private final AtomicBoolean released = new AtomicBoolean();

  WorkReservation(
      String modelId, OptionalDouble estimatedMillis, Instant created, Runnable onRelease) {
    this.modelId = Objects.requireNonNull(modelId, "modelId");
    this.estimatedMillis = Objects.requireNonNull(estimatedMillis, "estimatedMillis");
    this.created = Objects.requireNonNull(created, "created");
    this.onRelease = Objects.requireNonNull(onRelease, "onRelease");
  }

  public String modelId() {
    return modelId;
  }

  /** Returns the estimated time this work occupies its destination, when it could be estimated. */
  public OptionalDouble estimatedMillis() {
    return estimatedMillis;
  }

  Instant created() {
    return created;
  }

  /** Returns whether this reservation has been released. */
  public boolean released() {
    return released.get();
  }

  /** Stops charging this work to its destination. */
  public void release() {
    if (released.compareAndSet(false, true)) {
      onRelease.run();
    }
  }

  @Override
  public void close() {
    release();
  }
}
