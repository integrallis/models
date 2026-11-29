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

import java.time.Duration;
import java.util.Objects;

/** Runtime and conversation-continuity controls for adaptive routing. */
public final class AdaptiveRoutingOptions {
  private final Duration sessionIdleTimeout;
  private final int maximumSessions;
  private final int minimumTurnsBeforeSwitch;
  private final double switchMargin;
  private final double cacheAffinityWeight;
  private final double residencyWeight;
  private final double loadWeight;
  private final double feedbackWeight;
  private final int consecutiveFailuresBeforeCooldown;
  private final Duration failureCooldown;
  private final boolean toolLoopHardLock;
  private final boolean nonPortableContextHardLock;
  private final double prefillTimeWeight;
  private final Duration calibrationMaxAge;
  private final Duration reservationTimeout;

  private AdaptiveRoutingOptions(Builder builder) {
    this.sessionIdleTimeout = builder.sessionIdleTimeout;
    this.maximumSessions = builder.maximumSessions;
    this.minimumTurnsBeforeSwitch = builder.minimumTurnsBeforeSwitch;
    this.switchMargin = builder.switchMargin;
    this.cacheAffinityWeight = builder.cacheAffinityWeight;
    this.residencyWeight = builder.residencyWeight;
    this.loadWeight = builder.loadWeight;
    this.feedbackWeight = builder.feedbackWeight;
    this.consecutiveFailuresBeforeCooldown = builder.consecutiveFailuresBeforeCooldown;
    this.failureCooldown = builder.failureCooldown;
    this.toolLoopHardLock = builder.toolLoopHardLock;
    this.nonPortableContextHardLock = builder.nonPortableContextHardLock;
    this.prefillTimeWeight = builder.prefillTimeWeight;
    this.calibrationMaxAge = builder.calibrationMaxAge;
    this.reservationTimeout = builder.reservationTimeout;
  }

  /** Returns production-oriented defaults with bounded state and conservative switching. */
  public static AdaptiveRoutingOptions defaults() {
    return builder().build();
  }

  /** Starts an options builder. */
  public static Builder builder() {
    return new Builder();
  }

  public Duration sessionIdleTimeout() {
    return sessionIdleTimeout;
  }

  public int maximumSessions() {
    return maximumSessions;
  }

  public int minimumTurnsBeforeSwitch() {
    return minimumTurnsBeforeSwitch;
  }

  public double switchMargin() {
    return switchMargin;
  }

  public double cacheAffinityWeight() {
    return cacheAffinityWeight;
  }

  public double residencyWeight() {
    return residencyWeight;
  }

  public double loadWeight() {
    return loadWeight;
  }

  public double feedbackWeight() {
    return feedbackWeight;
  }

  public int consecutiveFailuresBeforeCooldown() {
    return consecutiveFailuresBeforeCooldown;
  }

  public Duration failureCooldown() {
    return failureCooldown;
  }

  public boolean toolLoopHardLock() {
    return toolLoopHardLock;
  }

  public boolean nonPortableContextHardLock() {
    return nonPortableContextHardLock;
  }

  /**
   * Returns the weight of the experimental estimated-time ranking; zero, the default, disables it.
   *
   * <p>When positive, every eligible destination is charged its estimated time to first token in
   * milliseconds: pending work already assigned to it plus its uncached prompt tokens times its own
   * measured prefill rate. When every eligible destination has a fresh measurement, that estimate
   * replaces the token-count cache-affinity and queue-depth terms. When any lacks one, the decision
   * keeps the existing terms (counting in-flight assignments as queue depth) and reports the
   * missing estimates as unknown. It stays opt-in until real multi-turn qualification decides it.
   */
  public double prefillTimeWeight() {
    return prefillTimeWeight;
  }

  /** Returns how long a measured prefill rate stays usable before it is treated as unknown. */
  public Duration calibrationMaxAge() {
    return calibrationMaxAge;
  }

  /** Returns how long an unreleased work reservation is counted before it is dropped as stale. */
  public Duration reservationTimeout() {
    return reservationTimeout;
  }

  /** Fluent builder. */
  public static final class Builder {
    private Duration sessionIdleTimeout = Duration.ofMinutes(5);
    private int maximumSessions = 1_024;
    private int minimumTurnsBeforeSwitch = 1;
    private double switchMargin = 0.05;
    private double cacheAffinityWeight = 0.20;
    private double residencyWeight = 0.05;
    private double loadWeight = 0.10;
    private double feedbackWeight = 0.20;
    private int consecutiveFailuresBeforeCooldown = 3;
    private Duration failureCooldown = Duration.ofSeconds(30);
    private boolean toolLoopHardLock = true;
    private boolean nonPortableContextHardLock = true;
    private double prefillTimeWeight;
    private Duration calibrationMaxAge = Duration.ofMinutes(10);
    private Duration reservationTimeout = Duration.ofMinutes(5);

    private Builder() {}

    /** Enables the experimental estimated-time ranking; see {@link #prefillTimeWeight()}. */
    public Builder prefillTimeWeight(double value) {
      this.prefillTimeWeight = requireWeight(value, "prefillTimeWeight");
      return this;
    }

    public Builder calibrationMaxAge(Duration value) {
      this.calibrationMaxAge = requirePositive(value, "calibrationMaxAge");
      return this;
    }

    public Builder reservationTimeout(Duration value) {
      this.reservationTimeout = requirePositive(value, "reservationTimeout");
      return this;
    }

    private static Duration requirePositive(Duration value, String field) {
      Objects.requireNonNull(value, field);
      if (value.isNegative() || value.isZero()) {
        throw new IllegalArgumentException(field + " must be positive");
      }
      return value;
    }

    public Builder sessionIdleTimeout(Duration value) {
      this.sessionIdleTimeout = requireDuration(value, "sessionIdleTimeout");
      return this;
    }

    public Builder maximumSessions(int value) {
      if (value < 1) {
        throw new IllegalArgumentException("maximumSessions must be positive");
      }
      this.maximumSessions = value;
      return this;
    }

    public Builder minimumTurnsBeforeSwitch(int value) {
      if (value < 0) {
        throw new IllegalArgumentException("minimumTurnsBeforeSwitch must not be negative");
      }
      this.minimumTurnsBeforeSwitch = value;
      return this;
    }

    public Builder switchMargin(double value) {
      this.switchMargin = requireWeight(value, "switchMargin");
      return this;
    }

    public Builder cacheAffinityWeight(double value) {
      this.cacheAffinityWeight = requireWeight(value, "cacheAffinityWeight");
      return this;
    }

    public Builder residencyWeight(double value) {
      this.residencyWeight = requireWeight(value, "residencyWeight");
      return this;
    }

    public Builder loadWeight(double value) {
      this.loadWeight = requireWeight(value, "loadWeight");
      return this;
    }

    public Builder feedbackWeight(double value) {
      if (!Double.isFinite(value) || value <= 0 || value > 1) {
        throw new IllegalArgumentException("feedbackWeight must be within (0, 1]");
      }
      this.feedbackWeight = value;
      return this;
    }

    public Builder consecutiveFailuresBeforeCooldown(int value) {
      if (value < 1) {
        throw new IllegalArgumentException("consecutiveFailuresBeforeCooldown must be positive");
      }
      this.consecutiveFailuresBeforeCooldown = value;
      return this;
    }

    public Builder failureCooldown(Duration value) {
      this.failureCooldown = requireDuration(value, "failureCooldown");
      return this;
    }

    public Builder toolLoopHardLock(boolean value) {
      this.toolLoopHardLock = value;
      return this;
    }

    public Builder nonPortableContextHardLock(boolean value) {
      this.nonPortableContextHardLock = value;
      return this;
    }

    public AdaptiveRoutingOptions build() {
      return new AdaptiveRoutingOptions(this);
    }

    private static Duration requireDuration(Duration value, String field) {
      Objects.requireNonNull(value, field);
      if (value.isNegative()) {
        throw new IllegalArgumentException(field + " must not be negative");
      }
      return value;
    }

    private static double requireWeight(double value, String field) {
      if (!Double.isFinite(value) || value < 0) {
        throw new IllegalArgumentException(field + " must be finite and non-negative");
      }
      return value;
    }
  }
}
