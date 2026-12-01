/*
 * Copyright 2026 Integrallis Software, LLC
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

/**
 * Replica cache state for KV-aware placement among replicas of one chosen model (#397).
 *
 * <p>{@code ReplicaCacheWorker} serves requests on one replica, validates and pins the state it
 * reuses, and publishes lifecycle events; {@code ReplicaCacheIndex} turns those events into a
 * bounded map of resident prefix blocks that gives no credit for unknown, stale or expired state;
 * {@code ReplicaPlacement} combines that evidence with pending work. Everything here is opt-in and
 * the default router does not use it. Model choice stays with {@code ModelRouter}; moving KV state
 * between replicas is not done here.
 */
package com.integrallis.models.router.cache;
