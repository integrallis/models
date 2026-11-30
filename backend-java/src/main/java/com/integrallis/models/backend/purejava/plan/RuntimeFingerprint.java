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
package com.integrallis.models.backend.purejava.plan;

import com.integrallis.models.backend.purejava.internal.ComputeThreads;
import com.integrallis.vectors.core.VectorRuntimeCapabilities;
import com.integrallis.vectors.core.VectorUtil;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/** Stable runtime properties used to select a pure-Java execution plan. */
public record RuntimeFingerprint(
    String javaVersion,
    String vmName,
    String vmVendor,
    String vmVersion,
    String compiler,
    String osName,
    String architecture,
    String cpuModel,
    String vectorProvider,
    boolean vectorApi,
    int preferredVectorBits,
    int vectorBits,
    boolean fastVectorFma,
    boolean fastScalarFma,
    boolean sve,
    boolean q4ShortPairwiseSupported,
    boolean q4UnsignedPairwiseSupported,
    boolean ggufParallel,
    String ggufExecutor,
    int ggufThreads,
    int ggufChunksPerThread,
    int processors) {

  /**
   * Executors that retain one publication across an ordered multi-stage plan.
   *
   * <p>The staged plans ask the GGUF executor to run several dependent stages under a single
   * publication. An executor that does not implement that falls back to running the plan serially,
   * which is correct and much slower, so the staged optimisations are only worth planning on one
   * that does.
   *
   * <p>**This set is the one place in the planner that knows executor names.** Eight call sites
   * used to compare against the literal "persistent" each, and when the vectors default became
   * "countdown" in 0.1.33 every staged optimisation silently turned itself off -- caught by the
   * build rather than in production, but only because the version pin held it back. The capability
   * is what the planner cares about; the names are an implementation detail that belongs behind one
   * predicate, and the next executor is added here and nowhere else.
   */
  private static final java.util.Set<String> STAGE_SHARING_EXECUTORS =
      java.util.Set.of("persistent", "countdown");

  /** Whether this runtime's GGUF executor retains one publication across ordered stages. */
  public boolean sharesStagePublication() {
    return STAGE_SHARING_EXECUTORS.contains(ggufExecutor);
  }

  public RuntimeFingerprint {
    javaVersion = requireText(javaVersion, "javaVersion");
    vmName = requireText(vmName, "vmName");
    vmVendor = requireText(vmVendor, "vmVendor");
    vmVersion = requireText(vmVersion, "vmVersion");
    compiler = requireText(compiler, "compiler");
    osName = requireText(osName, "osName");
    architecture = requireText(architecture, "architecture");
    cpuModel = requireText(cpuModel, "cpuModel");
    vectorProvider = requireText(vectorProvider, "vectorProvider");
    if (preferredVectorBits <= 0) {
      throw new IllegalArgumentException("preferredVectorBits must be > 0");
    }
    if (vectorBits < 0) {
      throw new IllegalArgumentException("vectorBits must be >= 0");
    }
    if (vectorApi != (vectorBits > 0)) {
      throw new IllegalArgumentException("vectorApi and vectorBits disagree");
    }
    ggufExecutor = requireText(ggufExecutor, "ggufExecutor");
    if (ggufThreads <= 0 || ggufChunksPerThread <= 0) {
      throw new IllegalArgumentException("GGUF thread and chunk counts must be > 0");
    }
    if (processors <= 0) {
      throw new IllegalArgumentException("processors must be > 0");
    }
  }

  RuntimeFingerprint(
      String javaVersion,
      String vmName,
      String vmVendor,
      String vmVersion,
      String compiler,
      String osName,
      String architecture,
      int vectorBits,
      int processors) {
    this(
        javaVersion,
        vmName,
        vmVendor,
        vmVersion,
        compiler,
        osName,
        architecture,
        "unknown",
        vectorBits > 0 ? "test-vector" : "test-scalar",
        vectorBits > 0,
        Math.max(64, vectorBits),
        vectorBits,
        false,
        false,
        false,
        vectorBits >= 256,
        vectorBits >= 256,
        true,
        "persistent",
        processors,
        2,
        processors);
  }

  RuntimeFingerprint(
      String javaVersion,
      String vmName,
      String vmVendor,
      String vmVersion,
      String compiler,
      String osName,
      String architecture,
      String cpuModel,
      int vectorBits,
      int processors) {
    this(
        javaVersion,
        vmName,
        vmVendor,
        vmVersion,
        compiler,
        osName,
        architecture,
        cpuModel,
        vectorBits > 0 ? "test-vector" : "test-scalar",
        vectorBits > 0,
        Math.max(64, vectorBits),
        vectorBits,
        false,
        false,
        false,
        vectorBits >= 256,
        vectorBits >= 256,
        true,
        "persistent",
        processors,
        2,
        processors);
  }

  /** Captures properties without running a startup performance probe. */
  public static RuntimeFingerprint capture() {
    Map<String, String> properties = new LinkedHashMap<>();
    for (String name : System.getProperties().stringPropertyNames()) {
      properties.put(name, System.getProperty(name));
    }
    VectorRuntimeCapabilities vectors = VectorUtil.runtimeCapabilities();
    return from(properties, vectors, ComputeThreads.logicalProcessors());
  }

  static RuntimeFingerprint from(Map<String, String> properties, int vectorBits, int processors) {
    Objects.requireNonNull(properties, "properties");
    String vmName = property(properties, "java.vm.name");
    String vmVendor = property(properties, "java.vm.vendor");
    String vmVersion = property(properties, "java.vm.version");
    String runtimeName = properties.getOrDefault("java.runtime.name", "");
    String compiler = compiler(vmName, vmVendor, vmVersion, runtimeName);
    return new RuntimeFingerprint(
        property(properties, "java.version"),
        vmName,
        vmVendor,
        vmVersion,
        compiler,
        property(properties, "os.name"),
        property(properties, "os.arch"),
        cpuModel(properties),
        vectorBits,
        processors);
  }

  private static RuntimeFingerprint from(
      Map<String, String> properties, VectorRuntimeCapabilities vectors, int processors) {
    Objects.requireNonNull(properties, "properties");
    Objects.requireNonNull(vectors, "vectors");
    String vmName = property(properties, "java.vm.name");
    String vmVendor = property(properties, "java.vm.vendor");
    String vmVersion = property(properties, "java.vm.version");
    String runtimeName = properties.getOrDefault("java.runtime.name", "");
    return new RuntimeFingerprint(
        property(properties, "java.version"),
        vmName,
        vmVendor,
        vmVersion,
        compiler(vmName, vmVendor, vmVersion, runtimeName),
        property(properties, "os.name"),
        property(properties, "os.arch"),
        cpuModel(properties),
        vectors.providerName(),
        vectors.vectorApi(),
        vectors.preferredVectorBits(),
        vectors.activeVectorBits(),
        vectors.fastVectorFma(),
        vectors.fastScalarFma(),
        vectors.sve(),
        vectors.q4ShortPairwiseSupported(),
        vectors.q4UnsignedPairwiseSupported(),
        vectors.ggufParallel(),
        vectors.ggufExecutor(),
        vectors.ggufThreads(),
        vectors.ggufChunksPerThread(),
        processors);
  }

  /** Returns the backend-neutral diagnostic representation. */
  public Map<String, String> asEnvironment() {
    Map<String, String> environment = new LinkedHashMap<>();
    environment.put("java-version", javaVersion);
    environment.put("java-feature", Integer.toString(Runtime.Version.parse(javaVersion).feature()));
    environment.put("vm-name", vmName);
    environment.put("vm-vendor", vmVendor);
    environment.put("vm-version", vmVersion);
    environment.put("compiler", compiler);
    environment.put("os", osName);
    environment.put("architecture", architecture);
    environment.put("cpu-model", cpuModel);
    environment.put("vector-provider", vectorProvider);
    environment.put("vector-api", Boolean.toString(vectorApi));
    environment.put("preferred-vector-bits", Integer.toString(preferredVectorBits));
    environment.put("active-vector-bits", Integer.toString(vectorBits));
    environment.put("fast-vector-fma", Boolean.toString(fastVectorFma));
    environment.put("fast-scalar-fma", Boolean.toString(fastScalarFma));
    environment.put("q4-short-pairwise-supported", Boolean.toString(q4ShortPairwiseSupported));
    environment.put(
        "q4-unsigned-pairwise-supported", Boolean.toString(q4UnsignedPairwiseSupported));
    environment.put("sve", Boolean.toString(sve));
    environment.put("gguf-parallel", Boolean.toString(ggufParallel));
    environment.put("gguf-executor", ggufExecutor);
    environment.put("gguf-threads", Integer.toString(ggufThreads));
    environment.put("gguf-chunks-per-thread", Integer.toString(ggufChunksPerThread));
    environment.put("processors", Integer.toString(processors));
    return Map.copyOf(environment);
  }

  private static String compiler(
      String vmName, String vmVendor, String vmVersion, String runtimeName) {
    String identity =
        String.join(" ", vmName, vmVendor, vmVersion, runtimeName).toLowerCase(Locale.ROOT);
    if (identity.contains("graal")) {
      return "graal-jvmci";
    }
    if (identity.contains("openj9")) {
      return "openj9";
    }
    return "hotspot-c2";
  }

  private static String property(Map<String, String> properties, String name) {
    return requireText(properties.get(name), name);
  }

  private static String cpuModel(Map<String, String> properties) {
    String configured = properties.get("models.runtime.cpuModel");
    if (configured != null && !configured.isBlank()) {
      return configured.trim();
    }
    if (!"linux".equalsIgnoreCase(properties.get("os.name"))) {
      return "unknown";
    }
    try (var lines = Files.lines(Path.of("/proc/cpuinfo"))) {
      return lines
          .filter(line -> line.regionMatches(true, 0, "model name", 0, "model name".length()))
          .map(line -> line.split(":", 2))
          .filter(parts -> parts.length == 2 && !parts[1].isBlank())
          .map(parts -> parts[1].trim())
          .findFirst()
          .orElse("unknown");
    } catch (IOException | SecurityException ignored) {
      return "unknown";
    }
  }

  private static String requireText(String value, String name) {
    if (value == null || value.isBlank()) {
      throw new IllegalArgumentException(name + " must not be blank");
    }
    return value.trim();
  }
}
