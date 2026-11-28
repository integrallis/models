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
package com.integrallis.models.backend.nativekernel;

import com.integrallis.models.api.BackendConfiguration;
import com.integrallis.models.api.BackendDiagnostics;
import com.integrallis.models.api.GroupedDecisionBackend;
import com.integrallis.models.api.InferenceSession;
import com.integrallis.models.api.LogitBatch;
import com.integrallis.models.api.ModelMetadata;
import com.integrallis.models.api.OptimizationDecision;
import com.integrallis.models.api.OptimizationStatus;
import com.integrallis.models.api.PortablePrefixCapabilities;
import com.integrallis.models.api.PortablePrefixInferenceBackend;
import com.integrallis.models.api.ResumableInferenceBackend;
import com.integrallis.models.api.SharedInferencePrefix;
import com.integrallis.models.api.SpeculativeInferenceBackend;
import com.integrallis.models.api.Tokenizer;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.backend.purejava.diagnostics.PerformanceCliffs;
import com.integrallis.models.backend.purejava.plan.PureJavaExecutionPlan;
import com.integrallis.vectors.core.VectorUtil;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * GGUF backend that keeps transformer execution in Java and delegates eligible operations to
 * Models-owned Rust kernels through FFM.
 */
public final class RustFfmBackend
    implements GroupedDecisionBackend,
        ResumableInferenceBackend,
        SpeculativeInferenceBackend,
        PortablePrefixInferenceBackend {
  public static final String LIBRARY_PATH_PROPERTY = "models.native.kernels.library";
  public static final String LIBRARY_PATH_ENV = "MODELS_NATIVE_KERNELS_LIBRARY";
  public static final String PLAN_VERSION = "rust-ffm-v14";

  /** The recorded decision this backend's grouping break-even turns on. */
  private static final String NATIVE_DECODE_ENVIRONMENT_KEY = "native-quantized-decode";

  private final PureJavaBackend delegate;
  private final BackendDiagnostics diagnostics;
  private final Path portableLibrary;
  private volatile String portableIdentity;

  RustFfmBackend(PureJavaBackend delegate, BackendDiagnostics diagnostics) {
    this(delegate, diagnostics, null);
  }

  RustFfmBackend(PureJavaBackend delegate, BackendDiagnostics diagnostics, Path library) {
    this.delegate = Objects.requireNonNull(delegate, "delegate");
    this.diagnostics = Objects.requireNonNull(diagnostics, "diagnostics");
    this.portableLibrary = library;
  }

  /** Loads a model using the native library configured by a system property or environment. */
  public static RustFfmBackend load(Path modelPath) {
    return load(modelPath, BackendConfiguration.empty());
  }

  /** Loads a model with registry-neutral, artifact-qualified recommendations. */
  public static RustFfmBackend load(Path modelPath, BackendConfiguration backendConfiguration) {
    String configured = System.getProperty(LIBRARY_PATH_PROPERTY);
    if (configured == null || configured.isBlank()) {
      configured = System.getenv(LIBRARY_PATH_ENV);
    }
    if (configured == null || configured.isBlank()) {
      return load(modelPath, BundledNativeKernelLibrary.resolve(), backendConfiguration);
    }
    return load(modelPath, Path.of(configured), backendConfiguration);
  }

  /** Loads a model with an explicit Models native-kernel platform library. */
  public static RustFfmBackend load(Path modelPath, Path libraryPath) {
    return load(modelPath, libraryPath, BackendConfiguration.empty());
  }

  /** Loads a model with an explicit native library and artifact-qualified recommendations. */
  public static RustFfmBackend load(
      Path modelPath, Path libraryPath, BackendConfiguration backendConfiguration) {
    Objects.requireNonNull(modelPath, "modelPath");
    Objects.requireNonNull(libraryPath, "libraryPath");
    Objects.requireNonNull(backendConfiguration, "backendConfiguration");
    NativeKernelSettings settings =
        NativeKernelSettings.fromSystemProperties(backendConfiguration.recommendations());
    RustGgufBatchedMatrixKernel kernel = RustGgufBatchedMatrixKernel.open(libraryPath, settings);
    PureJavaBackend engine = PureJavaBackend.load(modelPath, backendConfiguration, kernel);
    try {
      return new RustFfmBackend(
          engine,
          diagnostics(engine.diagnostics(), kernel, settings.ignoredRemovedSettings()),
          libraryPath);
    } catch (RuntimeException | Error failure) {
      try {
        engine.close();
      } catch (RuntimeException | Error closeFailure) {
        failure.addSuppressed(closeFailure);
      }
      throw failure;
    }
  }

  /**
   * Loads a pinned Activated-LoRA adapter over the Java transformer with the bundled native matrix
   * kernel.
   *
   * <p>The result is the Java shared-prefix backend itself: activation, the adapter delta, and the
   * physically shared KV prefix stay in Java, and only the base matrix products run natively. The
   * caller records {@link #PLAN_VERSION} beside its evidence and must prove token identity with the
   * pure-Java arm before treating the two as the same model.
   */
  public static PureJavaBackend loadActivatedAdapter(Path modelPath, Path adapterDirectory) {
    return loadActivatedAdapter(modelPath, adapterDirectory, BackendConfiguration.empty());
  }

  /** Loads a pinned Activated-LoRA adapter with the native kernel and backend recommendations. */
  public static PureJavaBackend loadActivatedAdapter(
      Path modelPath, Path adapterDirectory, BackendConfiguration backendConfiguration) {
    String configured = System.getProperty(LIBRARY_PATH_PROPERTY);
    if (configured == null || configured.isBlank()) {
      configured = System.getenv(LIBRARY_PATH_ENV);
    }
    Path libraryPath =
        configured == null || configured.isBlank()
            ? BundledNativeKernelLibrary.resolve()
            : Path.of(configured);
    return loadActivatedAdapter(modelPath, adapterDirectory, libraryPath, backendConfiguration);
  }

  /** Loads a pinned Activated-LoRA adapter with an explicit native library. */
  public static PureJavaBackend loadActivatedAdapter(
      Path modelPath,
      Path adapterDirectory,
      Path libraryPath,
      BackendConfiguration backendConfiguration) {
    Objects.requireNonNull(modelPath, "modelPath");
    Objects.requireNonNull(adapterDirectory, "adapterDirectory");
    Objects.requireNonNull(libraryPath, "libraryPath");
    Objects.requireNonNull(backendConfiguration, "backendConfiguration");
    NativeKernelSettings settings =
        NativeKernelSettings.fromSystemProperties(backendConfiguration.recommendations());
    RustGgufBatchedMatrixKernel kernel = RustGgufBatchedMatrixKernel.open(libraryPath, settings);
    return PureJavaBackend.loadActivatedAdapter(
        modelPath, adapterDirectory, backendConfiguration, kernel);
  }

  @Override
  public String name() {
    return "rust-ffm";
  }

  @Override
  public ModelMetadata metadata() {
    return delegate.metadata();
  }

  @Override
  public int contextCapacity() {
    return delegate.contextCapacity();
  }

  /** Returns the Java transformer execution plan surrounding the native kernels. */
  public PureJavaExecutionPlan executionPlan() {
    return delegate.executionPlan();
  }

  @Override
  public BackendDiagnostics diagnostics() {
    return PerformanceCliffs.enrich(diagnostics);
  }

  @Override
  public Tokenizer tokenizer() {
    return delegate.tokenizer();
  }

  @Override
  public float[] forward(int token, int position) {
    return delegate.forward(token, position);
  }

  @Override
  public float[] forwardTransient(int token, int position) {
    return delegate.forwardTransient(token, position);
  }

  @Override
  public float[] prefill(int[] tokens, int startPosition) {
    return delegate.prefill(tokens, startPosition);
  }

  @Override
  public int maxBatchSize() {
    return delegate.maxBatchSize();
  }

  @Override
  public InferenceSession openSession() {
    return delegate.openSession();
  }

  @Override
  public boolean supportsSharedPrefixes() {
    return delegate.supportsSharedPrefixes();
  }

  @Override
  public boolean supportsPortablePrefixes() {
    return portablePrefixCapabilities().supported();
  }

  @Override
  public PortablePrefixCapabilities portablePrefixCapabilities() {
    return portableLibrary == null
        ? PortablePrefixCapabilities.unsupported(
            PortablePrefixCapabilities.Status.NATIVE_IDENTITY_UNAVAILABLE)
        : delegate.portablePrefixCapabilities();
  }

  @Override
  public boolean supportsActivatedBranch() {
    return delegate.supportsActivatedBranch();
  }

  @Override
  public void validatePrefixTokens(SharedInferencePrefix prefix, int[] tokens)
      throws java.io.IOException {
    delegate.validatePrefixTokens(prefix, tokens);
  }

  @Override
  public SharedInferencePrefix freezePrefix(InferenceSession source) {
    return delegate.freezePrefix(source);
  }

  @Override
  public InferenceSession fork(SharedInferencePrefix prefix, Branch branch) {
    return delegate.fork(prefix, branch);
  }

  @Override
  public boolean sharesPrefixStorage(InferenceSession a, InferenceSession b) {
    return delegate.sharesPrefixStorage(a, b);
  }

  @Override
  public String portablePrefixFingerprint() throws java.io.IOException {
    if (!supportsPortablePrefixes())
      throw new UnsupportedOperationException("Native library identity is unavailable");
    if (portableIdentity == null)
      portableIdentity =
          com.integrallis.models.backend.purejava.cache.PrefixFingerprint.of(
              portableLibrary,
              delegate.portablePrefixFingerprint()
                  + ";"
                  + diagnostics.planVersion()
                  + ";"
                  + new java.util.TreeMap<>(diagnostics.environment()),
              RustFfmBackend.class);
    return portableIdentity;
  }

  @Override
  public long portablePrefixBytes(int tokens) {
    return Math.addExact(32L, delegate.portablePrefixBytes(tokens));
  }

  @Override
  public SharedInferencePrefix truncatePrefix(SharedInferencePrefix prefix, int tokens) {
    return delegate.truncatePrefix(prefix, tokens);
  }

  @Override
  public void writePrefix(SharedInferencePrefix prefix, int tokens, java.io.DataOutput output)
      throws java.io.IOException {
    output.write(java.util.HexFormat.of().parseHex(portablePrefixFingerprint()));
    delegate.writePrefix(prefix, tokens, output);
  }

  @Override
  public SharedInferencePrefix readPrefix(java.io.DataInput input, int tokens, long maxBytes)
      throws java.io.IOException {
    // 32 (Rust identity) + 32 (Java identity) + 4 (attention length) + 20 (decoder header) = 88
    if (maxBytes < 88) throw new java.io.IOException("Native prefix exceeds import budget");
    byte[] identity = new byte[32];
    input.readFully(identity);
    if (!java.security.MessageDigest.isEqual(
        identity, java.util.HexFormat.of().parseHex(portablePrefixFingerprint())))
      throw new java.io.IOException("Native KV execution identity differs");
    return delegate.readPrefix(input, tokens, maxBytes - 32);
  }

  @Override
  public float[] forward(InferenceSession session, int token, int position) {
    return delegate.forward(session, token, position);
  }

  @Override
  public float[] forwardTransient(InferenceSession session, int token, int position) {
    return delegate.forwardTransient(session, token, position);
  }

  @Override
  public float[] prefill(InferenceSession session, int[] tokens, int startPosition) {
    return delegate.prefill(session, tokens, startPosition);
  }

  @Override
  public boolean supportsRaggedPrefillBatch() {
    return delegate.supportsRaggedPrefillBatch();
  }

  @Override
  public LogitBatch prefillBatch(InferenceSession[] sessions, int[][] tokenBatches) {
    return delegate.prefillBatch(sessions, tokenBatches);
  }

  @Override
  public LogitBatch prefillBatchTransient(InferenceSession[] sessions, int[][] tokenBatches) {
    return delegate.prefillBatchTransient(sessions, tokenBatches);
  }

  @Override
  public LogitBatch forwardBatch(InferenceSession[] sessions, int[] tokens) {
    return delegate.forwardBatch(sessions, tokens);
  }

  @Override
  public LogitBatch forwardBatchTransient(InferenceSession[] sessions, int[] tokens) {
    return delegate.forwardBatchTransient(sessions, tokens);
  }

  @Override
  public void rewind(InferenceSession session, int checkpoint) {
    delegate.rewind(session, checkpoint);
  }

  @Override
  public void reset(InferenceSession session) {
    delegate.reset(session);
  }

  @Override
  public int checkpoint() {
    return delegate.checkpoint();
  }

  @Override
  public LogitBatch verify(int[] tokens, int startPosition) {
    return delegate.verify(tokens, startPosition);
  }

  @Override
  public LogitBatch verifyTransient(int[] tokens, int startPosition) {
    return delegate.verifyTransient(tokens, startPosition);
  }

  @Override
  public void rewind(int checkpoint) {
    delegate.rewind(checkpoint);
  }

  @Override
  public boolean supportsResumption() {
    return delegate.supportsResumption();
  }

  @Override
  public boolean supportsGroupedDecisions() {
    return delegate.supportsGroupedDecisions();
  }

  @Override
  public int maximumGroupSize() {
    return delegate.maximumGroupSize();
  }

  @Override
  public boolean groupedDecisionsMatchSingleDecisions() {
    // No. MEASURED 2026-09-24: this kernel keeps a dedicated single-row path -- the `batch_size ==
    // 1`
    // specialisations reduce one row's blocks straight to a scalar, while two or more rows
    // accumulate per-row vector lanes and reduce at the end. Both are correct and they round
    // differently: 4e-7 relative on one projection, 6e-2 mean logit by the end of the graph, about
    // 0.03 to 0.10 of probability. Splitting a prefill into several batches is bit-identical, so
    // the
    // grouping of rows is not the issue; crossing between one row and many is.
    return false;
  }

  @Override
  public int groupedDecisionBreakEven() {
    // Not delegated, because what decides this is the kernel this backend adds and not the graph
    // underneath it. The native quantized decode kernel makes the single-token step that ends each
    // question cheap, and that step is the only thing grouping removes. MEASURED 2026-09-24 on a
    // Hetzner CCX33, twenty questions over one contract: with the kernel on, grouped and one-at-a-
    // time are within noise at every group size from ten to thirty (0.94x, 1.00x, 1.05x, band
    // +-5%); with it off, grouping is worth 1.69x. So grouping earns its place only without it.
    return "true".equals(diagnostics.environment().get(NATIVE_DECODE_ENVIRONMENT_KEY))
        ? Integer.MAX_VALUE
        : 2;
  }

  @Override
  public float[][] decideGrouped(int[][] suffixes) {
    return delegate.decideGrouped(suffixes);
  }

  @Override
  public Resumption capture() {
    return delegate.capture();
  }

  @Override
  public void resume(Resumption point) {
    delegate.resume(point);
  }

  @Override
  public void reset() {
    delegate.reset();
  }

  @Override
  public void close() {
    delegate.close();
  }

  static BackendDiagnostics diagnostics(
      BackendDiagnostics javaDiagnostics, RustGgufBatchedMatrixKernel kernel) {
    return diagnostics(javaDiagnostics, kernel, List.of());
  }

  /**
   * @param ignoredRemovedSettings settings a profile or deployment asked for that no longer exist.
   *     Recorded rather than dropped: each named a faster route the shim now takes unconditionally,
   *     so the caller got what it asked for, but a report that did not say so would leave a reader
   *     believing a setting still has an effect.
   */
  static BackendDiagnostics diagnostics(
      BackendDiagnostics javaDiagnostics,
      RustGgufBatchedMatrixKernel kernel,
      List<String> ignoredRemovedSettings) {
    Map<String, String> environment = new LinkedHashMap<>(javaDiagnostics.environment());
    environment.put("transformer-runtime", "java");
    environment.put("kernel-runtime", "rust-ffm");
    environment.put("kernel-implementation", kernel.implementation());
    environment.put("native-kernel-abi", Integer.toString(NativeKernelLibrary.ABI_VERSION));
    environment.put("native-kernel-threads", Integer.toString(kernel.threadCount()));
    environment.put("native-kernel-decode-threads", Integer.toString(kernel.decodeThreadCount()));
    environment.put(
        "native-kernel-poll-millis",
        kernel.supportsPollBudget() ? Long.toString(kernel.pollMillis()) : "unsupported");
    environment.put("java-executor-poll-millis", Long.toString(VectorUtil.ggufPollMillis()));
    environment.put(NATIVE_DECODE_ENVIRONMENT_KEY, "true");
    if (!ignoredRemovedSettings.isEmpty()) {
      environment.put("native-ignored-removed-settings", String.join(",", ignoredRemovedSettings));
    }
    environment.put(
        "native-grouped-attention", Boolean.toString(kernel.supportsGroupedAttention()));
    environment.put("native-q5-0-grouped", "false");
    environment.put("native-gated-delta-net", Boolean.toString(kernel.supportsGatedDeltaNet()));
    List<OptimizationDecision> optimizations = new ArrayList<>(javaDiagnostics.optimizations());
    boolean ptq =
        kernel.supports(com.integrallis.models.backend.purejava.gguf.GgufTensorType.PTQ1_0);
    environment.put("ptq-activation-contract", "q8_0-f16-scales-nearest-even");
    optimizations.add(
        new OptimizationDecision(
            "rust-ptq1-0-q8-0-batched-matmul",
            ptq ? OptimizationStatus.ENABLED : OptimizationStatus.DISABLED,
            ptq
                ? "eligible PTQ1_0 projections use Q8_0 activations with the Java fallback's pinned FMA order"
                : "native PTQ1_0 capability absent; use the Java Q8_0 activation contract",
            Map.of("activation", "Q8_0", "weight", "PTQ1_0", "transformer", "java")));

    optimizations.add(
        nativeQuantizedDecision(
            "rust-q4-0-batched-matmul",
            "eligible Q4_0 batched and grouped projections execute in the Models Rust kernel"));
    optimizations.add(
        nativeQuantizedDecision(
            "rust-q5-0-batched-matmul",
            "eligible Q5_0 batched projections execute in the Models Rust kernel"));
    optimizations.add(
        nativeQuantizedDecision(
            "rust-q8-0-batched-matmul",
            "eligible Q8_0 batched and grouped projections execute in the Models Rust kernel"));
    optimizations.add(
        nativeQuantizedDecision(
            "rust-q4-k-batched-matmul",
            "eligible Q4_K batched and grouped projections execute in the Models Rust kernel"));
    optimizations.add(
        nativeQuantizedDecision(
            "rust-q5-k-batched-matmul",
            "eligible Q5_K batched and grouped projections execute in the Models Rust kernel"));
    optimizations.add(
        nativeQuantizedDecision(
            "rust-q6-k-batched-matmul",
            "eligible Q6_K batched and grouped projections execute in the Models Rust kernel"));
    optimizations.add(
        nativeQuantizedDecision(
            "rust-mixed-k-grouped-matmul",
            "mixed Q4_K, Q5_K, and Q6_K projections share one Q8_K activation quantization"));
    optimizations.add(
        new OptimizationDecision(
            "rust-gated-delta-net",
            kernel.supportsGatedDeltaNet()
                ? OptimizationStatus.ENABLED
                : OptimizationStatus.DISABLED,
            kernel.supportsGatedDeltaNet()
                ? "sequential recurrent heads share the projection worker pool; dimensions up to 256"
                : "the native recurrence is unavailable or incompatible with the Java fused arithmetic contract",
            Map.of(
                "abi",
                Integer.toString(NativeKernelLibrary.ABI_VERSION),
                "boundary",
                "panama-ffm-critical",
                "state",
                "caller-owned-java-array")));
    optimizations.add(
        new OptimizationDecision(
            "rust-grouped-gated-delta-net",
            kernel.supportsGroupedGatedDeltaNet()
                ? OptimizationStatus.ENABLED
                : OptimizationStatus.DISABLED,
            kernel.supportsGroupedGatedDeltaNet()
                ? "independent recurrent state slots share one native worker dispatch"
                : "the grouped native recurrence is unavailable or incompatible with the Java fused arithmetic contract",
            Map.of(
                "abi",
                Integer.toString(NativeKernelLibrary.ABI_VERSION),
                "boundary",
                "panama-ffm-critical",
                "state",
                "branch-major-caller-owned-java-array")));
    optimizations.add(
        new OptimizationDecision(
            "rust-q5-0-grouped-matmul",
            OptimizationStatus.DISABLED,
            "Q5_0 grouped projections use Java; the unqualified native grouped capability was"
                + " removed after supported-host whole-model comparisons",
            Map.of("evidence", "benchmark-results/2026-10-12-q5-production/")));

    optimizations.add(
        new OptimizationDecision(
            "rust-quantized-decode",
            OptimizationStatus.ENABLED,
            "eligible single-token projections execute in the Models Rust kernel; the per-type"
                + " decisions above report hardware and operation eligibility, with Java handling"
                + " the remaining projections",
            Map.of("transformer", "java")));
    return new BackendDiagnostics("rust-ffm", PLAN_VERSION, environment, optimizations);
  }

  private static OptimizationDecision nativeQuantizedDecision(String id, String reason) {
    return new OptimizationDecision(
        id,
        OptimizationStatus.ENABLED,
        reason,
        Map.of(
            "abi", Integer.toString(NativeKernelLibrary.ABI_VERSION),
            "boundary", "panama-ffm",
            "transformer", "java"));
  }
}
