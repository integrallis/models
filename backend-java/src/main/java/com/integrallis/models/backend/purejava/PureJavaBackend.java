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
package com.integrallis.models.backend.purejava;

import com.integrallis.models.api.ActivatedAdapterMetadata;
import com.integrallis.models.api.AuxiliaryInferenceBackend;
import com.integrallis.models.api.BackendConfiguration;
import com.integrallis.models.api.BackendDiagnostics;
import com.integrallis.models.api.GroupedDecisionBackend;
import com.integrallis.models.api.HiddenStateInferenceBackend;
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
import com.integrallis.models.backend.purejava.bert.BertConfig;
import com.integrallis.models.backend.purejava.bert.BertForwardPass;
import com.integrallis.models.backend.purejava.cache.KvCache;
import com.integrallis.models.backend.purejava.cact.CactFile;
import com.integrallis.models.backend.purejava.cact.CactHeader;
import com.integrallis.models.backend.purejava.cact.CactNeedle2Layout;
import com.integrallis.models.backend.purejava.cact.CactParser;
import com.integrallis.models.backend.purejava.cact.CactTokenizer;
import com.integrallis.models.backend.purejava.cact.Needle2Weights;
import com.integrallis.models.backend.purejava.deepseek2.Deepseek2Config;
import com.integrallis.models.backend.purejava.deepseek2.Deepseek2ForwardPass;
import com.integrallis.models.backend.purejava.diagnostics.PerformanceCliffs;
import com.integrallis.models.backend.purejava.flint.FlintConfig;
import com.integrallis.models.backend.purejava.flint.FlintForwardPass;
import com.integrallis.models.backend.purejava.gemma3n.Gemma3nConfig;
import com.integrallis.models.backend.purejava.gemma3n.Gemma3nForwardPass;
import com.integrallis.models.backend.purejava.gemma4.Gemma4Config;
import com.integrallis.models.backend.purejava.gemma4.Gemma4Decoder;
import com.integrallis.models.backend.purejava.gemmaembedding2.EmbeddingGemma2Config;
import com.integrallis.models.backend.purejava.gemmaembedding2.EmbeddingGemma2Encoder;
import com.integrallis.models.backend.purejava.gguf.GgufFile;
import com.integrallis.models.backend.purejava.gguf.GgufParser;
import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.gptoss.GptOssConfig;
import com.integrallis.models.backend.purejava.gptoss.GptOssForwardPass;
import com.integrallis.models.backend.purejava.huggingface.HuggingFaceEndOfGeneration;
import com.integrallis.models.backend.purejava.huggingface.Qwen2HuggingFaceConfig;
import com.integrallis.models.backend.purejava.internal.ModelMemoryArena;
import com.integrallis.models.backend.purejava.lfm2.Lfm2Config;
import com.integrallis.models.backend.purejava.lfm2.Lfm2ForwardPass;
import com.integrallis.models.backend.purejava.lfm2.Lfm2SequenceEncoder;
import com.integrallis.models.backend.purejava.llama.DenseProjectionHead;
import com.integrallis.models.backend.purejava.llama.EncoderForwardPass;
import com.integrallis.models.backend.purejava.llama.LlamaConfig;
import com.integrallis.models.backend.purejava.llama.LlamaForwardPass;
import com.integrallis.models.backend.purejava.llama.LlamaWeights;
import com.integrallis.models.backend.purejava.lora.ActivatedLoraAdapter;
import com.integrallis.models.backend.purejava.lora.ActivatedLoraAdapter.Architecture;
import com.integrallis.models.backend.purejava.mobilemoe.MobileMoeForwardPass;
import com.integrallis.models.backend.purejava.mobilemoe.MobileMoeHuggingFaceConfig;
import com.integrallis.models.backend.purejava.plan.ExecutionPlanner;
import com.integrallis.models.backend.purejava.plan.ModelTopology;
import com.integrallis.models.backend.purejava.plan.PureJavaExecutionPlan;
import com.integrallis.models.backend.purejava.plan.PureJavaPlanConfiguration;
import com.integrallis.models.backend.purejava.plan.RuntimeFingerprint;
import com.integrallis.models.backend.purejava.qwen35.Qwen35Config;
import com.integrallis.models.backend.purejava.qwen35.Qwen35ForwardPass;
import com.integrallis.models.backend.purejava.safetensors.SafetensorsBundle;
import com.integrallis.models.backend.purejava.spi.BatchedCausalAttentionKernel;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import com.integrallis.models.backend.purejava.spi.GgufMatrixKernelProvider;
import com.integrallis.models.backend.purejava.spi.PureJavaBackendProvider;
import com.integrallis.models.backend.purejava.tensor.SafetensorsTensorSource;
import com.integrallis.models.backend.purejava.tokenizer.GgufTokenizer;
import com.integrallis.models.backend.purejava.tokenizer.HuggingFaceTokenizer;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.ServiceConfigurationError;
import java.util.ServiceLoader;
import java.util.Set;

/**
 * Java inference backend that loads a GGUF model and runs its forward passes in Java. Batched
 * projections run in an injected matrix kernel: {@link #load(Path)} takes the bundled native kernel
 * when its library is present and the Vector API kernels otherwise (#482).
 */
public final class PureJavaBackend
    implements GroupedDecisionBackend,
        ResumableInferenceBackend,
        SpeculativeInferenceBackend,
        AuxiliaryInferenceBackend,
        HiddenStateInferenceBackend,
        PortablePrefixInferenceBackend {

  public static final String MAX_CONTEXT_LENGTH_PROPERTY = "models.purejava.maxContextLength";

  /**
   * Switch for the native batched-matrix kernel {@link #load(Path)} and {@link #load(Path,
   * BackendConfiguration)} discover (#482). {@code true}, the default, takes the bundled native
   * kernel when its library is present and falls back to the Vector API kernels when it is absent;
   * {@code false} keeps those two overloads on the Vector API kernels. Any other value fails the
   * load. The kernel-taking overloads never discover: passing {@link
   * GgufBatchedMatrixKernel#none()} to one is the explicit pure-Java route.
   */
  public static final String NATIVE_KERNELS_PROPERTY = "models.purejava.nativeKernels";

  private static final System.Logger LOGGER = System.getLogger(PureJavaBackend.class.getName());

  private final ModelMemoryArena arenaOwner;
  private final Path modelPath;
  private volatile String portableFingerprint;
  private final Tokenizer tokenizer;
  private final PureJavaDecoder decoder;
  private final ModelMetadata modelMetadata;
  private final int contextCapacity;
  private final PureJavaExecutionPlan executionPlan;
  private final BackendDiagnostics diagnostics;
  private final GgufBatchedMatrixKernel batchedMatrixKernel;
  private final BatchedCausalAttentionKernel batchedAttentionKernel;
  private final Set<PureJavaInferenceSession> activeSessions =
      Collections.newSetFromMap(new IdentityHashMap<>());
  private PureJavaDecoder.Session[] sessionBatch = new PureJavaDecoder.Session[0];
  // Immutable prefixes may be exported on a transfer thread independently of inference.
  private volatile boolean closed;

  private record LoadedDecoder(
      PureJavaDecoder decoder,
      ModelMetadata metadata,
      int contextCapacity,
      PureJavaExecutionPlan executionPlan) {}

  private static final class PureJavaInferenceSession implements InferenceSession {
    private final PureJavaBackend owner;
    private PureJavaDecoder.Session delegate;
    private boolean closed;

    private PureJavaInferenceSession(PureJavaBackend owner, PureJavaDecoder.Session delegate) {
      this.owner = owner;
      this.delegate = delegate;
    }

    @Override
    public int checkpoint() {
      owner.requireOpen(this);
      return delegate.checkpoint();
    }

    @Override
    public boolean isClosed() {
      return closed || owner.closed;
    }

    @Override
    public java.util.OptionalLong allocatedStateBytes() {
      owner.requireOpen(this);
      return delegate.allocatedStateBytes();
    }

    @Override
    public void close() {
      owner.closeSession(this);
    }
  }

  private static final class PureJavaSharedPrefix implements SharedInferencePrefix {
    private final PureJavaBackend owner;
    private final PureJavaDecoder.SharedPrefix delegate;

    private PureJavaSharedPrefix(PureJavaBackend owner, PureJavaDecoder.SharedPrefix delegate) {
      this.owner = owner;
      this.delegate = delegate;
    }

    @Override
    public int checkpoint() {
      owner.checkOpen();
      return delegate.checkpoint();
    }

    @Override
    public long sharedBytes() {
      owner.checkOpen();
      return delegate.sharedBytes();
    }
  }

  /** Adapts a {@link KvCache.SharedPrefix} to the {@link PureJavaDecoder.SharedPrefix} contract. */
  private PureJavaBackend(
      Path modelPath,
      ModelMemoryArena arenaOwner,
      Tokenizer tokenizer,
      PureJavaDecoder decoder,
      ModelMetadata modelMetadata,
      int contextCapacity,
      PureJavaExecutionPlan executionPlan,
      BackendDiagnostics diagnostics,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      BatchedCausalAttentionKernel batchedAttentionKernel) {
    this.modelPath = modelPath;
    this.arenaOwner = arenaOwner;
    this.tokenizer = tokenizer;
    this.decoder = decoder;
    this.modelMetadata = modelMetadata;
    this.contextCapacity = contextCapacity;
    this.executionPlan = executionPlan;
    this.diagnostics = diagnostics;
    this.batchedMatrixKernel = batchedMatrixKernel;
    this.batchedAttentionKernel = batchedAttentionKernel;
  }

  /** Loads a matched LLaVA text model and its separate vision projector. */
  public static com.integrallis.models.api.ImageInferenceBackend load(
      Path modelPath, Path mmprojPath) {
    return LlavaBackend.load(modelPath, mmprojPath);
  }

  /**
   * Loads a GGUF model file and returns a ready-to-use backend.
   *
   * <p>When the bundled native kernel library is present (the {@code backend-native} module and its
   * platform artifact on the classpath, or {@code models.native.kernels.library} naming a library),
   * batched projections run in the native kernel {@code RustFfmBackend} opens; otherwise they run
   * on the Vector API kernels. {@link #NATIVE_KERNELS_PROPERTY}{@code =false} keeps this overload
   * on the Vector API. The {@code native-batched-matrix-kernel} diagnostic names the route and,
   * when it is the Vector API, the reason.
   */
  public static PureJavaBackend load(Path modelPath) {
    return load(modelPath, BackendConfiguration.empty());
  }

  /**
   * Loads a GGUF model with registry-neutral, artifact-qualified recommendations, taking the native
   * batched-matrix kernel by default as {@link #load(Path)} does.
   */
  public static PureJavaBackend load(Path modelPath, BackendConfiguration backendConfiguration) {
    Objects.requireNonNull(modelPath, "modelPath");
    Objects.requireNonNull(backendConfiguration, "backendConfiguration");
    MatrixKernelSelection selection = discoverMatrixKernel(backendConfiguration);
    return load(
        modelPath,
        ModelMemoryArena.create(),
        backendConfiguration,
        selection.kernel(),
        BatchedCausalAttentionKernel.none(),
        null,
        selection.route());
  }

  /** How the batched matrix kernel reached this backend, for its diagnostic. */
  private record MatrixKernelRoute(String source, String enabledReason, String disabledReason) {
    static final MatrixKernelRoute SUPPLIED =
        new MatrixKernelRoute(
            "supplied",
            "a batched projection kernel was supplied at load",
            "GgufBatchedMatrixKernel.none() was supplied at load; prefill projections run on the"
                + " Vector API kernels");
    static final MatrixKernelRoute DISCOVERED =
        new MatrixKernelRoute(
            "discovered",
            "the bundled native batched projection kernel was discovered at load; set -D"
                + NATIVE_KERNELS_PROPERTY
                + "=false, or pass GgufBatchedMatrixKernel.none() to a kernel-taking load overload,"
                + " to run prefill projections on the Vector API kernels",
            "");
    static final MatrixKernelRoute SWITCHED_OFF =
        new MatrixKernelRoute(
            "switched-off",
            "",
            NATIVE_KERNELS_PROPERTY
                + "=false: native kernel discovery is switched off; prefill projections run on the"
                + " Vector API kernels");

    static MatrixKernelRoute unavailable(String cause) {
      return new MatrixKernelRoute(
          "unavailable",
          "",
          "no native kernel library is available ("
              + cause
              + "); prefill projections run on the Vector API kernels. Add backend-native and its"
              + " platform artifact to the runtime classpath, or name a library with"
              + " models.native.kernels.library");
    }
  }

  private record MatrixKernelSelection(GgufBatchedMatrixKernel kernel, MatrixKernelRoute route) {}

  private static boolean nativeKernelsSwitchedOn() {
    String value = System.getProperty(NATIVE_KERNELS_PROPERTY);
    if (value == null) return true;
    return switch (value.strip()) {
      case "true" -> true;
      case "false" -> false;
      default ->
          throw new IllegalArgumentException(
              NATIVE_KERNELS_PROPERTY + " must be true or false: " + value);
    };
  }

  /**
   * Finds the default batched matrix kernel through {@link GgufMatrixKernelProvider}, the discovery
   * {@code backend-native} already supplies to the multimodal decoders. A provider's absent library
   * is a fallback with its reason recorded; a present library that fails to open is thrown.
   */
  private static MatrixKernelSelection discoverMatrixKernel(BackendConfiguration configuration) {
    if (!nativeKernelsSwitchedOn()) {
      return new MatrixKernelSelection(
          GgufBatchedMatrixKernel.none(), MatrixKernelRoute.SWITCHED_OFF);
    }
    List<String> reasons = new ArrayList<>();
    try {
      for (GgufMatrixKernelProvider provider :
          ServiceLoader.load(
              GgufMatrixKernelProvider.class, PureJavaBackend.class.getClassLoader())) {
        GgufMatrixKernelProvider.DefaultKernel found;
        try {
          found = provider.openDefault(configuration);
        } catch (RuntimeException | LinkageError failure) {
          throw new IllegalStateException(
              "A native kernel library is present but failed to open ("
                  + failure
                  + "); fix or remove it, or set -D"
                  + NATIVE_KERNELS_PROPERTY
                  + "=false to load on the Vector API kernels",
              failure);
        }
        if (found.kernel().isPresent()) {
          return new MatrixKernelSelection(
              found.kernel().orElseThrow(), MatrixKernelRoute.DISCOVERED);
        }
        reasons.add(found.unavailableReason());
      }
    } catch (ServiceConfigurationError failure) {
      LOGGER.log(
          System.Logger.Level.WARNING,
          "Native kernel discovery failed; using the Vector API: {0}",
          failure.getClass().getSimpleName());
      reasons.add("kernel provider discovery failed: " + failure.getClass().getSimpleName());
    }
    if (reasons.isEmpty()) {
      reasons.add("no " + GgufMatrixKernelProvider.class.getSimpleName() + " is on the classpath");
    }
    return new MatrixKernelSelection(
        GgufBatchedMatrixKernel.none(), MatrixKernelRoute.unavailable(String.join("; ", reasons)));
  }

  /**
   * Loads a causal GGUF model and a pinned Activated-LoRA adapter executed entirely in Java.
   *
   * <p>The adapter metadata must bind to the SHA-256 of {@code modelPath}, declare every supported
   * projection, and match the loaded model dimensions. The returned backend can fork base and
   * activated branches from one physically shared KV-cache prefix.
   */
  public static PureJavaBackend loadActivatedAdapter(Path modelPath, Path adapterDirectory) {
    return loadActivatedAdapter(modelPath, adapterDirectory, BackendConfiguration.empty());
  }

  /** Loads a pinned Activated-LoRA adapter with registry-neutral backend recommendations. */
  public static PureJavaBackend loadActivatedAdapter(
      Path modelPath, Path adapterDirectory, BackendConfiguration backendConfiguration) {
    return loadActivatedAdapter(
        modelPath, adapterDirectory, backendConfiguration, GgufBatchedMatrixKernel.none());
  }

  /**
   * Loads a pinned Activated-LoRA adapter with an injected batched projection kernel.
   *
   * <p>The kernel only replaces the base matrix products. The transformer plan, the adapter delta,
   * the activation boundary, and the physically shared KV prefix remain the Java implementation, so
   * a kernel arm must be token-identical to the pure-Java arm to count as the same model. The
   * returned backend owns and closes {@code batchedMatrixKernel}.
   */
  public static PureJavaBackend loadActivatedAdapter(
      Path modelPath,
      Path adapterDirectory,
      BackendConfiguration backendConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    return load(
        modelPath,
        ModelMemoryArena.create(),
        Objects.requireNonNull(backendConfiguration, "backendConfiguration"),
        Objects.requireNonNull(batchedMatrixKernel, "batchedMatrixKernel"),
        BatchedCausalAttentionKernel.none(),
        Objects.requireNonNull(adapterDirectory, "adapterDirectory"));
  }

  /**
   * Loads an optional in-process accelerator when one qualifies this artifact and machine, then
   * falls back to the ordinary Java Vector API backend.
   */
  public static PureJavaBackend loadAutomatic(Path modelPath) {
    return loadAutomatic(modelPath, BackendConfiguration.empty());
  }

  /**
   * Loads an optional in-process accelerator with artifact-qualified recommendations, then falls
   * back to the ordinary Java Vector API backend.
   */
  public static PureJavaBackend loadAutomatic(
      Path modelPath, BackendConfiguration backendConfiguration) {
    Objects.requireNonNull(modelPath, "modelPath");
    Objects.requireNonNull(backendConfiguration, "backendConfiguration");
    try {
      for (PureJavaBackendProvider provider :
          ServiceLoader.load(
              PureJavaBackendProvider.class, PureJavaBackend.class.getClassLoader())) {
        try {
          Optional<PureJavaBackend> accelerated = provider.tryLoad(modelPath, backendConfiguration);
          if (accelerated.isPresent()) {
            return accelerated.orElseThrow();
          }
        } catch (LinkageError | RuntimeException failure) {
          LOGGER.log(
              System.Logger.Level.WARNING,
              "Models accelerator provider {0} failed; using the next available path: {1}",
              provider.getClass().getName(),
              failure.getClass().getSimpleName());
        }
      }
    } catch (ServiceConfigurationError failure) {
      LOGGER.log(
          System.Logger.Level.WARNING,
          "Models accelerator discovery failed; using the Vector API: {0}",
          failure.getClass().getSimpleName());
    }
    return load(modelPath, backendConfiguration);
  }

  /**
   * Loads a GGUF model with an injected batched projection implementation.
   *
   * <p>The returned backend owns and closes {@code batchedMatrixKernel}.
   */
  public static PureJavaBackend load(Path modelPath, GgufBatchedMatrixKernel batchedMatrixKernel) {
    return load(
        modelPath,
        ModelMemoryArena.create(),
        BackendConfiguration.empty(),
        Objects.requireNonNull(batchedMatrixKernel, "batchedMatrixKernel"),
        BatchedCausalAttentionKernel.none());
  }

  /**
   * Loads a GGUF model with injected batched projection and causal-attention implementations.
   *
   * <p>The returned backend owns and closes both kernels.
   */
  public static PureJavaBackend load(
      Path modelPath,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      BatchedCausalAttentionKernel batchedAttentionKernel) {
    return load(
        modelPath,
        ModelMemoryArena.create(),
        BackendConfiguration.empty(),
        Objects.requireNonNull(batchedMatrixKernel, "batchedMatrixKernel"),
        Objects.requireNonNull(batchedAttentionKernel, "batchedAttentionKernel"));
  }

  /**
   * Loads a GGUF model with an injected projection kernel and registry-neutral recommendations.
   *
   * <p>The returned backend owns and closes {@code batchedMatrixKernel}.
   */
  public static PureJavaBackend load(
      Path modelPath,
      BackendConfiguration backendConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    return load(
        modelPath,
        ModelMemoryArena.create(),
        Objects.requireNonNull(backendConfiguration, "backendConfiguration"),
        Objects.requireNonNull(batchedMatrixKernel, "batchedMatrixKernel"),
        BatchedCausalAttentionKernel.none());
  }

  static PureJavaBackend load(Path modelPath, Arena arena) {
    return load(
        modelPath,
        ModelMemoryArena.owning(arena),
        BackendConfiguration.empty(),
        GgufBatchedMatrixKernel.none(),
        BatchedCausalAttentionKernel.none());
  }

  private static PureJavaBackend load(
      Path modelPath,
      ModelMemoryArena arenaOwner,
      BackendConfiguration backendConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      BatchedCausalAttentionKernel batchedAttentionKernel) {
    return load(
        modelPath,
        arenaOwner,
        backendConfiguration,
        batchedMatrixKernel,
        batchedAttentionKernel,
        null);
  }

  private static PureJavaBackend load(
      Path modelPath,
      ModelMemoryArena arenaOwner,
      BackendConfiguration backendConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      BatchedCausalAttentionKernel batchedAttentionKernel,
      Path activatedAdapterDirectory) {
    return load(
        modelPath,
        arenaOwner,
        backendConfiguration,
        batchedMatrixKernel,
        batchedAttentionKernel,
        activatedAdapterDirectory,
        MatrixKernelRoute.SUPPLIED);
  }

  private static PureJavaBackend load(
      Path modelPath,
      ModelMemoryArena arenaOwner,
      BackendConfiguration backendConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      BatchedCausalAttentionKernel batchedAttentionKernel,
      Path activatedAdapterDirectory,
      MatrixKernelRoute matrixKernelRoute) {
    Objects.requireNonNull(matrixKernelRoute, "matrixKernelRoute");
    Objects.requireNonNull(arenaOwner, "arenaOwner");
    Objects.requireNonNull(backendConfiguration, "backendConfiguration");
    Objects.requireNonNull(batchedMatrixKernel, "batchedMatrixKernel");
    Objects.requireNonNull(batchedAttentionKernel, "batchedAttentionKernel");
    LoadedDecoder loaded = null;
    try {
      Objects.requireNonNull(modelPath, "modelPath");
      JvmLaunchSupport.requireOptimizingCompiler();
      RuntimeFingerprint runtime = RuntimeFingerprint.capture();
      Map<String, String> recommendations =
          recommendations(backendConfiguration, batchedMatrixKernel);
      PureJavaPlanConfiguration planConfiguration =
          PureJavaPlanConfiguration.fromSystemProperties(
              backendConfiguration.overrides(), recommendations);
      Tokenizer tokenizer;
      Arena arena = arenaOwner.arena();
      if (Files.isDirectory(modelPath)) {
        requireGgufAdapterModel(activatedAdapterDirectory, modelPath);
        Path configPath = modelPath.resolve("config.json");
        if (MobileMoeHuggingFaceConfig.matches(configPath)) {
          MobileMoeHuggingFaceConfig config = MobileMoeHuggingFaceConfig.parse(configPath);
          tokenizer =
              HuggingFaceTokenizer.fromMobileMoe(
                  modelPath.resolve("tokenizer.json"),
                  modelPath.resolve("tokenizer_config.json"),
                  config,
                  Set.copyOf(HuggingFaceEndOfGeneration.tokenIds(modelPath)));
          loaded =
              loadHuggingFaceMobileMoe(
                  modelPath,
                  config,
                  new SafetensorsTensorSource(SafetensorsBundle.open(modelPath, arena)),
                  arena,
                  runtime,
                  planConfiguration,
                  batchedMatrixKernel);
        } else if (GptOssConfig.matches(configPath)) {
          GptOssConfig config = GptOssConfig.parse(configPath);
          tokenizer =
              HuggingFaceTokenizer.fromGptOss(
                  modelPath.resolve("tokenizer.json"),
                  modelPath.resolve("tokenizer_config.json"),
                  config,
                  Set.copyOf(HuggingFaceEndOfGeneration.tokenIds(modelPath)));
          loaded =
              loadHuggingFaceGptOss(
                  modelPath,
                  config,
                  new SafetensorsTensorSource(SafetensorsBundle.open(modelPath, arena)),
                  runtime,
                  planConfiguration,
                  batchedMatrixKernel);
        } else {
          Qwen2HuggingFaceConfig config = Qwen2HuggingFaceConfig.parse(configPath);
          tokenizer =
              HuggingFaceTokenizer.fromQwen2(
                  modelPath.resolve("tokenizer.json"),
                  modelPath.resolve("tokenizer_config.json"),
                  config,
                  Set.copyOf(HuggingFaceEndOfGeneration.tokenIds(modelPath)));
          loaded =
              loadHuggingFaceQwen2(
                  modelPath,
                  config,
                  new SafetensorsTensorSource(SafetensorsBundle.open(modelPath, arena)),
                  runtime,
                  planConfiguration,
                  batchedMatrixKernel,
                  batchedAttentionKernel);
        }
      } else if (CactParser.matches(modelPath)) {
        requireGgufAdapterModel(activatedAdapterDirectory, modelPath);
        CactFile file = CactParser.parse(modelPath, arena);
        CactNeedle2Layout layout = CactNeedle2Layout.from(file);
        CactTokenizer cactTokenizer = CactTokenizer.from(file);
        tokenizer = cactTokenizer;
        loaded =
            loadNeedle2(
                modelPath, layout, cactTokenizer, runtime, planConfiguration, batchedMatrixKernel);
      } else {
        GgufFile file = GgufParser.parse(modelPath, arena);
        tokenizer = GgufTokenizer.fromMetadata(file.metadata());
        String modelFamily = file.metadata().getString("general.architecture").orElse("llama");
        if (file.metadata().get("prism.hadamard.version").isPresent()
            && !List.of("qwen35", "qwen35moe", "qwen3next").contains(modelFamily)) {
          throw new UnsupportedOperationException(
              "Prism Hadamard execution is not supported for " + modelFamily);
        }
        // EdgeRock is served by the Qwen3.5 decoder: its published GGUF carries a complete
        // qwen35.* key set beside its own, every tensor name in it is one Qwen35Weights resolves,
        // and the memory module its earlier refusal named is now implemented and wired, with the
        // graph refusing to construct unless the anchors are present.
        //
        // One header key is still unaccounted for. The file publishes rope.dimension_sections
        // [11, 11, 10, 0] and the reference config sets mrope_interleaved, which is the
        // multimodal rope split. This decoder applies plain NeoX rope over
        // rope.dimension_count. For text-only decoding the three sections carry the same
        // position and the split is expected to collapse to exactly that, which is why the model
        // loads here rather than being refused -- but it is an expectation read off the config,
        // not a measurement, and it is settled by full-model parity against the reference and not
        // by this comment. See experiments/edgerock-decoder/IMPLEMENTATION.md.
        if ("gemma-embedding2".equals(modelFamily)) {
          requireLlamaAdapterModel(activatedAdapterDirectory, modelFamily);
          loaded =
              loadEmbeddingGemma2(modelPath, file, runtime, planConfiguration, batchedMatrixKernel);
        } else if ("gemma4".equals(modelFamily)) {
          requireLlamaAdapterModel(activatedAdapterDirectory, modelFamily);
          loaded =
              loadGemma4(
                  modelPath,
                  file,
                  modelFamily,
                  runtime,
                  planConfiguration,
                  backendConfiguration,
                  batchedMatrixKernel);
        } else if ("qwen35".equals(modelFamily)
            || "qwen35moe".equals(modelFamily)
            || "qwen3next".equals(modelFamily)
            || "edgerock".equals(modelFamily)) {
          requireLlamaAdapterModel(activatedAdapterDirectory, modelFamily);
          loaded =
              loadQwen35(
                  modelPath, file, modelFamily, runtime, planConfiguration, batchedMatrixKernel);
        } else if ("gpt-oss".equals(modelFamily)) {
          requireLlamaAdapterModel(activatedAdapterDirectory, modelFamily);
          loaded = loadGgufGptOss(modelPath, file, runtime, planConfiguration, batchedMatrixKernel);
        } else if ("flint".equals(modelFamily)) {
          requireLlamaAdapterModel(activatedAdapterDirectory, modelFamily);
          loaded = loadFlint(modelPath, file, runtime, planConfiguration, batchedMatrixKernel);
        } else if ("deepseek2".equals(modelFamily)) {
          requireLlamaAdapterModel(activatedAdapterDirectory, modelFamily);
          loaded = loadDeepseek2(modelPath, file, runtime, planConfiguration, batchedMatrixKernel);
        } else if ("gemma3n".equals(modelFamily)) {
          requireLlamaAdapterModel(activatedAdapterDirectory, modelFamily);
          loaded = loadGemma3n(modelPath, file, runtime, planConfiguration, batchedMatrixKernel);
        } else if ("lfm2".equals(modelFamily) || "lfm2moe".equals(modelFamily)) {
          // Both strings reach the same decoder: lfm2moe keeps every structural property of lfm2
          // and replaces the feed-forward on its routed blocks. Lfm2Config accepts either and
          // reports which one it read, so the family is threaded through rather than assumed.
          requireLlamaAdapterModel(activatedAdapterDirectory, modelFamily);
          loaded =
              loadLfm2(
                  modelPath, file, modelFamily, runtime, planConfiguration, batchedMatrixKernel);
        } else if ("bert".equals(modelFamily) || "nomic-bert".equals(modelFamily)) {
          requireLlamaAdapterModel(activatedAdapterDirectory, modelFamily);
          loaded = loadBert(modelPath, file, runtime, planConfiguration, batchedMatrixKernel);
        } else {
          loaded =
              loadLlama(
                  modelPath,
                  file,
                  modelFamily,
                  runtime,
                  planConfiguration,
                  batchedMatrixKernel,
                  batchedAttentionKernel,
                  activatedAdapterDirectory,
                  arena);
        }
      }

      BackendDiagnostics diagnostics =
          kernelDiagnostics(
              endOfGenerationDiagnostics(
                  backendConfiguration.enrich(
                      architectureDiagnostics(
                          loaded.executionPlan().diagnostics(), loaded.decoder())),
                  tokenizer),
              batchedMatrixKernel,
              matrixKernelRoute,
              batchedAttentionKernel);

      return new PureJavaBackend(
          modelPath,
          arenaOwner,
          tokenizer,
          loaded.decoder(),
          loaded.metadata(),
          loaded.contextCapacity(),
          loaded.executionPlan(),
          diagnostics,
          batchedMatrixKernel,
          batchedAttentionKernel);
    } catch (IOException e) {
      closeAfterFailure(null, arenaOwner, batchedMatrixKernel, batchedAttentionKernel, e);
      throw new UncheckedIOException("Failed to load model: " + modelPath, e);
    } catch (RuntimeException | Error e) {
      closeAfterFailure(
          loaded == null ? null : loaded.decoder(),
          arenaOwner,
          batchedMatrixKernel,
          batchedAttentionKernel,
          e);
      throw e;
    }
  }

  private static LoadedDecoder loadNeedle2(
      Path modelPath,
      CactNeedle2Layout layout,
      CactTokenizer tokenizer,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    CactHeader config = layout.header();
    int queryWidth = Math.multiplyExact(config.queryHeadCount(), config.headWidth());
    int kvWidth = Math.multiplyExact(config.kvHeadCount(), config.headWidth());
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            ModelTopology.mappedArchitecture(
                "needle2", queryWidth, kvWidth, kvWidth, config.layerCount()),
            planConfiguration,
            batchedMatrixKernel);
    int contextCapacity = runtimeContextLength(config.maximumSequenceLength(), planConfiguration);
    ModelMetadata metadata =
        new ModelMetadata(
            "needle2",
            modelPath.getFileName().toString(),
            config.maximumSequenceLength(),
            config.vocabularySize(),
            config.modelWidth(),
            config.layerCount(),
            config.queryHeadCount(),
            config.kvHeadCount());
    return new LoadedDecoder(
        new Needle2DecoderAdapter(
            Needle2Weights.load(layout), contextCapacity, tokenizer.tokenId("</tools>")),
        metadata,
        contextCapacity,
        executionPlan);
  }

  private static LoadedDecoder loadBert(
      Path modelPath,
      GgufFile file,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    BertConfig config = BertConfig.fromMetadata(file.metadata());
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            ModelTopology.mappedArchitecture(
                "bert",
                config.embeddingDim(),
                config.embeddingDim(),
                config.embeddingDim(),
                config.numLayers()),
            planConfiguration,
            batchedMatrixKernel);
    int contextCapacity = runtimeContextLength(config.contextLength(), planConfiguration);
    ModelMetadata metadata =
        new ModelMetadata(
            config.architecture(),
            modelPath.getFileName().toString(),
            config.contextLength(),
            config.vocabSize(),
            config.embeddingDim(),
            config.numLayers(),
            config.numHeads(),
            config.numHeads());
    return new LoadedDecoder(
        new EncoderDecoderAdapter(BertForwardPass.fromGgufFile(file, config, batchedMatrixKernel)),
        metadata,
        contextCapacity,
        executionPlan);
  }

  private static LoadedDecoder loadHuggingFaceQwen2(
      Path modelPath,
      Qwen2HuggingFaceConfig huggingFaceConfig,
      SafetensorsTensorSource tensors,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      BatchedCausalAttentionKernel batchedAttentionKernel) {
    LlamaConfig config = huggingFaceConfig.model();
    LlamaWeights weights = LlamaWeights.fromQwen2Safetensors(tensors, huggingFaceConfig);
    String modelFamily = "qwen2";
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            ModelTopology.from(modelFamily, config, weights),
            planConfiguration,
            batchedMatrixKernel);
    int contextCapacity = runtimeContextLength(config.contextLength(), planConfiguration);
    KvCache cache =
        new KvCache(config.numLayers(), contextCapacity, config.keyDim(), config.valueDim());
    PureJavaDecoder decoder =
        new LlamaDecoder(
            new LlamaForwardPass(
                config,
                weights,
                cache,
                executionPlan,
                batchedMatrixKernel,
                batchedAttentionKernel));
    ModelMetadata metadata =
        new ModelMetadata(
            modelFamily,
            modelPath.getFileName().toString(),
            config.contextLength(),
            config.vocabSize(),
            config.embeddingDim(),
            config.numLayers(),
            config.numHeads(),
            config.numKvHeads());
    return new LoadedDecoder(decoder, metadata, contextCapacity, executionPlan);
  }

  /**
   * The GGUF release of GPT-OSS, which is the same decoder over a different weight layout.
   *
   * <p>Separate from {@link #loadHuggingFaceGptOss} only in where the weights come from: the config
   * is built from the GGUF header rather than a {@code config.json}, and the graph is handed a GGUF
   * file.
   */
  private static LoadedDecoder loadGgufGptOss(
      Path modelPath,
      GgufFile file,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    GptOssConfig config = GptOssConfig.fromGgufMetadata(file.metadata());
    String modelFamily = "gpt-oss";
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            ModelTopology.mappedArchitecture(
                modelFamily,
                config.queryDimension(),
                config.keyValueDimension(),
                config.keyValueDimension(),
                config.numLayers()),
            planConfiguration,
            batchedMatrixKernel);
    int contextCapacity = runtimeContextLength(config.maxPosition(), planConfiguration);
    PureJavaDecoder decoder =
        new GptOssDecoderAdapter(GptOssForwardPass.loadGguf(config, file, contextCapacity));
    ModelMetadata metadata =
        new ModelMetadata(
            modelFamily,
            modelName(modelPath, file),
            config.maxPosition(),
            config.vocabSize(),
            config.hiddenSize(),
            config.numLayers(),
            config.numHeads(),
            config.numKvHeads());
    return new LoadedDecoder(decoder, metadata, contextCapacity, executionPlan);
  }

  private static LoadedDecoder loadHuggingFaceGptOss(
      Path modelPath,
      GptOssConfig config,
      SafetensorsTensorSource tensors,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    String modelFamily = "gpt-oss";
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            ModelTopology.mappedArchitecture(
                modelFamily,
                config.queryDimension(),
                config.keyValueDimension(),
                config.keyValueDimension(),
                config.numLayers()),
            planConfiguration,
            batchedMatrixKernel);
    int contextCapacity = runtimeContextLength(config.maxPosition(), planConfiguration);
    PureJavaDecoder decoder =
        new GptOssDecoderAdapter(GptOssForwardPass.load(config, tensors, contextCapacity));
    ModelMetadata metadata =
        new ModelMetadata(
            modelFamily,
            modelPath.getFileName().toString(),
            config.maxPosition(),
            config.vocabSize(),
            config.hiddenSize(),
            config.numLayers(),
            config.numHeads(),
            config.numKvHeads());
    return new LoadedDecoder(decoder, metadata, contextCapacity, executionPlan);
  }

  private static LoadedDecoder loadHuggingFaceMobileMoe(
      Path modelPath,
      MobileMoeHuggingFaceConfig config,
      SafetensorsTensorSource tensors,
      Arena arena,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    String modelFamily = "mobilemoe";
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            ModelTopology.mappedArchitecture(
                modelFamily,
                config.queryDimension(),
                config.keyValueDimension(),
                config.keyValueDimension(),
                config.numLayers()),
            planConfiguration,
            batchedMatrixKernel);
    int contextCapacity = runtimeContextLength(config.contextLength(), planConfiguration);
    PureJavaDecoder decoder =
        new MobileMoeDecoderAdapter(
            MobileMoeForwardPass.load(config, tensors, contextCapacity, arena));
    ModelMetadata metadata =
        new ModelMetadata(
            modelFamily,
            modelPath.getFileName().toString(),
            config.contextLength(),
            config.vocabSize(),
            config.hiddenSize(),
            config.numLayers(),
            config.numHeads(),
            config.numKvHeads());
    return new LoadedDecoder(decoder, metadata, contextCapacity, executionPlan);
  }

  private static LoadedDecoder loadLlama(
      Path modelPath,
      GgufFile file,
      String modelFamily,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      BatchedCausalAttentionKernel batchedAttentionKernel,
      Path activatedAdapterDirectory,
      Arena arena)
      throws IOException {
    LlamaConfig config = LlamaConfig.fromMetadata(file.metadata());
    LlamaWeights weights = LlamaWeights.fromGgufFile(file, config);
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            ModelTopology.from(modelFamily, config, weights),
            planConfiguration,
            batchedMatrixKernel);
    int contextCapacity = runtimeContextLength(config.contextLength(), planConfiguration);
    PureJavaDecoder decoder;
    if (config.usesBidirectionalAttention()) {
      requireLlamaAdapterModel(activatedAdapterDirectory, config.architecture().toString());
      // An encoder holds no KV cache: every position depends on every other, so there is nothing
      // from a previous step to reuse.
      decoder =
          new EncoderDecoderAdapter(
              new EncoderForwardPass(
                  config,
                  weights,
                  DenseProjectionHead.load(file, modelFamily, config.embeddingDim()).orElse(null),
                  batchedMatrixKernel));
    } else {
      ActivatedLoraAdapter activatedAdapter =
          activatedAdapterDirectory == null
              ? null
              : ActivatedLoraAdapter.open(
                  activatedAdapterDirectory,
                  arena,
                  modelPath,
                  new Architecture(
                      config.numLayers(),
                      config.embeddingDim(),
                      config.queryDim(),
                      config.keyDim(),
                      config.valueDim(),
                      config.attentionOutputDim(),
                      config.hiddenDim(),
                      config.numHeads(),
                      config.numKvHeads(),
                      !config.usesNeoxRope()));
      KvCache cache =
          new KvCache(config.numLayers(), contextCapacity, config.keyDim(), config.valueDim());
      LlamaForwardPass forwardPass =
          activatedAdapter == null
              ? new LlamaForwardPass(
                  config,
                  weights,
                  cache,
                  executionPlan,
                  batchedMatrixKernel,
                  batchedAttentionKernel)
              : new LlamaForwardPass(
                  config,
                  weights,
                  cache,
                  executionPlan,
                  batchedMatrixKernel,
                  batchedAttentionKernel,
                  activatedAdapter);
      decoder = new LlamaDecoder(forwardPass);
    }
    ModelMetadata metadata =
        new ModelMetadata(
            modelFamily,
            modelName(modelPath, file),
            config.contextLength(),
            config.vocabSize(),
            config.embeddingDim(),
            config.numLayers(),
            config.numHeads(),
            config.numKvHeads());
    return new LoadedDecoder(decoder, metadata, contextCapacity, executionPlan);
  }

  private static void requireGgufAdapterModel(Path adapterDirectory, Path modelPath) {
    if (adapterDirectory != null) {
      throw new IllegalArgumentException(
          "activated adapters require a causal Llama-family GGUF model, not " + modelPath);
    }
  }

  private static void requireLlamaAdapterModel(Path adapterDirectory, String modelFamily) {
    if (adapterDirectory != null) {
      throw new IllegalArgumentException(
          "activated adapters require a causal Llama-family graph; got " + modelFamily);
    }
  }

  private static LoadedDecoder loadGemma4(
      Path modelPath,
      GgufFile file,
      String modelFamily,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      BackendConfiguration backendConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel)
      throws IOException {
    Gemma4Config config = Gemma4Config.fromMetadata(file.metadata());
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime, gemma4Topology(file, config), planConfiguration, batchedMatrixKernel);
    ModelMetadata metadata =
        new ModelMetadata(
            modelFamily,
            modelName(modelPath, file),
            config.contextLength(),
            config.vocabSize(),
            config.embeddingDim(),
            config.numLayers(),
            config.numHeads(),
            config.numKvHeads(0));
    int contextCapacity = runtimeContextLength(config.contextLength(), planConfiguration);
    Gemma4Decoder decoder = Gemma4Decoder.load(file, contextCapacity, batchedMatrixKernel);
    return new LoadedDecoder(
        new Gemma4DecoderAdapter(decoder), metadata, contextCapacity, executionPlan);
  }

  /**
   * Loads the LFM2 hybrid decoder.
   *
   * <p>The execution plan is built from a mapped-architecture topology rather than a per-layer
   * tensor one: most LFM2 layers have no attention projections at all, so there is no uniform
   * query, key and value set for the planner to inspect. The attention layers' dimensions are
   * reported, which is what the plan's kernel choices key on.
   */
  private static LoadedDecoder loadDeepseek2(
      Path modelPath,
      GgufFile file,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    Deepseek2Config config = Deepseek2Config.fromMetadata(file.metadata());
    // Conservative: this decoder runs one token at a time, so the planner has no batched projection
    // to
    // choose a kernel for.
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            ModelTopology.mappedArchitecture(
                "deepseek2",
                config.queryDim(),
                config.cachedKeyDim(),
                config.cachedValueDim(),
                config.numLayers()),
            planConfiguration,
            batchedMatrixKernel);
    int contextCapacity = runtimeContextLength(config.contextLength(), planConfiguration);
    PureJavaDecoder decoder =
        new Deepseek2DecoderAdapter(
            Deepseek2ForwardPass.fromGgufFile(file, config, contextCapacity, batchedMatrixKernel));
    ModelMetadata metadata =
        new ModelMetadata(
            "deepseek2",
            modelName(modelPath, file),
            config.contextLength(),
            config.vocabSize(),
            config.embeddingDim(),
            config.numLayers(),
            config.numHeads(),
            config.numHeads());
    return new LoadedDecoder(decoder, metadata, contextCapacity, executionPlan);
  }

  private static LoadedDecoder loadFlint(
      Path modelPath,
      GgufFile file,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    FlintConfig config = FlintConfig.fromMetadata(file.metadata());
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            ModelTopology.mappedArchitecture(
                "flint",
                config.queryDimension(),
                config.keyValueDimension(),
                config.keyValueDimension(),
                config.numLayers()),
            planConfiguration,
            batchedMatrixKernel);
    int capacity = runtimeContextLength(config.maxPosition(), planConfiguration);
    PureJavaDecoder decoder =
        new FlintDecoderAdapter(
            FlintForwardPass.loadGguf(config, file, capacity, batchedMatrixKernel));
    ModelMetadata metadata =
        new ModelMetadata(
            "flint",
            modelName(modelPath, file),
            config.maxPosition(),
            config.vocabSize(),
            config.hiddenSize(),
            config.numLayers(),
            config.numHeads(),
            config.numKvHeads());
    return new LoadedDecoder(decoder, metadata, capacity, executionPlan);
  }

  private static LoadedDecoder loadGemma3n(
      Path modelPath,
      GgufFile file,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    Gemma3nConfig config = Gemma3nConfig.fromMetadata(file.metadata());
    // A conservative topology: this decoder runs one token at a time, so the planner has no batched
    // projection to choose a kernel for, and reporting the real tensor types would advertise a
    // batched path that does not exist here.
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            ModelTopology.mappedArchitecture(
                "gemma3n", config.queryDim(), config.keyDim(), config.keyDim(), config.numLayers()),
            planConfiguration,
            batchedMatrixKernel);
    int contextCapacity = runtimeContextLength(config.contextLength(), planConfiguration);
    PureJavaDecoder decoder =
        new Gemma3nDecoderAdapter(
            Gemma3nForwardPass.fromGgufFile(file, config, contextCapacity, batchedMatrixKernel));
    ModelMetadata metadata =
        new ModelMetadata(
            "gemma3n",
            modelName(modelPath, file),
            config.contextLength(),
            config.vocabSize(),
            config.embeddingDim(),
            config.numLayers(),
            config.numHeads(),
            config.numKvHeads());
    return new LoadedDecoder(decoder, metadata, contextCapacity, executionPlan);
  }

  private static LoadedDecoder loadEmbeddingGemma2(
      Path modelPath,
      GgufFile file,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    EmbeddingGemma2Config config = EmbeddingGemma2Config.fromMetadata(file.metadata());
    int contextCapacity = runtimeContextLength(config.contextLength(), planConfiguration);
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            ModelTopology.mappedArchitecture(
                "gemma-embedding2",
                config.numHeads() * config.fullHeadDim(),
                config.kvHeads().get(0) * config.headDim(0),
                config.kvHeads().get(0) * config.headDim(0),
                config.numLayers()),
            planConfiguration,
            batchedMatrixKernel);
    PureJavaDecoder decoder =
        new EncoderDecoderAdapter(
            EmbeddingGemma2Encoder.fromGgufFile(
                file, config, contextCapacity, batchedMatrixKernel));
    ModelMetadata metadata =
        new ModelMetadata(
            "gemma-embedding2",
            modelName(modelPath, file),
            config.contextLength(),
            config.vocabSize(),
            config.outputDim(),
            config.numLayers(),
            config.numHeads(),
            config.kvHeads().get(0));
    return new LoadedDecoder(decoder, metadata, contextCapacity, executionPlan);
  }

  private static LoadedDecoder loadLfm2(
      Path modelPath,
      GgufFile file,
      String modelFamily,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    Lfm2Config config = Lfm2Config.fromMetadata(file.metadata());
    int firstAttentionLayer = -1;
    for (int layer = 0; layer < config.numLayers(); layer++) {
      if (config.usesAttention(layer)) {
        firstAttentionLayer = layer;
        break;
      }
    }
    int keyDim = config.keyDim(firstAttentionLayer);
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(
            runtime,
            // The family string, not the literal "lfm2": a routed file and a dense one have
            // different feed-forward shapes, and a topology that called them the same thing would
            // make the planner's record of what it planned untrue.
            ModelTopology.mappedArchitecture(
                modelFamily, config.queryDim(), keyDim, keyDim, config.numLayers()),
            planConfiguration,
            batchedMatrixKernel);
    int contextCapacity = runtimeContextLength(config.contextLength(), planConfiguration);
    // An lfm2 file that declares attention.causal = false is an encoder, and the decoder cannot
    // serve it: its attention would mask away the tokens the model was trained to see and its
    // convolution would look only backwards. Measured against llama.cpp, the decoder returned
    // worst-probe cosine 0.03 on all seven LFM2.5-Embedding artifacts.
    PureJavaDecoder decoder =
        config.encodesWholeSequence()
            ? new EncoderDecoderAdapter(
                Lfm2SequenceEncoder.fromGgufFile(file, config, batchedMatrixKernel))
            : new Lfm2DecoderAdapter(
                Lfm2ForwardPass.fromGgufFile(file, config, contextCapacity, batchedMatrixKernel));
    ModelMetadata metadata =
        new ModelMetadata(
            modelFamily,
            modelName(modelPath, file),
            config.contextLength(),
            config.vocabSize(),
            config.embeddingDim(),
            config.numLayers(),
            config.numHeads(),
            config.numKvHeads(firstAttentionLayer));
    return new LoadedDecoder(decoder, metadata, contextCapacity, executionPlan);
  }

  private static LoadedDecoder loadQwen35(
      Path modelPath,
      GgufFile file,
      String modelFamily,
      RuntimeFingerprint runtime,
      PureJavaPlanConfiguration planConfiguration,
      GgufBatchedMatrixKernel batchedMatrixKernel) {
    Qwen35Config config = Qwen35Config.fromMetadata(file.metadata());
    Qwen35ForwardPass graph = Qwen35ForwardPass.fromGgufFile(file, batchedMatrixKernel);
    PureJavaExecutionPlan executionPlan =
        ExecutionPlanner.plan(runtime, graph.topology(), planConfiguration, batchedMatrixKernel);
    int contextCapacity = runtimeContextLength(config.contextLength(), planConfiguration);
    ModelMetadata metadata =
        new ModelMetadata(
            // qwen35, qwen35moe and qwen3next share this decoder but are not the same model
            // family, and the reported architecture is what qualification records against a model.
            modelFamily,
            modelName(modelPath, file),
            config.contextLength(),
            config.vocabSize(),
            config.embeddingDim(),
            config.numLayers(),
            config.numHeads(),
            config.numKvHeads());
    PureJavaDecoder decoder =
        new Qwen35DecoderAdapter(graph.withExecutionPlan(executionPlan), contextCapacity);
    return new LoadedDecoder(decoder, metadata, contextCapacity, executionPlan);
  }

  @Override
  public String name() {
    return "pure-java";
  }

  @Override
  public ModelMetadata metadata() {
    return modelMetadata;
  }

  @Override
  public int contextCapacity() {
    return contextCapacity;
  }

  /** Returns the immutable execution plan selected while loading this model. */
  public PureJavaExecutionPlan executionPlan() {
    return executionPlan;
  }

  @Override
  public BackendDiagnostics diagnostics() {
    return PerformanceCliffs.enrich(diagnostics);
  }

  @Override
  public Tokenizer tokenizer() {
    return tokenizer;
  }

  @Override
  public int maxBatchSize() {
    checkOpen();
    return decoder.maxBatchSize();
  }

  String attentionKernelImplementation() {
    checkOpen();
    return batchedAttentionKernel.getClass().getSimpleName();
  }

  /** Whether this loaded graph accepts projected image rows. */
  public boolean supportsEmbeddingInput() {
    checkOpen();
    return decoder instanceof LlamaDecoder llama
        && llama.config().architecture()
            == com.integrallis.models.backend.purejava.llama.DecoderArchitecture.LLAMA;
  }

  /** Dimension of the supported decoder's image input rows. */
  public int embeddingInputDimension() {
    checkOpen();
    if (!supportsEmbeddingInput())
      throw new UnsupportedOperationException("Image input requires a Llama decoder");
    return ((LlamaDecoder) decoder).config().embeddingDim();
  }

  /** Consumes projected image rows in the same sequence as text prefill and decode. */
  public float[] prefillEmbeddings(float[] embeddings, int startPosition) {
    checkOpen();
    if (!supportsEmbeddingInput())
      throw new UnsupportedOperationException("Image input requires a Llama decoder");
    return ((LlamaDecoder) decoder).prefillEmbeddings(embeddings, startPosition);
  }

  /**
   * Consumes projected image rows into one session, so an image can be part of a frozen, forked or
   * portable prefix (#425). Batched like session token prefill when the plan batches (#492); see
   * {@link com.integrallis.models.backend.purejava.llama.LlamaForwardPass#prefillEmbeddings(
   * com.integrallis.models.backend.purejava.llama.LlamaForwardPass.Session, float[], int)}.
   */
  public float[] prefillEmbeddings(
      InferenceSession session, float[] embeddings, int startPosition) {
    PureJavaInferenceSession state = requireOpen(session);
    if (!supportsEmbeddingInput())
      throw new UnsupportedOperationException("Image input requires a Llama decoder");
    return ((LlamaDecoder) decoder).prefillEmbeddings(state.delegate, embeddings, startPosition);
  }

  @Override
  public float[] forward(int token, int position) {
    checkOpen();
    return decoder.forward(token, position);
  }

  @Override
  public float[] forwardTransient(int token, int position) {
    checkOpen();
    return decoder.forwardTransient(token, position);
  }

  @Override
  public float[] prefill(int[] tokens, int startPosition) {
    checkOpen();
    return decoder.prefill(tokens, startPosition);
  }

  /**
   * Runs the stack over a sequence and returns the final position's hidden state.
   *
   * <p>Skips the vocabulary projection, which is the widest matmul in the pass — so producing an
   * embedding costs less per token than generating one.
   *
   * <p>The array is backend-owned scratch, valid until the next call. Copy it to keep it.
   */
  @Override
  public float[] prefillHiddenState(int[] tokens, int startPosition) {
    checkOpen();
    return decoder.prefillHiddenState(tokens, startPosition);
  }

  /**
   * Runs one step and returns its hidden state instead of logits.
   *
   * <p>Needed for mean pooling, which reduces over every position rather than only the last.
   *
   * <p>The array is backend-owned scratch, valid until the next call.
   */
  public float[] hiddenState(int token, int position) {
    checkOpen();
    return decoder.hiddenState(token, position);
  }

  /**
   * The GGUF or CACT file this backend was loaded from; empty for a Hugging Face directory, whose
   * weights are spread over several files.
   */
  @Override
  public Optional<Path> weightsFile() {
    return modelPath != null && Files.isRegularFile(modelPath)
        ? Optional.of(modelPath)
        : Optional.empty();
  }

  /** Whether this model's architecture exposes hidden states for embedding. */
  @Override
  public boolean supportsHiddenState() {
    return decoder.supportsHiddenState();
  }

  /**
   * Encodes a whole sequence into one vector using the model's own pooling and projection.
   *
   * <p>Available only where the model owns its embedding pipeline; check {@link
   * #supportsSequenceEmbedding()} first.
   *
   * @param tokens the tokenized text
   * @return a newly allocated pooled embedding, not normalized
   */
  public float[] embedSequence(int[] tokens) {
    checkOpen();
    return decoder.embedSequence(tokens);
  }

  /**
   * Encodes several independent sequences using the model's own pooling and projection.
   *
   * <p>Each vector equals what {@link #embedSequence(int[])} returns for that sequence alone; an
   * encoder with a packed multi-sequence pass runs them together, others run them in turn. The
   * caller bounds how many tokens one call carries, because a packed pass holds activations for all
   * of them at once.
   *
   * @param sequences one tokenized text per document
   * @return newly allocated pooled embeddings, not normalized, in input order
   */
  public float[][] embedSequences(int[][] sequences) {
    checkOpen();
    return decoder.embedSequences(sequences);
  }

  /** Whether this model encodes whole sequences rather than exposing per-position states. */
  public boolean supportsSequenceEmbedding() {
    return decoder.supportsSequenceEmbedding();
  }

  @Override
  public boolean supportsContrastiveEncoding() {
    return decoder.supportsContrastiveEncoding();
  }

  @Override
  public int contrastiveDimension() {
    checkOpen();
    return decoder.contrastiveDimension();
  }

  @Override
  public float[] encodeContrastive(int[] tokens) {
    checkOpen();
    return decoder.encodeContrastive(tokens);
  }

  @Override
  public boolean supportsConfidenceScoring() {
    return decoder.supportsConfidenceScoring();
  }

  @Override
  public float scoreConfidence(int[] tokens) {
    checkOpen();
    return decoder.scoreConfidence(tokens);
  }

  @Override
  public InferenceSession openSession() {
    checkOpen();
    return registerSession(decoder.openSession());
  }

  @Override
  public boolean supportsSharedPrefixes() {
    checkOpen();
    return decoder.supportsSharedPrefixes();
  }

  @Override
  public boolean supportsActivatedBranch() {
    checkOpen();
    return decoder.supportsActivatedBranch();
  }

  @Override
  public Optional<ActivatedAdapterMetadata> activatedAdapter() {
    checkOpen();
    return decoder.activatedAdapter();
  }

  @Override
  public void activateAdapter(InferenceSession session) {
    PureJavaInferenceSession state = requireOpen(session);
    if (!decoder.supportsActivatedBranch()) {
      throw new IllegalStateException("loaded model has no activated adapter");
    }
    decoder.activateAdapter(state.delegate);
  }

  @Override
  public SharedInferencePrefix freezePrefix(InferenceSession source) {
    PureJavaInferenceSession session = requireOpen(source);
    if (!decoder.supportsSharedPrefixes()) {
      throw new UnsupportedOperationException(
          "model family " + modelMetadata.modelFamily() + " cannot share KV-cache prefixes");
    }
    PureJavaDecoder.SharedPrefix prefix = decoder.freezePrefix(session.delegate);
    session.closed = true;
    activeSessions.remove(session);
    session.delegate = null;
    return new PureJavaSharedPrefix(this, prefix);
  }

  @Override
  public boolean supportsPortablePrefixes() {
    return portablePrefixCapabilities().supported();
  }

  @Override
  public PortablePrefixCapabilities portablePrefixCapabilities() {
    checkOpen();
    var truncation = decoder.portablePrefixTruncation();
    if (truncation == PortablePrefixCapabilities.Truncation.UNSUPPORTED)
      return PortablePrefixCapabilities.unsupported(
          PortablePrefixCapabilities.Status.DECODER_STATE_UNSUPPORTED);
    if (!Files.isRegularFile(modelPath))
      return PortablePrefixCapabilities.unsupported(
          PortablePrefixCapabilities.Status.MODEL_IDENTITY_UNAVAILABLE);
    if (decoder.supportsActivatedBranch())
      return PortablePrefixCapabilities.unsupported(
          PortablePrefixCapabilities.Status.ACTIVATED_STATE_UNSUPPORTED);
    // A session prefix never holds native attention state (the kernel serves only the default
    // sequence; sessions run on the Java cache), but a kernel can still change session arithmetic
    // (its rotary recurrence is part of the fingerprint), so only kernels that declare themselves
    // portable are admitted (#425).
    if (!batchedAttentionKernel.supportsPortableState())
      return PortablePrefixCapabilities.unsupported(
          PortablePrefixCapabilities.Status.ATTENTION_STATE_UNSUPPORTED);
    // MATRIX_KERNEL_UNSUPPORTED for a kernel that has not opted in; NATIVE_IDENTITY_UNAVAILABLE for
    // a native kernel that could not establish the identity of the library it loaded (#482).
    var matrixBlocker = batchedMatrixKernel.portablePrefixBlocker();
    if (matrixBlocker.isPresent())
      return PortablePrefixCapabilities.unsupported(matrixBlocker.orElseThrow());
    return PortablePrefixCapabilities.supported(truncation);
  }

  @Override
  public String portablePrefixFingerprint() throws IOException {
    checkOpen();
    if (!supportsPortablePrefixes())
      throw new UnsupportedOperationException("model cannot transfer KV prefixes");
    if (portableFingerprint == null) {
      String settings =
          decoder.portablePrefixConfiguration()
              + ";context="
              + contextCapacity
              + ";runtime="
              + executionPlan.runtime()
              + ";plan="
              + diagnostics.planVersion()
              + ";settings="
              + new java.util.TreeMap<>(diagnostics.environment())
              + ";matrix="
              + batchedMatrixKernel.portablePrefixFingerprint()
              + ";attention="
              + batchedAttentionKernel.getClass().getName();
      portableFingerprint =
          com.integrallis.models.backend.purejava.cache.PrefixFingerprint.of(
              modelPath,
              settings,
              java.util.stream.Stream.concat(
                      java.util.Arrays.stream(decoder.portablePrefixImplementations()),
                      java.util.stream.Stream.of(
                          com.integrallis.vectors.core.VectorUtil.class,
                          batchedMatrixKernel.getClass(),
                          batchedAttentionKernel.getClass()))
                  .toArray(Class<?>[]::new));
    }
    return portableFingerprint;
  }

  @Override
  public long portablePrefixBytes(int tokenCount) {
    checkOpen();
    if (!supportsPortablePrefixes())
      throw new UnsupportedOperationException("model cannot transfer KV prefixes");
    // Identity, the attention-state length field (always zero, see writePrefix), the decoder state.
    return Math.addExact(32L + Integer.BYTES, decoder.portablePrefixBytes(tokenCount));
  }

  @Override
  public SharedInferencePrefix truncatePrefix(SharedInferencePrefix prefix, int tokenCount) {
    checkOpen();
    return new PureJavaSharedPrefix(
        this, decoder.truncatePrefix(requirePrefix(prefix).delegate, tokenCount));
  }

  @Override
  public void writePrefix(SharedInferencePrefix prefix, int tokenCount, java.io.DataOutput output)
      throws IOException {
    var owned = requirePrefix(prefix);
    // Fixed-size identity avoids peer-controlled string allocation on import.
    output.write(java.util.HexFormat.of().parseHex(portablePrefixFingerprint()));
    // The wire format keeps a native-attention length field, and it is always zero. The batched
    // attention kernel serves only the default sequence; a session prefix lives entirely in the
    // Java
    // KV cache. The kernel's retained store is the default sequence's, not this prefix's: exporting
    // it would ship unrelated state, and importing it would overwrite a receiver's live default
    // sequence (#425).
    output.writeInt(0);
    decoder.writePrefix(owned.delegate, tokenCount, output);
  }

  @Override
  public SharedInferencePrefix readPrefix(java.io.DataInput input, int tokenCount, long maxBytes)
      throws IOException {
    // 32 (fingerprint) + 4 (attention length) + 20 (decoder header) = 56 minimum
    if (maxBytes < 56) throw new IOException("prefix exceeds import budget");
    byte[] identity = new byte[32];
    input.readFully(identity);
    if (!java.security.MessageDigest.isEqual(
        identity, java.util.HexFormat.of().parseHex(portablePrefixFingerprint()))) {
      throw new IOException("incompatible model or KV execution identity");
    }
    int attentionLength = input.readInt();
    if (attentionLength != 0) {
      // Never applied: see writePrefix. Refused before any of it is read or the receiver touched.
      throw new IOException(
          "invalid native attention state length "
              + attentionLength
              + ": a session prefix carries no native attention state");
    }
    return new PureJavaSharedPrefix(this, decoder.readPrefix(input, tokenCount, maxBytes - 36));
  }

  @Override
  public void writePrefixBlock(
      SharedInferencePrefix prefix, int startToken, int endToken, java.io.DataOutput output)
      throws IOException {
    checkOpen();
    var owned = requirePrefix(prefix);
    if (startToken < 0 || endToken > owned.delegate.checkpoint() || startToken >= endToken) {
      throw new IllegalArgumentException(
          "invalid block range [" + startToken + ", " + endToken + ")");
    }
    output.write(java.util.HexFormat.of().parseHex(portablePrefixFingerprint()));
    output.writeInt(1); // block count in this self-contained unit
    output.writeInt(startToken);
    output.writeInt(endToken);
    decoder.writePrefixBlock(owned.delegate, startToken, endToken, output);
  }

  @Override
  public SharedInferencePrefix readPrefixBlocks(
      java.io.DataInput input, int tokenCount, long maxBytes) throws IOException {
    checkOpen();
    if (maxBytes < 44)
      throw new IOException("assembled prefix exceeds import budget"); // 32 + 4 + 4 + 4 minimum

    byte[] expectedIdentity = java.util.HexFormat.of().parseHex(portablePrefixFingerprint());
    byte[] identity = new byte[32];
    input.readFully(identity);
    if (!java.security.MessageDigest.isEqual(identity, expectedIdentity)) {
      throw new IOException("incompatible model or KV execution identity");
    }

    boolean[] covered = new boolean[tokenCount];
    var cache =
        com.integrallis.models.backend.purejava.cache.KvCache.createForAssembly(
            decoder.numLayers(),
            decoder.contextCapacity(),
            decoder.keyDim(),
            decoder.valueDim(),
            tokenCount);

    boolean firstUnit = true;
    while (true) {
      int blockCount;
      try {
        blockCount = input.readInt();
      } catch (java.io.EOFException e) {
        if (firstUnit) throw new IOException("no blocks found in assembled prefix");
        break;
      }
      if (blockCount < 0) throw new IOException("invalid block count");

      for (int b = 0; b < blockCount; b++) {
        int start, end;
        try {
          start = input.readInt();
          end = input.readInt();
        } catch (java.io.EOFException e) {
          throw new IOException("truncated block metadata");
        }
        if (start < 0 || end > tokenCount || start >= end)
          throw new IOException("invalid block range [" + start + ", " + end + ")");

        cache.readBlock(start, end, input);
        for (int i = start; i < end; i++) {
          if (covered[i]) throw new IOException("overlapping block at position " + i);
          covered[i] = true;
        }
      }

      boolean complete = true;
      for (int i = 0; i < tokenCount; i++) {
        if (!covered[i]) {
          complete = false;
          break;
        }
      }
      if (complete) break;

      // Need more blocks. Check if another unit is available.
      firstUnit = false;
      boolean moreAvailable = false;
      if (input instanceof java.io.DataInputStream dis) {
        moreAvailable = dis.available() >= 32;
      }
      if (!moreAvailable) {
        // Best-effort: try to read next identity. If EOF, we know we're done.
        try {
          input.readFully(identity);
        } catch (java.io.EOFException e) {
          throw new IOException("incomplete block coverage: missing ranges");
        }
      } else {
        input.readFully(identity);
      }
      if (!java.security.MessageDigest.isEqual(identity, expectedIdentity)) {
        throw new IOException("inconsistent identity in assembled prefix");
      }
    }

    // Verify coverage one last time
    for (int i = 0; i < tokenCount; i++) {
      if (!covered[i]) throw new IOException("incomplete block coverage at position " + i);
    }

    // Round-trip through the decoder so the returned prefix has the correct runtime type.
    var assembled = new ByteArrayOutputStream();
    cache.freezePrefix(tokenCount).writeTo(new DataOutputStream(assembled), tokenCount);
    byte[] bytes = assembled.toByteArray();
    return new PureJavaSharedPrefix(
        this,
        decoder.readPrefix(
            new DataInputStream(new ByteArrayInputStream(bytes)), tokenCount, bytes.length));
  }

  @Override
  public void validatePrefixTokens(SharedInferencePrefix prefix, int[] tokens) throws IOException {
    decoder.validatePrefixTokens(requirePrefix(prefix).delegate, tokens);
  }

  @Override
  public InferenceSession fork(SharedInferencePrefix prefix, Branch branch) {
    checkOpen();
    Objects.requireNonNull(branch, "branch");
    PureJavaSharedPrefix ownedPrefix = requirePrefix(prefix);
    boolean activated = branch == Branch.ACTIVATED_ADAPTER;
    if (activated && !decoder.supportsActivatedBranch()) {
      throw new IllegalStateException("loaded model has no activated adapter");
    }
    return registerSession(decoder.fork(ownedPrefix.delegate, activated));
  }

  @Override
  public boolean sharesPrefixStorage(InferenceSession first, InferenceSession second) {
    return decoder.sharesPrefixStorage(requireOpen(first).delegate, requireOpen(second).delegate);
  }

  @Override
  public float[] forward(InferenceSession session, int token, int position) {
    return decoder.forward(requireOpen(session).delegate, token, position);
  }

  @Override
  public float[] forwardTransient(InferenceSession session, int token, int position) {
    return decoder.forwardTransient(requireOpen(session).delegate, token, position);
  }

  @Override
  public float[] prefill(InferenceSession session, int[] tokens, int startPosition) {
    return decoder.prefill(requireOpen(session).delegate, tokens, startPosition);
  }

  @Override
  public float[] forwardHiddenState(int token, int position) {
    return decoder.hiddenState(token, position).clone();
  }

  @Override
  public float[] forwardHiddenStateTransient(int token, int position) {
    return decoder.hiddenState(token, position);
  }

  @Override
  public float[] forwardHiddenState(InferenceSession session, int token, int position) {
    return decoder.hiddenState(requireOpen(session).delegate, token, position);
  }

  @Override
  public float[] forwardHiddenStateTransient(InferenceSession session, int token, int position) {
    return decoder.hiddenStateTransient(requireOpen(session).delegate, token, position);
  }

  @Override
  public float[] prefillHiddenState(InferenceSession session, int[] tokens, int startPosition) {
    return decoder.prefillHiddenState(requireOpen(session).delegate, tokens, startPosition);
  }

  @Override
  public boolean supportsRaggedPrefillBatch() {
    return decoder.supportsRaggedPrefillBatch();
  }

  @Override
  public LogitBatch prefillBatch(InferenceSession[] sessions, int[][] tokenBatches) {
    if (!decoder.supportsRaggedPrefillBatch()) {
      return PortablePrefixInferenceBackend.super.prefillBatch(sessions, tokenBatches);
    }
    return decoder.prefillBatch(unwrapSessions(sessions), tokenBatches);
  }

  /** Whether several sessions can be prefilled together and their hidden states returned. */
  public boolean supportsBatchedHiddenStates() {
    return decoder.supportsBatchedHiddenStates();
  }

  /**
   * Prefills independent sessions together and returns one final normalized hidden state each.
   *
   * <p>Falls back to prefilling them one at a time where the decoder cannot batch, so a caller gets
   * the same answers either way and only the cost changes.
   */
  public float[][] prefillBatchHiddenStates(
      InferenceSession[] sessions, int[][] tokenBatches, int[] startPositions) {
    Objects.requireNonNull(sessions, "sessions");
    Objects.requireNonNull(tokenBatches, "tokenBatches");
    Objects.requireNonNull(startPositions, "startPositions");
    if (sessions.length != tokenBatches.length || sessions.length != startPositions.length) {
      throw new IllegalArgumentException(
          "sessions "
              + sessions.length
              + ", tokenBatches "
              + tokenBatches.length
              + " and startPositions "
              + startPositions.length
              + " must agree");
    }
    if (!decoder.supportsBatchedHiddenStates()) {
      // The same answers by a slower route, so a caller never has to ask which path it got.
      float[][] states = new float[sessions.length][];
      for (int index = 0; index < sessions.length; index++) {
        states[index] =
            prefillHiddenState(sessions[index], tokenBatches[index], startPositions[index]);
      }
      return states;
    }
    return decoder.prefillBatchHiddenStates(unwrapSessions(sessions), tokenBatches);
  }

  @Override
  public LogitBatch prefillBatchTransient(InferenceSession[] sessions, int[][] tokenBatches) {
    if (!decoder.supportsRaggedPrefillBatch()) {
      return PortablePrefixInferenceBackend.super.prefillBatchTransient(sessions, tokenBatches);
    }
    return decoder.prefillBatchTransient(unwrapSessions(sessions), tokenBatches);
  }

  @Override
  public LogitBatch forwardBatch(InferenceSession[] sessions, int[] tokens) {
    return decoder.forwardBatch(unwrapSessions(sessions), tokens);
  }

  @Override
  public LogitBatch forwardBatchTransient(InferenceSession[] sessions, int[] tokens) {
    return decoder.forwardBatchTransient(unwrapSessions(sessions), tokens);
  }

  @Override
  public void rewind(InferenceSession session, int checkpoint) {
    decoder.rewind(requireOpen(session).delegate, checkpoint);
  }

  @Override
  public void reset(InferenceSession session) {
    decoder.reset(requireOpen(session).delegate);
  }

  @Override
  public int checkpoint() {
    checkOpen();
    return decoder.checkpoint();
  }

  @Override
  public LogitBatch verify(int[] tokens, int startPosition) {
    checkOpen();
    return decoder.verify(tokens, startPosition);
  }

  @Override
  public LogitBatch verifyTransient(int[] tokens, int startPosition) {
    checkOpen();
    return decoder.verifyTransient(tokens, startPosition);
  }

  @Override
  public boolean supportsResumption() {
    return decoder.supportsResumption();
  }

  @Override
  public boolean supportsGroupedDecisions() {
    return decoder.supportsGroupedDecisions();
  }

  @Override
  public int maximumGroupSize() {
    return decoder.maximumGroupSize();
  }

  @Override
  public boolean groupedDecisionsMatchSingleDecisions() {
    // Yes, and measured rather than assumed. MEASURED 2026-09-24 on the shipped Qwen3.5-4B at
    // Q4_K_M: four questions over 120 tokens of shared evidence, answered as a group and then each
    // asked on its own, agreed to the bit -- 0.000e+00 on every logit of all four. The reason is
    // that this decoder's batched projection computes each row exactly as its single-row projection
    // would, so the number of rows in a call cannot reach the result. Splitting one prefill into
    // several batches is likewise bit-identical.
    return true;
  }

  @Override
  public int groupedDecisionBreakEven() {
    // Every question here ends with a single-token step through the whole of the weights in Java,
    // which is the most expensive step in a decision and the one grouping replaces with one step
    // for the group. MEASURED 2026-09-24 on a Hetzner CCX33 with the native decode kernel off:
    // 1.21x at two questions, 1.49x at five, 1.69x at twenty. Worth it from two.
    return 2;
  }

  @Override
  public float[][] decideGrouped(int[][] suffixes) {
    return decoder.decideGrouped(suffixes);
  }

  @Override
  public Resumption capture() {
    int position = decoder.checkpoint();
    Object point = decoder.captureResumption();
    return new DecoderResumption(position, point);
  }

  @Override
  public void resume(Resumption point) {
    Objects.requireNonNull(point, "point");
    if (!(point instanceof DecoderResumption resumption)) {
      throw new IllegalArgumentException("resumption was not issued by this backend");
    }
    decoder.resume(resumption.point());
  }

  private record DecoderResumption(int position, Object point) implements Resumption {}

  @Override
  public void rewind(int checkpoint) {
    checkOpen();
    decoder.rewind(checkpoint);
  }

  @Override
  public void reset() {
    checkOpen();
    decoder.reset();
  }

  @Override
  public void close() {
    if (closed) {
      return;
    }
    closed = true;
    for (PureJavaInferenceSession session : Set.copyOf(activeSessions)) {
      session.closed = true;
      session.delegate = null;
    }
    activeSessions.clear();
    Arrays.fill(sessionBatch, null);
    RuntimeException closeFailure = null;
    try {
      decoder.close();
    } catch (IOException failure) {
      closeFailure = new UncheckedIOException("Failed to close decoder resources", failure);
    } catch (RuntimeException failure) {
      closeFailure = failure;
    }
    try {
      batchedMatrixKernel.close();
    } catch (RuntimeException failure) {
      closeFailure = combineCloseFailures(closeFailure, failure);
    }
    try {
      batchedAttentionKernel.close();
    } catch (RuntimeException failure) {
      closeFailure = combineCloseFailures(closeFailure, failure);
    }
    try {
      arenaOwner.close();
    } catch (RuntimeException failure) {
      closeFailure = combineCloseFailures(closeFailure, failure);
    }
    if (closeFailure != null) {
      throw closeFailure;
    }
  }

  private PureJavaDecoder.Session[] unwrapSessions(InferenceSession[] sessions) {
    Objects.requireNonNull(sessions, "sessions");
    if (sessionBatch.length != sessions.length) {
      sessionBatch = new PureJavaDecoder.Session[sessions.length];
    }
    for (int index = 0; index < sessions.length; index++) {
      sessionBatch[index] = requireOpen(sessions[index]).delegate;
    }
    return sessionBatch;
  }

  private PureJavaInferenceSession requireOpen(InferenceSession session) {
    checkOpen();
    Objects.requireNonNull(session, "session");
    if (!(session instanceof PureJavaInferenceSession pureJavaSession)
        || pureJavaSession.owner != this) {
      throw new IllegalArgumentException("session belongs to a different backend");
    }
    return requireOpen(pureJavaSession);
  }

  private PureJavaSharedPrefix requirePrefix(SharedInferencePrefix prefix) {
    Objects.requireNonNull(prefix, "prefix");
    if (!(prefix instanceof PureJavaSharedPrefix pureJavaPrefix) || pureJavaPrefix.owner != this) {
      throw new IllegalArgumentException("prefix belongs to a different backend");
    }
    return pureJavaPrefix;
  }

  private PureJavaInferenceSession requireOpen(PureJavaInferenceSession session) {
    checkOpen();
    if (session.closed || session.delegate == null) {
      throw new IllegalStateException("session is closed");
    }
    return session;
  }

  private PureJavaInferenceSession registerSession(PureJavaDecoder.Session delegate) {
    PureJavaInferenceSession session = new PureJavaInferenceSession(this, delegate);
    activeSessions.add(session);
    return session;
  }

  private void closeSession(PureJavaInferenceSession session) {
    if (session.closed) {
      return;
    }
    PureJavaDecoder.Session delegate = session.delegate;
    session.closed = true;
    activeSessions.remove(session);
    try {
      if (!closed && delegate != null) {
        decoder.reset(delegate);
      }
    } finally {
      session.delegate = null;
      for (int index = 0; index < sessionBatch.length; index++) {
        if (sessionBatch[index] == delegate) {
          sessionBatch[index] = null;
        }
      }
    }
  }

  private void checkOpen() {
    if (closed) {
      throw new IllegalStateException("backend is closed");
    }
  }

  /**
   * The context a session is sized for: the model's own declared maximum unless something asks for
   * less.
   *
   * <p>The declared maximum is the only defensible default. It is the model's statement about what
   * it can attend to, and a caller is entitled to all of it without having to discover a knob.
   * Capping it at a figure chosen here would refuse prompts the model accepts, and silently --
   * which is worse than running out of memory, because it looks like a defect in the model.
   *
   * <p>What the OOM in #357 actually came from was allocating that ceiling at session open, not
   * from the ceiling itself. The caches grow on demand instead, so a declared 262,144 positions
   * costs a session nothing until a sequence reaches them. A ModelJar can still recommend a lower
   * bound through the plan configuration, and a deployment setting still wins over the
   * recommendation.
   */
  // Package-private so the sizing policy can be asserted without opening a multi-gigabyte model.
  static int runtimeContextLength(
      int modelContextLength, PureJavaPlanConfiguration planConfiguration) {
    int recommended = planConfiguration.maxContextLength();
    if (recommended != PureJavaPlanConfiguration.MODEL_MAXIMUM_CONTEXT) {
      return Math.min(modelContextLength, recommended);
    }
    return modelContextLength;
  }

  /** Visible for testing: the shared-key-value mapping here is not reachable through load(). */
  static ModelTopology gemma4Topology(GgufFile file, Gemma4Config config) {
    List<ModelTopology.LayerTopology> layers = new ArrayList<>(config.numLayers());
    int queryRows = 0;
    int keyRows = 0;
    int valueRows = 0;
    for (int layer = 0; layer < config.numLayers(); layer++) {
      String prefix = "blk." + layer + ".";
      // A shared-key-value layer carries no attn_k or attn_v of its own: it reads the cache another
      // layer wrote. Reading its own names refused every Gemma 4 E4B with "Tensor not found:
      // blk.24.attn_k.weight" -- and the honest type to report is the one the plan will actually
      // multiply, which belongs to the layer this one borrows from.
      int kvLayer = config.ownsKvCache(layer) ? layer : config.kvSourceLayer(layer);
      String kvPrefix = "blk." + kvLayer + ".";
      GgufTensorType key = tensorType(file, kvPrefix + "attn_k.weight");
      layers.add(
          new ModelTopology.LayerTopology(
              tensorType(file, prefix + "attn_q.weight"),
              key,
              config.usesSlidingWindow(kvLayer)
                  ? tensorType(file, kvPrefix + "attn_v.weight")
                  : key,
              tensorType(file, prefix + "attn_output.weight"),
              tensorType(file, prefix + "ffn_gate.weight"),
              tensorType(file, prefix + "ffn_up.weight"),
              tensorType(file, prefix + "ffn_down.weight")));
      queryRows = Math.max(queryRows, config.queryDim(layer));
      keyRows = Math.max(keyRows, config.keyDim(layer));
      valueRows = Math.max(valueRows, config.valueDim(layer));
    }
    return new ModelTopology("gemma4", queryRows, keyRows, valueRows, layers, true);
  }

  /**
   * Adds the resolved end-of-generation set ({@code end-of-generation-token-ids}) and, for GGUF
   * tokenizers, the rules behind each id ({@code end-of-generation.<id>}) and the chat template's
   * end-of-turn resolution ({@code end-of-generation.chat-template}).
   */
  private static BackendDiagnostics endOfGenerationDiagnostics(
      BackendDiagnostics diagnostics, Tokenizer tokenizer) {
    Map<String, String> environment = new LinkedHashMap<>(diagnostics.environment());
    environment.put(
        "end-of-generation-token-ids",
        java.util.Arrays.stream(tokenizer.endOfGenerationTokenIds())
            .mapToObj(Integer::toString)
            .collect(java.util.stream.Collectors.joining(",")));
    if (tokenizer instanceof GgufTokenizer gguf) {
      gguf.endOfGenerationSources()
          .forEach(
              (token, sources) ->
                  environment.put("end-of-generation." + token, String.join(",", sources)));
      environment.put("end-of-generation.chat-template", gguf.chatTemplateEndOfTurnResolution());
      // The declared byte-level pre-tokenizer, and whether this build implements it. Recorded
      // because an unimplemented one falls back to no word-boundary splitting at all: the token
      // stream changes, output gets slightly worse, and nothing fails. Without this in the record
      // the loss is indistinguishable from the model being bad. BpePreTokenizer has tracked the
      // fallback since it was written, but only in a package-private diagnostic that no production
      // caller could reach.
      environment.put("tokenizer.pre", gguf.declaredPreTokenizer());
      environment.put(
          "tokenizer.pre.implemented", Boolean.toString(gguf.preTokenizerImplemented()));
    }
    return new BackendDiagnostics(
        diagnostics.backend(), diagnostics.planVersion(), environment, diagnostics.optimizations());
  }

  /** Diagnostic id: whether a native batched projection kernel was supplied to this backend. */
  public static final String NATIVE_BATCHED_MATRIX_KERNEL = "native-batched-matrix-kernel";

  /** Diagnostic id: whether a native batched causal-attention kernel was supplied. */
  public static final String NATIVE_BATCHED_ATTENTION_KERNEL = "native-batched-attention-kernel";

  /**
   * Records which batched kernels this backend was given and how, so a published measurement can
   * name its route (#482). {@link #load(Path)} and {@link #load(Path, BackendConfiguration)}
   * discover the bundled native matrix kernel ({@code source=discovered}), or report why they run
   * on the Vector API kernels ({@code unavailable}, {@code switched-off}); the kernel-taking
   * overloads report {@code supplied}. The decision says what was installed, not which projections
   * a kernel accepted: an installed kernel may still decline individual shapes.
   */
  private static BackendDiagnostics kernelDiagnostics(
      BackendDiagnostics diagnostics,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      MatrixKernelRoute matrixKernelRoute,
      BatchedCausalAttentionKernel batchedAttentionKernel) {
    List<OptimizationDecision> optimizations = new ArrayList<>(diagnostics.optimizations());
    boolean matrixInstalled = batchedMatrixKernel != GgufBatchedMatrixKernel.none();
    optimizations.add(
        new OptimizationDecision(
            NATIVE_BATCHED_MATRIX_KERNEL,
            matrixInstalled ? OptimizationStatus.ENABLED : OptimizationStatus.DISABLED,
            matrixInstalled
                ? matrixKernelRoute.enabledReason()
                : matrixKernelRoute.disabledReason(),
            Map.of(
                "implementation",
                batchedMatrixKernel.implementation(),
                "source",
                matrixKernelRoute.source())));
    boolean attentionInstalled = batchedAttentionKernel != BatchedCausalAttentionKernel.none();
    optimizations.add(
        new OptimizationDecision(
            NATIVE_BATCHED_ATTENTION_KERNEL,
            attentionInstalled ? OptimizationStatus.ENABLED : OptimizationStatus.DISABLED,
            attentionInstalled
                ? "a batched causal-attention kernel was supplied at load"
                : "no batched causal-attention kernel was supplied at load; attention runs in Java",
            Map.of(
                "implementation",
                attentionInstalled ? batchedAttentionKernel.getClass().getName() : "java")));
    return new BackendDiagnostics(
        diagnostics.backend(), diagnostics.planVersion(), diagnostics.environment(), optimizations);
  }

  private static BackendDiagnostics architectureDiagnostics(
      BackendDiagnostics diagnostics, PureJavaDecoder decoder) {
    if (decoder instanceof FlintDecoderAdapter flint) {
      return flint.diagnostics(diagnostics);
    }
    if (decoder instanceof MobileMoeDecoderAdapter mobileMoe) {
      Map<String, String> environment = new LinkedHashMap<>(diagnostics.environment());
      environment.put("artifact-format", "safetensors");
      environment.put("weight-encoding", "packed-int4-g32");
      environment.put("runtime-weight-layout", mobileMoe.runtimeWeightLayout());
      environment.put(
          "architecture-prefill-batch-size", Integer.toString(mobileMoe.prefillBatchSize()));
      List<OptimizationDecision> optimizations = new ArrayList<>(diagnostics.optimizations());
      optimizations.removeIf(
          decision ->
              Set.of("grouped-projections", "batched-prefill", "mapped-model-weights")
                  .contains(decision.id()));
      optimizations.add(
          new OptimizationDecision(
              "mapped-model-weights",
              OptimizationStatus.ENABLED,
              "the source Safetensors checkpoint remains mapped while prepared runtime weights use backend-owned native memory",
              Map.of("artifact-format", "safetensors", "storage", "memory-segment")));
      boolean q8Runtime = "q8".equals(mobileMoe.runtimeWeightLayout());
      optimizations.add(
          new OptimizationDecision(
              "mobilemoe-runtime-weight-layout",
              q8Runtime ? OptimizationStatus.ENABLED : OptimizationStatus.DISABLED,
              q8Runtime
                  ? "packed group-32 INT4 checkpoint weights are prepared once as row-major Q8_0 for Java Vector API execution"
                  : "compact mode executes packed group-32 INT4 weights directly from the mapped checkpoint",
              Map.of(
                  "artifact-layout",
                  "packed-int4-g32",
                  "implementation",
                  "java-vector-api",
                  "runtime-layout",
                  mobileMoe.runtimeWeightLayout())));
      optimizations.add(
          new OptimizationDecision(
              "grouped-projections",
              q8Runtime ? OptimizationStatus.ENABLED : OptimizationStatus.UNSUPPORTED,
              q8Runtime
                  ? "MobileMoE QKV and shared gate/up projections reuse one quantized activation and one row dispatch"
                  : "the compact packed-INT4 fallback has no grouped projection kernel",
              Map.of("qkv", "grouped", "gate-up", "grouped")));
      int prefillBatchSize = mobileMoe.prefillBatchSize();
      optimizations.add(
          new OptimizationDecision(
              "batched-prefill",
              prefillBatchSize > 1 ? OptimizationStatus.ENABLED : OptimizationStatus.DISABLED,
              prefillBatchSize > 1
                  ? "MobileMoE attention, shared FFN, router, and routed experts execute prompt batches with retained weights"
                  : "MobileMoE prefill batching is disabled by configuration",
              Map.of("batch-size", Integer.toString(prefillBatchSize))));
      return new BackendDiagnostics(
          diagnostics.backend(), diagnostics.planVersion(), environment, optimizations);
    }
    if (decoder instanceof GptOssDecoderAdapter) {
      Map<String, String> environment = new LinkedHashMap<>(diagnostics.environment());
      environment.put("artifact-format", "safetensors");
      environment.put("weight-encoding", "mxfp4");
      List<OptimizationDecision> optimizations = new ArrayList<>(diagnostics.optimizations());
      optimizations.add(
          new OptimizationDecision(
              "gpt-oss-mxfp4",
              OptimizationStatus.ENABLED,
              "MXFP4 routed experts execute directly from the mapped artifact",
              Map.of("implementation", "java-vector-api")));
      return new BackendDiagnostics(
          diagnostics.backend(), diagnostics.planVersion(), environment, optimizations);
    }
    if (decoder instanceof Needle2DecoderAdapter needle2) {
      CactHeader header = needle2.header();
      Map<String, String> environment = new LinkedHashMap<>(diagnostics.environment());
      environment.put("artifact-format", "cact");
      environment.put("weight-encoding", "rotated-codebook");
      environment.put("kv-bits", Integer.toString(header.kvBits()));
      List<OptimizationDecision> optimizations = new ArrayList<>(diagnostics.optimizations());
      optimizations.add(
          new OptimizationDecision(
              "cact-rotated-codebook",
              OptimizationStatus.ENABLED,
              "packed CQ weights execute directly from the mapped artifact",
              Map.of("codebook-values", Integer.toString(header.codebookLength()))));
      return new BackendDiagnostics(
          diagnostics.backend(), diagnostics.planVersion(), environment, optimizations);
    }
    if (decoder instanceof LlamaDecoder llama) {
      return llamaAttentionDiagnostics(diagnostics, llama.config());
    }
    if (!(decoder instanceof Gemma4DecoderAdapter gemma4)) {
      return diagnostics;
    }
    int batchSize = gemma4.prefillBatchSize();
    Map<String, String> environment = new LinkedHashMap<>(diagnostics.environment());
    environment.put("architecture-prefill-batch-size", Integer.toString(batchSize));
    List<OptimizationDecision> optimizations = new ArrayList<>(diagnostics.optimizations());
    optimizations.add(
        new OptimizationDecision(
            "gemma4-batched-prefill",
            batchSize > 1 ? OptimizationStatus.ENABLED : OptimizationStatus.UNSUPPORTED,
            batchSize > 1
                ? "Gemma 4 attention, shared FFN, router, and routed experts use retained batched kernels"
                : "at least one Gemma 4 projection or routed-expert tensor lacks a retained batched kernel",
            Map.of("batch-size", Integer.toString(batchSize))));
    return new BackendDiagnostics(
        diagnostics.backend(), diagnostics.planVersion(), environment, optimizations);
  }

  /**
   * Records whether bounded attention and the expert SwiGLU clamp actually engaged, and on how many
   * layers.
   *
   * <p>Both are switches that fail silently when they fail. maple declares {@code
   * attention.sliding_window=512} with a per-layer pattern and {@code swiglu_clamp_exp} at 7.0, and
   * until 2026-10-24 this graph honoured neither: the window was gated on {@code isGemmaFamily()},
   * so all 24 layers ran full attention, and the clamp was not implemented at all. Nothing threw,
   * no logit went non-finite, and a short probe could not distinguish it -- below the window,
   * bounded and full attention are the same computation. The model simply answered slightly worse,
   * which is indistinguishable from the model being slightly worse.
   *
   * <p>So the decision is reported rather than inferred, the same reason {@code
   * tokenizer.pre.implemented} is reported above. A {@code sliding-window-attention: DISABLED} on
   * an architecture whose header declares a window is now visible in the record instead of waiting
   * to be found by an ablation.
   */
  // Package-private so the two states that matter can be asserted directly: a declared window
  // honoured, and a declared window ignored. The second is the pre-2026-10-24 maple behaviour.
  static BackendDiagnostics llamaAttentionDiagnostics(
      BackendDiagnostics diagnostics, LlamaConfig config) {
    int localLayers = 0;
    int clampedLayers = 0;
    for (int layer = 0; layer < config.numLayers(); layer++) {
      if (config.usesSlidingWindow(layer)) {
        localLayers++;
      }
      if (config.swigluClampExp(layer) > 1.0e-6f) {
        clampedLayers++;
      }
    }

    List<OptimizationDecision> optimizations = new ArrayList<>(diagnostics.optimizations());
    boolean windowDeclared = config.slidingWindow() > 0;
    optimizations.add(
        new OptimizationDecision(
            "sliding-window-attention",
            localLayers > 0
                ? OptimizationStatus.ENABLED
                : windowDeclared ? OptimizationStatus.UNSUPPORTED : OptimizationStatus.DISABLED,
            localLayers > 0
                ? "attention is bounded to the declared window on the layers the checkpoint marks local"
                : windowDeclared
                    ? "the checkpoint declares a sliding window that this graph does not apply to any layer"
                    : "the checkpoint declares no sliding window, so every layer attends to the full context",
            Map.of(
                "declared-window",
                Integer.toString(config.slidingWindow()),
                "local-layers",
                localLayers + "/" + config.numLayers(),
                "pattern-source",
                config.slidingWindowLayers() != null
                    ? "declared-per-layer"
                    : windowDeclared ? "architecture-stride" : "none")));
    optimizations.add(
        new OptimizationDecision(
            "expert-swiglu-clamp",
            clampedLayers > 0 ? OptimizationStatus.ENABLED : OptimizationStatus.DISABLED,
            clampedLayers > 0
                ? "routed-expert activations are clamped per layer, one-sided on the gate and two-sided on the up projection"
                : "the checkpoint declares no expert SwiGLU clamp",
            Map.of("clamped-layers", clampedLayers + "/" + config.numLayers())));
    return new BackendDiagnostics(
        diagnostics.backend(), diagnostics.planVersion(), diagnostics.environment(), optimizations);
  }

  private static GgufTensorType tensorType(GgufFile file, String name) {
    return file.getTensor(name).type();
  }

  private static String modelName(Path modelPath, GgufFile file) {
    return file.metadata().getString("general.name").orElse(modelPath.getFileName().toString());
  }

  private static Map<String, String> recommendations(
      BackendConfiguration backendConfiguration, GgufBatchedMatrixKernel batchedMatrixKernel) {
    Map<String, String> combined = new LinkedHashMap<>(backendConfiguration.recommendations());
    combined.putAll(batchedMatrixKernel.planRecommendations());
    return Map.copyOf(combined);
  }

  private static void closeAfterFailure(
      PureJavaDecoder decoder,
      ModelMemoryArena arenaOwner,
      GgufBatchedMatrixKernel batchedMatrixKernel,
      BatchedCausalAttentionKernel batchedAttentionKernel,
      Throwable failure) {
    if (decoder != null) {
      try {
        decoder.close();
      } catch (IOException | RuntimeException closeFailure) {
        failure.addSuppressed(closeFailure);
      }
    }
    try {
      batchedMatrixKernel.close();
    } catch (RuntimeException closeFailure) {
      failure.addSuppressed(closeFailure);
    }
    try {
      batchedAttentionKernel.close();
    } catch (RuntimeException closeFailure) {
      failure.addSuppressed(closeFailure);
    }
    try {
      arenaOwner.close();
    } catch (RuntimeException closeFailure) {
      failure.addSuppressed(closeFailure);
    }
  }

  private static RuntimeException combineCloseFailures(
      RuntimeException current, RuntimeException next) {
    if (current == null) {
      return next;
    }
    current.addSuppressed(next);
    return current;
  }
}
