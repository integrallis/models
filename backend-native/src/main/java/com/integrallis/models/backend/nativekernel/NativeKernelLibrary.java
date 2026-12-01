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

import com.integrallis.models.backend.purejava.diagnostics.PerformanceCliff;
import com.integrallis.models.backend.purejava.diagnostics.PerformanceCliffs;
import com.integrallis.models.backend.purejava.internal.ComputeThreads;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Objects;
import java.util.Optional;

/** Versioned FFM access to Models-owned native inference kernels. */
@SuppressWarnings("restricted")
public final class NativeKernelLibrary implements AutoCloseable {
  public static final int ABI_VERSION = 7;
  public static final String THREAD_COUNT_PROPERTY = "models.native.kernels.threads";

  /**
   * Whether models in one process share one open kernel library, and so one worker pool; true by
   * default.
   *
   * <p>A library's worker pool holds one thread per logical CPU, so a second resident model on its
   * own library doubled the threads competing for the same cores and a fourth quadrupled them. 65
   * of the catalog's 68 qualifications resolve to this backend, so any process holding two models
   * paid it.
   *
   * <p>Sharing is reference counted: libraries opened with the same path and the same worker,
   * decode and poll settings return one instance, and the native context is destroyed and the
   * library unloaded when the last holder closes it. That ordering is the point — a worker thread
   * must never outlive the mapping it is running in — so models wanting different settings get
   * their own library and their own pool rather than a shared pool with a shorter life than its
   * users.
   *
   * <p>Setting this to {@code false} gives every caller its own library, which is how the two arms
   * are measured against each other.
   */
  public static final String SHARED_LIBRARY_PROPERTY = "models.native.kernels.sharedLibrary";

  /**
   * Workers that take rows on single-token (decode) projections; defaults to the pool size. Batched
   * prefill keeps the whole pool. Honoured only when the library exports the active-thread setter
   * ({@link NativeKernelCapability#ACTIVE_THREADS}).
   */
  public static final String DECODE_THREAD_COUNT_PROPERTY = "models.native.kernels.decodeThreads";

  /**
   * Milliseconds the native workers keep polling for the next dispatch before they park. The
   * default (5 ms) is longer than any gap between two dispatches of one token, so the pool stays
   * hot for a whole generation and parks shortly after it ends; ggml's CPU backend runs the same
   * regime unbounded. Measured 2026-09-16: on a shared 16-vCPU host 4,000 spin rounds then park
   * gave 15.6-16.6 tok/s with ~800k context switches per run and a token-sized budget 24.0-26.0
   * tok/s with ~180k; on dedicated cores (c7a.4xlarge) 1 / 5 / 25 ms gave 25.8 / 25.9 / 26.1 tok/s
   * against 25.5. Five milliseconds keeps the whole gain and a fifth of the idle tail.
   */
  public static final String POLL_MILLIS_PROPERTY = "models.native.kernels.pollMillis";

  static final long DEFAULT_POLL_MILLIS = 5;

  private static final int STATUS_OK = 0;
  private static final int STATUS_INVALID_SHAPE = 2;
  private static final int FORMAT_Q4_0 = 0;
  private static final int FORMAT_Q8_0 = 1;
  private static final int FORMAT_Q4_K = 2;
  private static final int FORMAT_Q6_K = 3;
  private static final int FORMAT_Q5_K = 4;
  private static final int FORMAT_Q5_0 = 5;
  private static final int FORMAT_Q5_1 = 6;
  private static final int FORMAT_Q8_0_F32_ACTIVATION = 8;
  private static final int FORMAT_PTQ1_0 = 7;
  private static final int FORMAT_TQ1_0 = 9;
  private static final int FORMAT_Q4_K_ORDERED = 10;
  private static final int FORMAT_Q4_K_REPACKED = 11;
  private static final Linker LINKER = Linker.nativeLinker();
  private static final MethodHandle FLOAT_ARRAY_SEGMENT = floatArraySegment();
  private static final FunctionDescriptor BF16_BATCHED_DESCRIPTOR =
      FunctionDescriptor.of(
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT);
  private static final FunctionDescriptor ABI_VERSION_DESCRIPTOR =
      FunctionDescriptor.of(ValueLayout.JAVA_INT);
  private static final FunctionDescriptor CAPABILITIES_DESCRIPTOR =
      FunctionDescriptor.of(ValueLayout.JAVA_LONG);
  private static final FunctionDescriptor CONTEXT_CREATE_DESCRIPTOR =
      FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT);
  private static final FunctionDescriptor SWIGLU_DESCRIPTOR =
      FunctionDescriptor.of(
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT);
  private static final FunctionDescriptor SIGMOID_SOFTPLUS_DESCRIPTOR =
      FunctionDescriptor.of(
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT);
  private static final FunctionDescriptor CONV_SILU_DESCRIPTOR =
      FunctionDescriptor.of(
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT);
  private static final FunctionDescriptor SET_ACTIVE_THREADS_DESCRIPTOR =
      FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT);
  private static final FunctionDescriptor SET_POLL_NANOS_DESCRIPTOR =
      FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG);
  private static final FunctionDescriptor GROUPED_ATTENTION_DESCRIPTOR =
      FunctionDescriptor.of(
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_FLOAT);
  private static final FunctionDescriptor CONTEXT_DESTROY_DESCRIPTOR =
      FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS);
  private static final FunctionDescriptor QUANTIZED_BATCHED_WITH_CONTEXT_DESCRIPTOR =
      FunctionDescriptor.of(
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT);
  private static final FunctionDescriptor QUANTIZED_GROUPED_BATCHED_WITH_CONTEXT_DESCRIPTOR =
      FunctionDescriptor.of(
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT);
  private static final FunctionDescriptor QUANTIZED_INDEPENDENT_BATCHED_WITH_CONTEXT_DESCRIPTOR =
      FunctionDescriptor.of(
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT);
  private static final FunctionDescriptor GATED_DELTA_NET_WITH_CONTEXT_DESCRIPTOR =
      FunctionDescriptor.of(
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT);
  private static final FunctionDescriptor GROUPED_GATED_DELTA_NET_WITH_CONTEXT_DESCRIPTOR =
      FunctionDescriptor.of(
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT);

  private static final FunctionDescriptor HEAD_MAJOR_ATTENTION_DESCRIPTOR =
      FunctionDescriptor.of(
          ValueLayout.JAVA_INT,
          ValueLayout.ADDRESS,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_INT,
          ValueLayout.JAVA_FLOAT);

  private final Arena libraryArena;
  private final long capabilities;
  private final MemorySegment context;
  private final MethodHandle contextDestroyHandle;
  private final MethodHandle quantizedBatchedHandle;
  private final MethodHandle quantizedGroupedBatchedHandle;
  private final MethodHandle quantizedIndependentBatchedHandle;
  private final DeferredCriticalCall gatedDeltaNetHandle;
  private final DeferredCriticalCall groupedGatedDeltaNetHandle;
  private final MethodHandle setActiveThreadsHandle;
  private final DeferredCriticalCall groupedAttentionHandle;
  private final DeferredCriticalCall headMajorAttentionHandle;
  private final DeferredCriticalCall bfloat16Handle;
  private final DeferredCriticalCall swiGluHandle;
  private final DeferredCriticalCall sigmoidSoftplusHandle;
  private final DeferredCriticalCall convolutionSiluHandle;
  private final int threadCount;
  private final int decodeThreadCount;
  private final long pollMillis;
  private int activeThreadCount;

  /** Non-null while this instance is in the shared cache; its key there. */
  private SharedLibraryKey sharedKey;

  /** Callers still holding a shared instance. Guarded by {@code SHARED_LIBRARIES}. */
  private int holders;

  /**
   * SHA-256 of the library bytes, read immediately before they were loaded; empty when they could
   * not be read. Set once by {@link #openIdentified} before the instance is published.
   */
  private Optional<String> contentSha256 = Optional.empty();

  private boolean closed;

  /** Hashes the library, then loads it, so the identity describes the bytes this instance runs. */
  private static NativeKernelLibrary openIdentified(Path normalized, int threadCount) {
    Optional<String> identity = NativeLibraryIdentity.sha256(normalized);
    NativeKernelLibrary opened = openExclusively(normalized, threadCount);
    opened.contentSha256 = identity;
    return opened;
  }

  /** The loaded library's content SHA-256, or empty when its identity was not established. */
  Optional<String> contentSha256() {
    return contentSha256;
  }

  private NativeKernelLibrary(
      Arena libraryArena,
      long capabilities,
      MemorySegment context,
      MethodHandle contextDestroyHandle,
      MethodHandle quantizedBatchedHandle,
      MethodHandle quantizedGroupedBatchedHandle,
      MethodHandle quantizedIndependentBatchedHandle,
      DeferredCriticalCall gatedDeltaNetHandle,
      DeferredCriticalCall groupedGatedDeltaNetHandle,
      MethodHandle setActiveThreadsHandle,
      DeferredCriticalCall groupedAttentionHandle,
      DeferredCriticalCall headMajorAttentionHandle,
      DeferredCriticalCall bfloat16Handle,
      DeferredCriticalCall swiGluHandle,
      DeferredCriticalCall sigmoidSoftplusHandle,
      DeferredCriticalCall convolutionSiluHandle,
      int threadCount,
      int decodeThreadCount,
      long pollMillis) {
    this.libraryArena = libraryArena;
    this.capabilities = capabilities;
    this.context = context;
    this.contextDestroyHandle = contextDestroyHandle;
    this.quantizedBatchedHandle = quantizedBatchedHandle;
    this.quantizedGroupedBatchedHandle = quantizedGroupedBatchedHandle;
    this.quantizedIndependentBatchedHandle = quantizedIndependentBatchedHandle;
    this.gatedDeltaNetHandle = gatedDeltaNetHandle;
    this.groupedGatedDeltaNetHandle = groupedGatedDeltaNetHandle;
    this.setActiveThreadsHandle = setActiveThreadsHandle;
    this.groupedAttentionHandle = groupedAttentionHandle;
    this.headMajorAttentionHandle = headMajorAttentionHandle;
    this.bfloat16Handle = bfloat16Handle;
    this.swiGluHandle = swiGluHandle;
    this.sigmoidSoftplusHandle = sigmoidSoftplusHandle;
    this.convolutionSiluHandle = convolutionSiluHandle;
    this.pollMillis = pollMillis;
    this.threadCount = threadCount;
    this.decodeThreadCount = decodeThreadCount;
    this.activeThreadCount = threadCount;
  }

  /** Opens a platform library and rejects incompatible ABI versions immediately. */
  public static NativeKernelLibrary open(Path libraryPath) {
    return open(libraryPath, configuredThreadCount());
  }

  static NativeKernelLibrary open(Path libraryPath, int threadCount) {
    Objects.requireNonNull(libraryPath, "libraryPath");
    validateThreadCount(threadCount, Integer.toString(threadCount));
    Path normalized = libraryPath.toAbsolutePath().normalize();
    if (!Files.isRegularFile(normalized)) {
      throw new IllegalArgumentException("native kernel library does not exist: " + normalized);
    }
    if (!sharedLibraryRequested()) {
      return openIdentified(normalized, threadCount);
    }
    // Everything that shapes the pool is in the key, so two models only share a library when they
    // would have configured it identically. Computed before any native work, so an impossible
    // decode count still fails at the same point it always did.
    SharedLibraryKey key =
        new SharedLibraryKey(
            normalized,
            threadCount,
            configuredDecodeThreadCount(threadCount),
            configuredPollMillis());
    synchronized (SHARED_LIBRARIES) {
      NativeKernelLibrary shared = SHARED_LIBRARIES.get(key);
      if (shared != null) {
        shared.holders++;
        return shared;
      }
      NativeKernelLibrary opened = openIdentified(normalized, threadCount);
      opened.sharedKey = key;
      opened.holders = 1;
      SHARED_LIBRARIES.put(key, opened);
      return opened;
    }
  }

  /** What a shared library is keyed by: the same path configured the same way. */
  private record SharedLibraryKey(
      Path library, int threadCount, int decodeThreadCount, long pollMillis) {}

  private static final java.util.Map<SharedLibraryKey, NativeKernelLibrary> SHARED_LIBRARIES =
      new java.util.HashMap<>();

  private static boolean sharedLibraryRequested() {
    String configured = System.getProperty(SHARED_LIBRARY_PROPERTY);
    return configured == null || configured.isBlank() || Boolean.parseBoolean(configured);
  }

  private static NativeKernelLibrary openExclusively(Path normalized, int threadCount) {
    Arena arena = Arena.ofShared();
    try {
      SymbolLookup lookup = SymbolLookup.libraryLookup(normalized, arena);
      MethodHandle abiVersion =
          downcall(lookup, "jmodels_kernels_abi_version", ABI_VERSION_DESCRIPTOR);
      int actualAbiVersion = invokeInt(abiVersion, "read ABI version");
      if (actualAbiVersion != ABI_VERSION) {
        throw new IllegalArgumentException(
            "unsupported native kernel ABI " + actualAbiVersion + "; expected " + ABI_VERSION);
      }
      MethodHandle capabilities =
          downcall(lookup, "jmodels_kernels_capabilities", CAPABILITIES_DESCRIPTOR);
      long capabilityMask = invokeLong(capabilities, "read capabilities");
      if ((capabilityMask & NativeKernelCapability.PERSISTENT_WORKER_CONTEXT.mask()) == 0) {
        throw new IllegalArgumentException(
            "native kernel library does not provide a persistent worker context");
      }
      MethodHandle contextCreate =
          downcall(lookup, "jmodels_kernels_context_create", CONTEXT_CREATE_DESCRIPTOR);
      MethodHandle contextDestroy =
          downcall(lookup, "jmodels_kernels_context_destroy", CONTEXT_DESTROY_DESCRIPTOR);
      MethodHandle quantizedBatched =
          downcall(
              lookup,
              "jmodels_quantized_f32_batched_matmul_with_context",
              QUANTIZED_BATCHED_WITH_CONTEXT_DESCRIPTOR);
      MethodHandle quantizedGroupedBatched =
          downcall(
              lookup,
              "jmodels_quantized_f32_grouped_batched_matmul_with_context",
              QUANTIZED_GROUPED_BATCHED_WITH_CONTEXT_DESCRIPTOR);
      MethodHandle quantizedIndependentBatched =
          downcall(
              lookup,
              "jmodels_quantized_f32_independent_batched_matmul_with_context",
              QUANTIZED_INDEPENDENT_BATCHED_WITH_CONTEXT_DESCRIPTOR);
      DeferredCriticalCall gatedDeltaNet =
          deferredCritical(
              lookup,
              "jmodels_gated_delta_net_f32_with_context",
              GATED_DELTA_NET_WITH_CONTEXT_DESCRIPTOR,
              1,
              3,
              5,
              7,
              9,
              11,
              13);
      DeferredCriticalCall groupedGatedDeltaNet =
          (capabilityMask & NativeKernelCapability.GROUPED_GATED_DELTA_NET_F32.mask()) != 0
              ? deferredCritical(
                  lookup,
                  "jmodels_gated_delta_net_group_f32_with_context",
                  GROUPED_GATED_DELTA_NET_WITH_CONTEXT_DESCRIPTOR)
              : null;
      MethodHandle setActiveThreads =
          (capabilityMask & NativeKernelCapability.ACTIVE_THREADS.mask()) != 0
              ? downcall(
                  lookup,
                  "jmodels_kernels_context_set_active_threads",
                  SET_ACTIVE_THREADS_DESCRIPTOR)
              : null;
      DeferredCriticalCall groupedAttention =
          (capabilityMask & NativeKernelCapability.GROUPED_ATTENTION_F32.mask()) != 0
              ? deferredCritical(
                  lookup,
                  "jmodels_grouped_attention_f32_with_context",
                  GROUPED_ATTENTION_DESCRIPTOR)
              : null;
      DeferredCriticalCall headMajorAttention =
          lookup.find("jmodels_head_major_attention_f32_with_context").isPresent()
              ? deferredCritical(
                  lookup,
                  "jmodels_head_major_attention_f32_with_context",
                  HEAD_MAJOR_ATTENTION_DESCRIPTOR)
              : null;
      DeferredCriticalCall bfloat16 =
          (capabilityMask & NativeKernelCapability.BF16_F32_BATCHED_MATMUL.mask()) != 0
              ? deferredCritical(
                  lookup, "jmodels_bf16_f32_batched_matmul", BF16_BATCHED_DESCRIPTOR, 2, 4)
              : null;
      DeferredCriticalCall swiGlu =
          (capabilityMask & NativeKernelCapability.SWIGLU_F32.mask()) != 0
              ? deferredCritical(lookup, "jmodels_swiglu_f32", SWIGLU_DESCRIPTOR, 0, 3, 6)
              : null;
      boolean sleefActivations =
          (capabilityMask & NativeKernelCapability.SLEEF_ACTIVATIONS_F32.mask()) != 0;
      DeferredCriticalCall sigmoidSoftplus =
          sleefActivations
              ? deferredCritical(
                  lookup,
                  "jmodels_sigmoid_scaled_softplus_f32",
                  SIGMOID_SOFTPLUS_DESCRIPTOR,
                  0,
                  3,
                  6,
                  9,
                  12)
              : null;
      DeferredCriticalCall convolutionSilu =
          sleefActivations
              ? deferredCritical(
                  lookup, "jmodels_causal_depthwise_conv_silu_f32", CONV_SILU_DESCRIPTOR, 0, 3, 6)
              : null;
      MethodHandle setPollNanos =
          (capabilityMask & NativeKernelCapability.POLL_BUDGET.mask()) != 0
              ? downcall(
                  lookup, "jmodels_kernels_context_set_poll_nanos", SET_POLL_NANOS_DESCRIPTOR)
              : null;
      int decodeThreadCount = configuredDecodeThreadCount(threadCount);
      long pollMillis = configuredPollMillis();
      MemorySegment context = invokeAddress(contextCreate, threadCount, "create worker context");
      if (context.address() == 0) {
        throw new IllegalStateException("native kernel worker context creation failed");
      }
      applyPollBudget(setPollNanos, context, pollMillis);
      return new NativeKernelLibrary(
          arena,
          capabilityMask,
          context,
          contextDestroy,
          quantizedBatched,
          quantizedGroupedBatched,
          quantizedIndependentBatched,
          gatedDeltaNet,
          groupedGatedDeltaNet,
          setActiveThreads,
          groupedAttention,
          headMajorAttention,
          bfloat16,
          swiGlu,
          sigmoidSoftplus,
          convolutionSilu,
          threadCount,
          decodeThreadCount,
          pollMillis);
    } catch (RuntimeException | LinkageError failure) {
      arena.close();
      throw failure;
    }
  }

  private static MethodHandle floatArraySegment() {
    try {
      return MethodHandles.publicLookup()
          .findStatic(
              MemorySegment.class,
              "ofArray",
              MethodType.methodType(MemorySegment.class, float[].class));
    } catch (ReflectiveOperationException failure) {
      throw new ExceptionInInitializerError(failure);
    }
  }

  private static MethodHandle withFloatArrays(MethodHandle downcall, int... positions) {
    // Keep ephemeral heap-segment conversions beside the critical downcall in its LambdaForm.
    // Arrays retain their existing ownership and lifetime; no input/state buffer is cached.
    for (int position : positions) {
      downcall = MethodHandles.filterArguments(downcall, position, FLOAT_ARRAY_SEGMENT);
    }
    return downcall;
  }

  /** Returns the ABI version accepted by this Java binding. */
  public int abiVersion() {
    return ABI_VERSION;
  }

  int threadCount() {
    return threadCount;
  }

  /** Returns whether the loaded library advertises the given operation. */
  public boolean supports(NativeKernelCapability capability) {
    Objects.requireNonNull(capability, "capability");
    return (capabilities & capability.mask()) != 0;
  }

  /** Executes the supported fixed-shape BF16 projection without copying caller arrays. */
  synchronized void bfloat16F32BatchedMatmul(
      MemorySegment weights,
      float[] input,
      float[] output,
      int batchSize,
      int rows,
      int columns,
      int lanes,
      boolean fused) {
    if (closed) throw new IllegalStateException("native kernel library is closed");
    Objects.requireNonNull(weights, "weights");
    Objects.requireNonNull(input, "input");
    Objects.requireNonNull(output, "output");
    if (bfloat16Handle == null) throw new UnsupportedOperationException("native BF16 unavailable");
    if (rows != 48
        || columns != 5120
        || batchSize < 1
        || batchSize > 32
        || (lanes != 4 && lanes != 8)
        || !weights.isNative()
        || input == output) {
      throw new IllegalArgumentException("unsupported BF16 projection shape, storage or alias");
    }
    requireCapacity(input, Math.multiplyExact(batchSize, columns), "input");
    requireCapacity(output, Math.multiplyExact(batchSize, rows), "output");
    if (weights.byteSize() < (long) rows * columns * Short.BYTES)
      throw new IllegalArgumentException("BF16 weight buffer is too small");
    try {
      int status =
          (int)
              bfloat16Handle
                  .handle()
                  .invokeExact(
                      weights,
                      weights.byteSize(),
                      input,
                      (long) input.length,
                      output,
                      (long) output.length,
                      batchSize,
                      rows,
                      columns,
                      lanes,
                      fused ? 1 : 0);
      if (status != STATUS_OK)
        throw new IllegalStateException("native BF16 projection failed: " + statusName(status));
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure("BF16 projection", failure);
    }
  }

  /** Returns false without writing when the native arithmetic cannot serve these inputs. */
  synchronized boolean trySwiGlu(
      float[] out, int outAt, float[] gate, int gateAt, float[] up, int upAt, int length) {
    if (closed) throw new IllegalStateException("native kernel library is closed");
    Objects.checkFromIndexSize(outAt, length, out.length);
    Objects.checkFromIndexSize(gateAt, length, gate.length);
    Objects.checkFromIndexSize(upAt, length, up.length);
    if (swiGluHandle == null
        || length == 0
        || (length % 4 != 0 && !supports(NativeKernelCapability.SLEEF_ACTIVATIONS_F32)))
      return false;
    try {
      int status =
          (int)
              swiGluHandle
                  .handle()
                  .invokeExact(
                      out,
                      (long) out.length,
                      outAt,
                      gate,
                      (long) gate.length,
                      gateAt,
                      up,
                      (long) up.length,
                      upAt,
                      length);
      if (status == STATUS_INVALID_SHAPE) return false;
      if (status != STATUS_OK)
        throw new IllegalStateException("native SwiGLU failed: " + statusName(status));
      return true;
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure("SwiGLU", failure);
    }
  }

  /** Returns false without writing when the native arithmetic cannot serve these inputs. */
  synchronized boolean trySwiGlu(
      MemorySegment out,
      int outAt,
      MemorySegment gate,
      int gateAt,
      MemorySegment up,
      int upAt,
      int length) {
    if (closed) throw new IllegalStateException("native kernel library is closed");
    Objects.checkFromIndexSize(outAt, length, (out.byteSize() / Float.BYTES));
    Objects.checkFromIndexSize(gateAt, length, (gate.byteSize() / Float.BYTES));
    Objects.checkFromIndexSize(upAt, length, (up.byteSize() / Float.BYTES));
    if (swiGluHandle == null
        || length == 0
        || (length % 4 != 0 && !supports(NativeKernelCapability.SLEEF_ACTIVATIONS_F32)))
      return false;
    try {
      int status =
          (int)
              swiGluHandle
                  .segmentHandle()
                  .invokeExact(
                      out,
                      out.byteSize() / Float.BYTES,
                      outAt,
                      gate,
                      gate.byteSize() / Float.BYTES,
                      gateAt,
                      up,
                      up.byteSize() / Float.BYTES,
                      upAt,
                      length);
      if (status == STATUS_INVALID_SHAPE) return false;
      if (status != STATUS_OK)
        throw new IllegalStateException("native SwiGLU failed: " + statusName(status));
      return true;
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure("SwiGLU", failure);
    }
  }

  synchronized boolean trySigmoidAndScaledSoftplus(
      float[] sigmoid,
      int sigmoidAt,
      float[] softplus,
      int softplusAt,
      float[] bias,
      int biasAt,
      float[] scale,
      int scaleAt,
      float[] out,
      int outAt,
      int length) {
    if (closed) throw new IllegalStateException("native kernel library is closed");
    Objects.checkFromIndexSize(sigmoidAt, length, sigmoid.length);
    Objects.checkFromIndexSize(softplusAt, length, softplus.length);
    Objects.checkFromIndexSize(biasAt, length, bias.length);
    Objects.checkFromIndexSize(scaleAt, length, scale.length);
    Objects.checkFromIndexSize(outAt, length, out.length);
    if (sigmoidSoftplusHandle == null || length == 0) return false;
    try {
      int status =
          (int)
              sigmoidSoftplusHandle
                  .handle()
                  .invokeExact(
                      sigmoid,
                      (long) sigmoid.length,
                      sigmoidAt,
                      softplus,
                      (long) softplus.length,
                      softplusAt,
                      bias,
                      (long) bias.length,
                      biasAt,
                      scale,
                      (long) scale.length,
                      scaleAt,
                      out,
                      (long) out.length,
                      outAt,
                      length);
      if (status == STATUS_INVALID_SHAPE) return false;
      if (status != STATUS_OK)
        throw new IllegalStateException("native sigmoid/softplus failed: " + statusName(status));
      return true;
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure("sigmoid/softplus", failure);
    }
  }

  synchronized boolean trySigmoidAndScaledSoftplus(
      MemorySegment sigmoid,
      int sigmoidAt,
      MemorySegment softplus,
      int softplusAt,
      MemorySegment bias,
      int biasAt,
      MemorySegment scale,
      int scaleAt,
      MemorySegment out,
      int outAt,
      int length) {
    if (closed) throw new IllegalStateException("native kernel library is closed");
    Objects.checkFromIndexSize(sigmoidAt, length, (sigmoid.byteSize() / Float.BYTES));
    Objects.checkFromIndexSize(softplusAt, length, (softplus.byteSize() / Float.BYTES));
    Objects.checkFromIndexSize(biasAt, length, (bias.byteSize() / Float.BYTES));
    Objects.checkFromIndexSize(scaleAt, length, (scale.byteSize() / Float.BYTES));
    Objects.checkFromIndexSize(outAt, length, (out.byteSize() / Float.BYTES));
    if (sigmoidSoftplusHandle == null || length == 0) return false;
    try {
      int status =
          (int)
              sigmoidSoftplusHandle
                  .segmentHandle()
                  .invokeExact(
                      sigmoid,
                      (sigmoid.byteSize() / Float.BYTES),
                      sigmoidAt,
                      softplus,
                      (softplus.byteSize() / Float.BYTES),
                      softplusAt,
                      bias,
                      (bias.byteSize() / Float.BYTES),
                      biasAt,
                      scale,
                      (scale.byteSize() / Float.BYTES),
                      scaleAt,
                      out,
                      (out.byteSize() / Float.BYTES),
                      outAt,
                      length);
      if (status == STATUS_INVALID_SHAPE) return false;
      if (status != STATUS_OK)
        throw new IllegalStateException("native sigmoid/softplus failed: " + statusName(status));
      return true;
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure("sigmoid/softplus", failure);
    }
  }

  synchronized boolean tryCausalDepthwiseConv1dSilu(
      float[] values,
      int valuesAt,
      float[] history,
      int historyAt,
      float[] weights,
      int weightsAt,
      int channels,
      int kernel,
      boolean fused) {
    if (closed) throw new IllegalStateException("native kernel library is closed");
    if (kernel < 2) throw new IllegalArgumentException("convolution kernel must be at least two");
    Objects.checkFromIndexSize(valuesAt, channels, values.length);
    Objects.checkFromIndexSize(historyAt, Math.multiplyExact(channels, kernel - 1), history.length);
    Objects.checkFromIndexSize(weightsAt, Math.multiplyExact(channels, kernel), weights.length);
    if (convolutionSiluHandle == null || channels == 0) return false;
    try {
      int status =
          (int)
              convolutionSiluHandle
                  .handle()
                  .invokeExact(
                      values,
                      (long) values.length,
                      valuesAt,
                      history,
                      (long) history.length,
                      historyAt,
                      weights,
                      (long) weights.length,
                      weightsAt,
                      channels,
                      kernel,
                      fused ? 1 : 0);
      if (status == STATUS_INVALID_SHAPE) return false;
      if (status != STATUS_OK)
        throw new IllegalStateException("native convolution/SiLU failed: " + statusName(status));
      return true;
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure("convolution/SiLU", failure);
    }
  }

  synchronized boolean tryCausalDepthwiseConv1dSilu(
      MemorySegment values,
      int valuesAt,
      MemorySegment history,
      int historyAt,
      MemorySegment weights,
      int weightsAt,
      int channels,
      int kernel,
      boolean fused) {
    if (closed) throw new IllegalStateException("native kernel library is closed");
    if (kernel < 2) throw new IllegalArgumentException("convolution kernel must be at least two");
    Objects.checkFromIndexSize(valuesAt, channels, (values.byteSize() / Float.BYTES));
    Objects.checkFromIndexSize(
        historyAt, Math.multiplyExact(channels, kernel - 1), (history.byteSize() / Float.BYTES));
    Objects.checkFromIndexSize(
        weightsAt, Math.multiplyExact(channels, kernel), (weights.byteSize() / Float.BYTES));
    if (convolutionSiluHandle == null || channels == 0) return false;
    try {
      int status =
          (int)
              convolutionSiluHandle
                  .segmentHandle()
                  .invokeExact(
                      values,
                      (values.byteSize() / Float.BYTES),
                      valuesAt,
                      history,
                      (history.byteSize() / Float.BYTES),
                      historyAt,
                      weights,
                      (weights.byteSize() / Float.BYTES),
                      weightsAt,
                      channels,
                      kernel,
                      fused ? 1 : 0);
      if (status == STATUS_INVALID_SHAPE) return false;
      if (status != STATUS_OK)
        throw new IllegalStateException("native convolution/SiLU failed: " + statusName(status));
      return true;
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure("convolution/SiLU", failure);
    }
  }

  /** Applies the Qwen 3.5 float32 Gated DeltaNet recurrence in caller-owned arrays. */
  public void gatedDeltaNetF32(
      float[] query,
      float[] key,
      float[] value,
      float[] logDecay,
      float[] beta,
      float[] state,
      float[] output,
      int tokenCount,
      int keyHeadCount,
      int valueHeadCount,
      int keyDimension,
      int valueDimension) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(key, "key");
    Objects.requireNonNull(value, "value");
    Objects.requireNonNull(logDecay, "logDecay");
    Objects.requireNonNull(beta, "beta");
    Objects.requireNonNull(state, "state");
    Objects.requireNonNull(output, "output");
    requireDistinctRecurrentWrites(query, key, value, logDecay, beta, state, output);
    requirePositive(tokenCount, "tokenCount");
    requirePositive(keyHeadCount, "keyHeadCount");
    requirePositive(valueHeadCount, "valueHeadCount");
    requirePositive(keyDimension, "keyDimension");
    requirePositive(valueDimension, "valueDimension");
    if (valueHeadCount % keyHeadCount != 0) {
      throw new IllegalArgumentException("valueHeadCount must be divisible by keyHeadCount");
    }
    if (keyDimension > 256 || valueDimension > 256) {
      throw new IllegalArgumentException("Gated DeltaNet dimensions must not exceed 256");
    }
    int requiredQuery =
        Math.multiplyExact(Math.multiplyExact(tokenCount, keyHeadCount), keyDimension);
    int requiredValue =
        Math.multiplyExact(Math.multiplyExact(tokenCount, valueHeadCount), valueDimension);
    int requiredGates = Math.multiplyExact(tokenCount, valueHeadCount);
    int requiredState =
        Math.multiplyExact(Math.multiplyExact(valueHeadCount, keyDimension), valueDimension);
    requireCapacity(query, requiredQuery, "query");
    requireCapacity(key, requiredQuery, "key");
    requireCapacity(value, requiredValue, "value");
    requireCapacity(logDecay, requiredGates, "logDecay");
    requireCapacity(beta, requiredGates, "beta");
    requireCapacity(state, requiredState, "state");
    requireCapacity(output, requiredValue, "output");
    if (!supports(NativeKernelCapability.GATED_DELTA_NET_F32)) {
      throw new UnsupportedOperationException("loaded native library has no Gated DeltaNet kernel");
    }

    try {
      int status =
          (int)
              gatedDeltaNetHandle
                  .handle()
                  .invokeExact(
                      context,
                      query,
                      (long) query.length,
                      key,
                      (long) key.length,
                      value,
                      (long) value.length,
                      logDecay,
                      (long) logDecay.length,
                      beta,
                      (long) beta.length,
                      state,
                      (long) state.length,
                      output,
                      (long) output.length,
                      tokenCount,
                      keyHeadCount,
                      valueHeadCount,
                      keyDimension,
                      valueDimension);
      if (status != STATUS_OK) {
        throw new IllegalStateException(
            "native Gated DeltaNet kernel failed: " + statusName(status));
      }
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure("Gated DeltaNet recurrence", failure);
    }
  }

  private static void requireDistinctRecurrentWrites(
      float[] query,
      float[] key,
      float[] value,
      float[] logDecay,
      float[] beta,
      float[] state,
      float[] output) {
    if (state == output
        || state == query
        || state == key
        || state == value
        || state == logDecay
        || state == beta
        || output == query
        || output == key
        || output == value
        || output == logDecay
        || output == beta) {
      throw new IllegalArgumentException(
          "recurrent state and output must not alias any other buffer");
    }
  }

  /** Returns whether the loaded library can advance a group of sequences in one launch. */
  public boolean supportsGroupedGatedDeltaNet() {
    return groupedGatedDeltaNetHandle != null;
  }

  /**
   * Advances {@code rowCount} independent sequences by one token each, one recurrent state apiece.
   *
   * <p>{@code state} is addressed by slot rather than by row, and {@code rowStateSlot} maps row to
   * slot. A group of questions whose lengths differ stops feeding the short ones first, so the rows
   * still advancing are a scattered subset of the slots. Null means row {@code i} owns slot {@code
   * i}.
   */
  public void groupedGatedDeltaNetF32(
      float[] query,
      float[] key,
      float[] value,
      float[] logDecay,
      float[] beta,
      float[] state,
      float[] output,
      int[] rowStateSlot,
      int rowCount,
      int stateSlotCount,
      int keyHeadCount,
      int valueHeadCount,
      int keyDimension,
      int valueDimension) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(key, "key");
    Objects.requireNonNull(value, "value");
    Objects.requireNonNull(logDecay, "logDecay");
    Objects.requireNonNull(beta, "beta");
    Objects.requireNonNull(state, "state");
    Objects.requireNonNull(output, "output");
    requireDistinctRecurrentWrites(query, key, value, logDecay, beta, state, output);
    requirePositive(rowCount, "rowCount");
    requirePositive(stateSlotCount, "stateSlotCount");
    requirePositive(keyHeadCount, "keyHeadCount");
    requirePositive(valueHeadCount, "valueHeadCount");
    requirePositive(keyDimension, "keyDimension");
    requirePositive(valueDimension, "valueDimension");
    if (stateSlotCount < rowCount) {
      throw new IllegalArgumentException(
          "stateSlotCount must be at least rowCount: " + stateSlotCount + " < " + rowCount);
    }
    if (valueHeadCount % keyHeadCount != 0) {
      throw new IllegalArgumentException("valueHeadCount must be divisible by keyHeadCount");
    }
    if (keyDimension > 256 || valueDimension > 256) {
      throw new IllegalArgumentException("Gated DeltaNet dimensions must not exceed 256");
    }
    if (rowStateSlot != null && rowStateSlot.length < rowCount) {
      throw new IllegalArgumentException(
          "rowStateSlot holds " + rowStateSlot.length + " entries for " + rowCount + " rows");
    }
    int requiredQuery =
        Math.multiplyExact(Math.multiplyExact(rowCount, keyHeadCount), keyDimension);
    int requiredValue =
        Math.multiplyExact(Math.multiplyExact(rowCount, valueHeadCount), valueDimension);
    int requiredGates = Math.multiplyExact(rowCount, valueHeadCount);
    int requiredState =
        Math.multiplyExact(
            Math.multiplyExact(Math.multiplyExact(stateSlotCount, valueHeadCount), keyDimension),
            valueDimension);
    requireCapacity(query, requiredQuery, "query");
    requireCapacity(key, requiredQuery, "key");
    requireCapacity(value, requiredValue, "value");
    requireCapacity(logDecay, requiredGates, "logDecay");
    requireCapacity(beta, requiredGates, "beta");
    requireCapacity(state, requiredState, "state");
    requireCapacity(output, requiredValue, "output");
    if (groupedGatedDeltaNetHandle == null) {
      throw new UnsupportedOperationException(
          "loaded native library has no grouped Gated DeltaNet kernel");
    }

    // invokeExact is typed on the static types at the call site, so the slot table has to be a
    // MemorySegment local rather than a ternary that widens to Object.
    MemorySegment slots =
        rowStateSlot == null ? MemorySegment.NULL : MemorySegment.ofArray(rowStateSlot);
    try {
      int status =
          (int)
              groupedGatedDeltaNetHandle
                  .handle()
                  .invokeExact(
                      context,
                      MemorySegment.ofArray(query),
                      MemorySegment.ofArray(key),
                      MemorySegment.ofArray(value),
                      MemorySegment.ofArray(logDecay),
                      MemorySegment.ofArray(beta),
                      MemorySegment.ofArray(state),
                      (long) state.length,
                      MemorySegment.ofArray(output),
                      slots,
                      rowCount,
                      stateSlotCount,
                      keyHeadCount,
                      valueHeadCount,
                      keyDimension,
                      valueDimension);
      if (status != STATUS_OK) {
        throw new IllegalStateException(
            "native grouped Gated DeltaNet kernel failed: " + statusName(status));
      }
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure("grouped Gated DeltaNet recurrence", failure);
    }
  }

  /** Computes a batch-major {@code input[batch, cols] * weights[rows, cols]} Q4_0 projection. */
  public void q4_0F32BatchedMatmul(
      MemorySegment weights, float[] input, int batchSize, int rows, int cols, float[] output) {
    f32BatchedMatmul(
        "Q4_0",
        FORMAT_Q4_0,
        32,
        18L,
        NativeKernelCapability.Q4_0_F32_BATCHED_MATMUL,
        weights,
        input,
        batchSize,
        rows,
        cols,
        output);
  }

  /** Computes a batch-major {@code input[batch, cols] * weights[rows, cols]} Q8_0 projection. */
  public void q8_0F32BatchedMatmul(
      MemorySegment weights, float[] input, int batchSize, int rows, int cols, float[] output) {
    f32BatchedMatmul(
        "Q8_0",
        FORMAT_Q8_0,
        32,
        34L,
        NativeKernelCapability.Q8_0_F32_BATCHED_MATMUL,
        weights,
        input,
        batchSize,
        rows,
        cols,
        output);
  }

  /** Computes a batch-major {@code input[batch, cols] * weights[rows, cols]} Q5_0 projection. */
  public void q5_0F32BatchedMatmul(
      MemorySegment weights, float[] input, int batchSize, int rows, int cols, float[] output) {
    f32BatchedMatmul(
        "Q5_0",
        FORMAT_Q5_0,
        32,
        22L,
        NativeKernelCapability.Q5_0_F32_BATCHED_MATMUL,
        weights,
        input,
        batchSize,
        rows,
        cols,
        output);
  }

  /** Computes a batch-major {@code input[batch, cols] * weights[rows, cols]} Q5_1 projection. */
  public void q5_1F32BatchedMatmul(
      MemorySegment weights, float[] input, int batchSize, int rows, int cols, float[] output) {
    f32BatchedMatmul(
        "Q5_1",
        FORMAT_Q5_1,
        32,
        24L,
        NativeKernelCapability.Q5_1_F32_BATCHED_MATMUL,
        weights,
        input,
        batchSize,
        rows,
        cols,
        output);
  }

  /**
   * Computes a batch-major {@code input[batch, cols] * weights[rows, cols]} PTQ1_0 projection. F32
   * describes the input array; the kernel quantizes it to Q8_0 with binary16-rounded scales and
   * nearest-even quants, then folds four integer block sums in a pinned FMA order.
   */
  public void ptq1_0F32BatchedMatmul(
      MemorySegment weights, float[] input, int batchSize, int rows, int cols, float[] output) {
    f32BatchedMatmul(
        "PTQ1_0",
        FORMAT_PTQ1_0,
        128,
        28L,
        NativeKernelCapability.PTQ1_0_Q8_0_BATCHED_MATMUL,
        weights,
        input,
        batchSize,
        rows,
        cols,
        output);
  }

  /**
   * Computes a batch-major {@code input[batch, cols] * weights[rows, cols]} TQ1_0 projection.
   *
   * <p>Quantizes the activations to Q8_K, as ggml does for this weight type, so the result is
   * bit-exact with {@code ggml_vec_dot_tq1_0_q8_K} rather than merely close to it.
   */
  public void tq1_0F32BatchedMatmul(
      MemorySegment weights, float[] input, int batchSize, int rows, int cols, float[] output) {
    f32BatchedMatmul(
        "TQ1_0",
        FORMAT_TQ1_0,
        256,
        54L,
        NativeKernelCapability.TQ1_0_Q8_K_BATCHED_MATMUL,
        weights,
        input,
        batchSize,
        rows,
        cols,
        output);
  }

  /** Computes a batch-major {@code input[batch, cols] * weights[rows, cols]} Q4_K projection. */
  public void q4_KF32BatchedMatmul(
      MemorySegment weights, float[] input, int batchSize, int rows, int cols, float[] output) {
    f32BatchedMatmul(
        "Q4_K",
        FORMAT_Q4_K,
        256,
        144L,
        NativeKernelCapability.Q4_K_F32_BATCHED_MATMUL,
        weights,
        input,
        batchSize,
        rows,
        cols,
        output);
  }

  /** Computes a batch-major {@code input[batch, cols] * weights[rows, cols]} Q5_K projection. */
  public void q5_KF32BatchedMatmul(
      MemorySegment weights, float[] input, int batchSize, int rows, int cols, float[] output) {
    f32BatchedMatmul(
        "Q5_K",
        FORMAT_Q5_K,
        256,
        176L,
        NativeKernelCapability.Q5_K_F32_BATCHED_MATMUL,
        weights,
        input,
        batchSize,
        rows,
        cols,
        output);
  }

  /** Computes a batch-major {@code input[batch, cols] * weights[rows, cols]} Q6_K projection. */
  public void q6_KF32BatchedMatmul(
      MemorySegment weights, float[] input, int batchSize, int rows, int cols, float[] output) {
    f32BatchedMatmul(
        "Q6_K",
        FORMAT_Q6_K,
        256,
        210L,
        NativeKernelCapability.Q6_K_F32_BATCHED_MATMUL,
        weights,
        input,
        batchSize,
        rows,
        cols,
        output);
  }

  void q4_0F32BatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "Q4_0",
        FORMAT_Q4_0,
        NativeKernelCapability.Q4_0_F32_BATCHED_MATMUL,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void q8_0F32BatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "Q8_0",
        FORMAT_Q8_0,
        NativeKernelCapability.Q8_0_F32_BATCHED_MATMUL,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  /**
   * Computes a Q8_0 projection whose activations are not quantized.
   *
   * <p>Same weights, same 34-byte blocks and same entry point shape as {@code q8_0F32BatchedMatmul}
   * above; only the format code differs, which selects the row kernel that reads F32 activations
   * directly instead of the one that quantizes them to eight bits first. Measured 2026-10-23: the
   * quantizing route costs three of 120 items on a typed-decision cohort, so a caller whose output
   * is an argmax takes this one.
   */
  void q8_0F32ActivationBatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "Q8_0-F32-activation",
        FORMAT_Q8_0_F32_ACTIVATION,
        NativeKernelCapability.Q8_0_F32_ACTIVATION_BATCHED_MATMUL,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void q5_0F32BatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "Q5_0",
        FORMAT_Q5_0,
        NativeKernelCapability.Q5_0_F32_BATCHED_MATMUL,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void q5_1F32BatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "Q5_1",
        FORMAT_Q5_1,
        NativeKernelCapability.Q5_1_F32_BATCHED_MATMUL,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void ptq1_0F32BatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "PTQ1_0",
        FORMAT_PTQ1_0,
        NativeKernelCapability.PTQ1_0_Q8_0_BATCHED_MATMUL,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void tq1_0F32BatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "TQ1_0",
        FORMAT_TQ1_0,
        NativeKernelCapability.TQ1_0_Q8_K_BATCHED_MATMUL,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void q4_KF32BatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "Q4_K",
        FORMAT_Q4_K,
        NativeKernelCapability.Q4_K_F32_BATCHED_MATMUL,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void q4_KOrderedBatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "Q4_K",
        FORMAT_Q4_K_ORDERED,
        NativeKernelCapability.Q4_K_ORDERED_REDUCTION,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void q4_KRepackedBatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "Q4_K",
        FORMAT_Q4_K_REPACKED,
        NativeKernelCapability.REFERENCE_K_QUANT_REDUCTION,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void q5_KF32BatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    q5_KF32BatchedMatmul(
        false,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void q5_KF32BatchedMatmul(
      boolean reference,
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "Q5_K",
        reference ? 12 : FORMAT_Q5_K,
        reference
            ? NativeKernelCapability.REFERENCE_K_QUANT_REDUCTION
            : NativeKernelCapability.Q5_K_F32_BATCHED_MATMUL,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void q6_KF32BatchedMatmul(
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    q6_KF32BatchedMatmul(
        false,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void q6_KF32BatchedMatmul(
      boolean reference,
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    invokeBatched(
        "Q6_K",
        reference ? 13 : FORMAT_Q6_K,
        reference
            ? NativeKernelCapability.REFERENCE_K_QUANT_REDUCTION
            : NativeKernelCapability.Q6_K_F32_BATCHED_MATMUL,
        weights,
        weightBytes,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        rows,
        cols);
  }

  void quantizedF32GroupedBatchedMatmul(
      String type,
      NativeKernelCapability capability,
      MemorySegment formats,
      MemorySegment weightPointers,
      MemorySegment weightBytes,
      MemorySegment rows,
      int matrixCount,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int cols) {
    invokeGrouped(
        type,
        capability,
        formats,
        weightPointers,
        weightBytes,
        rows,
        matrixCount,
        nativeInput,
        inputElements,
        nativeOutput,
        outputElements,
        batchSize,
        cols);
  }

  void quantizedF32IndependentBatchedMatmul(
      MemorySegment formats,
      MemorySegment weightPointers,
      MemorySegment weightBytes,
      MemorySegment rows,
      MemorySegment batchSizes,
      int matrixCount,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int cols) {
    if (!supports(NativeKernelCapability.INDEPENDENT_BATCHED_MATMUL)) {
      throw new UnsupportedOperationException(
          "loaded native library has no independent batched kernel");
    }
    // Independent batches always carry more than one token in total; use the whole pool.
    selectWorkers(Integer.MAX_VALUE);
    try {
      int status =
          (int)
              quantizedIndependentBatchedHandle.invokeExact(
                  context,
                  formats,
                  weightPointers,
                  weightBytes,
                  rows,
                  batchSizes,
                  matrixCount,
                  nativeInput,
                  inputElements,
                  nativeOutput,
                  outputElements,
                  cols);
      if (status != STATUS_OK) {
        throw new IllegalStateException(
            "native independent batched kernel failed: " + statusName(status));
      }
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure("independent batched matmul", failure);
    }
  }

  private void f32BatchedMatmul(
      String type,
      int format,
      int blockElements,
      long blockBytes,
      NativeKernelCapability capability,
      MemorySegment weights,
      float[] input,
      int batchSize,
      int rows,
      int cols,
      float[] output) {
    Objects.requireNonNull(weights, "weights");
    Objects.requireNonNull(input, "input");
    Objects.requireNonNull(output, "output");
    if (!supports(capability)) {
      throw new UnsupportedOperationException(
          "loaded native library has no " + type + " batched kernel");
    }
    if (batchSize < 1 || rows < 1 || cols < 1) {
      throw new IllegalArgumentException("batchSize, rows, and cols must be positive");
    }
    if (cols % blockElements != 0) {
      throw new IllegalArgumentException(
          type + " column count must be a multiple of " + blockElements + ": " + cols);
    }

    int inputElements = Math.multiplyExact(batchSize, cols);
    int outputElements = Math.multiplyExact(batchSize, rows);
    long weightBytes =
        Math.multiplyExact(Math.multiplyExact((long) rows, cols / blockElements), blockBytes);
    if (input.length < inputElements) {
      throw new IllegalArgumentException(
          "input requires " + inputElements + " elements but has " + input.length);
    }
    if (output.length < outputElements) {
      throw new IllegalArgumentException(
          "output requires " + outputElements + " elements but has " + output.length);
    }
    if (weights.byteSize() < weightBytes) {
      throw new IllegalArgumentException(
          "weights require " + weightBytes + " bytes but have " + weights.byteSize());
    }
    if (!weights.isNative()) {
      throw new IllegalArgumentException("weights must be backed by native or mapped memory");
    }

    try (Arena callArena = Arena.ofConfined()) {
      MemorySegment nativeInput = callArena.allocate(ValueLayout.JAVA_FLOAT, inputElements);
      MemorySegment nativeOutput = callArena.allocate(ValueLayout.JAVA_FLOAT, outputElements);
      MemorySegment.copy(input, 0, nativeInput, ValueLayout.JAVA_FLOAT, 0, inputElements);
      invokeBatched(
          type,
          format,
          capability,
          weights,
          weightBytes,
          nativeInput,
          inputElements,
          nativeOutput,
          outputElements,
          batchSize,
          rows,
          cols);
      MemorySegment.copy(nativeOutput, ValueLayout.JAVA_FLOAT, 0, output, 0, outputElements);
    }
  }

  private void invokeBatched(
      String type,
      int format,
      NativeKernelCapability capability,
      MemorySegment weights,
      long weightBytes,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int rows,
      int cols) {
    if (!supports(capability)) {
      throw new UnsupportedOperationException(
          "loaded native library has no " + type + " batched kernel");
    }
    selectWorkers(batchSize);
    try {
      int status =
          (int)
              quantizedBatchedHandle.invokeExact(
                  context,
                  format,
                  weights,
                  weightBytes,
                  nativeInput,
                  inputElements,
                  nativeOutput,
                  outputElements,
                  batchSize,
                  rows,
                  cols);
      if (status != STATUS_OK) {
        throw new IllegalStateException(
            "native " + type + " batched kernel failed: " + statusName(status));
      }
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure(type + " batched matmul", failure);
    }
  }

  private void invokeGrouped(
      String type,
      NativeKernelCapability capability,
      MemorySegment formats,
      MemorySegment weightPointers,
      MemorySegment weightBytes,
      MemorySegment rows,
      int matrixCount,
      MemorySegment nativeInput,
      long inputElements,
      MemorySegment nativeOutput,
      long outputElements,
      int batchSize,
      int cols) {
    if (!supports(capability)) {
      throw new UnsupportedOperationException(
          "loaded native library has no grouped " + type + " batched kernel");
    }
    selectWorkers(batchSize);
    try {
      int status =
          (int)
              quantizedGroupedBatchedHandle.invokeExact(
                  context,
                  formats,
                  weightPointers,
                  weightBytes,
                  rows,
                  matrixCount,
                  nativeInput,
                  inputElements,
                  nativeOutput,
                  outputElements,
                  batchSize,
                  cols);
      if (status != STATUS_OK) {
        throw new IllegalStateException(
            "native grouped " + type + " batched kernel failed: " + statusName(status));
      }
    } catch (RuntimeException failure) {
      throw failure;
    } catch (Throwable failure) {
      throw bridgeFailure("grouped " + type + " batched matmul", failure);
    }
  }

  @Override
  public void close() {
    synchronized (SHARED_LIBRARIES) {
      if (sharedKey != null) {
        if (--holders > 0) {
          // Another model is still using this library. Destroying the context here would stop its
          // worker pool, and closing the arena would unload the code that pool is running.
          return;
        }
        SHARED_LIBRARIES.remove(sharedKey);
        sharedKey = null;
      }
    }
    closeExclusively();
  }

  private synchronized void closeExclusively() {
    if (closed) {
      return;
    }
    closed = true;
    RuntimeException failure = null;
    try {
      int status = (int) contextDestroyHandle.invokeExact(context);
      if (status != STATUS_OK) {
        failure =
            new IllegalStateException(
                "native worker context shutdown failed: " + statusName(status));
      }
    } catch (RuntimeException closeFailure) {
      failure = closeFailure;
    } catch (Throwable closeFailure) {
      failure = bridgeFailure("destroy worker context", closeFailure);
    } finally {
      libraryArena.close();
    }
    if (failure != null) {
      throw failure;
    }
  }

  private static MethodHandle downcall(
      SymbolLookup lookup, String symbolName, FunctionDescriptor descriptor) {
    MemorySegment symbol =
        lookup
            .find(symbolName)
            .orElseThrow(
                () -> new IllegalArgumentException("missing native kernel symbol: " + symbolName));
    return LINKER.downcallHandle(symbol, descriptor);
  }

  private static DeferredCriticalCall deferredCritical(
      SymbolLookup lookup,
      String symbolName,
      FunctionDescriptor descriptor,
      int... arrayPositions) {
    // Resolve every advertised entry while opening the library, so malformed binaries still fail
    // immediately. Link only operations the loaded model uses; first use owns that setup cost.
    MemorySegment symbol =
        lookup
            .find(symbolName)
            .orElseThrow(
                () -> new IllegalArgumentException("missing native kernel symbol: " + symbolName));
    return new DeferredCriticalCall(symbol, descriptor, arrayPositions);
  }

  private static final class DeferredCriticalCall {
    private final MemorySegment symbol;
    private final FunctionDescriptor descriptor;
    private final int[] arrayPositions;
    private volatile MethodHandle linked;
    private volatile MethodHandle rawLinked;

    private DeferredCriticalCall(
        MemorySegment symbol, FunctionDescriptor descriptor, int[] arrayPositions) {
      this.symbol = symbol;
      this.descriptor = descriptor;
      this.arrayPositions = arrayPositions;
    }

    private MethodHandle segmentHandle() {
      MethodHandle result = rawLinked;
      if (result == null) {
        synchronized (this) {
          result = rawLinked;
          if (result == null) {
            result = LINKER.downcallHandle(symbol, descriptor, Linker.Option.critical(true));
            rawLinked = result;
          }
        }
      }
      return result;
    }

    private MethodHandle handle() {
      MethodHandle result = linked;
      if (result == null) {
        synchronized (this) {
          result = linked;
          if (result == null) {
            result = withFloatArrays(segmentHandle(), arrayPositions);
            linked = result;
          }
        }
      }
      return result;
    }
  }

  private static void requirePositive(int value, String name) {
    if (value < 1) {
      throw new IllegalArgumentException(name + " must be positive: " + value);
    }
  }

  private static void requireCapacity(float[] values, int required, String name) {
    if (values.length < required) {
      throw new IllegalArgumentException(
          name + " requires " + required + " elements but has " + values.length);
    }
  }

  private static int invokeInt(MethodHandle handle, String operation) {
    try {
      return (int) handle.invokeExact();
    } catch (Throwable failure) {
      throw bridgeFailure(operation, failure);
    }
  }

  private static long invokeLong(MethodHandle handle, String operation) {
    try {
      return (long) handle.invokeExact();
    } catch (Throwable failure) {
      throw bridgeFailure(operation, failure);
    }
  }

  private static MemorySegment invokeAddress(MethodHandle handle, int argument, String operation) {
    try {
      return (MemorySegment) handle.invokeExact(argument);
    } catch (Throwable failure) {
      throw bridgeFailure(operation, failure);
    }
  }

  /** Milliseconds the native workers poll before parking, as configured for this context. */
  long pollMillis() {
    return pollMillis;
  }

  /** Whether the loaded library lets the poll budget be set per context. */
  boolean supportsPollBudget() {
    return (capabilities & NativeKernelCapability.POLL_BUDGET.mask()) != 0;
  }

  /**
   * Rows-taking workers on single-token projections, as configured; equals the pool size by
   * default.
   */
  int decodeThreadCount() {
    return decodeThreadCount;
  }

  /**
   * Points the native pool at the worker count this batch size wants: the configured decode count
   * for a single token, the whole pool otherwise. No-op when unchanged or unsupported.
   */
  private void selectWorkers(int batchSize) {
    if (setActiveThreadsHandle == null) {
      return;
    }
    int desired = batchSize == 1 ? decodeThreadCount : threadCount;
    if (desired == activeThreadCount) {
      return;
    }
    try {
      int inEffect = (int) setActiveThreadsHandle.invokeExact(context, desired);
      if (inEffect < 0) {
        throw new IllegalStateException(
            "native kernel refused active thread count " + desired + ": status " + (-inEffect));
      }
      activeThreadCount = inEffect;
    } catch (Throwable failure) {
      throw bridgeFailure("set active worker count", failure);
    }
  }

  /**
   * Grouped-query attention for one query row over up to two cached key/value spans, computed by
   * the native kernel on its worker pool and written into {@code output} (overwritten, not
   * accumulated). Heap arrays cross the boundary without copying under the critical linker option.
   * {@code scores} is scratch of at least {@code numHeads * (positionsA + positionsB)}.
   */
  public void groupedAttentionF32(
      float[] query,
      int queryOffset,
      float[] keysA,
      int keysAOffset,
      float[] valuesA,
      int valuesAOffset,
      int positionsA,
      float[] keysB,
      int keysBOffset,
      float[] valuesB,
      int valuesBOffset,
      int positionsB,
      float[] output,
      int outputOffset,
      float[] scores,
      int keyDim,
      int valueDim,
      int keyLength,
      int valueLength,
      int numHeads,
      int numKvHeads,
      float scale) {
    if (groupedAttentionHandle == null) {
      throw new UnsupportedOperationException(
          "loaded native library has no grouped attention kernel");
    }
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(keysA, "keysA");
    Objects.requireNonNull(valuesA, "valuesA");
    Objects.requireNonNull(output, "output");
    Objects.requireNonNull(scores, "scores");
    float[] safeKeysB = keysB == null ? EMPTY : keysB;
    float[] safeValuesB = valuesB == null ? EMPTY : valuesB;
    selectWorkers(1);
    try {
      int status =
          (int)
              groupedAttentionHandle
                  .handle()
                  .invokeExact(
                      context,
                      MemorySegment.ofArray(query),
                      (long) queryOffset,
                      (long) query.length,
                      MemorySegment.ofArray(keysA),
                      (long) keysAOffset,
                      (long) keysA.length,
                      MemorySegment.ofArray(valuesA),
                      (long) valuesAOffset,
                      (long) valuesA.length,
                      positionsA,
                      MemorySegment.ofArray(safeKeysB),
                      (long) keysBOffset,
                      (long) safeKeysB.length,
                      MemorySegment.ofArray(safeValuesB),
                      (long) valuesBOffset,
                      (long) safeValuesB.length,
                      positionsB,
                      MemorySegment.ofArray(output),
                      (long) outputOffset,
                      (long) output.length,
                      MemorySegment.ofArray(scores),
                      (long) scores.length,
                      keyDim,
                      valueDim,
                      keyLength,
                      valueLength,
                      numHeads,
                      numKvHeads,
                      scale);
      if (status != 0) {
        throw new IllegalStateException("native grouped attention failed: " + statusName(status));
      }
    } catch (Throwable failure) {
      throw bridgeFailure("grouped attention", failure);
    }
  }

  private static final float[] EMPTY = new float[0];

  /**
   * Applies the configured worker poll budget, or reports {@link
   * PerformanceCliff#NATIVE_POLL_BUDGET_UNSUPPORTED} when the loaded library has no poll-budget
   * entry point ({@code setPollNanos == null}) and its workers keep their built-in behaviour.
   */
  static void applyPollBudget(MethodHandle setPollNanos, MemorySegment context, long pollMillis) {
    if (setPollNanos == null) {
      PerformanceCliffs.report(
          PerformanceCliff.NATIVE_POLL_BUDGET_UNSUPPORTED,
          "abi=" + ABI_VERSION + ", poll-millis=" + pollMillis);
      return;
    }
    try {
      long applied = (long) setPollNanos.invokeExact(context, pollMillis * 1_000_000L);
      if (applied <= 0) {
        throw new IllegalStateException("native kernel poll budget was not applied");
      }
    } catch (Throwable failure) {
      throw new IllegalStateException("native kernel poll budget could not be set", failure);
    }
  }

  static long configuredPollMillis() {
    String configured = System.getProperty(POLL_MILLIS_PROPERTY);
    if (configured == null || configured.isBlank()) {
      return DEFAULT_POLL_MILLIS;
    }
    try {
      long millis = Long.parseLong(configured.trim());
      if (millis < 1 || millis > 60_000) {
        throw new IllegalArgumentException(
            POLL_MILLIS_PROPERTY + " must be between 1 and 60000 milliseconds: " + configured);
      }
      return millis;
    } catch (NumberFormatException failure) {
      throw new IllegalArgumentException(
          POLL_MILLIS_PROPERTY + " must be an integer: " + configured, failure);
    }
  }

  boolean supportsHeadMajorAttention() {
    return headMajorAttentionHandle != null;
  }

  void headMajorAttentionF32(
      float[] query,
      float[] keys,
      float[] values,
      float[] output,
      float[] scores,
      int heads,
      int width,
      int capacity,
      int positions,
      float scale) {
    if (headMajorAttentionHandle == null)
      throw new UnsupportedOperationException("Native head-major attention unavailable");
    selectWorkers(1);
    try {
      int status =
          (int)
              headMajorAttentionHandle
                  .handle()
                  .invokeExact(
                      context,
                      MemorySegment.ofArray(query),
                      (long) query.length,
                      MemorySegment.ofArray(keys),
                      (long) keys.length,
                      MemorySegment.ofArray(values),
                      (long) values.length,
                      MemorySegment.ofArray(output),
                      (long) output.length,
                      MemorySegment.ofArray(scores),
                      (long) scores.length,
                      heads,
                      width,
                      capacity,
                      positions,
                      scale);
      if (status != 0)
        throw new IllegalStateException(
            "Native head-major attention failed: " + statusName(status));
    } catch (Throwable failure) {
      throw bridgeFailure("head-major attention", failure);
    }
  }

  private static int configuredDecodeThreadCount(int threadCount) {
    String configured = System.getProperty(DECODE_THREAD_COUNT_PROPERTY);
    if (configured == null || configured.isBlank()) {
      return threadCount;
    }
    try {
      int decodeThreads = Integer.parseInt(configured);
      if (decodeThreads < 1 || decodeThreads > threadCount) {
        throw new IllegalArgumentException(
            DECODE_THREAD_COUNT_PROPERTY
                + " must be between 1 and the pool size "
                + threadCount
                + ": "
                + configured);
      }
      return decodeThreads;
    } catch (NumberFormatException failure) {
      throw new IllegalArgumentException(
          DECODE_THREAD_COUNT_PROPERTY + " must be an integer: " + configured, failure);
    }
  }

  static int configuredThreadCount() {
    String configured = System.getProperty(THREAD_COUNT_PROPERTY);
    if (configured == null || configured.isBlank()) {
      // The shared compute-thread rule, as NativeKernelSettings resolves it (#481).
      return ComputeThreads.defaultThreads();
    }
    try {
      int threadCount = Integer.parseInt(configured);
      validateThreadCount(threadCount, configured);
      return threadCount;
    } catch (NumberFormatException failure) {
      throw new IllegalArgumentException(
          THREAD_COUNT_PROPERTY + " must be an integer: " + configured, failure);
    }
  }

  private static void validateThreadCount(int threadCount, String configured) {
    if (threadCount < 1 || threadCount > 256) {
      throw new IllegalArgumentException(
          THREAD_COUNT_PROPERTY + " must be between 1 and 256: " + configured);
    }
  }

  private static String statusName(int status) {
    return switch (status) {
      case 1 -> "null pointer";
      case 2 -> "invalid shape";
      case 3 -> "buffer too small";
      case 4 -> "native panic";
      default -> "unknown status " + status;
    };
  }

  private static IllegalStateException bridgeFailure(String operation, Throwable failure) {
    if (failure instanceof Error error) {
      throw error;
    }
    return new IllegalStateException("native kernel bridge failed during " + operation, failure);
  }
}
