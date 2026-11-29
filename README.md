<p align="center">
  <img src="media/icons/android-chrome-512x512.png" alt="models logo" width="200">
</p>

# models

```
      ███╗   ███╗ ██████╗ ██████╗ ███████╗██╗     ███████╗     ██╗
      ████╗ ████║██╔═══██╗██╔══██╗██╔════╝██║     ██╔════╝     ╚██╗
█████╗██╔████╔██║██║   ██║██║  ██║█████╗  ██║     ███████╗█████╗╚██╗
╚════╝██║╚██╔╝██║██║   ██║██║  ██║██╔══╝  ██║     ╚════██║╚════╝██╔╝
      ██║ ╚═╝ ██║╚██████╔╝██████╔╝███████╗███████╗███████║     ██╔╝
      ╚═╝     ╚═╝ ╚═════╝ ╚═════╝ ╚══════╝╚══════╝╚══════╝     ╚═╝
```

> In-process small-language-model inference for Java 25.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![JDK 25+](https://img.shields.io/badge/JDK-25%2B-orange.svg)](https://openjdk.org/projects/jdk/25/)
[![MFCQI](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/integrallis/models/main/.github/badges/mfcqi.json)](https://github.com/integrallis/mfcqi-java)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-2f6fed.svg)](https://integrallis.github.io/models/)

Models is an in-process inference library for Java applications. It loads an
open-weight language model and generates text without Python, a separate model
server, or a network request.

Models reads GGUF files, Hugging Face Safetensors checkpoint bundles, and the
architecture-specific CACT artifact used by Needle 2. GGUF commonly packages
configuration, tokenizer metadata, and quantized weights in one file. A
Safetensors model is a checked bundle of configuration, tokenizer, and one or
more weight shards. Efficient inference must map the weights, tokenize input,
execute the model layers, maintain context state, and sample and stream output
tokens. Models implements that pipeline on Java 25 and uses the Vector API for
CPU SIMD execution:

- `backend-java` executes every inference kernel in Java.
- `backend-cuda` optionally runs the K-quant projections and grouped-query decode
  attention on a qualified NVIDIA GPU, through our own Rust kernels compiled to
  PTX. It keeps the Models graph in-process and falls back to the Vector API when
  the device or artifact is not eligible.
- `backend-native` runs the same Java 25 and Vector API pipeline, substituting
  only selected, measured bottleneck kernels with a small Models-owned Rust
  library through Java's Foreign Function and Memory (FFM) API.

On supported Apple Silicon Macs, `backend-apple` also exposes Apple's
OS-managed, on-device `SystemLanguageModel` to Java through FFM and a small
Models-owned Swift binary. It uses Apple Intelligence rather than GGUF weights,
and its client plugs into the same Models, LangChain4j, and Spring AI
text-generation contract. See the
[Apple Foundation Models guide](https://integrallis.github.io/models/docs/models/current/apple-foundation-models.html).

The native backend is not a wrapper around llama.cpp or Ollama. Those runtimes
are controlled performance comparators only. The project intends to replace
each Rust kernel with pure Java when a released JDK can provide equivalent
correctness and performance. See [Runtime architecture](https://integrallis.github.io/models/docs/models/current/architecture.html)
for the exact boundary and migration policy.

<p align="center">
  <img src="media/diagrams/models-0001.png" alt="Models runtime architecture" width="1100">
</p>

## Capabilities

[Flint GGUF execution](docs/flint.md) supports pure Java and Rust FFM. The pinned Q4_K_M
artifact passes the RAG qualification policy on the measured Linux CPU host at 11.93 tokens/second,
with 27/27 complete visible answers across nine questions. Tool task qualification is separate
and has not passed. See the [current evidence](benchmark-results/2026-10-30-flint-qualification/README.md)
for the measured profile, latency limits, and remaining catalog-admission checks.

Implemented functionality includes:

- GGUF v2/v3 parsing with memory-mapped tensor access
- strict, memory-mapped single-file and sharded Safetensors bundles
- CACT parsing and the Needle 2 CQ2/CQ4 execution path
- BERT/MiniLM and EmbeddingGemma 2 text encoders plus Llama, Qwen2, Qwen3, dense Qwen3.5, Gemma 4,
  MobileMoE, GPT-OSS, and Needle 2 decoder architectures
- F32, F16, BF16, MXFP4, PTQ1_0, CQ2/CQ4, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, and Q6_K tensor paths
- BERT WordPiece, T5/SentencePiece unigram, byte-level BPE, and Llama SentencePiece tokenizers
- grouped-query attention, RoPE, SwiGLU, KV caching, and autoregressive decode
- Qwen3.5 hybrid full-attention/Gated DeltaNet execution with batched prefill and reusable
  recurrent state
- Bonsai 2 PTQ1_0 text execution with the artifact-declared signed Hadamard transforms;
  real-weight compatibility is tested, while production catalog qualification remains pending
- greedy, temperature, top-k, top-p, and repetition-penalty sampling
- tool calling across Qwen, Hermes, Llama 3, GPT-OSS Harmony, Needle 2, Gemma 4, and
  MiniCPM5 formats,
  with LangChain4j and Spring AI schema-constrained tool decoding for
  enumerable arguments; Needle 2 additionally constrains its array protocol
  from JSON Schema and retrieves the five most relevant tools with its in-model
  contrastive head. Spring AI `ChatClient` requests execute registered Java
  callbacks on both blocking and streaming paths. Generative models receive the
  result for their follow-up answer; Needle 2 uses deterministic,
  schema-constrained action selection and a typed result renderer supplied by
  the application. Empty Needle selections produce a clean no-applicable-tool
  response instead of leaking model protocol. ModelJars callers can enforce artifact
  qualification by passing the descriptor capabilities to the adapter
- in-JVM text embeddings from causal decoders and bidirectional encoders, with
  model-declared or explicit pooling and vectors tested against llama.cpp
- in-process text-to-speech with normalized PCM output, WAV encoding, and true
  incremental audio streaming; Soprano 1.1 runs from one GGUF artifact with a
  pure-Java graph and an optional Models-owned Q8 projection kernel through FFM
- pure-Java BERT and DeBERTa-v2 cross-encoder reranking from GGUF and Safetensors, with a
  framework-neutral API plus
  LangChain4j `ScoringModel` and Spring AI `DocumentPostProcessor` adapters
- plain Java, LangChain4j, Spring AI, and Spring Boot integrations
- Apple Foundation Models on supported Apple Silicon Macs
- framework-neutral guarded RAG
- adaptive, explainable routing across local and hosted application clients,
  with bounded conversation affinity, live load and reliability feedback,
  model-specific cache awareness, and ordered failover
- compact WordTour semantic-order models

## Supported Models

Committed same-host evidence covers 33 exact artifacts across 30 model
identities below. Support is bound to an artifact SHA, workload, runtime
selector, backend plan, correctness result, and latency measurements; consult
the qualification ledger for those exact details.

| Model identity | Domain |
|---|---|
| SmolLM2 360M | General |
| SmolLM2 1.7B | General |
| SmolLM3 3B | General |
| Qwen3 1.7B | General |
| Qwen3.5 0.8B | General |
| Qwen2.5 0.5B | General |
| Qwen2.5 1.5B | General |
| Qwen2.5 3B | General |
| Llama 3.2 1B | General |
| Llama 3.2 3B | General |
| Gemma 3 1B | General |
| Gemma 4 26B-A4B Instruct | General |
| H2O Danube2 1.8B | General |
| DeepSeek-R1-Distill-Qwen 1.5B | General |
| TinyLlama 1.1B Chat | General |
| Meta MobileMoE-S QAT | General |
| Qwen3 0.6B | Coding |
| Qwen2.5-Coder 0.5B | Coding |
| Qwen2.5-Coder 1.5B | Coding |
| DeepSeek-Coder 1.3B | Coding |
| MiniCPM5 1B | Coding |
| Yi-Coder 1.5B | Coding |
| Qwen2.5-Math 1.5B | Math |
| EuroLLM 1.7B | Multilingual |
| UmarTransit 1B | Transportation |
| Indian-Legal-Qwen2.5 3B | Legal |
| Nexus Legal | Legal |
| Nexus Finance | Finance |
| Nexus Medical | Healthcare |
| mxbai-rerank-xsmall-v1 | Reranking |

Gemma 4 26B-A4B Instruct Q4_K_M is qualified at the usable tier through the
Models Rust/FFM backend. See the
[qualification analysis](GEMMA4_QUALIFICATION.md) and
[retained evidence](benchmark-results/certified-20260825/rag/gemma4-26b-a4b-q4_k_m/README.md).

Qwen2.5 0.5B Instruct BF16 is the first qualified Hugging Face Safetensors
bundle. The pure-Java path is `USABLE` on the controlled EPYC host and is
checked against the same pinned snapshot through Transformers. See the
[retained Safetensors evidence](benchmark-results/certified-20260825/rag/qwen2.5-0.5b-instruct-bf16/README.md).

Meta MobileMoE-S QAT INT4 G32 executes entirely in Java from its pinned
Safetensors bundle and reaches `PRODUCTION_READY` on the controlled EPYC host:
27/27 correct answers, 958.0 ms p95 TTFT, 21.83 tokens/second median decode,
and 2,315.6 ms p95 end-to-end latency. The runtime keeps the source checkpoint
mapped and prepares Q8 execution weights in backend-owned native memory; a
direct packed-INT4 fallback is available for lower-memory environments. See the
[retained MobileMoE evidence](benchmark-results/certified-20260902/rag/mobilemoe-s-qat-int4-g32/README.md).

Qwen3.5 0.8B Q4_K_M and Qwen2.5 3B Instruct Q4_K_M now clear the unchanged
production RAG policy at the `USABLE` tier on the controlled 16-core EPYC host.
The Qwen3.5 profile combines Java Vector API convolution and gate kernels with
the narrow Models-owned Gated DeltaNet FFM kernel; its surrounding graph and
state remain Java-owned. Qwen3.5 4B remains integration-tested but not
production-qualified. Qwen3.5 MoE, vision, and MTP execution are not supported
by this release. See the [production RAG ledger](RAG_BENCHMARKS.md).

The official GPT-OSS 20B Safetensors/MXFP4 checkpoint passes cross-host first-token
equivalence, greedy generation, and the exact Spring AI Harmony weather-tool loop through the
pure-Java backend. It is not yet a qualified ModelJar: the retained two-turn EPYC test took
1,370.459 seconds with serial prompt rewind and prefill. Two layer-wise prefill candidates
preserved the oracle result but regressed an isolated EPYC baseline by 31% and 42%, so neither was
retained; optimization is now focused on the measured MXFP4 expert hot loop. See the
[GPT-OSS evidence](benchmark-results/freetoken-compatibility-20260829/gpt-oss-20b-official-checkpoint-java.json).

- [Model support and qualification](https://integrallis.github.io/models/docs/models/current/model-support.html)
- [Production RAG results](RAG_BENCHMARKS.md)
- [Controlled inference results](INFERENCE_BENCHMARKS.md)
- [Experiment journal](benchmark-results/README.md)
- [Experiment-backed requests for JVM-native AI](JVM_NATIVE_INFERENCE_GAP.md)

## Install

Models requires Java 25 or newer. For a versioned, qualified artifact, add ModelJars and the marker
JAR for the selected model:

```kotlin
val modeljarsVersion = providers.gradleProperty("modeljarsVersion").get()

dependencies {
    implementation("org.modeljars:modeljars:$modeljarsVersion")
    implementation(
        "org.modeljars.huggingface:" +
            "ggml-org.qwen3-0.6b-gguf.q4_0:" +
            "3.0.0-q4_0.1",
    )
}
```

The ModelJars facade brings Models and both execution backends, then selects the backend qualified
for that exact artifact. Applications that manage their own GGUF files can depend on Models
directly:

```kotlin
val modelsVersion = providers.gradleProperty("modelsVersion").get()

dependencies {
    implementation("com.integrallis:models:$modelsVersion")
    implementation("com.integrallis:backend-java:$modelsVersion") // or backend-native
}
```

For qualified NVIDIA acceleration, add `backend-cuda`. One `sm_80` PTX module
ships inside the jar for every device of compute capability 8.0 or above, so no
external runtime is installed; the path is opt-in through
`CudaGgufBatchedMatrixKernel.open()` and falls back to the Vector API when the
device or artifact is not eligible. See
[Java GPU acceleration](https://integrallis.github.io/models/docs/models/current/gpu-acceleration.html).

Use Apple's on-device system model on a supported Apple Silicon Mac:

```kotlin
dependencies {
    implementation("com.integrallis:backend-apple:$modelsVersion")
}
```

Model marker artifacts, checksums, variants, and measured runtime profiles are
provided by [ModelJars.org](https://modeljars.org). ModelJars is a separate
project and depends on Models; the Models artifacts remain usable without a
catalog dependency.

## Quick Start

```java
import static org.modeljars.catalog.Qwen3_0_6b_Q4_0.MODEL;

var options = SamplingOptions.builder()
    .temperature(0.0f)
    .maxTokens(128)
    .build();

try (var runtime = ModelJars.openRuntime(MODEL)) {
    ModelPrompt prompt = runtime.chatTemplate().render(List.of(
        ChatMessage.system("Classify the user's intent in one phrase."),
        ChatMessage.user("I want to cancel my order")));
    String result = runtime.model().generate(prompt, options);
    System.out.println(result);
}
```

`ModelJars.openRuntime` resolves the pinned artifact, downloads and verifies it when needed, chooses
its qualified Models backend and chat template, and applies a matching performance profile.
Applications that manage
their own GGUF files, supported Hugging Face directories, or CACT artifacts can
use the lower-level loaders described in the
[Using Models guide](https://integrallis.github.io/models/docs/models/current/using-models.html).
The two loaders take different prefill routes:

- `PureJavaBackend.load(Path)` runs every kernel in Java with the Vector API. It installs no
  native batched kernel.
- `RustFfmBackend.load(Path)`, from `backend-native` with the matching
  `models-kernels-<platform>` jar on the runtime classpath, installs the bundled Rust projection
  kernel. ModelJars loads artifacts qualified on `backend-native` through this loader.

`diagnostics()` on the backend or the pipeline reports which route was taken, in its
`native-batched-matrix-kernel` and `native-batched-attention-kernel` decisions. Record that
route beside any published measurement.

Wrap either backend in `InferencePipeline` for ownership-safe access to the
tokenizer, model metadata, active context window, structured prefill,
forward-pass logits, reset, checkpoint, rewind, and measurements for the most
recent generation. `pipeline.lastGenerationMetrics()` reports tokenization,
prompt preparation, prefill, time to first token, decode and total duration,
along with token counts, prompt-cache reuse, and decode throughput.

Batch-capable backends can also open one `TextGenerationSession` per
conversation. Sessions share the loaded model weights but keep independent KV
state, exact prompt-prefix reuse, and metrics:

```java
try (var pipeline = new InferencePipeline(PureJavaBackend.load(gguf));
     var conversation = pipeline.openGenerationSession()) {
    String answer = conversation.generate(prompt, options);
    var cache = conversation.lastGenerationMetrics().promptCache();
}
```

Servers can construct the pipeline with `ContinuousBatchingOptions` to batch concurrent decode
steps. Qualified deployments can additionally opt into `batchPrefillAcrossSessions(true)` for
unequal prompt chunks. Both choices remain explicit because the exact model, quantization, batch
size, JVM, and host determine whether shared passes improve latency, throughput, and memory. See
the [session batching guide](https://integrallis.github.io/models/docs/models/current/session-batching.html).

For speech synthesis, add `com.integrallis:models-audio` and open a qualified
Soprano artifact directly or through ModelJars:

```java
try (var speech = SopranoTextToSpeechModel.loadNative(modelPath)) {
    var audio = speech.synthesize("The JVM can speak for itself.");
    Files.write(Path.of("speech.wav"), WavEncoder.pcm16(audio));
}
```

See the [Text-to-speech guide](https://integrallis.github.io/models/docs/models/current/text-to-speech.html)
for streaming, supported controls, and the qualification contract.

Needle 2 CACT artifacts use the same public prompt and parsing APIs. The
`ChatTemplate.NEEDLE2` renderer emits the model's raw tool-schema envelope and
`ToolCallScanner` recovers its array-wrapped calls; callers do not need to
reproduce the CACT reference prompt by hand.

```java
import static org.modeljars.catalog.Cactus_Compute_Needle2_Cact_Cq2_Mixed.MODEL;

var weatherTool = new ToolSpec(
    "get_weather", "Get weather for a city.",
    "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},"
        + "\"required\":[\"city\"]}");
var options = SamplingOptions.builder().temperature(0).maxTokens(128).build();

try (var runtime = ModelJars.openRuntime(MODEL)) {
    var tools = List.of(weatherTool);
    var prompt = runtime.chatTemplate().render(
        List.of(ChatMessage.user("weather in Lagos")), tools);
    var constraint = ToolCallTokenConstraints.compile(
        runtime.tokenizer(), runtime.chatTemplate().toolSyntax(), tools,
        ignored -> List.of()).orElseThrow();
    var output = runtime.pipeline().generate(prompt, options, constraint);
    var calls = ToolCallScanner.scan(
        output, runtime.chatTemplate().toolSyntax()).toolCalls();
}
```

The loaded `InferencePipeline` also exposes Needle 2's trained auxiliary heads
through `AuxiliaryTextGenerationModel`. `ToolSpecSelector` uses the contrastive
head to reduce declarations larger than five tools and keeps a bounded cache of
schema embeddings. The LangChain4j and Spring AI adapters apply that selection
automatically before rendering the prompt and compiling its decoding grammar.

Streaming uses the same loaded model:

```java
try (var runtime = ModelJars.openRuntime(MODEL)) {
    var prompt = runtime.chatTemplate().render(
        List.of(ChatMessage.user("Explain local inference in one sentence.")));
    runtime.model().generate(prompt, options, new TokenStream() {
        @Override
        public void onToken(String token) {
            System.out.print(token);
        }

        @Override
        public void onComplete() {
            System.out.println();
        }

        @Override
        public void onError(Throwable error) {
            error.printStackTrace();
        }
    });
}
```

Backend diagnostics expose the exact plan selected for the loaded model:

```java
try (var runtime = ModelJars.openRuntime(MODEL)) {
    runtime.model().diagnostics().optimizations().forEach(System.out::println);
}
```

Profile matching, explicit overrides, and every execution-plan switch are
documented in [Execution planning](https://integrallis.github.io/models/docs/models/current/execution-planning.html).

## Integrations

| Integration | Module | Surface |
|---|---|---|
| Plain Java | `models-runtime` | `GenerationLoop` and `TokenStream` |
| LangChain4j | `models-langchain4j` | blocking and streaming chat, embeddings, and cross-encoder scoring |
| Spring AI | `models-spring-ai` | observed blocking and streaming chat, embeddings, document reranking, and qualified `ChatClient` tool execution |
| Spring Boot | `models-spring-boot-starter` | local Spring AI `ChatModel`, observations, and token-usage meters |
| Guarded RAG | `models-rag` | retrieval abstention, citation validation, and fallback |
| Model routing | `models-router` | adaptive selection and failover across in-process and hosted clients, with hard per-request capability and data-boundary requirements, without a provider SDK dependency |
| Vector storage | `models-embedding` | optional bridge to `vectors` |
| Apple on-device model | `backend-apple` | Apple Foundation Models through Java FFM |
| NVIDIA GPU acceleration | `backend-cuda` | optional Rust-authored PTX K-quant projections and decode attention |
| ONNX graphs | `models-backend-onnx` | in-process, pure-Java execution of ONNX models, never ONNX Runtime |

These adapters are implemented and tested against the same backend contracts;
they do not select hidden inference paths. Their framework dependencies are
caller-owned, and CI composes them with the corresponding Vectors adapters and
starter across the supported versions. See the guides for
[LangChain4j](https://integrallis.github.io/models/docs/models/current/langchain4j.html),
[Spring AI](https://integrallis.github.io/models/docs/models/current/spring-ai.html), and
[Spring Boot](https://integrallis.github.io/models/docs/models/current/spring-boot.html). See
[Model routing](https://integrallis.github.io/models/docs/models/current/routing.html) to combine
those local clients with hosted models while preserving framework-native requests.

For a tool turn whose prompt may leave the process, make both decisions explicit:

```java
var requirements = RoutingRequirements.builder()
    .requireCapability("tool-calling")
    .dataBoundary(RoutingDataBoundary.REMOTE_ALLOWED)
    .build();
var selected = fleet.route(request, requirements);
```

Use `RoutingDataBoundary.LOCAL_ONLY` for unredacted sensitive input. The router enforces declared
capabilities and the boundary before it scores candidates; an application still owns provider
credentials and clients through `ModelFleet`.

## Documentation

The [documentation site](https://integrallis.github.io/models/) covers
architecture, model qualification, execution planning, integrations, guarded
RAG, Javadocs, and release testing.

- [Executable Java notebooks](notebooks/README.md)
- [Apple Foundation Models bridge](models-backend-apple/README.md)
- [NVIDIA GPU acceleration](backend-cuda/README.md)
- [Native kernel backend](backend-native/README.md)

## Build

```bash
./gradlew build
./gradlew test
./gradlew integrationTest
./gradlew spotlessApply
```

Real-model tests resolve immutable ModelJars revisions, download missing GGUF
files, verify size and SHA-256, and fail if a required model cannot run. The
complete test matrix and individual large-model tasks are in
[Building and testing](https://integrallis.github.io/models/docs/models/current/testing.html).

## Scope

Models is intended for local and private inference with small, qualified model
artifacts. It is not a training framework, a high-throughput GPU serving system,
or a claim that every GGUF architecture works. Use the qualification ledger for
the exact model, quantization, runtime, workload, and hardware evidence.

## License

Licensed under the [Apache License 2.0](LICENSE).
