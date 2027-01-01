import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Path
import javax.inject.Inject
import org.gradle.process.ExecOperations
import java.util.Properties
import org.gradle.testing.jacoco.plugins.JacocoTaskExtension
import org.gradle.testing.jacoco.tasks.JacocoCoverageVerification
import org.gradle.testing.jacoco.tasks.JacocoReport

// backend-java - GGUF parser, vectors-backed inference kernels, and KV cache

// Keep the synthetic hybrid checkpoint probe in the decoder's fixture package, and run it against
// the actual host library in every native platform check. No model downloads are needed.
val portableNativePrefixTest = tasks.register<Test>("portableNativePrefixTest") {
    group = "verification"
    description = "Verify complete Qwen3.5 checkpoints through the host native wrapper"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("integration"); excludeTags("model-fixture") }
    filter { includeTestsMatching("*.PortableQwen35NativeTest") }
    dependsOn(":backend-native:cargoBuildRelease")
    inputs.files(provider { project(":backend-native").tasks.named("cargoBuildRelease").get().outputs.files })
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    doFirst {
        systemProperty("models.native.kernels.library",
            project(":backend-native").tasks.named("cargoBuildRelease").get().outputs.files.singleFile.absolutePath)
    }
}

tasks.register<Test>("portableQwen35ModelTest") {
    group = "verification"
    description = "Verify portable checkpoints against the pinned Qwen3.5 4B artifact"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("model-fixture") }
    filter { includeTestsMatching("*.PortableQwen35NativeTest") }
    dependsOn(":backend-native:cargoBuildRelease")
    maxParallelForks = 1
    maxHeapSize = "4g"
    jvmArgs("--enable-native-access=ALL-UNNAMED", "-XX:ActiveProcessorCount=4")
    extensions.configure<JacocoTaskExtension> { isEnabled = false }
    outputs.upToDateWhen { false }
    doFirst {
        systemProperty("models.native.kernels.library",
            project(":backend-native").tasks.named("cargoBuildRelease").get().outputs.files.singleFile.absolutePath)
        systemProperty("models.qwen35.portable.model", providers.systemProperty("models.qwen35.portable.model").get())
    }
}

// #482: portable prefixes on the native route PureJavaBackend.load(Path) takes by default, on real
// Qwen3 0.6B Q4_0 weights. Not part of check, because it downloads the fixture;
// NativeRoutePortablePrefixTest covers the same contract on a synthetic Q4_0 model in
// testWithNativeKernels.
tasks.register<Test>("nativeRoutePortablePrefixModelTest") {
    group = "verification"
    description = "Verify portable prefixes on the default native route against Qwen3 0.6B Q4_0"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("integration") }
    filter { includeTestsMatching("*.NativeRoutePortablePrefixModelTest") }
    dependsOn(":backend-native:cargoBuildRelease", "downloadQwen306BQ40Model")
    maxParallelForks = 1
    maxHeapSize = "4g"
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    extensions.configure<JacocoTaskExtension> { isEnabled = false }
    outputs.upToDateWhen { false }
    testLogging { showStandardStreams = true }
    doFirst {
        systemProperty("models.native.kernels.library",
            project(":backend-native").tasks.named("cargoBuildRelease").get().outputs.files.singleFile.absolutePath)
    }
}

// The default test suite, run again with the host native library discoverable. The release build
// compiles that library before `build`, so backends that discover kernels through ServiceLoader
// (LlavaBackend.load, and since #482 PureJavaBackend.load(Path)) take the native route there and
// the Vector API route everywhere else. The 0.5.24 dry run failed on four LLaVA portable-prefix
// tests that assumed the Vector API route and had passed every PR check; this task makes CI run the
// release build's route.
val testWithNativeKernels = tasks.register<Test>("testWithNativeKernels") {
    group = "verification"
    description = "Run the default test suite with the host native kernel library discoverable"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { excludeTags("slow", "benchmark", "integration", "model-fixture") }
    dependsOn(":backend-native:cargoBuildRelease")
    inputs.files(provider { project(":backend-native").tasks.named("cargoBuildRelease").get().outputs.files })
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    doFirst {
        systemProperty("models.native.kernels.library",
            project(":backend-native").tasks.named("cargoBuildRelease").get().outputs.files.singleFile.absolutePath)
    }
}

tasks.named("check") { dependsOn(portableNativePrefixTest, testWithNativeKernels) }

// #390: every row of a multi-document embedding batch equals the document embedded alone, on each
// embedding route's pinned model, with the Java projections and with the host's Rust kernel.
// EmbeddingGemma 300M is read from ~/.jvllm/models when present (Gemma terms keep it out of the
// fixture downloads) and skipped otherwise. -Dmodels.embedding.multiDocument.smokeOutput=<file>
// appends a one-at-a-time versus batched wall-clock smoke comparison, which is not a result.
tasks.register<Test>("multiDocumentEmbeddingModelTest") {
    group = "verification"
    description = "Verify batched multi-document embeddings bit for bit on real weights"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("model-fixture") }
    filter { includeTestsMatching("*.MultiDocumentEmbeddingModelTest") }
    dependsOn(":backend-native:cargoBuildRelease")
    dependsOn(
        "downloadEmbeddingGemma2Q80Model",
        "downloadQwen3Embedding06BQ80Model",
        "downloadAllMiniLmL6V2Q4KMModel",
    )
    maxParallelForks = 1
    maxHeapSize = "4g"
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    extensions.configure<JacocoTaskExtension> { isEnabled = false }
    outputs.upToDateWhen { false }
    testLogging { showStandardStreams = true }
    val smokeOutput = providers.systemProperty("models.embedding.multiDocument.smokeOutput")
    doFirst {
        systemProperty("models.native.kernels.library",
            project(":backend-native").tasks.named("cargoBuildRelease").get().outputs.files.singleFile.absolutePath)
        smokeOutput.orNull?.let { systemProperty("models.embedding.multiDocument.smokeOutput", it) }
    }
}

// These loaders and forward passes require real model artifacts. They are covered by pinned
// real-model integration and qualification gates, not by the ordinary unit-test task whose
// execution data feeds the 80% JaCoCo gate.
val modelArtifactIntegrationClasses =
    listOf(
        "**/soprano/SopranoBackend*.class",
        "**/soprano/SopranoVocoder*.class",
        "**/SafetensorsRerankingModel*.class",
        "**/deberta/DebertaV2*.class",
        "**/tokenizer/DebertaV2Tokenizer*.class",
    )

// Hardware dispatch is fixed at class initialization. Exercise the 128-bit production route in
// its own instrumented JVM so wide-host CI checks both implementations and records their coverage.
// Allocation probes remain separate, uninstrumented child processes: coverage changes JIT costs.
val narrowVectorTest = tasks.register<Test>("narrowVectorTest") {
    description = "Verify numerical contracts through the 128-bit inference route"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform()
    jvmArgs("-XX:MaxVectorSize=16")
    filter {
        includeTestsMatching("*.GroupedQueryAttentionKernelTest")
        includeTestsMatching("*.PinnedAttentionWidthContractTest")
        includeTestsMatching("*.PinnedReductionTest")
        includeTestsMatching("*.TernaryDequantizerTest")
    }
}

tasks.withType<JacocoReport>().configureEach {
    dependsOn(narrowVectorTest)
    executionData(narrowVectorTest.map { it.extensions.getByType<JacocoTaskExtension>().destinationFile })
    classDirectories.setFrom(
        files(classDirectories.files.map { directory ->
            fileTree(directory) { exclude(modelArtifactIntegrationClasses) }
        }),
    )
}

tasks.withType<JacocoCoverageVerification>().configureEach {
    dependsOn(narrowVectorTest)
    executionData(narrowVectorTest.map { it.extensions.getByType<JacocoTaskExtension>().destinationFile })
    classDirectories.setFrom(
        files(classDirectories.files.map { directory ->
            fileTree(directory) { exclude(modelArtifactIntegrationClasses) }
        }),
    )
}

data class ModelFixture(
    val taskName: String,
    val id: String,
    val displayName: String,
    val slow: Boolean,
    val backend: String,
)

val fixtureProperties =
    Properties().apply {
        file("src/test/resources/model-fixtures.properties").inputStream().use { load(it) }
    }

fun modelFixture(taskName: String, id: String): ModelFixture {
    val encoded =
        requireNotNull(fixtureProperties.getProperty(id)) {
            "No pinned model fixture is declared for $id"
        }
    val fields = encoded.split('|')
    require(fields.size in 15..16) {
        "Pinned model fixture $id has ${fields.size} fields; expected 15 or 16"
    }
    return ModelFixture(
        taskName = taskName,
        id = id,
        displayName = fields[0],
        slow = fields[14].toBooleanStrict(),
        backend = fields[4],
    )
}

val modelFixtures =
    listOf(
        modelFixture("downloadFlintQ4KMModel", "flint_40b_a2_5b_q4_k_m"),
        modelFixture("downloadBonsai2Ptq10Model", "bonsai2_27b_ptq1_0"),
        // Laya's gates read these two paths and skip when they are absent, so before this entry
        // existed the oracle-parity gate, the JevBench qualification and the BF16 quantization
        // control all skipped on any machine that had not fetched the weights by hand -- including
        // every CI runner. A published, catalogued model's evidence was re-derivable only by
        // someone who already knew to download it.
        modelFixture("downloadLayaQ80Model", "laya_q8_0"),
        // Pinned to revision f5466f91, not resolve/main: the intake record's URI used main, which
        // moves, so a fixture built from it would not be the artifact the evidence names.
        modelFixture("downloadMaplePreviewTq10Model", "maple_preview_tq1_0"),
        modelFixture("downloadLayaBf16Model", "laya_bf16"),
        modelFixture("downloadEmbeddingGemma2Q80Model", "embeddinggemma2_q8_0"),
        // 635 MB, so marked slow: the ordinary integrationTest does not fetch it. Its own task does.
        modelFixture("downloadBgeM3Q80Model", "bge_m3_q8_0"),
        modelFixture(
            "downloadQwen306BQ40Model",
            "qwen3_0_6b_q4_0",
        ),
        modelFixture(
            "downloadQwen317BQ80Model",
            "qwen3_1_7b_q8_0",
        ),
        modelFixture(
            "downloadQwen3Embedding06BQ80Model",
            "qwen3_embedding_0_6b_q8_0",
        ),
        modelFixture(
            "downloadAllMiniLmL6V2Q4KMModel",
            "all_minilm_l6_v2_q4_k_m",
        ),
        modelFixture(
            "downloadMsMarcoMiniLmL6V2RerankerModel",
            "ms_marco_minilm_l6_v2_q4_k_imatrix_g7c_f7",
        ),
        modelFixture(
            "downloadMsMarcoMiniLmL12V2RerankerModel",
            "ms_marco_minilm_l12_v2_q4_k_imatrix_g7c_f7",
        ),
        // 639 MB, so marked slow and left out of the ordinary integrationTest's downloads. Its own
        // task, qwen3RerankerIntegrationTest, fetches it; model-integration.yml runs that task on
        // every pull request and downloads it there, uncached (#355).
        modelFixture("downloadQwen3Reranker06BQ80Model", "qwen3_reranker_0_6b_q8_0"),
        modelFixture(
            "downloadGraniteEmbedding107MMultilingualQ4KMModel",
            "granite_embedding_107m_multilingual_q4_k_m",
        ),
        modelFixture(
            "downloadNomicEmbedTextV15F16Model",
            "nomic_embed_text_v1_5_f16",
        ),
        modelFixture(
            "downloadBgeSmallEnV15F16Model",
            "bge_small_en_v1_5_f16",
        ),
        modelFixture(
            "downloadQwen38BQ4KMModel",
            "qwen3_8b_q4_k_m",
        ),
        modelFixture(
            "downloadGemma426BA4BQ4KMModel",
            "gemma4_26b_a4b_it_q4_k_m",
        ),
        modelFixture(
            "downloadQwen25Coder05BQ40Model",
            "qwen2_5_coder_0_5b_instruct_q4_0",
        ),
        modelFixture(
            "downloadQwen25Coder05BQ80Model",
            "qwen2_5_coder_0_5b_instruct_q8_0",
        ),
        modelFixture(
            "downloadQwen25Coder15BQ40Model",
            "qwen2_5_coder_1_5b_instruct_q4_0",
        ),
        modelFixture(
            "downloadQwen25Coder15BQ80Model",
            "qwen2_5_coder_1_5b_instruct_q8_0",
        ),
        modelFixture(
            "downloadQwen25Coder3BQ40Model",
            "qwen2_5_coder_3b_instruct_q4_0",
        ),
        modelFixture(
            "downloadQwen25Coder7BQ40Model",
            "qwen2_5_coder_7b_instruct_q4_0",
        ),
        modelFixture(
            "downloadQwen25Math15BQ4KMModel",
            "qwen2_5_math_1_5b_instruct_q4_k_m",
        ),
        modelFixture(
            "downloadSmolLm2360MQ80Model",
            "smollm2_360m_instruct_q8_0",
        ),
        modelFixture(
            "downloadTinyLlama11BChatV10Q40Model",
            "tinyllama_1_1b_chat_v1_0_q4_0",
        ),
        modelFixture(
            "downloadDeepSeekCoder13BQ4KMModel",
            "deepseek_coder_1_3b_instruct_q4_k_m",
        ),
        modelFixture(
            "downloadDeepSeekCoder67BQ4KMModel",
            "deepseek_coder_6_7b_instruct_q4_k_m",
        ),
        modelFixture(
            "downloadDeepSeekR1DistillQwen7BQ4KMModel",
            "deepseek_r1_distill_qwen_7b_q4_k_m",
        ),
        modelFixture(
            "downloadHuatuoGptO17BQ4KMModel",
            "huatuogpt_o1_7b_q4_k_m",
        ),
        modelFixture(
            "downloadSqlCoder7B2Q5KMModel",
            "sqlcoder_7b_2_q5_k_m",
        ),
        modelFixture(
            "downloadSmolLm33BQ4KMModel",
            "smollm3_3b_q4_k_m",
        ),
        modelFixture(
            "downloadMiniCpm51BQ4KMModel",
            "minicpm5_1b_q4_k_m",
        ),
        modelFixture(
            "downloadGemma31BQ4KMModel",
            "bartowski_google_gemma_3_1b_it_gguf_q4_k_m",
        ),
        modelFixture(
            "downloadEuroLlm17BQ4KMModel",
            "eurollm_1_7b_instruct_q4_k_m",
        ),
        modelFixture(
            "downloadFinR17BQ4KMModel",
            "fin_r1_7b_q4_k_m",
        ),
    )

val needle2CactFixture = modelFixture("downloadNeedle2Cact", "needle2_cq2")
val qwen35GgufFixture =
    modelFixture("downloadQwen3508BQ4KMGguf", "qwen3_5_0_8b_q4_k_m")
val qwen354BGgufFixture =
    modelFixture("downloadQwen354BQ4KMGguf", "qwen3_5_4b_q4_k_m")

dependencies {
    api(project(":models-api"))

    implementation("com.integrallis:vectors-core:${providers.gradleProperty("vectorsVersion").get()}")
    implementation("com.fasterxml.jackson.core:jackson-core:${rootProject.extra["jacksonVersion"]}")

    testImplementation(project(":models-runtime"))
    // Nano GGUF fixtures. models-test's main sources depend on nothing, so this is a test-only
    // edge in one direction: its own tests depend on backend-java's main sources, not the reverse.
    testImplementation(project(":models-test"))
    // Native kernels for benchmarking the Q8_0 vision path.
    testImplementation(project(":backend-native"))
}

// Allow tests that load the bundled native kernel to find the .so directly,
// the same way backend-native's own tests do.
tasks.withType<Test>().configureEach {
    val nativeSo = rootProject.project(":backend-native").layout.buildDirectory
        .file("rust-target/release/libjmodels_kernels.so")
    if (nativeSo.isPresent && nativeSo.get().asFile.exists()) {
        systemProperty("models.native.kernels.library", nativeSo.get().asFile.absolutePath)
    }
}

val fixtureDirectory = providers.systemProperty("models.fixtures.directory")
val configuredNeedle2CactPath = providers.systemProperty("models.fixtures.needle2Cact")
val configuredSafetensorsReferencePath =
    providers.systemProperty("models.fixtures.safetensorsReference")
val configuredQwen25HuggingFaceDirectory =
    providers.systemProperty("models.fixtures.qwen25HuggingFaceDirectory")
val configuredGptOssHuggingFaceDirectory =
    providers.systemProperty("models.fixtures.gptOssHuggingFaceDirectory")
val configuredGptOssOracleLogits =
    providers.systemProperty("models.fixtures.gptOssOracleLogits")
val configuredMobileMoeQatDirectory =
    providers.systemProperty("models.fixtures.mobileMoeQatDirectory")
val configuredHammer21GgufPath = providers.systemProperty("models.fixtures.hammer21Gguf")
val configuredEdgeRock4bGgufPath = providers.systemProperty("models.fixtures.edgeRock4bGguf")
val configuredEdgeRockCases = providers.systemProperty("models.fixtures.edgeRockCases")
val configuredDecodeRateModel = providers.systemProperty("models.fixtures.decodeRateModel")
val configuredTinyBertRerankerPath =
    providers.systemProperty("models.fixtures.tinyBertReranker")
val configuredMxbaiRerankerDirectory =
    providers.systemProperty("models.fixtures.mxbaiRerankerDirectory")
val configuredActivatedLoraDirectory =
    providers.systemProperty("models.fixtures.activatedLoraDirectory")
val configuredActivatedLoraModel = providers.systemProperty("models.fixtures.activatedLoraModel")
val configuredActivatedLoraOracle =
    providers.systemProperty("models.fixtures.activatedLoraOracle")
val configuredActivatedLoraPolicyOracle =
    providers.systemProperty("models.fixtures.activatedLoraPolicyOracle")
val configuredActivatedLoraSystemPolicy =
    providers.systemProperty("models.fixtures.activatedLoraSystemPolicy")
val configuredActivatedLoraCandidate =
    providers.systemProperty("models.fixtures.activatedLoraCandidate")
val configuredGranite32AloraBase =
    providers.systemProperty("models.fixtures.granite32AloraBase")
val configuredGranite32AloraAdapter =
    providers.systemProperty("models.fixtures.granite32AloraAdapter")
val configuredGranite41AloraBase =
    providers.systemProperty("models.fixtures.granite41AloraBase")
val configuredGranite41AloraAdapter =
    providers.systemProperty("models.fixtures.granite41AloraAdapter")
val configuredDebertaThreads = providers.systemProperty("models.deberta.threads")

tasks.withType<Test>().configureEach {
    fixtureDirectory.orNull?.let { systemProperty("models.fixtures.directory", it) }
    configuredNeedle2CactPath.orNull?.let {
        systemProperty("models.fixtures.needle2Cact", it)
    }
    configuredSafetensorsReferencePath.orNull?.let {
        systemProperty("models.fixtures.safetensorsReference", it)
    }
    configuredQwen25HuggingFaceDirectory.orNull?.let {
        systemProperty("models.fixtures.qwen25HuggingFaceDirectory", it)
    }
    configuredGptOssHuggingFaceDirectory.orNull?.let {
        systemProperty("models.fixtures.gptOssHuggingFaceDirectory", it)
    }
    configuredGptOssOracleLogits.orNull?.let {
        systemProperty("models.fixtures.gptOssOracleLogits", it)
    }
    configuredMobileMoeQatDirectory.orNull?.let {
        systemProperty("models.fixtures.mobileMoeQatDirectory", it)
    }
    configuredHammer21GgufPath.orNull?.let {
        systemProperty("models.fixtures.hammer21Gguf", it)
    }
    configuredEdgeRock4bGgufPath.orNull?.let {
        systemProperty("models.fixtures.edgeRock4bGguf", it)
    }
    configuredEdgeRockCases.orNull?.let {
        systemProperty("models.fixtures.edgeRockCases", it)
    }
    configuredTinyBertRerankerPath.orNull?.let {
        systemProperty("models.fixtures.tinyBertReranker", it)
    }
    configuredMxbaiRerankerDirectory.orNull?.let {
        systemProperty("models.fixtures.mxbaiRerankerDirectory", it)
    }
    configuredActivatedLoraDirectory.orNull?.let {
        systemProperty("models.fixtures.activatedLoraDirectory", it)
    }
    configuredActivatedLoraModel.orNull?.let {
        systemProperty("models.fixtures.activatedLoraModel", it)
    }
    configuredActivatedLoraOracle.orNull?.let {
        systemProperty("models.fixtures.activatedLoraOracle", it)
    }
    configuredActivatedLoraPolicyOracle.orNull?.let {
        systemProperty("models.fixtures.activatedLoraPolicyOracle", it)
    }
    configuredActivatedLoraSystemPolicy.orNull?.let {
        systemProperty("models.fixtures.activatedLoraSystemPolicy", it)
    }
    configuredActivatedLoraCandidate.orNull?.let {
        systemProperty("models.fixtures.activatedLoraCandidate", it)
    }
    configuredGranite32AloraBase.orNull?.let {
        systemProperty("models.fixtures.granite32AloraBase", it)
    }
    configuredGranite32AloraAdapter.orNull?.let {
        systemProperty("models.fixtures.granite32AloraAdapter", it)
    }
    configuredGranite41AloraBase.orNull?.let {
        systemProperty("models.fixtures.granite41AloraBase", it)
    }
    configuredGranite41AloraAdapter.orNull?.let {
        systemProperty("models.fixtures.granite41AloraAdapter", it)
    }
    providers.systemProperty("models.fixtures.granite41AloraProbeDump").orNull?.let {
        systemProperty("models.fixtures.granite41AloraProbeDump", it)
    }
    providers.systemProperty("models.fixtures.granite41AloraProbeHiddenOutput").orNull?.let {
        systemProperty("models.fixtures.granite41AloraProbeHiddenOutput", it)
    }
    configuredDebertaThreads.orNull?.let {
        systemProperty("models.deberta.threads", it)
    }
}

tasks.withType<JavaExec>().configureEach {
    fixtureDirectory.orNull?.let { systemProperty("models.fixtures.directory", it) }
    configuredDebertaThreads.orNull?.let {
        systemProperty("models.deberta.threads", it)
    }
}

tasks.register<JavaExec>(needle2CactFixture.taskName) {
    description = "Download and verify the pinned ${needle2CactFixture.displayName} parser fixture"
    group = "model acquisition"
    dependsOn(tasks.named("testClasses"))
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set("com.integrallis.models.backend.purejava.fixture.ModelFixtureInstallerCli")
    args(needle2CactFixture.id)
}

tasks.register<JavaExec>(qwen35GgufFixture.taskName) {
    description = "Download and verify the pinned ${qwen35GgufFixture.displayName} parser fixture"
    group = "model acquisition"
    dependsOn(tasks.named("testClasses"))
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set("com.integrallis.models.backend.purejava.fixture.ModelFixtureInstallerCli")
    args(qwen35GgufFixture.id)
}

tasks.register<JavaExec>(qwen354BGgufFixture.taskName) {
    description = "Download and verify the pinned ${qwen354BGgufFixture.displayName} grouped-GDN fixture"
    group = "model acquisition"
    dependsOn(tasks.named("testClasses"))
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set("com.integrallis.models.backend.purejava.fixture.ModelFixtureInstallerCli")
    args(qwen354BGgufFixture.id)
}

tasks.register<Test>("qwen35GgufLayoutTest") {
    description = "Verify the pinned Qwen3.5 0.8B hybrid-attention GGUF layout"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform()
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.qwen35.Qwen35GgufLayoutTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.qwen35.Qwen35ForwardPassIntegrationTest",
        )
    }
    dependsOn(tasks.named(qwen35GgufFixture.taskName))
    outputs.upToDateWhen { false }
}

tasks.register<Test>("qwen35GroupedGdnCompatibilityTest") {
    description = "Verify the pinned Qwen3.5 4B grouped-GDN execution path"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform()
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.qwen35.Qwen35GroupedGdnIntegrationTest",
        )
    }
    dependsOn(tasks.named(qwen354BGgufFixture.taskName))
    outputs.upToDateWhen { false }
}

tasks.register<JavaExec>("qwen35LinearStateSnapshotExperiment") {
    description = "Compare Qwen3.5 prefix replay with bounded Java linear-state snapshot restore"
    group = "verification"
    dependsOn(tasks.named(qwen35GgufFixture.taskName))
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set(
        "com.integrallis.models.backend.purejava.qwen35.Qwen35LinearStateSnapshotExperiment",
    )
    jvmArgs("--add-modules", "jdk.incubator.vector")
    args(
        providers.gradleProperty("qwen35.snapshot.prefixTokens").getOrElse("32"),
        providers.gradleProperty("qwen35.snapshot.warmups").getOrElse("1"),
        providers.gradleProperty("qwen35.snapshot.iterations").getOrElse("5"),
    )
    maxHeapSize = "4g"
}

tasks.register<JavaExec>("generationSafetyLoopExperiment") {
    description =
        "Run the repetition-loop detector over greedy outputs of locally available GGUF fixtures"
    group = "verification"
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set("com.integrallis.models.backend.purejava.GenerationSafetyLoopExperiment")
    jvmArgs("--add-modules", "jdk.incubator.vector")
    val modelDirectory =
        providers.gradleProperty("generationSafety.modelDirectory")
            .getOrElse(Path.of(System.getProperty("user.home"), ".jvllm", "models").toString())
    val models =
        providers.gradleProperty("generationSafety.models")
            .getOrElse(
                "Qwen3-0.6B-Q4_0.gguf,smollm2-360m-instruct-q8_0.gguf," +
                    "qwen2.5-coder-0.5b-instruct-q4_0.gguf,tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
            )
    args(
        listOf(
            providers.gradleProperty("generationSafety.maxTokens").getOrElse("200"),
            providers.gradleProperty("generationSafety.contextLength").getOrElse("512"),
            providers.gradleProperty("generationSafety.report")
                .getOrElse(
                    rootProject.file("benchmark-results/2026-09-16-generation-safety/raw-report.md")
                        .path,
                ),
        ) + models.split(',').map { Path.of(modelDirectory, it.trim()).toString() },
    )
    maxHeapSize = "4g"
}

tasks.register<Test>("needle2CactCompatibilityTest") {
    description = "Verify the pinned official Needle 2 .cact artifact and tokenizer"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform()
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.cact.CactParserTest.parsesPinnedOfficialNeedle2ArtifactWhenProvided",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.cact.CactTokenizerTest.matchesPinnedOfficialNeedle2ReferenceValuesWhenProvided",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.cact.CactTokenizerTest.matchesPinnedNeedleReferenceForRobotToolPromptWhenProvided",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.cact.CactNeedle2LayoutTest.matchesPinnedOfficialNeedle2TensorLayoutWhenProvided",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.cact.CactCqMatrixTest.multipliesPinnedOfficialCq4AndCq2MatricesWhenProvided",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.cact.Needle2ForwardPassTest.matchesPinnedNeedleJaxReferenceForBosTokenWhenProvided",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.cact.Needle2ForwardPassTest.advancingWithoutLogitsPreservesTheNextTokenResultWhenProvided",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.Needle2BackendIntegrationTest.loadsCactThroughThePublicBackendContractWhenProvided",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.Needle2BackendIntegrationTest.generatesTheOfficialWeatherToolCallWhenProvided",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.Needle2BackendIntegrationTest.generatesTheOfficialRobotToolSequenceWithSchemaGrammarWhenProvided",
        )
    }
    val configuredArtifact = configuredNeedle2CactPath.orNull
    val directory =
        fixtureDirectory.orNull
            ?: Path.of(System.getProperty("user.home"), ".jvllm", "models").toString()
    systemProperty(
        "models.fixtures.needle2Cact",
        configuredArtifact ?: Path.of(directory, "needle2.cact").toString(),
    )
    if (configuredArtifact == null) {
        dependsOn(tasks.named(needle2CactFixture.taskName))
    }
    outputs.upToDateWhen { false }
}

tasks.register<Test>("decodeRateProbe") {
    description = "Report steady-state pure-java decode rate for a given GGUF"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform()
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.PureJavaDecodeRateProbe",
        )
    }
    val configuredDecodeRate = configuredDecodeRateModel.orNull
    onlyIf("-Dmodels.fixtures.decodeRateModel points to a GGUF") { configuredDecodeRate != null }
    configuredDecodeRate?.let { systemProperty("models.fixtures.decodeRateModel", it) }
    providers.systemProperty("models.fixtures.decodeRateContext").orNull?.let {
        systemProperty("models.fixtures.decodeRateContext", it)
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "8g"
    extensions.configure<JacocoTaskExtension> { isEnabled = false }
}

tasks.register<Test>("edgeRockCompatibilityTest") {
    description = "Verify EdgeRock-4B loads and decodes through the Qwen3.5 hybrid decoder"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform()
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.EdgeRockModelIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.EdgeRockPublisherCaseTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.EdgeRockPrefillParityTest",
        )
    }
    configuredEdgeRockCases.orNull?.let {
        systemProperty("models.fixtures.edgeRockCases", it)
    }
    val configuredArtifact = configuredEdgeRock4bGgufPath.orNull
    onlyIf("-Dmodels.fixtures.edgeRock4bGguf points to the EdgeRock-4B GGUF") {
        configuredArtifact != null
    }
    configuredArtifact?.let {
        systemProperty("models.fixtures.edgeRock4bGguf", it)
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "8g"
    extensions.configure<JacocoTaskExtension> {
        isEnabled = false
    }
}

tasks.register<Test>("hammerYarnCompatibilityTest") {
    description = "Verify pinned Hammer 2.1 tool output through GGUF YaRN inference"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform()
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.HammerYarnModelIntegrationTest",
        )
    }
    val configuredArtifact = configuredHammer21GgufPath.orNull
    onlyIf("-Dmodels.fixtures.hammer21Gguf points to the pinned Hammer 2.1 GGUF") {
        configuredArtifact != null
    }
    configuredArtifact?.let {
        systemProperty("models.fixtures.hammer21Gguf", it)
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "2g"
    extensions.configure<JacocoTaskExtension> {
        isEnabled = false
    }
}

tasks.register<Test>("activatedLoraCompatibilityTest") {
    description = "Verify a pinned real-weight Activated-LoRA through the Java shared-prefix path"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform()
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.ActivatedLoraModelIntegrationTest",
        )
    }
    val configuredAdapter = configuredActivatedLoraDirectory.orNull
    onlyIf("-Dmodels.fixtures.activatedLoraDirectory points to a provenance-bound adapter") {
        configuredAdapter != null
    }
    configuredAdapter?.let {
        systemProperty("models.fixtures.activatedLoraDirectory", it)
    }
    configuredActivatedLoraOracle.orNull?.let {
        systemProperty("models.fixtures.activatedLoraOracle", it)
    }
    configuredActivatedLoraPolicyOracle.orNull?.let {
        systemProperty("models.fixtures.activatedLoraPolicyOracle", it)
    }
    configuredActivatedLoraSystemPolicy.orNull?.let {
        systemProperty("models.fixtures.activatedLoraSystemPolicy", it)
    }
    dependsOn(
        providers.provider {
            if (configuredActivatedLoraModel.orNull != null) {
                emptyList<String>()
            } else {
                listOf(
                    when (configuredActivatedLoraCandidate.orNull ?: "qwen3-0.6b") {
                        "qwen3-0.6b" -> "downloadQwen306BQ40Model"
                        "qwen3-1.7b" -> "downloadQwen317BQ80Model"
                        else ->
                            throw GradleException(
                                "unsupported activated-LoRA candidate: " +
                                    configuredActivatedLoraCandidate.get(),
                            )
                    },
                )
            }
        },
    )
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "3g"
    extensions.configure<JacocoTaskExtension> {
        isEnabled = false
    }
}

modelFixtures.forEach { fixture ->
    tasks.register<JavaExec>(fixture.taskName) {
        description =
            "Download and verify the pinned ${fixture.displayName} test fixture"
        dependsOn(tasks.named("testClasses"))
        classpath = sourceSets["test"].runtimeClasspath
        mainClass.set(
            "com.integrallis.models.backend.purejava.fixture.ModelFixtureInstallerCli",
        )
        args(fixture.id)
    }

    val runtimeSuffix =
        when (fixture.backend) {
            "pure-java" -> ""
            "rust-ffm" -> "Native"
            else -> error("No public task suffix is defined for backend '${fixture.backend}'")
        }
    val publicTaskName =
        fixture.taskName.removePrefix("download").removeSuffix("Model") + runtimeSuffix
    rootProject.project(":models").tasks.register(publicTaskName) {
        group = "model acquisition"
        description = "Download and verify ${fixture.displayName}"
        dependsOn(tasks.named(fixture.taskName))
    }
}

tasks.named<Test>("integrationTest") {
    // A preceding --tests filter can leave a successful but partial report that Gradle otherwise
    // considers up to date. An explicit real-model integration run must execute the full suite.
    outputs.upToDateWhen { false }
    dependsOn(
        modelFixtures
            .filterNot(ModelFixture::slow)
            .map { tasks.named(it.taskName) },
    )
    // Real-weight inference is correctness/compatibility evidence, not unit coverage. Instrumenting
    // every tensor loop makes these tests several times slower and does not feed the unit JaCoCo
    // gate.
    extensions.configure<JacocoTaskExtension> {
        isEnabled = false
    }
}

tasks.register<Test>("granite41AloraIntegrationTest") {
    description = "Run the pinned IBM Granite 4.1 3B aLoRA real-artifact conformance and boundary gates"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.Granite41AloraIntegrationTest",
        )
    }
    val configuredBase = configuredGranite41AloraBase.orNull
    onlyIf("-Dmodels.fixtures.granite41AloraBase points to the pinned Granite 4.1 3B GGUF") {
        configuredBase != null
    }
    configuredBase?.let {
        systemProperty("models.fixtures.granite41AloraBase", it)
    }
    configuredGranite41AloraAdapter.orNull?.let {
        systemProperty("models.fixtures.granite41AloraAdapter", it)
    }
    providers.systemProperty("models.fixtures.granite41AloraProbeDump").orNull?.let {
        systemProperty("models.fixtures.granite41AloraProbeDump", it)
    }
    providers.systemProperty("models.fixtures.granite41AloraProbeHiddenOutput").orNull?.let {
        systemProperty("models.fixtures.granite41AloraProbeHiddenOutput", it)
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "4g"
    extensions.configure<JacocoTaskExtension> {
        isEnabled = false
    }
}

tasks.register<Test>("granite32AloraIntegrationTest") {
    description = "Run the pinned IBM Granite 3.2 aLoRA real-artifact compatibility gate"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.GraniteAloraIntegrationTest",
        )
    }
    val configuredBase = configuredGranite32AloraBase.orNull
    onlyIf("-Dmodels.fixtures.granite32AloraBase points to the pinned Granite GGUF") {
        configuredBase != null
    }
    configuredBase?.let {
        systemProperty("models.fixtures.granite32AloraBase", it)
    }
    configuredGranite32AloraAdapter.orNull?.let {
        systemProperty("models.fixtures.granite32AloraAdapter", it)
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "4g"
    extensions.configure<JacocoTaskExtension> {
        isEnabled = false
    }
}

tasks.register<Test>("msMarcoMiniLmRerankerIntegrationTest") {
    description = "Run the pinned corrected MS MARCO MiniLM reranker equivalence tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.MsMarcoMiniLmRerankerIntegrationTest",
        )
    }
    dependsOn(tasks.named("downloadMsMarcoMiniLmL6V2RerankerModel"))
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "2g"
}

tasks.register<Test>("msMarcoMiniLmL12RerankerIntegrationTest") {
    description = "Run the pinned corrected MS MARCO MiniLM L12 reranker equivalence tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.MsMarcoMiniLmL12RerankerIntegrationTest",
        )
    }
    dependsOn(tasks.named("downloadMsMarcoMiniLmL12V2RerankerModel"))
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "2g"
}

tasks.register<JavaExec>("msMarcoMiniLmRerankerPerformanceExperiment") {
    description = "Measure the pinned MS MARCO MiniLM reranker's cold load and warm scoring"
    group = "verification"
    dependsOn(tasks.named("downloadMsMarcoMiniLmL6V2RerankerModel"))
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set(
        "com.integrallis.models.backend.purejava.MsMarcoMiniLmRerankerPerformanceExperiment",
    )
    jvmArgs("--add-modules", "jdk.incubator.vector")
    args(
        providers.gradleProperty("reranker.performance.warmups").getOrElse("3"),
        providers.gradleProperty("reranker.performance.pairIterations").getOrElse("30"),
        providers.gradleProperty("reranker.performance.batchIterations").getOrElse("10"),
    )
    maxHeapSize = "2g"
}

tasks.register<JavaExec>("msMarcoMiniLmL12RerankerPerformanceExperiment") {
    description = "Measure the pinned MS MARCO MiniLM L12 reranker's cold load and warm scoring"
    group = "verification"
    dependsOn(tasks.named("downloadMsMarcoMiniLmL12V2RerankerModel"))
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set(
        "com.integrallis.models.backend.purejava.MsMarcoMiniLmRerankerPerformanceExperiment",
    )
    jvmArgs("--add-modules", "jdk.incubator.vector")
    systemProperty(
        "models.reranker.performance.fixtureId",
        "ms_marco_minilm_l12_v2_q4_k_imatrix_g7c_f7",
    )
    args(
        providers.gradleProperty("reranker.performance.warmups").getOrElse("3"),
        providers.gradleProperty("reranker.performance.pairIterations").getOrElse("30"),
        providers.gradleProperty("reranker.performance.batchIterations").getOrElse("10"),
    )
    maxHeapSize = "2g"
}

tasks.register<JavaExec>("tinyBertStandardGgufPerformanceExperiment") {
    description = "Measure a local corrected standard-GGUF TinyBERT reranker"
    group = "verification"
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set(
        "com.integrallis.models.backend.purejava.MsMarcoMiniLmRerankerPerformanceExperiment",
    )
    jvmArgs("--add-modules", "jdk.incubator.vector")
    configuredTinyBertRerankerPath.orNull?.let {
        systemProperty("models.reranker.performance.path", it)
    }
    systemProperty(
        "models.reranker.performance.displayName",
        "MS MARCO TinyBERT L2 v2 corrected Q8_0",
    )
    args(
        providers.gradleProperty("reranker.performance.warmups").getOrElse("2"),
        providers.gradleProperty("reranker.performance.pairIterations").getOrElse("20"),
        providers.gradleProperty("reranker.performance.batchIterations").getOrElse("8"),
    )
    maxHeapSize = "1g"
}

tasks.register<JavaExec>("mxbaiDebertaRerankerPerformanceExperiment") {
    description = "Measure the pinned mxbai DeBERTa reranker's cold load and warm scoring"
    group = "verification"
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set(
        "com.integrallis.models.backend.purejava.MxbaiDebertaRerankerPerformanceExperiment",
    )
    jvmArgs("--add-modules", "jdk.incubator.vector")
    configuredMxbaiRerankerDirectory.orNull?.let {
        systemProperty("models.fixtures.mxbaiRerankerDirectory", it)
    }
    args(
        providers.gradleProperty("reranker.performance.warmups").getOrElse("2"),
        providers.gradleProperty("reranker.performance.pairIterations").getOrElse("10"),
        providers.gradleProperty("reranker.performance.batchIterations").getOrElse("3"),
    )
    maxHeapSize = "3g"
}

tasks.register<Test>("layaDecisionIntegrationTest") {
    description = "Gate the modern-bert decision forward pass against the laya reference logits"
    // Both artifacts, because this task owns three gates and one of them compares them: the BF16
    // arm is the control that shows the residual against the reference is quantization error and
    // not ours. Without the download it skipped everywhere, so the control never ran at all.
    dependsOn(tasks.named("downloadLayaQ80Model"), tasks.named("downloadLayaBf16Model"))
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("model-fixture")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.bert.ModernBertDecisionForwardPassIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.bert.LayaVariantSweepTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.bert.LayaTraceTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.bert.LayaJevBenchQualificationIT",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.bert.LayaTokenizerProbeTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.bert.ModernBertParallelLayoutAblationIntegrationTest",
        )
    }
    jvmArgs("--add-modules", "jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED")
    // The cohort and the evidence directory live at the repository root, not in this module, and a
    // Gradle test's working directory is the module. Passed explicitly so the test never has to
    // guess where it is.
    systemProperty("models.fixtures.jevbench",
        rootProject.file("benchmark-results/2026-09-24-decision-latency/clm-arm/cohort-jevbench-120.jsonl").absolutePath)
    systemProperty("laya.report.dir",
        rootProject.file("experiments/laya-modern-bert/evidence").absolutePath)
    maxHeapSize = "4g"
    outputs.upToDateWhen { false }
}

tasks.register<Test>("mxbaiDebertaRerankerIntegrationTest") {
    description = "Run the pinned mxbai DeBERTa reranker equivalence tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("model-fixture")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.MxbaiDebertaRerankerIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.deberta.DebertaV2ConfigIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.deberta.DebertaV2WeightsIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.deberta.MxbaiDebertaTokenizerIntegrationTest",
        )
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "3g"
}

tasks.register<Test>("qwen25HuggingFaceIntegrationTest") {
    description = "Run the pinned Qwen 2.5 0.5B Hugging Face Safetensors compatibility test"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.Qwen2HuggingFaceBackendIntegrationTest",
        )
    }
    maxHeapSize = "4g"
}

tasks.register<Test>("gptOssHuggingFaceIntegrationTest") {
    description = "Run the pinned GPT-OSS 20B MXFP4 Safetensors compatibility test"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.GptOssHuggingFaceBackendIntegrationTest",
        )
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "4g"
}

tasks.register<Test>("mobileMoeHuggingFaceIntegrationTest") {
    description = "Run the gated Meta MobileMoE-S QAT Safetensors compatibility tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform()
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.MobileMoeHuggingFaceBackendIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.mobilemoe.MobileMoeForwardPassIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.mobilemoe.MobileMoeQatLayoutIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.mobilemoe.MobileMoeTokenizerIntegrationTest",
        )
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "4g"
}

tasks.register<Test>("tinyBertStandardGgufIntegrationTest") {
    description = "Run the corrected standard-GGUF TinyBERT reranker compatibility test"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.TinyBertStandardGgufIntegrationTest",
        )
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "1g"
}

tasks.register<Test>("promptPrefixCacheIntegrationTest") {
    description =
        "Run the prompt-prefix cache (#474) on a real model fixture: identical answers, prefill reuse printed"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("model-fixture")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.PromptPrefixCacheFixtureIntegrationTest",
        )
    }
    systemProperty(
        "models.fixtures.directory",
        fixtureDirectory.orNull
            ?: Path.of(System.getProperty("user.home"), ".jvllm", "models").toString(),
    )
    testLogging {
        showStandardStreams = true
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "4g"
}

tasks.register<Test>("qwen306BQ40IntegrationTest") {
    description = "Run the pinned Qwen3 0.6B Q4_0 pure-Java integration tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.Qwen3ModelFixtureIntegrationTest.*Q40*",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.ContinuousBatchingIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.llama.Qwen3BatchedPrefillIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.tokenizer.GgufTokenizerIntegrationTest",
        )
    }
    dependsOn(tasks.named("downloadQwen306BQ40Model"))
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "4g"
}

tasks.register<Test>("qwen3EmbeddingIntegrationTest") {
    description = "Run the pinned Qwen3-Embedding 0.6B pure-Java embedding integration tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.Qwen3EmbeddingModelFixtureIntegrationTest",
        )
    }
    dependsOn(tasks.named("downloadQwen3Embedding06BQ80Model"))
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "4g"
}

tasks.register<Test>("miniLmEmbeddingIntegrationTest") {
    description = "Run the pinned All-MiniLM-L6-v2 Q4_K_M pure-Java embedding tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.BertMiniLmModelFixtureIntegrationTest",
        )
    }
    dependsOn(tasks.named("downloadAllMiniLmL6V2Q4KMModel"))
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "2g"
}

tasks.register<Test>("graniteEmbeddingIntegrationTest") {
    description = "Run the pinned Granite Embedding 107M Multilingual Q4_K_M pure-Java tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.GraniteEmbeddingModelFixtureIntegrationTest",
        )
    }
    dependsOn(tasks.named("downloadGraniteEmbedding107MMultilingualQ4KMModel"))
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "2g"
}

tasks.register<Test>("nomicEmbeddingIntegrationTest") {
    description = "Run the pinned Nomic Embed Text v1.5 F16 pure-Java embedding tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.NomicEmbeddingModelFixtureIntegrationTest",
        )
    }
    dependsOn(tasks.named("downloadNomicEmbedTextV15F16Model"))
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "2g"
}

tasks.register<Test>("bgeM3EmbeddingIntegrationTest") {
    description = "Run the pinned bge-m3 Q8_0 (XLM-RoBERTa, unigram) pure-Java embedding tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("model-fixture")
    }
    filter {
        includeTestsMatching("com.integrallis.models.backend.purejava.BgeM3*")
    }
    dependsOn(tasks.named("downloadBgeM3Q80Model"))
    jvmArgs("--add-modules", "jdk.incubator.vector")
    extensions.configure<JacocoTaskExtension> { isEnabled = false }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "3g"
}

// #355: Qwen3-Reranker-0.6B's yes/no rank head and query-prefix resume, against the committed
// llama-server oracle in benchmark-results/reranking/qwen3-reranker-0.6b-q8_0. Downloads 639 MB.
tasks.register<Test>("qwen3RerankerIntegrationTest") {
    description = "Verify the Qwen3-Reranker 0.6B Q8_0 rank head against llama.cpp"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("model-fixture")
    }
    filter {
        includeTestsMatching("com.integrallis.models.backend.purejava.Qwen3RerankerModelFixtureIntegrationTest")
    }
    dependsOn(tasks.named("downloadQwen3Reranker06BQ80Model"))
    // Real GGUFs the loader must refuse: a qwen3 generator (no pooling type), a qwen3 embedder
    // (pooling type 3) and a BERT cross-encoder.
    dependsOn(
        tasks.named("downloadQwen306BQ40Model"),
        tasks.named("downloadQwen3Embedding06BQ80Model"),
        tasks.named("downloadMsMarcoMiniLmL6V2RerankerModel"),
    )
    jvmArgs("--add-modules", "jdk.incubator.vector")
    extensions.configure<JacocoTaskExtension> { isEnabled = false }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "3g"
    val report = providers.systemProperty("models.qwen3Reranker.report")
    val margins = providers.systemProperty("models.qwen3Reranker.margins")
    doFirst {
        report.orNull?.let { systemProperty("models.qwen3Reranker.report", it) }
        margins.orNull?.let { systemProperty("models.qwen3Reranker.margins", it) }
    }
}

// GLiNER2 base v1 entity extraction (#542's parity row): the snapshot is four pinned fixture
// entries that install into one directory, the 0.83 GB weights among them, so only this task
// fetches it. The expected predictions are the parity row's committed reference output.
val gliner2BaseFixtureIds =
    listOf(
        "gliner2_base_v1_model",
        "gliner2_base_v1_config",
        "gliner2_base_v1_encoder_config",
        "gliner2_base_v1_tokenizer",
    )
val gliner2BaseDownloads =
    gliner2BaseFixtureIds.map { id ->
        tasks.register<JavaExec>(
            "download" + id.split('_').joinToString("") { part -> part.replaceFirstChar(Char::uppercase) },
        ) {
            description = "Download and verify the pinned $id test fixture"
            group = "model acquisition"
            dependsOn(tasks.named("testClasses"))
            classpath = sourceSets["test"].runtimeClasspath
            mainClass.set("com.integrallis.models.backend.purejava.fixture.ModelFixtureInstallerCli")
            args(id)
        }
    }

// #355: the N-label DeBERTa head on cross-encoder/nli-deberta-v3-xsmall (three labels), against the
// committed Transformers reference in benchmark-results/nli/nli-deberta-v3-xsmall. Three pinned
// fixture entries install into one directory (283 MB of weights), so only this task fetches them.
val nliDebertaFixtureIds =
    listOf("nli_deberta_v3_xsmall_model", "nli_deberta_v3_xsmall_config", "nli_deberta_v3_xsmall_tokenizer")
val nliDebertaDownloads =
    nliDebertaFixtureIds.map { id ->
        tasks.register<JavaExec>(
            "download" + id.split('_').joinToString("") { part -> part.replaceFirstChar(Char::uppercase) },
        ) {
            description = "Download and verify the pinned $id test fixture"
            group = "model acquisition"
            dependsOn(tasks.named("testClasses"))
            classpath = sourceSets["test"].runtimeClasspath
            mainClass.set("com.integrallis.models.backend.purejava.fixture.ModelFixtureInstallerCli")
            args(id)
        }
    }

tasks.register<Test>("nliDebertaIntegrationTest") {
    description = "Verify the N-label DeBERTa head on NLI DeBERTa v3 xsmall against Transformers"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("model-fixture") }
    filter { includeTestsMatching("*.NliDebertaV3XsmallModelFixtureIntegrationTest") }
    dependsOn(nliDebertaDownloads)
    jvmArgs("--add-modules", "jdk.incubator.vector")
    extensions.configure<JacocoTaskExtension> { isEnabled = false }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "3g"
    val report = providers.systemProperty("models.nliDeberta.report")
    doFirst { report.orNull?.let { systemProperty("models.nliDeberta.report", it) } }
}

tasks.register<Test>("glinerEntityExtractionIntegrationTest") {
    description = "Replay the GLiNER2 base v1 parity predictions through the public extraction API"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("model-fixture") }
    filter { includeTestsMatching("*.GlinerEntityExtractionIntegrationTest") }
    dependsOn(gliner2BaseDownloads)
    dependsOn(":backend-native:cargoBuildRelease")
    jvmArgs("--add-modules", "jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED")
    val parity = rootProject.layout.projectDirectory.dir("experiments/architecture-parity/results/gliner2")
    systemProperty("models.gliner2.parity.cases", parity.file("cases.jsonl").asFile.absolutePath)
    systemProperty("models.gliner2.parity.reference", parity.file("reference.jsonl").asFile.absolutePath)
    doFirst {
        systemProperty("models.native.kernels.library",
            project(":backend-native").tasks.named("cargoBuildRelease").get().outputs.files.singleFile.absolutePath)
    }
    extensions.configure<JacocoTaskExtension> { isEnabled = false }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "4g"
}

tasks.register<Test>("bgeSmallEmbeddingIntegrationTest") {
    description = "Run the pinned BGE Small EN v1.5 F16 pure-Java embedding tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.BgeSmallEmbeddingModelFixtureIntegrationTest",
        )
    }
    dependsOn(tasks.named("downloadBgeSmallEnV15F16Model"))
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "2g"
}

tasks.register<Test>("qwen25Math15BIntegrationTest") {
    description = "Run the pinned Qwen2.5-Math 1.5B model integration tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.Qwen25MathModelFixtureIntegrationTest",
        )
    }
    dependsOn(tasks.named("downloadQwen25Math15BQ4KMModel"))
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "4g"
}

tasks.register<Test>("euroLlm17BIntegrationTest") {
    description = "Run the pinned EuroLLM 1.7B pure-Java integration tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.EuroLlmModelFixtureIntegrationTest",
        )
    }
    dependsOn(tasks.named("downloadEuroLlm17BQ4KMModel"))
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "4g"
}

tasks.register<Test>("sopranoGgufIntegrationTest") {
    description = "Run the configured standalone Soprano Q8 GGUF pure-Java integration tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("integration")
    }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.soprano.SopranoBackendIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.soprano.SopranoVocoderWeightsIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.soprano.SopranoTokenizerIntegrationTest",
        )
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.soprano.SopranoReferenceEquivalenceIntegrationTest",
        )
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "2g"
}

// Measures whether each default-off optimization changes generated tokens. Deliberately does NOT
// depend on the model-fixture downloads: it takes one artifact already on disk via
// -Dmodels.parity.model and self-skips without it, so the measurement can be re-run in minutes
// instead of after a multi-gigabyte fetch.
tasks.register<Test>("defaultOffParityTest") {
    group = "verification"
    description = "Compare generated tokens with each default-off optimization enabled"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform {
        includeTags("slow")
    }
    filter {
        includeTestsMatching("*DefaultOffOptimizationParityTest*")
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "8g"
    testLogging {
        showStandardStreams = true
    }
    providers.systemProperty("models.parity.model").orNull?.let {
        systemProperty("models.parity.model", it)
    }
}

tasks.named<Test>("slowTest") {
    dependsOn(
        modelFixtures
            .filter(ModelFixture::slow)
            .map { tasks.named(it.taskName) },
    )
    maxParallelForks = 1
    maxHeapSize = "8g"
}

data class LargeModelTest(
    val taskName: String,
    val displayName: String,
    val fixtureTaskName: String,
    val testClassName: String,
)

listOf(
    LargeModelTest(
        "qwen25Coder7BSlowTest",
        "Qwen2.5-Coder 7B",
        "downloadQwen25Coder7BQ40Model",
        "com.integrallis.models.backend.purejava.Qwen25CoderLargeModelFixtureSlowTest",
    ),
    LargeModelTest(
        "deepSeekCoder67BSlowTest",
        "DeepSeek-Coder 6.7B",
        "downloadDeepSeekCoder67BQ4KMModel",
        "com.integrallis.models.backend.purejava.DeepSeekCoderLargeModelFixtureSlowTest",
    ),
    LargeModelTest(
        "qwen38BSlowTest",
        "Qwen3 8B",
        "downloadQwen38BQ4KMModel",
        "com.integrallis.models.backend.purejava.Qwen3LargeModelFixtureSlowTest",
    ),
    LargeModelTest(
        "deepSeekR1DistillQwen7BSlowTest",
        "DeepSeek-R1-Distill-Qwen-7B",
        "downloadDeepSeekR1DistillQwen7BQ4KMModel",
        "com.integrallis.models.backend.purejava.DeepSeekR1DistillQwenLargeModelFixtureSlowTest",
    ),
    LargeModelTest(
        "huatuoGptO17BSlowTest",
        "HuatuoGPT-o1-7B",
        "downloadHuatuoGptO17BQ4KMModel",
        "com.integrallis.models.backend.purejava.HuatuoGptO1LargeModelFixtureSlowTest",
    ),
    LargeModelTest(
        "sqlCoder7B2SlowTest",
        "SQLCoder-7B-2",
        "downloadSqlCoder7B2Q5KMModel",
        "com.integrallis.models.backend.purejava.SqlCoderLargeModelFixtureSlowTest",
    ),
    LargeModelTest(
        "smolLm33BSlowTest",
        "SmolLM3 3B",
        "downloadSmolLm33BQ4KMModel",
        "com.integrallis.models.backend.purejava.SmolLm3ModelFixtureSlowTest",
    ),
    LargeModelTest(
        "finR17BSlowTest",
        "Fin-R1 7B",
        "downloadFinR17BQ4KMModel",
        "com.integrallis.models.backend.purejava.FinR1LargeModelFixtureSlowTest",
    ),
    LargeModelTest(
        "gemma426BA4BSlowTest",
        "Gemma 4 26B-A4B IT",
        "downloadGemma426BA4BQ4KMModel",
        "com.integrallis.models.backend.purejava.gemma4.Gemma4LargeModelFixtureSlowTest",
    ),
).forEach { largeModelTest ->
    tasks.register<Test>(largeModelTest.taskName) {
        group = "verification"
        description =
            "Resolve, verify, and run the ${largeModelTest.displayName} pure-Java slow test"
        dependsOn(tasks.named(largeModelTest.fixtureTaskName))
        testClassesDirs = sourceSets["test"].output.classesDirs
        classpath = sourceSets["test"].runtimeClasspath
        useJUnitPlatform {
            includeTags("slow")
        }
        filter {
            includeTestsMatching(largeModelTest.testClassName)
        }
        outputs.upToDateWhen { false }
        maxParallelForks = 1
        maxHeapSize = if (largeModelTest.taskName == "gemma426BA4BSlowTest") "4g" else "8g"
        if (largeModelTest.taskName == "gemma426BA4BSlowTest") {
            systemProperty("models.gemma4.expertCacheSlots", "8")
            systemProperty("models.purejava.maxContextLength", "128")
        }
    }
}

// GroupedQueryAttentionKernel uses the Vector API directly (vectors-core exposes no fused
// grouped-query kernel), so main sources compile against the incubator module too.
tasks.withType<JavaCompile>().configureEach {
    options.compilerArgs.addAll(listOf("--add-modules", "jdk.incubator.vector"))
}
tasks.withType<Javadoc>().configureEach {
    (options as StandardJavadocDocletOptions).addStringOption("-add-modules", "jdk.incubator.vector")
}

// The llama.cpp pinned-greedy-token oracles, split by fixture size.
//
// Exists because a change to attention numerics cannot be judged by a sample of the oracles. The
// fused grouped-attention path differs from head-by-head by ~1.4e-6 relative on the attention
// output -- small, but greedy decoding is a discrete argmax, and swapping only the attention kernel
// under Granite changed 2 of 9 RAG answers from byte-identical prompts. A published qualification
// cannot be retracted, so the bar for changing a default is that EVERY pinned expectation still
// matches.
//
// Split into two tasks on purpose: one 7B class can run for 45+ minutes, so a single task reports
// nothing for most of an hour and tells you least when you most want to stop early. The small tier
// covers 6 architectures in a fraction of the time.
val greedyOracleSmall = listOf(
    "TinyLlamaModelFixtureIntegrationTest",
    "Qwen3ModelFixtureIntegrationTest",
    "Qwen25MathModelFixtureIntegrationTest",
    "EuroLlmModelFixtureIntegrationTest",
    "Gemma3ModelFixtureIntegrationTest",
    "MiniCpm5ModelFixtureIntegrationTest",
    "Qwen25CoderModelFixtureIntegrationTest",
    "DeepSeekCoderModelFixtureIntegrationTest",
)
val greedyOracleLarge = listOf(
    "SmolLm3ModelFixtureSlowTest",
    "FinR1LargeModelFixtureSlowTest",
    "SqlCoderLargeModelFixtureSlowTest",
    "Qwen3LargeModelFixtureSlowTest",
    "HuatuoGptO1LargeModelFixtureSlowTest",
    "DeepSeekR1DistillQwenLargeModelFixtureSlowTest",
    "DeepSeekCoderLargeModelFixtureSlowTest",
    "Qwen25CoderLargeModelFixtureSlowTest",
    "Gemma4LargeModelFixtureSlowTest",
)

fun Test.greedyOracleSweep(classes: List<String>) {
    group = "verification"
    // Must be forwarded explicitly: the default is OFF, so without this the sweep would exercise
    // head-by-head -- the very baseline the oracles were recorded on -- and pass while proving
    // nothing about the fused path.
    providers.systemProperty("models.purejava.fusedGroupedAttention").orNull?.let {
        systemProperty("models.purejava.fusedGroupedAttention", it)
    }
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("integration", "slow") }
    filter {
        isFailOnNoMatchingTests = false
        classes.forEach { includeTestsMatching("com.integrallis.models.backend.purejava.$it") }
    }
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "12g"
}

tasks.register<Test>("greedyOracleSweepSmall") {
    description = "Pinned llama.cpp greedy oracles, small fixtures (6 architectures)"
    greedyOracleSweep(greedyOracleSmall)
}

tasks.register<Test>("greedyOracleSweepLarge") {
    description = "Pinned llama.cpp greedy oracles, 6B-8B fixtures (slow)"
    greedyOracleSweep(greedyOracleLarge)
}


tasks.register<Test>("embeddingGemma2IntegrationTest") {
    description = "Run the pinned EmbeddingGemma 2 Q8_0 text embedding integration tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("integration") }
    filter { includeTestsMatching("com.integrallis.models.backend.purejava.EmbeddingGemma2ModelFixtureIntegrationTest") }
    dependsOn(tasks.named("downloadEmbeddingGemma2Q80Model"))
    outputs.upToDateWhen { false }
    maxParallelForks = 1
    maxHeapSize = "4g"
    // Real-model correctness runs do not feed the unit coverage gate.
    extensions.configure<JacocoTaskExtension> { isEnabled = false }

}


tasks.register<Test>("bonsai2IntegrationTest") {
    description = "Run the pinned Bonsai 2 27B PTQ1_0 real-model tests"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("integration") }
    filter { includeTestsMatching("com.integrallis.models.backend.purejava.Bonsai2ModelFixtureIntegrationTest") }
    dependsOn(tasks.named("downloadBonsai2Ptq10Model"))
    outputs.upToDateWhen { false }
    systemProperty("models.purejava.maxContextLength", "64")
    maxParallelForks = 1
    maxHeapSize = "4g"
    // Real-model correctness runs do not feed the unit coverage gate.
    extensions.configure<JacocoTaskExtension> { isEnabled = false }

}

tasks.register<Test>("flintIntegrationTest") {
    description = "Verify the pinned Flint 40B-A2.5B Q4_K_M checkpoint against llama.cpp"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("slow") }
    filter {
        includeTestsMatching("com.integrallis.models.backend.purejava.FlintModelFixtureIntegrationTest")
    }
    dependsOn(tasks.named("downloadFlintQ4KMModel"))
    outputs.upToDateWhen { false }
    systemProperty("models.purejava.maxContextLength", "128")
    maxParallelForks = 1
    maxHeapSize = "2g"
    extensions.configure<JacocoTaskExtension> { isEnabled = false }
}

tasks.register<JavaExec>("flintReferenceFixture") {
    description = "Write the small F32 Flint fixture for the independent numerical oracle"
    group = "verification"
    dependsOn(tasks.named("testClasses"))
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set("com.integrallis.models.backend.purejava.FlintGgufRouteTest")
    args(layout.buildDirectory.dir("flint-reference").get().asFile.absolutePath)
}

// ---------------------------------------------------------------------------------------------
// Reranker canary: the shipped pure-Java reranker path, PR build against the last release.
//
// Two gates that reached a release candidate in 0.5.21 without tripping anything: a batched path
// 1.31x slower than the loop it replaced, described in the changelog as a speedup (#457), and a
// default-on arithmetic change that moved a qualified model's scores past its ONNX tolerance
// (#452). Both are visible in one experiment run against the released artifact. This runs it on
// every pull request: the PR classpath and the released backend-java resolved from Central, same
// experiment class, on the same runner in the same minutes. It is a tripwire, not a measurement:
// a failure is a reason to measure on the registered host class, never a number to publish.
//
// Speed (#477): four rounds in ABBA order (released, candidate, candidate, released), each round
// `canary.forks` fresh JVMs whose medians are the round's value, judged by the one rule in
// models-bench's AbbaRule: noise is the larger relative spread of the two pairs, a regression
// passes up to max(2%, 2 x noise), and noise above 5% is INCONCLUSIVE. It replaced a fixed
// "candidate/released <= 1.15" ratio with escalating rounds; the ratio is still reported.
//
// An INCONCLUSIVE metric fails the task by default (`canary.inconclusive=fail`), which is the
// right behaviour on a quiet registered host. On a shared GitHub-hosted runner the pair noise was
// measured at 5.7-12.7% on PR #501, so the workflow passes `-Pcanary.inconclusive=report`: an
// inconclusive metric is then reported as such (summary and a warning annotation) and does not
// fail the job, while a demonstrated regression (FAIL: noise <= 5% and regression above the
// bound) and any output mismatch still fail it. The speed verdict is meaningful only where the
// noise is under 5%; on a hosted runner it is a tripwire for large regressions at best.
//
// Outputs (#477): token-exact against the released artifact. Every round must reproduce the
// reranker's exact scores and ranking and the greedy tokens of a small generative model
// (GreedyOutputCanaryExperiment) - within a build across all its rounds and forks, and between
// the builds. A change meant to alter output declares it with -Pcanary.expectOutputChange=true
// (or CANARY_EXPECT_OUTPUT_CHANGE=true; the workflow sets it from the PR label
// `expect-output-change`): each build must then still repeat itself, the difference is reported,
// and the CHANGELOG must say whether the change is opt-in or the model was re-qualified.
// ---------------------------------------------------------------------------------------------
val canaryBaselineVersion: Provider<String> =
    providers.gradleProperty("canary.baselineVersion").orElse(
        providers.provider {
            // The previous release is the second versioned heading of the changelog. Fail closed:
            // a canary that skips when it cannot find its baseline is the hole it exists to close.
            val headings =
                rootProject.file("CHANGELOG.md").readLines()
                    .filter { it.startsWith("## [") && !it.startsWith("## [Unreleased]") }
            require(headings.size >= 2) { "CHANGELOG.md needs two released sections to pick a canary baseline" }
            headings[1].substringAfter("## [").substringBefore("]")
        },
    )

// The last released backend-java and its runtime dependencies, from Maven Central. Detached, so
// its root is not :backend-java: in a configuration of this project, Gradle resolves a dependency
// on com.integrallis:backend-java:<release> to the project itself, and the released POM's
// models-api to the :models-api project. From 2026-11-14 until #507 the "released" arm therefore
// ran this build's jars, and every speed ratio and token-exact check compared the build with
// itself. The substitution rule keeps every in-build project out of the graph. It is not locked:
// the lock forced this build's vectorsVersion onto the release (0.5.22 ships Vectors 0.1.36), and
// a release and its POM are immutable on Central, so the version alone pins it.
val rerankerCanaryBaseline: Configuration =
    configurations.detachedConfiguration(
        dependencies.create("com.integrallis:backend-java:${canaryBaselineVersion.get()}"),
    ).apply {
        isTransitive = true
        resolutionStrategy.deactivateDependencyLocking()
        resolutionStrategy.dependencySubstitution {
            rootProject.allprojects.forEach { p ->
                substitute(project(p.path))
                    .using(module("com.integrallis:${p.name}:${canaryBaselineVersion.get()}"))
                    .because("the canary baseline is the released artifact, not this build")
            }
        }
    }

// The ABBA rule has one implementation, models-bench's AbbaRule; the canary runs it from the
// models-bench jar alone (the class uses only the JDK).
val rerankerCanaryRule: Configuration by configurations.creating {
    isCanBeConsumed = false
    isCanBeResolved = true
    isTransitive = false
    description = "models-bench's ABBA rule, which judges the canary's speed rounds"
}

dependencies {
    rerankerCanaryRule(project(":models-bench"))
}

abstract class RerankerCanaryTask : DefaultTask() {
    @get:Inject abstract val execOperations: ExecOperations
    @get:Classpath abstract val candidateClasspath: ConfigurableFileCollection
    @get:Classpath abstract val baselineClasspath: ConfigurableFileCollection
    @get:Classpath abstract val ruleClasspath: ConfigurableFileCollection
    @get:Input abstract val baselineVersion: Property<String>
    @get:Input abstract val forks: Property<Int>
    @get:Input abstract val inconclusive: Property<String>
    @get:Input abstract val expectOutputChange: Property<Boolean>
    @get:Input abstract val injectSlowdown: Property<Double>
    @get:Input abstract val selfTest: Property<Boolean>
    @get:Input abstract val warmups: Property<Int>
    @get:Input abstract val pairIterations: Property<Int>
    @get:Input abstract val batchIterations: Property<Int>
    @get:Input abstract val generationTokens: Property<Int>
    @get:Input @get:Optional abstract val fixtureDirectory: Property<String>
    @get:OutputFile abstract val summary: RegularFileProperty

    private val gated = listOf("coldLoadMillis", "pairP50Millis", "batchP50Millis")
    private val rerankerClass = "com.integrallis.models.backend.purejava.MsMarcoMiniLmRerankerPerformanceExperiment"
    private val generationClass = "com.integrallis.models.backend.purejava.GreedyOutputCanaryExperiment"
    private val ruleClass = "com.integrallis.models.bench.AbbaRule"

    private fun exec(label: String, classpath: FileCollection, main: String, arguments: List<String>, slowdown: Double = 0.0): String {
        val out = ByteArrayOutputStream()
        val result =
            execOperations.javaexec {
                this.classpath = classpath
                this.mainClass.set(main)
                jvmArgs("--add-modules", "jdk.incubator.vector", "-Xmx2g")
                fixtureDirectory.orNull?.let { systemProperty("models.fixtures.directory", it) }
                if (slowdown > 0) systemProperty("models.canary.injectSlowdown", slowdown.toString())
                args(arguments)
                standardOutput = out
                isIgnoreExitValue = true
            }
        val text = out.toString(Charsets.UTF_8)
        if (result.exitValue != 0) {
            throw GradleException("reranker canary: $label exited ${result.exitValue}\n${text.takeLast(2000)}")
        }
        return text
    }

    private fun field(text: String, key: String, pattern: String, label: String): String =
        Regex("\"$key\":\\s*($pattern)").find(text)?.groupValues?.get(1)
            ?: throw GradleException("reranker canary: $label printed no \"$key\"\n${text.takeLast(1500)}")

    private fun median(values: List<Double>): Double {
        val sorted = values.sorted(); val n = sorted.size
        return if (n % 2 == 1) sorted[n / 2] else (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }

    @TaskAction
    fun canary() {
        val released = "released ${baselineVersion.get()}"
        // ABBA: released, candidate, candidate, released.
        val order = listOf(false, true, true, false)
        val samples = List(4) { mutableMapOf<String, MutableList<Double>>() }
        val rerankerOutputs = List(4) { mutableSetOf<String>() }
        val generationOutputs = List(4) { mutableSetOf<String>() }
        val number = "-?[0-9.]+(?:[eE][-+]?[0-9]+)?"
        // A self-test runs this build in both arms: any verdict other than ok is the instrument's
        // own bias, which the noise estimate does not see (#507).
        val baselineArm = if (selfTest.get()) candidateClasspath else baselineClasspath
        fun armOf(candidate: Boolean) = if (candidate) "candidate" else released
        fun classpathOf(candidate: Boolean) = if (candidate) candidateClasspath else baselineArm
        // The ABBA order is applied within every pass of JVMs, not once over whole rounds: five
        // JVMs of one arm back to back gave a drift on the runner to that arm alone, and two arms
        // running the same jars read up to 9% apart at under 2% noise (#507).
        for (fork in 1..forks.get()) {
            for ((slot, candidate) in order.withIndex()) {
                val label = "${armOf(candidate)} round ${slot + 1} fork $fork"
                val slowdown = if (candidate) injectSlowdown.get() else 0.0
                val text = exec(label, classpathOf(candidate), rerankerClass,
                    listOf(warmups.get().toString(), pairIterations.get().toString(), batchIterations.get().toString()), slowdown)
                for (key in gated) samples[slot].getOrPut(key) { mutableListOf() } += field(text, key, number, label).toDouble()
                rerankerOutputs[slot] += "scores=" + field(text, "scores", "\\[[^\\]]*\\]", label) +
                    " top2=" + field(text, "topTwoOriginalIndexes", "\\[[^\\]]*\\]", label) +
                    " pairChecksum=" + field(text, "scoreChecksum", number, label)
            }
        }
        for ((slot, candidate) in order.withIndex()) {
            val arm = armOf(candidate)
            val classpath = classpathOf(candidate)
            val label = "$arm round ${slot + 1} greedy generation"
            val text = exec(label, classpath, generationClass, listOf(generationTokens.get().toString()))
            generationOutputs[slot] += field(text, "outputSha256", "\"[0-9a-f]{64}\"", label) + " " + field(text, "outputs", "\\[\\[.*?\\]\\]", label)
        }

        val failures = mutableListOf<String>()
        val inconclusiveMetrics = mutableListOf<String>()
        val reportInconclusive = when (inconclusive.get()) {
            "fail" -> false
            "report" -> true
            else -> throw GradleException("canary.inconclusive must be fail or report: ${inconclusive.get()}")
        }
        val lines = mutableListOf<String>()
        lines += "## Reranker canary: candidate vs $released"
        lines += ""
        if (selfTest.get()) lines += "**Self-test: both arms ran this build's jars.** Any verdict other than ok is the instrument's own bias."
        lines += "Four rounds in ABBA order (released, candidate, candidate, released), ${forks.get()} JVM(s) a round, the order applied within each pass of JVMs, each round's value the median over its JVMs; " +
            "`warmups=${warmups.get()} pairIterations=${pairIterations.get()} batchIterations=${batchIterations.get()} generationTokens=${generationTokens.get()}`" +
            (if (injectSlowdown.get() > 0) "; **a ${"%.1f".format(injectSlowdown.get() * 100)}% slowdown was injected into the candidate's timed calls** (acceptance check)" else "") +
            ". Rule: a regression passes up to max(2%, 2 x noise); noise above 5% is INCONCLUSIVE, which " +
            (if (reportInconclusive) "is reported without failing here (`canary.inconclusive=report`)" else "fails") +
            "; a demonstrated regression and any output mismatch fail. A tripwire on this runner, not a measurement."
        lines += ""
        lines += "| metric | R1 released | R2 candidate | R3 candidate | R4 released | candidate/released | noise | bound | verdict |"
        lines += "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        for (key in gated) {
            val rounds = (0..3).map { slot -> samples[slot].getValue(key) }
            val verdict = exec("ABBA rule for $key", ruleClasspath, ruleClass, rounds.map { it.joinToString(",") })
            val json = Regex("\\{\"verdict\".*\\}").find(verdict)?.value
                ?: throw GradleException("reranker canary: the ABBA rule printed no verdict for $key\n$verdict")
            fun value(name: String) = Regex("\"$name\":(-?[0-9.]+(?:[eE][-+]?[0-9]+)?)").find(json)!!.groupValues[1].toDouble()
            val outcome = Regex("\"verdict\":\"([A-Z]+)\"").find(json)!!.groupValues[1]
            val ratio = value("candidate") / value("baseline")
            val medians = rounds.map { "%.2f".format(median(it)) }
            val shown = if (outcome == "PASS") "ok" else "**$outcome**"
            lines += "| $key | ${medians.joinToString(" | ")} | ${"%.3f".format(ratio)} | ${"%.2f".format(value("noise") * 100)}% | ${"%.2f".format(value("bound") * 100)}% | $shown |"
            if (outcome == "INCONCLUSIVE" && reportInconclusive) {
                inconclusiveMetrics += "$key: noise ${"%.2f".format(value("noise") * 100)}% (limit 5%), regression ${"%+.2f".format(value("regression") * 100)}% against a bound of ${"%.2f".format(value("bound") * 100)}%"
            } else if (outcome != "PASS") {
                failures += "$key: $outcome - regression ${"%+.2f".format(value("regression") * 100)}% against a bound of ${"%.2f".format(value("bound") * 100)}%, noise ${"%.2f".format(value("noise") * 100)}%" +
                    if (outcome == "INCONCLUSIVE") " (above the 5% limit: this run measured nothing)" else ""
            }
        }

        fun outputs(name: String, perSlot: List<Set<String>>) {
            lines += ""
            lines += "$name: " + (0..3).joinToString(" · ") { slot -> "R${slot + 1} ${perSlot[slot].size} distinct" }
            perSlot.forEachIndexed { slot, values ->
                if (values.size != 1) failures += "$name are not deterministic within round ${slot + 1} (${values.size} distinct across its JVMs)"
            }
            if (perSlot.any { it.size != 1 }) return
            val (r1, r2, r3, r4) = perSlot.map { it.single() }
            if (r1 != r4) failures += "$name: the released build did not repeat itself (R1 != R4)"
            if (r2 != r3) failures += "$name: the candidate build did not repeat itself (R2 != R3)"
            if (r1 == r4 && r2 == r3 && r1 != r2) {
                if (expectOutputChange.get()) {
                    lines += ""
                    lines += "**$name differ from the released artifact** and the change declares it (`canary.expectOutputChange`). A qualified model's record is a claim about exact outputs: the change must be opt-in or re-qualified, and the CHANGELOG must say which."
                    lines += ""
                    lines += "released: `${r1.take(400)}`"
                    lines += ""
                    lines += "candidate: `${r2.take(400)}`"
                } else {
                    failures += "$name differ from $released. If the change is meant to alter output, declare it (PR label `expect-output-change`, or -Pcanary.expectOutputChange=true) and state in the CHANGELOG whether it is opt-in or the model was re-qualified.\n    released:  ${r1.take(300)}\n    candidate: ${r2.take(300)}"
                }
            }
        }
        outputs("Reranker scores", rerankerOutputs)
        outputs("Greedy tokens", generationOutputs)

        if (inconclusiveMetrics.isNotEmpty()) {
            lines += ""
            lines += "### Inconclusive (reported, not failed: `canary.inconclusive=report`)"
            lines += ""
            lines += "This runner's pair noise is above 5%, so these metrics measured nothing here: no speed verdict either way. Measure on the registered host class before claiming a speed change."
            inconclusiveMetrics.forEach { lines += "- $it" }
        }
        if (failures.isNotEmpty()) { lines += ""; lines += "### Failed"; failures.forEach { lines += "- $it" } }
        val text = lines.joinToString("\n") + "\n"
        summary.get().asFile.apply { parentFile.mkdirs(); writeText(text) }
        System.getenv("GITHUB_STEP_SUMMARY")?.let { File(it).appendText(text) }
        logger.lifecycle(text)
        if (System.getenv("GITHUB_ACTIONS") == "true") {
            inconclusiveMetrics.forEach { println("::warning title=Reranker canary speed INCONCLUSIVE::$it") }
        }
        if (failures.isNotEmpty()) {
            throw GradleException("reranker canary failed against $released:\n  " + failures.joinToString("\n  ") + "\nThis is a tripwire on a shared runner. Measure on the registered host class before concluding anything, and do not merge on a red canary without that measurement.")
        }
    }
}

tasks.register<RerankerCanaryTask>("rerankerCanary") {
    group = "verification"
    description = "Run the pinned reranker and greedy-generation experiments on this build and on the last release in ABBA rounds; judge speed by the ABBA rule and outputs token-exact"
    dependsOn(
        tasks.named("downloadMsMarcoMiniLmL6V2RerankerModel"),
        tasks.named("downloadQwen306BQ40Model"),
        tasks.named("testClasses"),
    )
    // Both arms have one shape: runtime jars, then the experiment classes and the fixture registry
    // from this build's test output. The candidate once ran from the test runtime classpath (main
    // classes as loose directories plus every test-time jar). At v0.5.23, whose backend-java and
    // models-api sources equal 0.5.22's and whose Vectors is locked to the same version in both
    // arms, that read coldLoadMillis 3.1% slower than the release at 1.0% noise (#507): the
    // classpath shape, not the code, was being measured.
    candidateClasspath.from(tasks.named("jar"), configurations["runtimeClasspath"], sourceSets["test"].output)
    // Released jars first so they, not this build's main classes, answer for the runtime.
    baselineClasspath.from(rerankerCanaryBaseline, sourceSets["test"].output)
    ruleClasspath.from(rerankerCanaryRule)
    baselineVersion.set(canaryBaselineVersion)
    forks.set(providers.gradleProperty("canary.forks").map { it.toInt() }.orElse(5))
    inconclusive.set(providers.gradleProperty("canary.inconclusive").orElse("fail"))
    expectOutputChange.set(
        providers.gradleProperty("canary.expectOutputChange")
            .orElse(providers.environmentVariable("CANARY_EXPECT_OUTPUT_CHANGE"))
            .map { it.toBoolean() }
            .orElse(false),
    )
    injectSlowdown.set(providers.gradleProperty("canary.injectSlowdown").map { it.toDouble() }.orElse(0.0))
    selfTest.set(providers.gradleProperty("canary.selfTest").map { it.toBoolean() }.orElse(false))
    warmups.set(providers.gradleProperty("canary.warmups").map { it.toInt() }.orElse(3))
    pairIterations.set(providers.gradleProperty("canary.pairIterations").map { it.toInt() }.orElse(30))
    batchIterations.set(providers.gradleProperty("canary.batchIterations").map { it.toInt() }.orElse(10))
    generationTokens.set(providers.gradleProperty("canary.generationTokens").map { it.toInt() }.orElse(24))
    // The script-level provider, named explicitly: inside this block the bare name is the task's own property.
    fixtureDirectory.set(providers.systemProperty("models.fixtures.directory"))
    summary.set(layout.buildDirectory.file("reports/reranker-canary/summary.md"))
    outputs.upToDateWhen { false }
}

// #425: a LLaVA 1.5 7B text-and-image prefix moved between two independently loaded backends,
// against the donor and against recomputation. Needs the pinned catalog files (second-state
// Llava-v1.5-7B-GGUF @ ffb5e9a1): -Dmodels.fixtures.llavaText=<Q4_K_M gguf>
// -Dmodels.fixtures.llavaProjector=<mmproj f16 gguf>.
tasks.register<Test>("llavaPortablePrefixIntegrationTest") {
    description = "Moves a LLaVA 1.5 7B text-and-image prefix between independent backends (#425)"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("model-fixture") }
    filter {
        includeTestsMatching(
            "com.integrallis.models.backend.purejava.LlavaRealModelPortablePrefixIntegrationTest"
        )
    }
    listOf("models.fixtures.llavaText", "models.fixtures.llavaProjector").forEach { key ->
        providers.systemProperty(key).orNull?.let { systemProperty(key, it) }
    }
    maxHeapSize = "8g"
    testLogging { showStandardStreams = true }
}
