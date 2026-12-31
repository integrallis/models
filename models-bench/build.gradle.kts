// models-bench — JMH benchmarks (not published as a library)

plugins {
    java
    application
    id("com.github.spotbugs")
    id("me.champeau.jmh") version "0.7.2"
}

java {
    toolchain {
        languageVersion = JavaLanguageVersion.of(25)
    }
}

val benchmarkJvmArgs =
    listOf(
        "--add-modules",
        "jdk.incubator.vector",
        "--enable-native-access=ALL-UNNAMED",
        "-XX:NativeMemoryTracking=summary",
    )

tasks.withType<JavaCompile> {
    options.encoding = "UTF-8"
    options.compilerArgs.addAll(listOf(
        "-parameters",
        "-Xlint:all",
        "-Xlint:-processing",
        "-Xlint:-incubating",
        "-Xlint:-classfile",
        "-Werror"
    ))
}

// The architecture-parity replay resolves its weights through backend-java's pinned fixture
// registry, which lives in that project's test sources.
evaluationDependsOn(":backend-java")
val backendJavaTestOutput =
    project(":backend-java").extensions.getByType<SourceSetContainer>()["test"].output
val architectureParityResults = rootProject.file("experiments/architecture-parity/results")

tasks.withType<Test> {
    useJUnitPlatform()
    jvmArgs(benchmarkJvmArgs)
    systemProperty("models.parity.results", architectureParityResults.absolutePath)
    inputs.dir(architectureParityResults).withPropertyName("architectureParityResults")
    System.getProperty("models.fixtures.directory")?.let {
        systemProperty("models.fixtures.directory", it)
    }
}

// Real-weight tests stay out of the ordinary unit run; they have their own tasks below.
tasks.named<Test>("test") {
    useJUnitPlatform { excludeTags("slow", "benchmark", "integration", "model-fixture") }
}

// Muse Glimmer's chat template against the publisher's rendering on the published vocabulary
// (#573). Reads only the header of the 15.7 GB artifact, which must be installed:
// -Dmodels.fixtures.museGlimmer=/path/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
tasks.register<Test>("museGlimmerTemplateTokenizationTest") {
    description = "Muse Glimmer chat template tokenization on the published vocabulary"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("model-fixture") }
    filter { includeTestsMatching("*.MuseGlimmerTemplateTokenizationTest") }
    System.getProperty("models.fixtures.museGlimmer")?.let {
        systemProperty("models.fixtures.museGlimmer", it)
    }
    outputs.upToDateWhen { false }
    testLogging {
        showStandardStreams = true
        events("passed", "skipped", "failed")
    }
}

// Replays every passing results/<architecture>/ directory of experiments/architecture-parity on
// its pinned published weights. Fixtures a hosted runner can hold are tagged integration; larger
// ones model-fixture (ArchitectureParityResults.HOSTED_RUNNER_FIXTURE_BYTES decides which).
listOf(
    "architectureParityTest" to "integration",
    "architectureParityModelFixtureTest" to "model-fixture",
).forEach { (taskName, tag) ->
    tasks.register<Test>(taskName) {
        description = "Replay committed llama.cpp parity runs on published weights ($tag fixtures)"
        group = "verification"
        testClassesDirs = sourceSets["test"].output.classesDirs
        classpath = sourceSets["test"].runtimeClasspath
        useJUnitPlatform { includeTags(tag) }
        filter { includeTestsMatching("*.ArchitectureParityReplay*Test") }
        outputs.upToDateWhen { false }
        maxParallelForks = 1
        maxHeapSize = if (tag == "integration") "4g" else "8g"
        testLogging {
            showStandardStreams = true
            events("passed", "skipped", "failed")
            exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
        }
    }
}

tasks.named("spotbugsTest") {
    enabled = false
}

application {
    mainClass = "com.integrallis.models.bench.InferenceBenchmarkCli"
    applicationDefaultJvmArgs = benchmarkJvmArgs
}

val aggregateNativeRelease =
    providers.gradleProperty("modelsNativeArtifactDirectory").isPresent
val nativeBenchmarkRuntime =
    providers.gradleProperty("modelsBenchNative").map(String::toBoolean).getOrElse(false)

tasks.withType<JavaExec>().configureEach {
    jvmArgs(benchmarkJvmArgs)
    System.getProperty("models.native.kernels.library")?.let {
        systemProperty("models.native.kernels.library", it)
    }
}

dependencies {
    // The Rust PTX GPU arm. Present on every platform: the module's own fallback reports an
    // absent or ineligible device rather than failing, so a CPU-only host still builds and runs
    // the gate command (it reports accelerated=false, which is the G3 evidence).
    implementation(project(":backend-cuda"))
    implementation(project(":models-runtime"))
    implementation(project(":backend-java"))
    implementation(project(":models-router"))
    // The typed-decision answer spaces and letter-logit scorer, so a decision benchmark puts the
    // same Choice and the same rendered rubric to a model as the shipped decision path does.
    implementation(project(":models-decisions"))
    if (nativeBenchmarkRuntime && !aggregateNativeRelease) {
        // The platform artifact contains only the compiled library and metadata. The Java FFM
        // bridge lives in backend-native's ordinary JAR and must be present as well.
        runtimeOnly(project(":backend-native"))
        runtimeOnly(
            project(
                path = ":backend-native",
                configuration = "hostNativeRuntimeElements",
            )
        )
    }
    // JMH sources compile against the native FFM bridge classes even when the benchmark
    // runtime is not requested; the bridge JAR needs no Cargo build to compile.
    jmhImplementation(project(":backend-native"))
    implementation("com.integrallis:vectors-core:${providers.gradleProperty("vectorsVersion").get()}")
    implementation("com.fasterxml.jackson.core:jackson-databind:${rootProject.extra["jacksonVersion"]}")
    implementation("com.fasterxml.jackson.datatype:jackson-datatype-jdk8:${rootProject.extra["jacksonVersion"]}")
    // The deterministic nano GGUF, so the session-replay and decode-churn instruments are tested
    // on a real pure-Java backend rather than on a stand-in.
    testImplementation(project(":models-test"))
    testImplementation(backendJavaTestOutput)
    testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
    testImplementation("org.assertj:assertj-core:3.27.2")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher:1.11.4")
}

if (nativeBenchmarkRuntime) {
    dependencies {
        testImplementation(project(":backend-native"))
    }
} else {
    sourceSets.named("test") {
        java.exclude("**/NativeBenchmarkRuntimeTest.java")
    }
}

jmh {
    jvmArgs.addAll(listOf(
        "--add-modules", "jdk.incubator.vector",
        "-Xms2g", "-Xmx8g",
        "-XX:+UseG1GC"
    ))

    (project.findProperty("bench.model") as String?)?.let {
        jvmArgs.add("-Dmodels.bench.model=$it")
    }
    // Extra JVM arguments for the benchmark forks, whitespace-separated, e.g. the -D fixture paths
    // the pool-sizing benchmarks (#481) read. Configuration in data, not a recompile.
    (project.findProperty("jmh.jvmArgsAppend") as String?)?.let {
        jvmArgsAppend.addAll(it.trim().split(Regex("\\s+")))
    }
    (project.findProperty("jmh.includes") as String?)?.let {
        includes.set(listOf(it))
    }
    (project.findProperty("jmh.fork") as String?)?.let {
        fork.set(it.toInt())
    }
    (project.findProperty("jmh.warmup") as String?)?.let {
        warmupIterations.set(it.toInt())
    }
    (project.findProperty("jmh.iterations") as String?)?.let {
        iterations.set(it.toInt())
    }
    (project.findProperty("jmh.timeOnIteration") as String?)?.let {
        timeOnIteration.set(it)
    }
    resultFormat.set(project.findProperty("jmh.resultFormat") as String? ?: "JSON")
    val resultExtension = (resultFormat.get() as String).lowercase()
    resultsFile.set(project.file("build/results/jmh/results.$resultExtension"))
}
