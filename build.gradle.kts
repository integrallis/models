import groovy.json.JsonSlurper
import java.security.MessageDigest
import java.util.jar.JarFile
import java.util.Properties

plugins {
    java
    `java-library`
    `maven-publish`
    id("com.github.spotbugs") version "6.4.4" apply false
    id("com.diffplug.spotless") version "6.25.0" apply false
    id("org.cyclonedx.bom") version "3.2.4" apply false
    id("org.owasp.dependencycheck") version "12.2.1" apply false
    id("com.integrallis.mfcqi") version "0.7.0"
    jacoco
}

val releaseDependencyPolicy = JsonSlurper().parse(file("gradle/dependency-policy.json")) as Map<*, *>
extra["jacksonVersion"] = releaseDependencyPolicy["jacksonBom"] as String
extra["slf4jVersion"] = releaseDependencyPolicy["slf4j"] as String

val notebookRepositoryUrl =
    providers.gradleProperty("notebookRepository")
        .orElse(providers.environmentVariable("MODELS_NOTEBOOK_REPOSITORY"))
        .map(String::trim)
        .filter(String::isNotEmpty)

allprojects {
    group = "com.integrallis"

    repositories {
        if (notebookRepositoryUrl.isPresent) {
            maven {
                name = "notebookCandidate"
                url = uri(notebookRepositoryUrl.get())
                content {
                    includeGroup("com.integrallis")
                }
            }
        }
        // See settings.gradle.kts (#517): the mirror answers most requests; artifacts it has not
        // mirrored yet (a release from the last hours) 404 there and resolve from Central.
        // Node.js distributions come only from the node plugin's own repository (nodejs.org). On
        // 2026-12-01 Deploy Docs asked Central for org.nodejs:node first; the mirror 404 fell
        // through to Central, whose 429 is fatal, so the docs build failed before reaching it.
        maven {
            name = "mavenCentralMirror"
            url = uri("https://maven-central.storage-download.googleapis.com/maven2/")
            content { excludeGroup("org.nodejs") }
        }
        mavenCentral { content { excludeGroup("org.nodejs") } }
    }
}

// Library subprojects (excludes executable benchmark applications)
val benchmarkProjectNames = setOf("models-bench", "models-accelerator-bench", "models-rag-bench")
val libraryProjects =
    subprojects.filterNot { it.name in benchmarkProjectNames || it.name == "docs" }
val benchmarkProjects = subprojects.filter { it.name in benchmarkProjectNames }
val libraryModuleNames = libraryProjects.map { it.name }.toSet()
val publishedModuleNames =
    setOf(
        "models-api",
        "models-runtime",
        "models",
        "models-rag",
        "models-semantic-order",
        "backend-java",
        "backend-native",
        "backend-cuda",
        "backend-apple",
        "models-backend-onnx",
        "models-langchain4j",
        "models-spring-ai",
        "models-spring-boot-starter",
        "models-embedding",
        "models-audio",
        "models-router",
        "models-decisions",
        "models-tinystruct"
    )
val publishedProjects = libraryProjects.filter { it.name in publishedModuleNames }
val scaffoldProjects = libraryProjects.filterNot { it.name in publishedModuleNames }
extra["publishedJavadocModuleNames"] = publishedModuleNames - setOf("models")

val notebookMode =
    providers.gradleProperty("notebookMode")
        .orElse(providers.environmentVariable("MODELS_NOTEBOOK_MODE"))
        .orElse("source")
val notebookVersion =
    providers.gradleProperty("notebookVersion")
        .orElse(providers.environmentVariable("MODELS_VERSION"))
        .orElse(provider { project.version.toString() })
val notebookLangchain4jVersion =
    providers.gradleProperty("langchain4jVersion").getOrElse("1.17.2")
val notebookSpringAiVersion =
    providers.gradleProperty("springAiVersion").getOrElse("2.0.0")

fun Configuration.asNotebookRuntimeClasspath() {
    isCanBeConsumed = false
    isCanBeResolved = true
    attributes {
        attribute(Category.CATEGORY_ATTRIBUTE, objects.named(Category.LIBRARY))
        attribute(Usage.USAGE_ATTRIBUTE, objects.named(Usage.JAVA_RUNTIME))
    }
}

val notebookSourceClasspath by configurations.creating {
    description = "Runtime classpath for notebooks using the current project sources"
    asNotebookRuntimeClasspath()
}
val notebookReleaseClasspath by configurations.creating {
    description = "Runtime classpath for notebooks using released com.integrallis artifacts"
    asNotebookRuntimeClasspath()
}

dependencies {
    listOf(
        ":models",
        ":backend-java",
        ":models-langchain4j",
        ":models-spring-ai",
        ":models-rag",
        ":models-test"
    ).forEach { notebookSourceClasspath(project(it)) }

    notebookReleaseClasspath(project(":models-test"))
    listOf(
        "models",
        "backend-java",
        "models-langchain4j",
        "models-spring-ai",
        "models-rag"
    ).forEach { artifact ->
        notebookReleaseClasspath("com.integrallis:$artifact:${notebookVersion.get()}")
    }

    listOf(
        "dev.langchain4j:langchain4j-core:$notebookLangchain4jVersion",
        "org.springframework.ai:spring-ai-model:$notebookSpringAiVersion",
        "org.slf4j:slf4j-nop:${rootProject.extra["slf4jVersion"]}"
    ).forEach { dependency ->
        notebookSourceClasspath(dependency)
        notebookReleaseClasspath(dependency)
    }
}

// MFCQI scores the production sources that make up the published Models release. CI stages those
// sources outside the repository because MFCQI intentionally excludes build output directories.
mfcqi {
    source.set(
        layout.projectDirectory.dir(providers.gradleProperty("mfcqi.sourceDir").getOrElse("."))
    )
    bytecodeSecurity.set(false)
    failOnGate.set(false)
}

// Every source-bearing module receives its own score and shields.io endpoint JSON.
configure(subprojects.filter { it.file("src/main/java").isDirectory }) {
    apply(plugin = "com.integrallis.mfcqi")
    configure<com.integrallis.mfcqi.gradle.MfcqiExtension> {
        source.set(layout.projectDirectory.dir("src/main/java"))
        bytecodeSecurity.set(false)
        failOnGate.set(false)
    }
}

val apacheLicenseHeader = """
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
""".trimIndent()

configure(libraryProjects) {
    apply(plugin = "java")
    apply(plugin = "java-library")
    apply(plugin = "com.github.spotbugs")
    apply(plugin = "com.diffplug.spotless")
    apply(plugin = "jacoco")
    apply(plugin = "org.owasp.dependencycheck")
    if (project.name in publishedModuleNames) {
        apply(plugin = "org.cyclonedx.bom")
        // Realize the plugin's outgoing configuration before maven-publish observes variants.
        tasks.named("cyclonedxDirectBom").get()
    }

    // Dependency locking — enforced when lockfiles exist, lenient otherwise
    dependencyLocking {
        lockAllConfigurations()
    }

    tasks.register("resolveAndLockAllConfigurations") {
        group = "verification"
        description = "Resolve this module's dependencies and write its lockfile"
        notCompatibleWithConfigurationCache("Resolves and locks every module configuration")
        doFirst {
            require(gradle.startParameter.isWriteDependencyLocks) {
                "${path} must be run with the --write-locks flag"
            }
        }
        doLast {
            configurations.filter { it.isCanBeResolved }.forEach { configuration ->
                configuration.resolve()
            }
        }
    }

    java {
        toolchain {
            languageVersion = JavaLanguageVersion.of(25)
        }
        withJavadocJar()
        withSourcesJar()
    }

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

    // Common JVM args and logging for ALL Test tasks
    tasks.withType<Test> {
        testLogging {
            events("passed", "skipped", "failed")
            exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
            showStandardStreams = false
        }
        maxParallelForks = (Runtime.getRuntime().availableProcessors() / 4).coerceAtLeast(1)
        // java-vectors (consumed by models-embedding via the composite build) links the incubating
        // Panama Vector API in its shared PanamaConstants class, so any test that exercises a
        // VectorCollection must have jdk.incubator.vector in the module graph or it fails to link.
        jvmArgs("--add-modules", "jdk.incubator.vector")
        // Forward the execution-policy switches to the test JVM. These select between two real code
        // paths, so a test run has to be able to ask for either one; each is read into a static
        // final at class initialisation, which a test cannot flip once the class has loaded. Without
        // this, asserting the alternative path means rebuilding to change a default, which is how a
        // configuration stops being re-measured.
        listOf(
            "models.purejava.swiGluSharedPool",
            "models.purejava.swiGluParallelThreshold",
            "vectors.gguf.executor",
            "vectors.gguf.threads",
            "vectors.gguf.chunksPerThread",
            "vectors.gguf.pollMillis",
        ).forEach { key -> System.getProperty(key)?.let { systemProperty(key, it) } }
    }

    tasks.register<Test>("unitTest") {
        description = "Run only unit tests"
        group = "verification"
        testClassesDirs = sourceSets["test"].output.classesDirs
        classpath = sourceSets["test"].runtimeClasspath
        useJUnitPlatform {
            includeTags("unit")
        }
        testLogging {
            events("passed", "skipped", "failed")
        }
    }

    tasks.register<Test>("slowTest") {
        description = "Run slow tests (large models, extended inference)"
        group = "verification"
        testClassesDirs = sourceSets["test"].output.classesDirs
        classpath = sourceSets["test"].runtimeClasspath
        useJUnitPlatform {
            includeTags("slow")
        }
        testLogging {
            events("passed", "skipped", "failed")
        }
    }

    tasks.register<Test>("integrationTest") {
        description = "Run integration tests"
        group = "verification"
        testClassesDirs = sourceSets["test"].output.classesDirs
        classpath = sourceSets["test"].runtimeClasspath
        useJUnitPlatform {
            includeTags("integration")
        }
        testLogging {
            events("passed", "skipped", "failed")
            exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
        }
        maxParallelForks = 1
        // Real model inference needs more heap than the default
        maxHeapSize = "4g"
    }

    // Default 'test' task excludes infrastructure-heavy tags
    tasks.named<Test>("test") {
        useJUnitPlatform {
            excludeTags("slow", "benchmark", "integration", "model-fixture")
        }
    }

    tasks.withType<Javadoc> {
        val javadocOptions = options as StandardJavadocDocletOptions
        javadocOptions.addBooleanOption("Xdoclint:all,-missing", true)
        javadocOptions.addBooleanOption("html5", true)
        isFailOnError = true
        enabled = project !in scaffoldProjects
    }

    configure<com.diffplug.gradle.spotless.SpotlessExtension> {
        java {
            googleJavaFormat("1.35.0")
            removeUnusedImports()
            trimTrailingWhitespace()
            endWithNewline()
            licenseHeader(apacheLicenseHeader)
        }
    }

    // Configure SpotBugs
    tasks.withType<com.github.spotbugs.snom.SpotBugsTask> {
        excludeFilter.set(file("${rootProject.projectDir}/spotbugs-exclude.xml"))
    }

    // Disable SpotBugs for test code
    tasks.named("spotbugsTest") {
        enabled = false
    }

    tasks.jacocoTestReport {
        dependsOn(tasks.test)
        reports {
            xml.required = true
            html.required = true
        }
    }

    tasks.jacocoTestCoverageVerification {
        dependsOn(tasks.test)
        enabled = project in publishedProjects
        violationRules {
            rule {
                limit {
                    minimum = "0.80".toBigDecimal()
                }
            }
        }
    }

    if (project in publishedProjects) {
        tasks.named("check") {
            dependsOn(tasks.jacocoTestCoverageVerification)
        }
    }

    // OWASP Dependency-Check — runs only when explicitly invoked
    configure<org.owasp.dependencycheck.gradle.extension.DependencyCheckExtension> {
        failBuildOnCVSS = 7.0f
        formats.set(listOf("HTML", "JSON", "SARIF"))
        outputDirectory.set(layout.buildDirectory.dir("reports/dependency-check"))
        suppressionFile = "${rootProject.projectDir}/owasp-suppressions.xml"
        nvd.apiKey = System.getenv("NVD_API_KEY") ?: ""
        analyzers.ossIndex.enabled = true
        analyzers.ossIndex.username = System.getenv("OSS_INDEX_USERNAME") ?: ""
        analyzers.ossIndex.password = System.getenv("OSS_INDEX_TOKEN") ?: ""
    }

    // Reproducible JAR manifest attributes
    tasks.withType<Jar>().configureEach {
        manifest {
            attributes(
                "Build-Jdk-Spec" to "25",
                "Created-By" to "Gradle ${gradle.gradleVersion}"
            )
        }
    }

    dependencies {
        // Testing
        testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
        testImplementation("org.assertj:assertj-core:3.27.2")
        testImplementation("org.mockito:mockito-core:5.23.0")
        testImplementation("org.mockito:mockito-junit-jupiter:5.23.0")
        testRuntimeOnly("org.junit.platform:junit-platform-launcher:1.11.4")
    }
}

// Runnable benchmark projects use the same formatting and license policy as library sources.
configure(benchmarkProjects) {
    apply(plugin = "com.diffplug.spotless")

    configure<com.diffplug.gradle.spotless.SpotlessExtension> {
        java {
            googleJavaFormat("1.35.0")
            removeUnusedImports()
            trimTrailingWhitespace()
            endWithNewline()
            licenseHeader(apacheLicenseHeader)
        }
    }
}

// ---------------------------------------------------------------------------
// Publishing: only implemented modules in the explicit allowlist stage for Maven Central.
// ---------------------------------------------------------------------------

configure(publishedProjects) {
    apply(plugin = "maven-publish")

    configure<PublishingExtension> {
        publications {
            create<MavenPublication>("maven") {
                from(components["java"])
                pom {
                    name.set(project.name)
                    description.set(provider { project.description ?: "models — ${project.name}" })
                    url.set("https://github.com/integrallis/models")
                    licenses {
                        license {
                            name.set("The Apache License, Version 2.0")
                            url.set("https://www.apache.org/licenses/LICENSE-2.0.txt")
                            distribution.set("repo")
                        }
                    }
                    developers {
                        developer {
                            id.set("bsbodden")
                            name.set("Brian Sam-Bodden")
                            email.set("bsbodden@gmail.com")
                            organization.set("Integrallis Software")
                            organizationUrl.set("https://integrallis.com")
                        }
                    }
                    scm {
                        connection.set("scm:git:https://github.com/integrallis/models.git")
                        developerConnection.set("scm:git:ssh://git@github.com/integrallis/models.git")
                        url.set("https://github.com/integrallis/models")
                    }
                }
            }
        }
        repositories {
            maven {
                name = "staging"
                url = uri(rootProject.layout.buildDirectory.dir("staging-deploy").get().asFile)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Compliance verification tasks
// ---------------------------------------------------------------------------

tasks.register("verifySbom") {
    group = "verification"
    description = "Verify CycloneDX SBOM generation for every published module"
    dependsOn(publishedProjects.map { "${it.path}:cyclonedxDirectBom" })
    doLast {
        publishedProjects.forEach { proj ->
            val file = proj.layout.buildDirectory.file("reports/cyclonedx-direct/bom.json").get().asFile
            require(file.exists()) { "SBOM not found: ${file.absolutePath}" }
            @Suppress("UNCHECKED_CAST")
            val json = groovy.json.JsonSlurper().parseText(file.readText()) as Map<String, Any?>
            require(json["bomFormat"] == "CycloneDX") {
                "Invalid bomFormat in ${proj.name}: ${json["bomFormat"]}"
            }
            val specVersion = json["specVersion"] as? String
            require(specVersion != null && specVersion.startsWith("1.")) {
                "Invalid specVersion in ${proj.name}: $specVersion"
            }
            println("  SBOM valid: ${proj.name} (CycloneDX $specVersion)")
        }
    }
}

tasks.register("verifyGovernanceFiles") {
    group = "verification"
    description = "Verify SECURITY.md and CONTRIBUTING.md exist"
    doLast {
        listOf("SECURITY.md", "CONTRIBUTING.md").forEach { name ->
            val f = file(name)
            require(f.exists()) { "$name not found in ${projectDir.absolutePath}" }
            require(f.length() > 0) { "$name is empty" }
            println("  $name exists (${f.length()} bytes)")
        }
    }
}

tasks.register("resolveAndLockAll") {
    group = "verification"
    description = "Resolve all library dependencies and write lockfiles (run with --write-locks)"
    dependsOn(libraryProjects.map { "${it.path}:resolveAndLockAllConfigurations" })
}

tasks.register("verifyLockfiles") {
    group = "verification"
    description =
        "Verify every library module has a lockfile and that every lockfile pins the configured vectorsVersion"
    doLast {
        // Existence alone let a vectors bump land with two lockfiles still on the old version; the
        // fix then rode in on an unrelated perf commit (8daeeae1, #453). The pin is checked here.
        val vectorsVersion =
            providers.gradleProperty("vectorsVersion").orNull
                ?: error("gradle.properties must declare vectorsVersion")
        val pin = Regex("""com\.integrallis:vectors-[a-z-]+:([0-9][A-Za-z0-9.-]*)""")
        val stale = mutableListOf<String>()
        libraryProjects.forEach { proj ->
            val lockfile = proj.file("gradle.lockfile")
            require(lockfile.isFile) { "Missing lockfile: ${lockfile.absolutePath}" }
            val pinned = pin.findAll(lockfile.readText()).map { it.groupValues[1] }.toSet()
            val wrong = pinned - vectorsVersion
            if (wrong.isNotEmpty()) stale += "${proj.name}/gradle.lockfile pins vectors ${wrong.joinToString()} (expected $vectorsVersion)"
            println("  Lockfile: ${proj.name}" + if (pinned.isEmpty()) "" else " (vectors ${pinned.joinToString()})")
        }
        if (stale.isNotEmpty()) {
            throw GradleException("verifyLockfiles: ${stale.size} lockfile(s) do not pin vectorsVersion=$vectorsVersion:\n  " + stale.joinToString("\n  "))
        }
    }
}

tasks.register("verifyPublishingConfigured") {
    group = "verification"
    description = "Verify Maven publications and JReleaser configuration for release modules"
    doLast {
        require(file("jreleaser.yml").isFile) { "jreleaser.yml not found" }
        publishedProjects.forEach { proj ->
            require(proj.plugins.hasPlugin("maven-publish")) {
                "maven-publish plugin not applied to ${proj.name}"
            }
            val publishing = proj.extensions.getByType<PublishingExtension>()
            require("maven" in publishing.publications.names) {
                "Maven publication not configured for ${proj.name}"
            }
            println("  Maven publication configured: ${proj.name}")
        }
    }
}

tasks.register("verifyArchitectureBoundaries") {
    group = "verification"
    description =
        "Verify dependency direction and prohibit external production inference processes"
    doLast {
        val forbiddenGroup = listOf("org", "modeljars").joinToString(".")
        val forbiddenComposite = "includeBuild(\"../" + "model-jars" + "\")"
        val forbiddenRepository = "repository: " + "ModelJars" + "/" + "modeljars"
        val forbiddenPackage = listOf("com", "integrallis", "models", "modeljars").joinToString(".")
        val forbiddenRuntimeFiles =
            fileTree(rootProject.projectDir) {
                include("settings.gradle.kts")
                include("**/*.gradle.kts")
                include("**/src/**/*.java")
                include(".github/workflows/*.yml")
                exclude("**/build/**")
                exclude("benchmark-results/**")
            }.filter { file ->
                val text = file.readText()
                forbiddenGroup in text ||
                    forbiddenComposite in text ||
                    forbiddenRepository in text ||
                    forbiddenPackage in text
            }
        val forbiddenModelOption = "--model" + "jar"
        val forbiddenBenchmarkAlias = "BENCH_" + "MODELJAR"
        val forbiddenLegacyInterfaceFiles =
            fileTree(rootProject.projectDir) {
                include("**/*.java")
                include("**/*.md")
                include("scripts/**/*.sh")
                exclude("**/build/**")
                exclude("benchmark-results/**")
            }.filter { file ->
                val text = file.readText()
                forbiddenModelOption in text || forbiddenBenchmarkAlias in text
            }
        val forbiddenFiles =
            (forbiddenRuntimeFiles.files + forbiddenLegacyInterfaceFiles.files)
                .distinct()
                .sortedBy { it.relativeTo(rootProject.projectDir).path }

        require(forbiddenFiles.isEmpty()) {
            "Models must not depend on ModelJars. Reverse coupling found in:\n" +
                forbiddenFiles.joinToString("\n") {
                    "  - ${it.relativeTo(rootProject.projectDir)}"
                }
        }

        val forbiddenInferenceTokens =
            mapOf(
                "Process" + "Builder(" to "external process launch",
                "Runtime.getRuntime()." + "exec(" to "external process launch",
                "127.0.0.1:11434" to "Ollama inference endpoint",
                "localhost:11434" to "Ollama inference endpoint",
                "127.0.0.1:8080/completion" to "llama.cpp inference endpoint",
                "localhost:8080/completion" to "llama.cpp inference endpoint",
            )
        val externalInferenceViolations =
            publishedProjects
                .filterNot { published -> published.name.endsWith("-bench") }
                .flatMap { production ->
                    fileTree(production.layout.projectDirectory.dir("src/main/java")) {
                        include("**/*.java")
                    }.files
                }
                .flatMap { source ->
                    val text = source.readText()
                    forbiddenInferenceTokens
                        .filterKeys(text::contains)
                        .values
                        .map { description ->
                            "${source.relativeTo(rootProject.projectDir)}: $description"
                        }
                }
                .sorted()
        require(externalInferenceViolations.isEmpty()) {
            "Published Models production modules must execute inference in process; external " +
                "systems are benchmark-only. Violations found:\n" +
                externalInferenceViolations.joinToString("\n") { "  - $it" }
        }
    }
}

tasks.register("verifyReleaseDependencies") {
    group = "verification"
    description =
        "Reject source composites, snapshots, and non-release Vectors dependencies from published modules"
    doLast {
        val settingsText = file("settings.gradle.kts").readText()
        require("""includeBuild("../vectors")""" !in settingsText) {
            "Release builds must consume Vectors from Maven Central, not ../vectors"
        }

        val expectedVectorsVersion =
            providers.gradleProperty("vectorsVersion").orNull
                ?: error("gradle.properties must declare vectorsVersion")
        val forbiddenGroup = listOf("org", "modeljars").joinToString(".")
        val vectorsDependencies = mutableListOf<String>()
        val publishedDependencyBuckets =
            setOf("api", "implementation", "compileOnly", "runtimeOnly")

        publishedProjects.forEach { proj ->
            proj.configurations
                .matching { configuration -> configuration.name in publishedDependencyBuckets }
                .forEach { configuration ->
                configuration.dependencies
                    .withType<ExternalModuleDependency>()
                    .forEach { dependency ->
                        val coordinate =
                            "${dependency.group}:${dependency.name}:${dependency.version}"
                        require(dependency.version?.endsWith("-SNAPSHOT") != true) {
                            "${proj.name} publishes a snapshot dependency: $coordinate"
                        }
                        require(dependency.group != forbiddenGroup) {
                            "${proj.name} publishes a reverse catalog dependency: $coordinate"
                        }
                        if (dependency.group == "com.integrallis" &&
                            dependency.name.startsWith("vectors")) {
                            vectorsDependencies += coordinate
                            require(dependency.version == expectedVectorsVersion) {
                                "${proj.name} must use Vectors $expectedVectorsVersion, not $coordinate"
                            }
                        }
                    }
            }
        }

        require(vectorsDependencies.isNotEmpty()) {
            "No published module declares a released Vectors dependency"
        }
        vectorsDependencies.distinct().sorted().forEach { coordinate ->
            println("  Released Vectors dependency: $coordinate")
        }
    }
}

tasks.register("verifyStagedPublications") {
    group = "verification"
    description = "Stage and validate every Maven Central artifact and its internal dependencies"
    dependsOn(publishedProjects.map { "${it.path}:publishMavenPublicationToStagingRepository" })
    val aggregateNativeRelease =
        providers.gradleProperty("modelsNativeArtifactDirectory").isPresent
    val aggregateAppleRelease =
        providers.gradleProperty("modelsAppleBridgeArtifactDirectory").isPresent
    inputs.property("aggregateNativeRelease", aggregateNativeRelease)
    inputs.property("aggregateAppleRelease", aggregateAppleRelease)
    doLast {
        val releaseVersion = project.version.toString()
        val stagingRoot = layout.buildDirectory.dir("staging-deploy/com/integrallis").get().asFile
        val internalDependency = Regex(
            """<dependency>\s*<groupId>com\.integrallis</groupId>\s*<artifactId>([^<]+)</artifactId>"""
        )
        publishedProjects.forEach { proj ->
            val versionDir = stagingRoot.resolve("${proj.name}/$releaseVersion")
            val pomFile = versionDir.listFiles()
                ?.filter { it.isFile && it.name.endsWith(".pom") }
                ?.maxByOrNull { it.lastModified() }
                ?: error("Missing staged POM in $versionDir")
            val artifactBase = pomFile.name.removeSuffix(".pom")
            listOf(
                "$artifactBase.jar",
                "$artifactBase-sources.jar",
                "$artifactBase-javadoc.jar"
            ).forEach { name ->
                require(versionDir.resolve(name).isFile) {
                    "Missing staged artifact: ${versionDir.resolve(name)}"
                }
            }
            if (proj.name == "backend-native") {
                JarFile(versionDir.resolve("$artifactBase.jar")).use { jar ->
                    val platforms =
                        listOf(
                            "linux-x86_64",
                            "linux-aarch64",
                            "macos-x86_64",
                            "macos-aarch64",
                            "windows-x86_64",
                            "windows-aarch64"
                        )
                    if (aggregateNativeRelease) {
                        platforms.forEach { platform ->
                            require(
                                jar.getJarEntry(
                                    "META-INF/models/native/$platform/native.properties"
                                ) != null
                            ) {
                                "Staged backend-native JAR is missing $platform resources"
                            }
                        }
                    } else {
                        val unexpectedNativeResources =
                            jar.entries().asSequence().filter {
                                it.name.startsWith("META-INF/models/native/")
                            }.map { it.name }.toList()
                        require(unexpectedNativeResources.isEmpty()) {
                            "Bridge-only backend-native staging must not contain a partial " +
                                "platform bundle: $unexpectedNativeResources"
                        }
                    }
                    require(
                        jar.getJarEntry(
                            "com/integrallis/models/backend/purejava/PureJavaBackend.class"
                        ) == null
                    ) {
                        "Staged backend-native JAR must not shade its dependencies"
                    }
                }
            }
            if (proj.name == "backend-apple") {
                val resourceDirectory =
                    "META-INF/models/apple-foundation/macos-aarch64/"
                JarFile(versionDir.resolve("$artifactBase.jar")).use { jar ->
                    val bridgeEntry =
                        jar.getJarEntry(
                            resourceDirectory +
                                "libjavamodels_apple_foundation.dylib"
                        )
                    val metadataEntry =
                        jar.getJarEntry(resourceDirectory + "native.properties")
                    if (aggregateAppleRelease) {
                        require(bridgeEntry != null) {
                            "Staged backend-apple JAR is missing the macOS AArch64 bridge"
                        }
                        require(metadataEntry != null) {
                            "Staged backend-apple JAR is missing bridge integrity metadata"
                        }
                    } else {
                        require(bridgeEntry == null && metadataEntry == null) {
                            "Source-only backend-apple staging must not contain an unverified bridge"
                        }
                    }
                }
                JarFile(versionDir.resolve("$artifactBase-sources.jar")).use { jar ->
                    val nativeResources =
                        jar.entries().asSequence()
                            .map { it.name }
                            .filter { it.startsWith(resourceDirectory) }
                            .toList()
                    require(nativeResources.isEmpty()) {
                        "Staged backend-apple sources JAR duplicates native resources: " +
                            nativeResources
                    }
                }
            }

            val pom = pomFile.readText()
            require("<licenses>" in pom && "<developers>" in pom && "<scm>" in pom) {
                "Incomplete Maven Central metadata in ${proj.name} POM"
            }
            if (proj.name in
                setOf(
                    "models-langchain4j",
                    "models-spring-ai",
                    "models-spring-boot-starter",
                    "models-tinystruct"
                )
            ) {
                listOf(
                    "dev.langchain4j",
                    "org.springframework.ai",
                    "org.springframework.boot",
                    "org.tinystruct"
                )
                    .forEach { frameworkGroup ->
                        require("<groupId>$frameworkGroup</groupId>" !in pom) {
                            "${proj.name} must let the application own $frameworkGroup versions"
                        }
                    }
            }
            if (proj.name in setOf("models-langchain4j", "models-spring-ai", "models-tinystruct")) {
                val runtimeApiDependency =
                    Regex(
                        """<dependency>\s*<groupId>com\.integrallis</groupId>""" +
                            """\s*<artifactId>models-runtime</artifactId>""" +
                            """\s*<version>[^<]+</version>\s*<scope>compile</scope>"""
                    )
                require(runtimeApiDependency.containsMatchIn(pom)) {
                    "${proj.name} must expose models-runtime because ChatTemplate is public API"
                }
            }
            val forbiddenGroup = listOf("org", "modeljars").joinToString(".")
            require("<groupId>$forbiddenGroup</groupId>" !in pom) {
                "${proj.name} staged POM contains a reverse catalog dependency"
            }
            internalDependency.findAll(pom).forEach { match ->
                val artifactId = match.groupValues[1]
                if (artifactId in libraryModuleNames) {
                    require(artifactId in publishedModuleNames) {
                        "${proj.name} publishes an unavailable internal dependency: $artifactId"
                    }
                }
            }
            println("  Staged publication valid: ${proj.name}")
        }
    }
}

tasks.register("verifyReproducibleBuild") {
    group = "verification"
    description = "Verify JAR tasks are configured for reproducible builds"
    doLast {
        libraryProjects.forEach { proj ->
            proj.tasks.withType<Jar>().forEach { jar ->
                require(!jar.isPreserveFileTimestamps) {
                    "preserveFileTimestamps must be false for ${proj.name}:${jar.name}"
                }
                require(jar.isReproducibleFileOrder) {
                    "reproducibleFileOrder must be true for ${proj.name}:${jar.name}"
                }
            }
            println("  Reproducible JARs: ${proj.name}")
        }
    }
}

tasks.register("verifyGithubWorkflows") {
    group = "verification"
    description = "Verify GitHub Actions workflow files exist"
    doLast {
        val workflowDir = rootProject.file(".github/workflows")
        listOf(
            "ci.yml",
            "docs.yml",
            "scorecard.yml",
            "codeql.yml",
            "mfcqi.yml",
            "release.yml",
            "native-kernels.yml",
            "apple-bridge.yml",
            "framework-compat.yml"
        ).forEach { name ->
            val f = workflowDir.resolve(name)
            require(f.exists()) { "Missing workflow: ${f.absolutePath}" }
            require(f.readText().contains("jobs:")) { "$name missing 'jobs:' section" }
            println("  Workflow: $name")
        }
        val mfcqiWorkflow = workflowDir.resolve("mfcqi.yml").readText()
        require("'backend-*/.github/badges/mfcqi.json'" in mfcqiWorkflow) {
            "MFCQI workflow must commit badges for the public backend modules"
        }

        val docsWorkflow = workflowDir.resolve("docs.yml").readText()
        require(
            "working-directory: models" in docsWorkflow &&
                Regex("""(?m)^\s+path: models\s*$""").containsMatchIn(docsWorkflow) &&
                "cache-dependency-path: models/docs/package-lock.json" in docsWorkflow &&
                "path: models/docs/build/public" in docsWorkflow
        ) {
            "Docs workflow must build the checked-out Models project"
        }

        val downstreamRepository = "ModelJars" + "/" + "modeljars"
        val testSourceClasses =
            fileTree(rootProject.projectDir) {
                include("**/src/test/java/**/*.java")
                exclude("**/build/**")
            }.files.mapTo(mutableSetOf()) { source ->
                source
                    .relativeTo(rootProject.projectDir)
                    .invariantSeparatorsPath
                    .substringAfter("/src/test/java/")
                    .removeSuffix(".java")
                    .replace('/', '.')
            }
        val testSelector = Regex("""--tests\s+([A-Za-z0-9_.$]+)""")
        workflowDir.listFiles()
            ?.filter { it.isFile && it.extension == "yml" }
            ?.forEach { workflow ->
                val workflowText = workflow.readText()
                require(downstreamRepository !in workflowText) {
                    "${workflow.name} must not checkout the downstream catalog project"
                }
                testSelector.findAll(workflowText).forEach { match ->
                    val selectedClass = match.groupValues[1].substringBefore('$')
                    require(selectedClass in testSourceClasses) {
                        "${workflow.name} selects missing test class $selectedClass"
                    }
                }
            }

        // Actions caches: the repository's limit is 10 GB, and a cache saved from a pull request can
        // only be restored by that pull request. Before this rule, every push saved more than 30 GiB
        // of model fixtures from the PR ref, evicting everything else, so main restored nothing.
        // Caches are restored everywhere, saved only from main, each key by exactly one step, and
        // the fixture bytes they hold stay inside a budget that leaves room for Gradle's own caches.
        val fixtureCacheBudgetBytes = 4L * 1024 * 1024 * 1024
        val fixtureBytes =
            Properties().apply {
                rootProject.file("backend-java/src/test/resources/model-fixtures.properties")
                    .inputStream().use { load(it) }
            }.entries.associate { (key, value) ->
                key.toString() to value.toString().split('|').getOrNull(9)?.toLongOrNull()
            }
        val savedKeys = mutableMapOf<String, String>()
        val cachedFixtures = mutableSetOf<String>()
        val stepSplit = Regex("""(?m)^\s*- (?=name:|uses:)""")
        val keyInvocation =
            Regex("""scripts/fixture-cache-key\.py\s+\S+\s+(\S+)((?:\s+[a-z0-9_]+)+)""")
        workflowDir.listFiles()
            ?.filter { it.isFile && it.extension == "yml" }
            ?.sortedBy { it.name }
            ?.forEach { workflow ->
                val text = workflow.readText()
                require(Regex("""uses:\s*actions/cache@""").find(text) == null) {
                    "${workflow.name} uses actions/cache, which also saves from pull requests; " +
                        "restore with actions/cache/restore and save from main with actions/cache/save"
                }
                keyInvocation.findAll(text).forEach { match ->
                    match.groupValues[2].trim().split(Regex("""\s+""")).forEach { id ->
                        require(fixtureBytes[id] != null) {
                            "${workflow.name} caches $id, which is not a pinned fixture"
                        }
                        cachedFixtures += id
                    }
                }
                val steps = stepSplit.split(text)
                val groupByStepId =
                    steps.mapNotNull { step ->
                        val id = Regex("""(?m)^\s*id:\s*(\S+)""").find(step)?.groupValues?.get(1)
                        val group = keyInvocation.find(step)?.groupValues?.get(1)
                        if (id != null && group != null) id to group else null
                    }.toMap()
                steps.filter { "actions/cache/save@" in it }.forEach { step ->
                    require(
                        Regex("""if:.*github\.ref == 'refs/heads/main'""").containsMatchIn(step) &&
                            "github.event_name == 'push'" in step
                    ) {
                        "${workflow.name}: every actions/cache/save step must be gated on a push to main"
                    }
                    val keyText =
                        Regex("""(?m)^\s*key:\s*(.+)$""").find(step)?.groupValues?.get(1)?.trim()
                            ?: error("${workflow.name}: an actions/cache/save step has no key")
                    // A key computed by fixture-cache-key.py is identified by its group name, so
                    // the same group saved from two workflows is caught whatever the step ids are.
                    val key =
                        Regex("""steps\.([A-Za-z0-9_-]+)\.outputs\.key""").find(keyText)
                            ?.groupValues?.get(1)?.let { groupByStepId[it] } ?: keyText
                    val previous = savedKeys.put(key, workflow.name)
                    require(previous == null) {
                        "cache key $key is saved by more than one step ($previous, ${workflow.name}); " +
                            "two jobs saving one key race for it"
                    }
                }
            }
        val cachedBytes = cachedFixtures.sumOf { fixtureBytes.getValue(it)!! }
        require(cachedBytes <= fixtureCacheBudgetBytes) {
            "cached fixtures total $cachedBytes bytes, over the $fixtureCacheBudgetBytes-byte budget: " +
                cachedFixtures.sorted()
        }
        println(
            "  Fixture caches: ${cachedFixtures.size} fixtures, " +
                "%.2f of %.2f GiB".format(cachedBytes / 1073741824.0, fixtureCacheBudgetBytes / 1073741824.0)
        )

        val releaseWorkflow = workflowDir.resolve("release.yml").readText()
        listOf(
            "actions/checkout@v5",
            "actions/setup-java@v5",
            "actions/setup-node@v6",
            "gradle/actions/setup-gradle@v6",
            "actions/upload-artifact@v7",
            "jreleaser/release-action@v2"
        ).forEach { action ->
            require(action in releaseWorkflow) {
                "Release workflow must use the Vectors release action baseline: $action"
            }
        }
        val windowsArmCacheOptOut =
            "cache-disabled: \${{ matrix.platform == 'windows-aarch64' }}"
        require(windowsArmCacheOptOut in releaseWorkflow) {
            "Release workflow must disable Gradle cache persistence on Windows ARM"
        }
        val nativeKernelsWorkflow = workflowDir.resolve("native-kernels.yml").readText()
        require(windowsArmCacheOptOut in nativeKernelsWorkflow) {
            "Native-kernels workflow must disable Gradle cache persistence on Windows ARM"
        }
        val appleBridgeWorkflow = workflowDir.resolve("apple-bridge.yml").readText()
        require(
            "runs-on: macos-26" in appleBridgeWorkflow &&
                "build-bridge.sh" in appleBridgeWorkflow &&
                ":backend-apple:integrationTest" in appleBridgeWorkflow &&
                "modelsAppleBridgeArtifactDirectory" in appleBridgeWorkflow
        ) {
            "Apple bridge workflow must compile, package, and test the macOS bridge"
        }
        val codeqlWorkflow = workflowDir.resolve("codeql.yml").readText()
        require("run: ./gradlew assemble testClasses" in codeqlWorkflow) {
            "CodeQL must compile production and test sources without invoking coverage gates"
        }
        val appleBridgeBuild =
            file(
                "models-backend-apple/src/native/apple-foundation-models/" +
                    "build-bridge.sh"
            ).readText()
        require(
            "codesign --force --sign -" in appleBridgeBuild &&
                "codesign --verify --strict" in appleBridgeBuild
        ) {
            "Apple bridge build must apply and verify an ad-hoc macOS code signature"
        }
        listOf(
            "JRELEASER_MAVENCENTRAL_SONATYPE_USERNAME: " +
                "\${{ secrets.MAVENCENTRAL_USERNAME }}",
            "JRELEASER_MAVENCENTRAL_SONATYPE_PASSWORD: " +
                "\${{ secrets.MAVENCENTRAL_PASSWORD }}",
            "JRELEASER_GPG_PUBLIC_KEY: \${{ secrets.GPG_PUBLIC_KEY }}",
            "JRELEASER_GPG_SECRET_KEY: \${{ secrets.GPG_SECRET_KEY }}",
            "JRELEASER_GPG_PASSPHRASE: \${{ secrets.GPG_PASSPHRASE }}"
        ).forEach { mapping ->
            require(releaseWorkflow.windowed(mapping.length).count { it == mapping } == 2) {
                "Release workflow must map the same secret to dry-run and live deployment: $mapping"
            }
        }
        require(
            "dry_run:" in releaseWorkflow &&
                "skip_deploy:" in releaseWorkflow &&
                "arguments: deploy --dry-run" in releaseWorkflow &&
                "arguments: deploy" in releaseWorkflow
        ) {
            "Release workflow must retain the Vectors dry-run and live-deployment sequence"
        }

        val credentialScript = rootProject.file("scripts/verify-release-credentials.sh")
        require(credentialScript.isFile && credentialScript.canExecute()) {
            "Release credential preflight script must exist and be executable"
        }
        require(
            "credentials:" in releaseWorkflow &&
                "name: Verify release credentials" in releaseWorkflow &&
                "scripts/verify-release-credentials.sh" in releaseWorkflow &&
                "needs: [version, credentials]" in releaseWorkflow &&
                "needs: [version, credentials, native, apple]" in releaseWorkflow &&
                "release-apple-foundation" in releaseWorkflow &&
                "-PmodelsAppleBridgeArtifactDirectory=apple-release-artifacts" in
                releaseWorkflow &&
                "--signing-only" !in releaseWorkflow
        ) {
            "Release workflow must verify credentials before starting native release jobs"
        }
    }
}

val verifyNotebookDocker by tasks.registering {
    group = "verification"
    description = "Verify that notebook containers never inherit host registry credentials"

    val dockerConfigFile = file("notebooks/.docker-public/config.json")
    val dockerStateIgnoreFile = file("notebooks/.docker-public/.gitignore")
    val composeLauncher = file("notebooks/docker-compose.sh")
    val dockerfile = file("notebooks/jupyter/Dockerfile")
    val documentation =
        files(
            "notebooks/README.md",
            "docs/content/modules/ROOT/pages/notebooks.adoc"
        )
    inputs.files(
        dockerConfigFile,
        dockerStateIgnoreFile,
        composeLauncher,
        dockerfile,
        documentation
    )

    doLast {
        require(dockerConfigFile.isFile) {
            "Missing credential-free notebook Docker configuration: $dockerConfigFile"
        }
        val dockerConfig = JsonSlurper().parse(dockerConfigFile) as Map<*, *>
        require("credsStore" !in dockerConfig && "credHelpers" !in dockerConfig) {
            "Notebook Docker configuration must not invoke credential helpers"
        }
        require((dockerConfig["auths"] as? Map<*, *>)?.isEmpty() == true) {
            "Notebook Docker configuration must use anonymous registry access"
        }
        require(
            dockerStateIgnoreFile.isFile &&
                "*" in dockerStateIgnoreFile.readLines() &&
                "!config.json" in dockerStateIgnoreFile.readLines()
        ) {
            "Notebook Docker runtime state must be excluded from version control"
        }

        require(composeLauncher.isFile && composeLauncher.canExecute()) {
            "Notebook Docker launcher must exist and be executable: $composeLauncher"
        }
        val launcher = composeLauncher.readText()
        require("DOCKER_CONFIG" in launcher && ".docker-public" in launcher) {
            "Notebook Docker launcher must isolate Docker from host credentials"
        }
        require(
            "DOCKER_HOST" in launcher &&
                "unset DOCKER_CONTEXT" in launcher &&
                "docker-buildx" in launcher
        ) {
            "Notebook Docker launcher must preserve the daemon endpoint and Docker plugins"
        }

        documentation.forEach { document ->
            val text = document.readText()
            require("docker compose " !in text && "docker-compose " !in text) {
                "${document.path} must use ./docker-compose.sh for notebook containers"
            }
        }

        val dockerfileText = dockerfile.readText()
        require("--ServerApp.token=" in dockerfileText && "--ServerApp.password=" in dockerfileText) {
            "Notebook Jupyter server must start without credential prompts"
        }
    }
}

tasks.register("verifyNotebooks") {
    group = "verification"
    description = "Verify that JJava notebooks are portable, executed, and free of errors"
    dependsOn(verifyNotebookDocker)

    val notebookFiles = fileTree("notebooks") {
        include("*.ipynb")
    }
    val kernelFile = file("notebooks/jupyter/kernel.json")
    val notebookReadme = file("notebooks/README.md")
    inputs.files(notebookFiles, kernelFile, notebookReadme)

    doLast {
        val expectedOutput =
            mapOf(
                "01_getting_started.ipynb" to
                    listOf(
                        "model: ModelsNano",
                        "family: llama",
                        "vocabulary: 32",
                        "logits: 32",
                        "backend: pure-java"
                    ),
                "02_framework_adapters.ipynb" to
                    listOf(
                        "plain java: local answer",
                        "langchain4j: local answer",
                        "spring ai: local answer",
                        "spring stream: local answer",
                        "diagnostics: notebook"
                    ),
                "03_guarded_rag.ipynb" to
                    listOf(
                        "cited: MODEL_ANSWER",
                        "derived: MODEL_ANSWER_WITH_DERIVED_CITATIONS",
                        "weak retrieval: RETRIEVAL_ABSTENTION",
                        "unsupported: EXTRACTIVE_FALLBACK"
                    )
            )
        val actualNotebookNames = notebookFiles.files.map(File::getName).toSet()
        require(actualNotebookNames == expectedOutput.keys) {
            "Notebook inventory differs. Expected ${expectedOutput.keys.sorted()}, " +
                "found ${actualNotebookNames.sorted()}"
        }

        val forbiddenText =
            mapOf(
                "0.1.0-SNAPSHOT" to "hardcoded snapshot dependency",
                "/build/libs/" to "hardcoded module JAR path",
                "%classpath" to "notebook-local classpath setup",
                "%%loadFromPOM" to "notebook-local Maven dependency setup",
                "models-backend-purejava" to "retired backend artifact name",
                "models-backend-java" to "retired backend artifact name"
            )

        fun fragments(value: Any?): String =
            when (value) {
                is List<*> -> value.joinToString("") { it.toString() }
                null -> ""
                else -> value.toString()
            }

        notebookFiles.files.sorted().forEach { notebookFile ->
            val notebook = JsonSlurper().parse(notebookFile) as Map<*, *>
            val metadata = notebook["metadata"] as? Map<*, *> ?: emptyMap<Any, Any>()
            val kernelSpec = metadata["kernelspec"] as? Map<*, *> ?: emptyMap<Any, Any>()
            require(kernelSpec["name"] == "java") {
                "${notebookFile.name} must use the JJava kernel"
            }

            val cells = notebook["cells"] as? List<*> ?: emptyList<Any>()
            val executionSourceDigest = MessageDigest.getInstance("SHA-256")
            cells.mapNotNull { it as? Map<*, *> }.forEach { cell ->
                executionSourceDigest.update(cell["cell_type"].toString().toByteArray())
                executionSourceDigest.update(0)
                executionSourceDigest.update(fragments(cell["source"]).toByteArray())
                executionSourceDigest.update(0)
            }
            val executionSourceSha256 =
                executionSourceDigest.digest().joinToString("") { "%02x".format(it) }
            val modelsMetadata = metadata["models"] as? Map<*, *> ?: emptyMap<Any, Any>()
            require(modelsMetadata["execution_source_sha256"] == executionSourceSha256) {
                "${notebookFile.name} outputs were not executed from its current cell sources"
            }

            val codeCells =
                cells.mapNotNull { it as? Map<*, *> }.filter { it["cell_type"] == "code" }
            require(codeCells.isNotEmpty()) {
                "${notebookFile.name} must contain executable code"
            }
            require(codeCells.all { it["execution_count"] is Number }) {
                "${notebookFile.name} must ship with every code cell executed"
            }

            val source =
                cells.joinToString("\n") { cell ->
                    fragments((cell as? Map<*, *>)?.get("source"))
                }
            forbiddenText.forEach { (needle, description) ->
                require(needle !in source) {
                    "${notebookFile.name} contains $description: $needle"
                }
            }

            val outputs =
                codeCells.flatMap { cell ->
                    (cell["outputs"] as? List<*> ?: emptyList<Any>())
                        .mapNotNull { it as? Map<*, *> }
                }
            require(outputs.none { it["output_type"] == "error" }) {
                "${notebookFile.name} contains checked-in execution errors"
            }
            require(
                outputs.none {
                    it["output_type"] == "stream" && it["name"] == "stderr"
                }
            ) {
                "${notebookFile.name} contains checked-in stderr output"
            }

            val renderedOutput =
                outputs.joinToString("") { output ->
                    when (output["output_type"]) {
                        "stream" -> fragments(output["text"])
                        "execute_result", "display_data" ->
                            fragments((output["data"] as? Map<*, *>)?.get("text/plain"))
                        else -> ""
                    }
                }
            require(!Regex("""\b(?:AssertionError|Exception|ERROR)\b""").containsMatchIn(renderedOutput)) {
                "${notebookFile.name} contains suspicious exception or error output"
            }
            expectedOutput.getValue(notebookFile.name).forEach { expected ->
                require(expected in renderedOutput) {
                    "${notebookFile.name} is missing checked-in output: $expected"
                }
            }
            println("  Notebook: ${notebookFile.name}")
        }

        require(kernelFile.isFile) { "Missing JJava kernelspec: $kernelFile" }
        val kernel = JsonSlurper().parse(kernelFile) as Map<*, *>
        val kernelEnv = kernel["env"] as? Map<*, *> ?: emptyMap<Any, Any>()
        require(
            kernelEnv["JJAVA_CLASSPATH"] ==
                "/home/jovyan/work/models/build/notebooks/classpath/*"
        ) {
            "JJava kernel must load the generated notebook classpath"
        }
        require(notebookReadme.isFile) { "Missing notebook README" }
        require("install.sh" !in notebookReadme.readText()) {
            "Notebook README references a nonexistent install script"
        }
    }
}

tasks.register("verifyReleaseMetadata") {
    group = "verification"
    description = "Verify that release metadata and user-facing Models versions agree"

    val changelogFile = file("CHANGELOG.md")
    val releasingFile = file("RELEASING.md")
    val securityFile = file("SECURITY.md")
    val antoraComponentFile = file("docs/content/antora.yml")
    val docsPackageFile = file("docs/package.json")
    val docsLockFile = file("docs/package-lock.json")
    val landingPageFile = file("docs/landing/index.html")
    val nativeCargoFile = file("backend-native/src/main/rust/model-kernels/Cargo.toml")
    val nativeCargoLockFile = file("backend-native/src/main/rust/model-kernels/Cargo.lock")
    val notebookEnvironmentFile = file("notebooks/.env.example")
    val notebookComposeFile = file("notebooks/docker-compose.yml")
    val notebookClasspathScript = file("notebooks/jupyter/prepare-classpath.sh")
    val notebookReadmeFile = file("notebooks/README.md")
    val versionedDocumentation =
        files(
            "README.md",
            "models-backend-apple/README.md",
            "models-rag/README.md",
            "docs/landing/index.html"
        )

    inputs.property("releaseVersion", provider { project.version.toString() })
    inputs.property("vectorsVersion", providers.gradleProperty("vectorsVersion"))
    inputs.files(
        changelogFile,
        releasingFile,
        securityFile,
        antoraComponentFile,
        docsPackageFile,
        docsLockFile,
        landingPageFile,
        nativeCargoFile,
        nativeCargoLockFile,
        notebookEnvironmentFile,
        notebookComposeFile,
        notebookClasspathScript,
        notebookReadmeFile,
        versionedDocumentation
    )

    doLast {
        val releaseVersion = project.version.toString()
        require(
            Regex("""(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)""")
                .matches(releaseVersion)
        ) {
            "Prepared release version must be a SemVer release without a qualifier: $releaseVersion"
        }

        val changelog = changelogFile.readText()
        require(Regex("""(?m)^## \[$releaseVersion] - \d{4}-\d{2}-\d{2}$""").containsMatchIn(changelog)) {
            "CHANGELOG.md must contain a dated $releaseVersion release section"
        }

        val releasing = releasingFile.readText()
        publishedModuleNames.forEach { module ->
            require("`$module`" in releasing) {
                "RELEASING.md publication inventory is missing $module"
            }
        }
        require("sibling composite build" !in releasing && "0.1.x" !in releasing) {
            "RELEASING.md must describe the current independent publication pipeline"
        }

        val antoraComponent = antoraComponentFile.readText()
        require("display_version: '$releaseVersion'" in antoraComponent) {
            "Antora display_version must match $releaseVersion"
        }
        require("models-version: '$releaseVersion'" in antoraComponent) {
            "Antora models-version must match $releaseVersion"
        }
        val documentedVectorsVersion = providers.gradleProperty("vectorsVersion").get()
        require("vectors-version: '$documentedVectorsVersion'" in antoraComponent) {
            "Antora vectors-version must match the released dependency $documentedVectorsVersion"
        }

        val docsPackage = JsonSlurper().parse(docsPackageFile) as Map<*, *>
        require(docsPackage["version"] == releaseVersion) {
            "docs/package.json version must match $releaseVersion"
        }
        val docsLock = JsonSlurper().parse(docsLockFile) as Map<*, *>
        require(docsLock["version"] == releaseVersion) {
            "docs/package-lock.json version must match $releaseVersion"
        }
        val lockedPackages = docsLock["packages"] as? Map<*, *> ?: emptyMap<Any, Any>()
        val lockedRoot = lockedPackages[""] as? Map<*, *> ?: emptyMap<Any, Any>()
        require(lockedRoot["version"] == releaseVersion) {
            "docs/package-lock.json root package version must match $releaseVersion"
        }

        require(">v$releaseVersion</a>" in landingPageFile.readText()) {
            "Landing-page version pill must match $releaseVersion"
        }

        fun packageVersion(tomlFile: File): String =
            Regex("""(?ms)^\[package]\s+.*?^version\s*=\s*"([^"]+)"\s*$""")
                .find(tomlFile.readText())
                ?.groupValues
                ?.get(1)
                ?: error("Unable to read package version from $tomlFile")

        require(packageVersion(nativeCargoFile) == releaseVersion) {
            "Native kernel crate version must match $releaseVersion"
        }
        val cargoLock = nativeCargoLockFile.readText()
        require(
            Regex(
                    """(?ms)^\[\[package]]\s+name = "jmodels-kernels"\s+version = "$releaseVersion"$"""
                )
                .containsMatchIn(cargoLock)
        ) {
            "Native kernel lockfile version must match $releaseVersion"
        }

        val coordinatePattern =
            Regex(
                """com\.integrallis:(models(?:-[A-Za-z0-9.-]+)?|backend-[A-Za-z0-9.-]+):""" +
                    """(\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?)"""
            )
        val staleCoordinates =
            versionedDocumentation.files
                .sorted()
                .flatMap { document ->
                    coordinatePattern.findAll(document.readText()).mapNotNull { match ->
                        val documentedVersion = match.groupValues[2]
                        if (documentedVersion == releaseVersion) {
                            null
                        } else {
                            "${document.relativeTo(rootDir)}: ${match.value}"
                        }
                    }
                }
        require(staleCoordinates.isEmpty()) {
            "Published Models coordinates must use $releaseVersion:\n" +
                staleCoordinates.joinToString("\n")
        }

        require(
            "MODELS_VERSION=$releaseVersion" in notebookEnvironmentFile.readText() &&
                "MODELS_VERSION=\${MODELS_VERSION:-$releaseVersion}" in
                notebookComposeFile.readText() &&
                "version=\${MODELS_VERSION:-$releaseVersion}" in
                notebookClasspathScript.readText()
        ) {
            "Notebook release defaults must match $releaseVersion"
        }
        val notebookReadme = notebookReadmeFile.readText()
        require(
            "-PnotebookVersion=$releaseVersion" in notebookReadme &&
                "MODELS_VERSION=$releaseVersion" in notebookReadme
        ) {
            "Notebook release examples must match $releaseVersion"
        }

        val security = securityFile.readText()
        require("No downloader is implemented in" !in security) {
            "SECURITY.md must describe the downloader boundary without a stale release series"
        }
        require(
            !Regex("""no \d+\.\d+\.\d+ release has been\s+signed yet""")
                .containsMatchIn(security)
        ) {
            "SECURITY.md must not claim that an already published release is unsigned"
        }
    }
}

tasks.register("verifyDocumentation") {
    group = "verification"
    description = "Verify the Antora site, landing page, and documentation toolchain"

    val readmeFile = file("README.md")
    val docsFiles = fileTree("docs") {
        include("**/*.adoc", "**/*.html", "**/*.hbs", "**/*.yml", "**/*.yaml")
        exclude("build/**", "node_modules/**", ".gradle/**", "content/**/attachments/**")
    }
    val docsPackageFile = file("docs/package.json")
    val docsLockFile = file("docs/package-lock.json")
    val docsBuildFile = file("docs/build.gradle")
    val docsPlaybookFile = file("docs/antora-playbook.yml")
    val uiBundleFile = file("docs/ui/antora-ui-default-0e38223.zip")
    val uiBundleLicenseFile = file("docs/ui/LICENSE")
    val docsThemeFile = file("docs/supplemental-ui/css/models-theme.css")
    val ciWorkflowFile = file(".github/workflows/ci.yml")
    val docsWorkflowFile = file(".github/workflows/docs.yml")
    val releaseWorkflowFile = file(".github/workflows/release.yml")
    val versionedDocFiles =
        fileTree(projectDir) {
            include("README.md", "*/README.md", "examples/**", "notebooks/**/*.md")
            exclude("**/build/**", "**/node_modules/**", "**/.gradle/**")
        }
    inputs.files(
        readmeFile,
        docsFiles,
        versionedDocFiles,
        docsPackageFile,
        docsLockFile,
        docsBuildFile,
        docsPlaybookFile,
        uiBundleFile,
        uiBundleLicenseFile,
        docsThemeFile,
        ciWorkflowFile,
        docsWorkflowFile,
        releaseWorkflowFile
    )

    doLast {
        require(docsLockFile.isFile) {
            "docs/package-lock.json must be committed for reproducible documentation builds"
        }
        require(uiBundleFile.isFile) {
            "The pinned Antora UI bundle must be committed at ${uiBundleFile.relativeTo(rootDir)}"
        }
        val uiBundleChecksum =
            MessageDigest.getInstance("SHA-256")
                .digest(uiBundleFile.readBytes())
                .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        require(
            uiBundleChecksum ==
                "e0ac81aad26961a9cd3cf9bce692a598eff4a1bd2822ce73c9cdc13a15a1e70d"
        ) {
            "The pinned Antora UI bundle checksum is invalid: $uiBundleChecksum"
        }
        require(
            docsPlaybookFile.readText().contains(
                "url: ./ui/antora-ui-default-0e38223.zip"
            )
        ) {
            "The Antora playbook must use the pinned local UI bundle"
        }
        require(
            "Mozilla Public License Version 2.0" in uiBundleLicenseFile.readText()
        ) {
            "The vendored Antora UI bundle must include its MPL-2.0 license"
        }

        val malformedPages =
            docsFiles.files.filter { documentation ->
                documentation.extension == "adoc"
                    && (
                        documentation.readText().contains("++_++")
                            || documentation.readText().contains("link:architecture.md")
                            || documentation.readLines().firstOrNull()?.startsWith("== ") == true
                    )
            }
        require(malformedPages.isEmpty()) {
            "Documentation contains malformed converted AsciiDoc: " +
                malformedPages.joinToString { it.relativeTo(rootDir).path }
        }

        val readme = readmeFile.readText()
        val hardcodedReadmeModelsCoordinate =
            Regex(
                """com\.integrallis:(?:models(?:-[A-Za-z0-9.-]+)?|backend-[A-Za-z0-9.-]+):""" +
                    """\d+\.\d+\.\d+(?:[-+][A-Za-z0-9._-]+)?"""
            )
        require(!hardcodedReadmeModelsCoordinate.containsMatchIn(readme)) {
            "README must use the modelsVersion property in dependency snippets, not hardcoded Models versions"
        }
        require("\$modelsVersion" in readme) {
            "README dependency snippets must pull the Models version from modelsVersion"
        }
        val hardcodedReadmeModelJarsCoordinate =
            Regex("""org\.modeljars:modeljars:\d+\.\d+\.\d+(?:[-+][A-Za-z0-9._-]+)?""")
        require(!hardcodedReadmeModelJarsCoordinate.containsMatchIn(readme)) {
            "README must use the modeljarsVersion property in ModelJars dependency snippets"
        }
        require("https://integrallis.github.io/models/" in readme) {
            "README must link to the published documentation site"
        }
        require("notebooks/README.md" in readme) {
            "README must link to the executable notebooks"
        }

        // Every other place that names a coordinate, not just the root README.
        //
        // The checks above read `readmeFile` alone, so module READMEs, docs/, examples/ and the
        // landing page drifted unnoticed. AUDITED 2026-10-23: the starter README advertised
        // models-spring-boot-starter 0.3.28 against a published 0.5.4 and
        // vectors-spring-boot-starter 0.1.9 against 0.1.30; the JBang example pinned 0.3.42;
        // antora.yml named ModelJars 0.1.62; and the landing page's install snippet said ModelJars
        // 0.1.29, thirty-six releases stale. Each one is an instruction a reader would copy.
        //
        // A literal is permitted only where interpolation is impossible -- a JBang //DEPS line, an
        // Antora attribute, an HTML snippet -- and then it must equal the current version. Prose
        // and Gradle snippets in Markdown use the version property instead, which is what the root
        // README does.
        val authoritativeVersions =
            mapOf(
                "models" to version.toString(),
                "vectors" to
                    providers.gradleProperty("vectorsVersion").get(),
                "modeljars" to
                    providers.gradleProperty("modeljarsVersion").get(),
            )
        // A family whose authoritative version cannot be resolved would make every check below
        // pass by skipping, which is how this check first shipped doing nothing: modeljarsVersion
        // was undefined here, so the landing page's ModelJars 0.1.29 and antora.yml's 0.1.62 were
        // both waved through. An empty value is a defect in this build, not a clean document.
        authoritativeVersions.forEach { (family, declared) ->
            require(declared.matches(Regex("""\d+\.\d+\.\d+"""))) {
                "verifyDocumentation needs a concrete $family version to check documents against, " +
                    "got '$declared'"
            }
        }
        val coordinateUse =
            Regex(
                """(com\.integrallis:(?:models|backend|vectors)[A-Za-z0-9.-]*|""" +
                    """org\.modeljars:[A-Za-z0-9.-]+):(\d+\.\d+\.\d+)"""
            )
        val versionedDocs =
            fileTree(projectDir) {
                include("README.md", "*/README.md", "docs/**", "examples/**", "notebooks/**")
                exclude(
                    "**/build/**",
                    "**/node_modules/**",
                    "**/.gradle/**",
                    "docs/ui/**",
                    "**/*.zip",
                    "**/*.png",
                    "**/*.svg",
                    "**/*.ipynb",
                )
            }
        val staleCoordinates = mutableListOf<String>()
        // Assembled from parts, as every other reference to the downstream group in this file is:
        // verifyArchitectureBoundaries forbids the literal group id in Models' build files, and a
        // documentation check naming it is still a mention it would reject.
        val downstreamGroupPrefix = listOf("org", "modeljars").joinToString(".") + ":"
        versionedDocs.files.filter { it.isFile }.forEach { file ->
            coordinateUse.findAll(file.readText()).forEach { match ->
                val coordinate = match.groupValues[1]
                val cited = match.groupValues[2]
                val family =
                    when {
                        coordinate.startsWith(downstreamGroupPrefix) -> "modeljars"
                        coordinate.startsWith("com.integrallis:vectors") -> "vectors"
                        else -> "models"
                    }
                val expected = authoritativeVersions.getValue(family)
                if (cited != expected) {
                    staleCoordinates +=
                        "${file.relativeTo(projectDir)}: $coordinate:$cited (current $expected)"
                }
            }
        }
        // Maven XML and SBT name the artifact and its version apart, so neither matches the
        // coordinate regex. The landing page's copy-to-clipboard snippets carry all four build
        // systems, and its Gradle forms were caught while its Maven and SBT forms were not --
        // AUDITED 2026-10-23, eight snippets on ModelJars 0.1.11, fifty-four releases stale.
        val mavenXmlUse =
            Regex(
                // The separator may be a real newline or, inside a JavaScript string literal, the
                // two characters backslash-n. `\s*` bridges only the first, which is why the
                // landing page's Maven snippet survived the first version of this check.
                """<artifactId>(modeljars|models|vectors)</artifactId>[\s\\n]*""" +
                    """<version>(\d+\.\d+\.\d+)</version>"""
            )
        val sbtUse =
            Regex(
                """"(org\.modeljars|com\.integrallis)"\s*%+\s*"(modeljars|models|vectors)"""" +
                    """\s*%\s*"(\d+\.\d+\.\d+)""""
            )
        versionedDocs.files.filter { it.isFile }.forEach { file ->
            val text = file.readText()
            mavenXmlUse.findAll(text).forEach { match ->
                val family = if (match.groupValues[1] == "modeljars") "modeljars" else match.groupValues[1]
                val expected = authoritativeVersions.getValue(family)
                if (match.groupValues[2] != expected) {
                    staleCoordinates +=
                        "${file.relativeTo(projectDir)}: <${match.groupValues[1]}> " +
                            "${match.groupValues[2]} (current $expected)"
                }
            }
            sbtUse.findAll(text).forEach { match ->
                val family = match.groupValues[2]
                val expected = authoritativeVersions.getValue(family)
                if (match.groupValues[3] != expected) {
                    staleCoordinates +=
                        "${file.relativeTo(projectDir)}: sbt ${match.groupValues[2]} " +
                            "${match.groupValues[3]} (current $expected)"
                }
            }
        }

        // Antora attributes name a version without a coordinate, so the coordinate regex above
        // cannot see them. antora.yml declared ModelJars 0.1.62 against a published 0.1.65 and no
        // check noticed; the site renders these attributes into every install snippet it shows.
        val attributeUse =
            Regex("""(models|vectors|modeljars)-version:\s*'(\d+\.\d+\.\d+)'""")
        versionedDocs.files.filter { it.isFile && it.name.endsWith(".yml") }.forEach { file ->
            attributeUse.findAll(file.readText()).forEach { match ->
                val family = match.groupValues[1]
                val cited = match.groupValues[2]
                val expected = authoritativeVersions.getValue(family)
                if (cited != expected) {
                    staleCoordinates +=
                        "${file.relativeTo(projectDir)}: $family-version $cited (current $expected)"
                }
            }
        }
        require(staleCoordinates.isEmpty()) {
            "Documentation cites versions that are not the current ones. Use the version property " +
                "where the file can interpolate, or the current version where it cannot:\n  " +
                staleCoordinates.sorted().joinToString("\n  ")
        }

        val docsIndex = file("docs/content/modules/ROOT/pages/index.adoc").readText()
        publishedModuleNames.forEach { module ->
            require("`$module`" in docsIndex) {
                "Documentation module inventory is missing $module"
            }
        }

        val conceptsFile = file("docs/content/modules/ROOT/pages/concepts.adoc")
        require(conceptsFile.isFile) {
            "Documentation must define the inference concepts used by technical pages"
        }
        val concepts = conceptsFile.readText()
        listOf(
            "== Model Artifact Formats",
            "== Tokens, Prefill, And Decode",
            "== Tensors, Kernels, And SIMD",
            "== Performance Measurements",
            "== Retrieval-Augmented Generation"
        ).forEach { section ->
            require(section in concepts) {
                "Inference concepts page is missing $section"
            }
        }
        listOf("GGUF", "Safetensors", "CACT").forEach { format ->
            require(format in concepts) {
                "Inference concepts page is missing the $format artifact format"
            }
        }
        val documentationNavigation =
            file("docs/content/modules/ROOT/nav.adoc").readText()
        require("xref:concepts.adoc" in documentationNavigation) {
            "Documentation navigation must link to the inference concepts page"
        }

        val usingModelsFile =
            file("docs/content/modules/ROOT/pages/using-models.adoc")
        require(usingModelsFile.isFile) {
            "Documentation must provide a dedicated Using Models page"
        }
        val usingModels = usingModelsFile.readText()
        require(
            "ModelJars.openRuntime(MODEL)" in usingModels &&
                "runtime.chatTemplate().render(" in usingModels &&
                "ChatMessage.system(" in usingModels &&
                "ChatMessage.user(" in usingModels &&
                "new TokenStream()" in usingModels
        ) {
            "Using Models must show qualification-owned role-aware prompting and token streaming"
        }
        require("xref:using-models.adoc[Using Models]" in documentationNavigation) {
            "Documentation navigation must expose the Using Models page"
        }

        val routingGuide = file("docs/content/modules/ROOT/pages/routing.adoc")
        require(routingGuide.isFile && "xref:routing.adoc[Model Routing]" in documentationNavigation) {
            "Documentation must provide and navigate to the Model Routing guide"
        }
        listOf(
            "ModelFleet<T>",
            "RoutedSpringAiChatModel",
            "RoutedStreamingChatModel",
            "RoutingFeedback.success",
            "cachedPrefixTokens",
            "never moves a KV cache"
        ).forEach { requiredText ->
            require(requiredText in routingGuide.readText()) {
                "Model Routing guide is missing $requiredText"
            }
        }

        require(
            "xref:using-models.adoc[Using Models]" in docsIndex &&
                "ModelJars.openRuntime(MODEL)" in docsIndex &&
                "runtime.chatTemplate().render(" in docsIndex
        ) {
            "The Models opening page must link to Using Models and show a complete quick example"
        }

        val architectureSource = file("media/diagrams/models-0001.svg")
        require(architectureSource.isFile) {
            "Architecture diagram must retain an editable source"
        }
        val architectureSvg = architectureSource.readText()
        require("backend-java" in architectureSvg && "models-backend-purejava" !in architectureSvg) {
            "Architecture diagram must use the current backend-java module name"
        }
        val architecturePng = file("media/diagrams/models-0001.png")
        val documentationArchitecturePng =
            file("docs/content/modules/ROOT/images/models-0001.png")
        require(architecturePng.readBytes().contentEquals(documentationArchitecturePng.readBytes())) {
            "README and documentation architecture diagrams must be identical"
        }

        val modelJarsGroup = listOf("org", "modeljars").joinToString(".")
        val modelJarsFacade = "Model" + "Jars"
        val frameworkPages =
            mapOf(
                "langchain4j.adoc" to "LangChain4j",
                "spring-ai.adoc" to "Spring AI",
                "spring-boot.adoc" to "Spring Boot"
            )
        val frameworkDocumentation =
            frameworkPages.mapValues { (page, title) ->
                val documentation = file("docs/content/modules/ROOT/pages/$page")
                require(documentation.isFile) {
                    "Documentation must provide a dedicated $title page"
                }
                require("xref:$page[$title]" in documentationNavigation) {
                    "Documentation navigation must link to the $title page"
                }
                documentation.readText()
            }
        require(!file("docs/content/modules/ROOT/pages/framework-integrations.adoc").exists()) {
            "Framework documentation must be split into individual framework pages"
        }
        require(
            frameworkDocumentation.values.none {
                "models.path" in it || "MODELS_MODEL_PATH" in it
            }
        ) {
            "Framework integration examples must resolve models through their marker JARs"
        }
        require(
            "roadmap.adoc" !in documentationNavigation &&
                !file("docs/content/modules/ROOT/pages/roadmap.adoc").exists()
        ) {
            "The documentation must not publish a Roadmap section"
        }

        val langChain4jGuide = frameworkDocumentation.getValue("langchain4j.adoc")
        listOf(
            "$modelJarsGroup:modeljars:{modeljars-version}",
            "$modelJarsGroup.catalog.Qwen3_0_6b_Q4_0.MODEL",
            "$modelJarsFacade.openRuntime(MODEL)",
            "runtime.chatTemplate()",
            "new ModelsChatModel(",
            "new ModelsStreamingChatModel(",
            "StreamingChatResponseHandler",
            "onPartialResponse",
            "onCompleteResponse",
            "onError",
            "stopSequences"
        ).forEach { example ->
            require(example in langChain4jGuide) {
                "LangChain4j guide is missing $example"
            }
        }

        val springAiGuide = frameworkDocumentation.getValue("spring-ai.adoc")
        listOf(
            "$modelJarsGroup:modeljars:{modeljars-version}",
            "$modelJarsGroup.catalog.Qwen3_0_6b_Q4_0.MODEL",
            "$modelJarsFacade.openRuntime(MODEL)",
            "runtime.chatTemplate()",
            "new ModelsSpringAiChatModel(",
            "model.stream(new Prompt(",
            "ChatOptions.builder()",
            "stopSequences",
            "subscriber thread"
        ).forEach { example ->
            require(example in springAiGuide) {
                "Spring AI guide is missing $example"
            }
        }

        val springBootGuide = frameworkDocumentation.getValue("spring-boot.adoc")
        listOf(
            "com.integrallis:models-spring-boot-starter:{models-version}",
            "com.integrallis:vectors-spring-boot-starter:{vectors-version}",
            "TextGenerationModel localModel()",
            "modelsChatModel",
            "stop-sequences"
        ).forEach { example ->
            require(example in springBootGuide) {
                "Spring Boot guide is missing $example"
            }
        }

        val vectorsGuide = file("docs/content/modules/ROOT/pages/vectors.adoc")
        require(vectorsGuide.isFile && "xref:vectors.adoc[Vectors]" in documentationNavigation) {
            "Documentation must provide a dedicated Vectors integration page"
        }
        require("new VectorCollectionEmbeddingSink(" in vectorsGuide.readText()) {
            "Vectors integration guide must show the Models embedding-storage bridge"
        }

        val ragGuide = file("docs/content/modules/ROOT/pages/rag.adoc").readText()
        listOf(
            "== Retrieval Validation",
            "== Answer Validation",
            "one retrieved document",
            "does not prove semantic or factual correctness",
            "GroundedAnswerPolicy.productionDefault()"
        ).forEach { requiredText ->
            require(requiredText in ragGuide) {
                "RAG validation guide is missing $requiredText"
            }
        }

        val landingPage = file("docs/landing/index.html").readText()
        val landingStyles = file("docs/landing/assets/css/landing.css").readText()
        val docsTheme = docsThemeFile.readText()
        require("backend-java" in landingPage && "backend-native" in landingPage) {
            "Landing page must describe both Models execution paths"
        }
        require("models-backend-java" !in landingPage) {
            "Landing page must use the canonical backend-java artifact name"
        }
        require("Java 25" in landingPage && "Vector API" in landingPage) {
            "Landing page must state the shared Java 25 and Vector API runtime"
        }
        require(
            "class=\"brand-mark\"" in landingPage &&
                "assets/images/integrallis-logo.png" in landingPage &&
                "class=\"version-pill\"" in landingPage
        ) {
            "Landing page navigation must show Integrallis branding and the release version"
        }
        require(
            "body::before" in landingStyles &&
                "linear-gradient(to right, var(--grid)" in landingStyles
        ) {
            "Landing page must retain the shared technical grid background"
        }
        require(".hero { min-height: auto; display:" in landingStyles) {
            "Landing hero must size to its content so the next section remains visible"
        }
        require(
            ".hero-logo { display: none; }" in landingStyles &&
                ".code-showcase .install-tabs { grid-template-columns: repeat(3" in landingStyles
        ) {
            "Landing hero must keep its three runtime choices compact on mobile"
        }
        require(
            landingPage.indexOf("class=\"code-showcase") in
                0 until landingPage.indexOf("</section>")
        ) {
            "Landing page hero must contain a quick usage example"
        }
        require(
            landingPage.windowed("class=\"footer-by\"".length)
                .count { it == "class=\"footer-by\"" } == 1
        ) {
            "Landing page must contain exactly one Integrallis footer credit"
        }
        require(
            ".body,\n  main {\n    width: 100vw;" in docsTheme &&
                "main > .content {\n    min-width: 0;\n    max-width: 100vw;" in docsTheme &&
                ".doc .listingblock > .content {\n    min-width: 0;\n    max-width: 100%;" in
                docsTheme &&
                ".doc .tablecontainer {\n    max-width: 100%;\n    overflow-x: auto;" in docsTheme
        ) {
            "Documentation content, code blocks, and tables must remain within mobile viewports"
        }
        require(
            "backend-apple" in landingPage &&
                "AppleFoundationModels.create()" in landingPage &&
                "apple-foundation-models.html" in landingPage
        ) {
            "Landing page must explain how Java applications use Apple Foundation Models"
        }

        val appleGuide =
            file("docs/content/modules/ROOT/pages/apple-foundation-models.adoc")
        require(appleGuide.isFile) {
            "Documentation must include an Apple Foundation Models usage guide"
        }
        val appleDocumentation = appleGuide.readText()
        listOf(
            "com.integrallis:backend-apple:",
            "AppleFoundationModels.create()",
            "availability()",
            "--enable-native-access=ALL-UNNAMED",
            "SystemLanguageModel",
            "new ModelsChatModel(client)",
            "new ModelsSpringAiChatModel(client)"
        ).forEach { requiredText ->
            require(requiredText in appleDocumentation) {
                "Apple Foundation Models guide is missing $requiredText"
            }
        }
        require(
            "xref:apple-foundation-models.adoc" in
                file("docs/content/modules/ROOT/nav.adoc").readText()
        ) {
            "Documentation navigation must link to the Apple Foundation Models guide"
        }

        val docsPackage = JsonSlurper().parse(docsPackageFile) as Map<*, *>
        val dependencies = docsPackage["dependencies"] as? Map<*, *> ?: emptyMap<Any, Any>()
        listOf("@antora/cli", "@antora/site-generator", "@antora/site-generator-default")
            .forEach { dependency ->
                require(dependencies[dependency] == "3.1.12") {
                    "$dependency must be pinned exactly to 3.1.12"
                }
            }
        val overrides = docsPackage["overrides"] as? Map<*, *> ?: emptyMap<Any, Any>()
        require(overrides["js-yaml"] == "4.3.0") {
            "Documentation dependencies must override js-yaml to 4.3.0"
        }
        require("args = ['ci']" in docsBuildFile.readText()) {
            "Documentation build must use npm ci"
        }
        require(":docs:build" in ciWorkflowFile.readText()) {
            "CI must execute the documentation build"
        }
        require(
            "test-notebooks.sh" in ciWorkflowFile.readText() &&
                "./docker-compose.sh" in ciWorkflowFile.readText()
        ) {
            "CI must execute Java notebooks through the credential-free Docker launcher"
        }
        require(":docs:build" in docsWorkflowFile.readText()) {
            "GitHub Pages workflow must execute the documentation build"
        }
        require(":docs:build" in releaseWorkflowFile.readText()) {
            "Release workflow must execute the documentation build"
        }
        require(
            "-PnotebookMode=release" in releaseWorkflowFile.readText() &&
                "test-notebooks.sh" in releaseWorkflowFile.readText() &&
                "./docker-compose.sh" in releaseWorkflowFile.readText()
        ) {
            "Release workflow must execute notebooks against the staged artifacts"
        }
        require(
            "-PmodelsNativeArtifactDirectory=native-release-artifacts" in
                releaseWorkflowFile.readText()
        ) {
            "Release workflow must aggregate every native platform before Maven staging"
        }
        require(
            "release-apple-foundation" in releaseWorkflowFile.readText() &&
                "-PmodelsAppleBridgeArtifactDirectory=apple-release-artifacts" in
                releaseWorkflowFile.readText()
        ) {
            "Release workflow must compile and bundle the Apple Foundation Models bridge"
        }
    }
}



tasks.register("verifyPerformanceClaims") {
    group = "verification"
    description =
        "Every Performance bullet in the current CHANGELOG section must cite a benchmark-results " +
            "directory whose README is measured here and names the previous release tag"

    doLast {
        // Fail closed. A gate that "skips" when it cannot find what it needs is how an unmeasured
        // "Measured improvement:" heading and a 1.31x regression described as a speedup both
        // reached a release candidate (#452, #457). Everything this reads is in the tree.
        val changelog = file("CHANGELOG.md")
        require(changelog.isFile) { "CHANGELOG.md is missing" }
        val lines = changelog.readLines()
        val headings = lines.withIndex().filter { it.value.startsWith("## [") }
        require(headings.size >= 2) {
            "CHANGELOG.md needs a current section and a previous release section to compare against"
        }
        // The current section is the first versioned one; [Unreleased] is skipped when empty.
        val sections = headings.filter { !it.value.startsWith("## [Unreleased]") }
        require(sections.size >= 2) { "CHANGELOG.md needs two released sections" }
        val current = sections[0]
        val previous = sections[1]
        val previousTag = "v" + previous.value.substringAfter("## [").substringBefore("]")
        val sectionEnd = headings.firstOrNull { it.index > current.index }?.index ?: lines.size
        val body = lines.subList(current.index, sectionEnd)
        val perfStart = body.indexOfFirst { it.trim() == "### Performance" }
        if (perfStart < 0) {
            logger.lifecycle("verifyPerformanceClaims: ${current.value.trim()} has no Performance section")
            return@doLast
        }
        val perfEnd = body.withIndex().firstOrNull { it.index > perfStart && it.value.startsWith("### ") }?.index ?: body.size
        val perf = body.subList(perfStart + 1, perfEnd)
        // One bullet = a "- " line plus its continuation lines.
        val bullets = mutableListOf<StringBuilder>()
        for (line in perf) {
            if (line.startsWith("- ")) bullets += StringBuilder(line)
            else if (bullets.isNotEmpty() && line.isNotBlank()) bullets.last().append(' ').append(line.trim())
        }
        require(bullets.isNotEmpty()) { "### Performance in ${current.value.trim()} has no bullets" }
        val artifactReference = Regex("""benchmark-results/([A-Za-z0-9._-]+)""")
        val failures = mutableListOf<String>()
        for (bullet in bullets) {
            val text = bullet.toString()
            val title = text.removePrefix("- ").substringBefore(".**").removePrefix("**").take(90)
            val references = artifactReference.findAll(text).map { it.groupValues[1] }.toSet()
            if (references.isEmpty()) {
                failures += "\"$title\": cites no benchmark-results/<dir> artifact"
                continue
            }
            for (dir in references) {
                val readme = file("benchmark-results/$dir/README.md")
                when {
                    !readme.isFile -> failures += "\"$title\": benchmark-results/$dir/README.md does not exist"
                    !readme.readText().contains("Measured here") ->
                        failures += "\"$title\": benchmark-results/$dir/README.md does not say it is measured here"
                    !readme.readText().contains(previousTag) ->
                        failures += "\"$title\": benchmark-results/$dir/README.md never names the previous release $previousTag; " +
                            "a performance claim is measured against the released tag, interleaved, or it is not measured"
                }
            }
        }
        if (failures.isNotEmpty()) {
            throw GradleException(
                "verifyPerformanceClaims: ${failures.size} Performance bullet(s) in ${current.value.trim()} " +
                    "are not backed by a measurement against $previousTag:\n  " + failures.joinToString("\n  ")
            )
        }
        logger.lifecycle(
            "verifyPerformanceClaims: ${bullets.size} Performance bullet(s) in ${current.value.trim()} each cite an " +
                "artifact measured against $previousTag"
        )
    }
}

tasks.named("check") {
    dependsOn("verifyLockfiles", "verifyPerformanceClaims")
}

tasks.register("complianceCheck") {
    group = "verification"
    description = "Run all compliance verification tasks"
    dependsOn(
        "verifySbom",
        "verifyGovernanceFiles",
        "verifyLockfiles",
        "verifyPublishingConfigured",
        "verifyArchitectureBoundaries",
        "verifyReleaseDependencies",
        "verifyStagedPublications",
        "verifyReproducibleBuild",
        "verifyGithubWorkflows",
        "verifyNotebooks",
        "verifyReleaseMetadata",
        "verifyDocumentation",
        "verifyPerformanceClaims"
    )
}

tasks.register<Sync>("prepareNotebookClasspath") {
    group = "documentation"
    description = "Prepare the JJava runtime classpath from source or released artifacts"

    val selectedMode = notebookMode.map(String::lowercase)
    val selectedClasspath =
        when (selectedMode.get()) {
            "source" -> notebookSourceClasspath
            "release" -> notebookReleaseClasspath
            else ->
                throw GradleException(
                    "Unsupported notebookMode '${notebookMode.get()}'; expected source or release"
                )
        }

    from(selectedClasspath)
    into(layout.buildDirectory.dir("notebooks/classpath"))
    duplicatesStrategy = DuplicatesStrategy.FAIL
    inputs.property("notebookMode", selectedMode)
    inputs.property("notebookVersion", notebookVersion)
    inputs.property("notebookRepository", notebookRepositoryUrl.orElse(""))

    doLast {
        val details =
            if (selectedMode.get() == "release") {
                "com.integrallis ${notebookVersion.get()}"
            } else {
                "current project sources"
            }
        println("  Notebook classpath: ${destinationDir.absolutePath}")
        println("  Dependency mode: $details")
    }
}

tasks.wrapper {
    gradleVersion = "9.4.1"
    distributionType = Wrapper.DistributionType.ALL
}

val cleanCollectedJavadocs by tasks.registering(Delete::class) {
    description = "Remove stale Javadocs before collecting the published API"
    group = "documentation"
    delete(layout.buildDirectory.dir("docs/javadoc"))
}

// Aggregated Javadoc generation
tasks.register<Javadoc>("aggregateJavadoc") {
    description = "Generate aggregated Javadoc for all library modules"
    group = "documentation"
    dependsOn(cleanCollectedJavadocs)
    javadocTool.set(
        javaToolchains.javadocToolFor {
            languageVersion = JavaLanguageVersion.of(25)
        }
    )

    val libProjects = publishedProjects.filter { it.name != "models" }
    libProjects.forEach { proj ->
        dependsOn(proj.tasks.named("compileJava"))
        source(proj.the<SourceSetContainer>()["main"].allJava)
        classpath += files(proj.the<SourceSetContainer>()["main"].compileClasspath)
    }
    setDestinationDir(layout.buildDirectory.dir("docs/javadoc/aggregate").get().asFile)

    (options as StandardJavadocDocletOptions).apply {
        title = "Models ${project.version} API"
        windowTitle = "Models ${project.version}"
        author(true)
        version(true)
        use(true)
        splitIndex(true)
        links("https://docs.oracle.com/en/java/javase/25/docs/api/")
        addStringOption("Xdoclint:-missing", "-quiet")
        addStringOption("-add-modules", "jdk.incubator.vector")
    }

    isFailOnError = true
}

val perModuleJavadocCopies =
    publishedProjects
        .filter { it.name != "models" }
        .map { proj ->
            tasks.register<Sync>("copyJavadoc_${proj.name}") {
                description = "Collects ${proj.name} Javadoc into the documentation tree"
                group = "documentation"
                dependsOn(cleanCollectedJavadocs)
                from(proj.tasks.named<Javadoc>("javadoc"))
                into(layout.buildDirectory.dir("docs/javadoc/modules/${proj.name}"))
            }
        }

tasks.register("generateModuleJavadocs") {
    description = "Generate Javadoc for individual published modules"
    group = "documentation"
    dependsOn(perModuleJavadocCopies)
}

// Validate released upstream jars and published consumer graphs, not sibling checkouts.
extra["javaAIFamily"] = "models"
extra["javaAIReleaseVersions"] = mapOf(
    "vectors" to providers.gradleProperty("vectorsVersion").get(),
    "models" to project.version.toString()
)
extra["javaAIPublishedProjects"] = publishedProjects
apply(from = "gradle/dependency-policy.gradle")
tasks.named("verifyReleaseDependencies") { dependsOn("verifyResolvedDependencyChain", "verifySharedDependencyPolicy") }
tasks.register<Exec>("verifyPublishedConsumerGraph") {
    group = "verification"
    description = "Consume every staged publication through clean Maven and Gradle projects"
    dependsOn("verifyReleaseTrain", "verifyStagedPublications")
    commandLine("python3", "scripts/verify-maven-runtime.py", "--repository", "build/staging-deploy")
}
tasks.named("complianceCheck") { dependsOn("verifyPublishedConsumerGraph") }

// Structural checks preserve the distinction between registered shims and demonstrated necessity.
tasks.register<Exec>("testNativeShimEvidence") {
    group = "verification"
    description = "Reject missing, stale, or unexecuted native shim proof records"
    commandLine("python3", "scripts/test-native-shim-evidence.py")
}
tasks.register<Exec>("verifyNativeShimEvidence") {
    group = "verification"
    description = "Check native capability/export coverage and retain the outstanding proof checklist"
    dependsOn("testNativeShimEvidence")
    commandLine("python3", "scripts/verify-native-shim-evidence.py", "--output", "build/reports/native-shims/inventory.json")
}
tasks.register<Exec>("verifyNativeShimCampaignComplete") {
    group = "verification"
    description = "Require every registered operation to have completed its proof or retirement"
    dependsOn("verifyNativeShimEvidence")
    commandLine("python3", "scripts/verify-native-shim-evidence.py", "--require-complete")
}
tasks.named("complianceCheck") { dependsOn("verifyNativeShimEvidence") }
