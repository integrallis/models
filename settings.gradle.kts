pluginManagement {
    repositories {
        // Google's mirror of Maven Central first (#517): hosted runners are rate-limited by Central
        // (HTTP 429), and Gradle treats a repository that fails its retries as fatal rather than
        // falling through. A mirror miss is a 404, which does fall through to the sources below.
        maven {
            name = "mavenCentralMirror"
            url = uri("https://maven-central.storage-download.googleapis.com/maven2/")
        }
        gradlePluginPortal()
        mavenCentral()
    }
}

rootProject.name = "models"

// --- Core ---
include("models-api")
include("models-runtime")
include("models")
include("models-rag")
include("models-semantic-order")
include("models-router")
include("models-decisions")

// --- Backends ---
include("backend-java")
include("models-backend-onnx")
include("backend-native")
include("backend-cuda")
include("backend-apple")
project(":backend-apple").projectDir = file("models-backend-apple")

// --- Framework adapters ---
include("models-spring-ai")
include("models-spring-boot-starter")
include("models-langchain4j")
include("models-quarkus")
include("models-semantic-kernel")
include("models-tinystruct")

// --- Bridges ---
include("models-embedding")
include("models-audio")

// --- Testing & benchmarks ---
include("models-test")
include("models-bench")
include("models-accelerator-bench")
include("models-rag-bench")
include("docs")

// Enable build cache
buildCache {
    local {
        isEnabled = true
    }
}
