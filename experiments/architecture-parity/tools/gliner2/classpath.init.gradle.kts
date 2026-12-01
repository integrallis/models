// Prints :backend-native's runtime classpath (its jar, its project dependencies' jars and the
// external jars) so the Models arm runs the production loader exactly as an application would.
allprojects {
    if (path == ":backend-native") {
        tasks.register("printGlinerParityClasspath") {
            val runtime = configurations.getByName("runtimeClasspath")
            dependsOn("jar", "nativePlatformJar", runtime) // runtime: builds the project jars
            val jar = tasks.named<org.gradle.api.tasks.bundling.AbstractArchiveTask>("jar").flatMap { it.archiveFile }
            val nativeJar = tasks.named<org.gradle.api.tasks.bundling.AbstractArchiveTask>("nativePlatformJar").flatMap { it.archiveFile }
            doLast {
                val entries = listOf(jar.get().asFile, nativeJar.get().asFile) + runtime.files
                println("GLINER_PARITY_CLASSPATH=" + entries.joinToString(java.io.File.pathSeparator))
            }
        }
    }
}
