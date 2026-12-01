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
package com.integrallis.models.bench;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.net.URISyntaxException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.CodeSource;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.TimeUnit;

/**
 * Where a measurement came from, and the refusal to take one from an unidentifiable tree (#477).
 *
 * <p>A measuring command calls {@link #requireMeasurable} before it loads anything: it finds the
 * git work tree the harness was built from (the tree holding this class's code source, else the
 * working directory; {@code -Dmodels.bench.sourceTree=DIR} names it explicitly), records its {@code
 * HEAD} and whether it has uncommitted or untracked changes, and refuses a dirty tree, or a tree it
 * cannot find, unless the command was given {@code --allow-dirty}. A number taken from a tree that
 * is not the commit it names is not reproducible from that commit.
 *
 * <p>Every such run writes a {@link Meta} record beside its results: the source revision, the
 * command and its arguments, the JDK and JVM arguments, the host (CPU, physical and logical cores,
 * CPU feature flags, memory, OS build, load average at the start), and the digest of every model
 * the run read. It replaces the hand-written {@code machine.txt} files earlier evidence carried.
 */
final class RunProvenance {

  static final int SCHEMA_VERSION = 1;
  static final String ALLOW_DIRTY = "--allow-dirty";
  static final String SOURCE_TREE_PROPERTY = "models.bench.sourceTree";

  private RunProvenance() {}

  /** Command-line arguments with {@code --allow-dirty} taken out. */
  record Arguments(List<String> remaining, boolean allowDirty) {
    Arguments {
      remaining = List.copyOf(remaining);
    }

    String[] array() {
      return remaining.toArray(String[]::new);
    }
  }

  /** The source revision a run measured. {@code dirty} is null when no work tree was found. */
  record Source(String workTree, String revision, Boolean dirty, List<String> changes) {
    Source {
      changes = List.copyOf(changes);
    }
  }

  /** A model file a run read. */
  record ModelDigest(String path, String sha256, long sizeBytes) {}

  /** What {@code machine.txt} used to hold, plus what the JVM itself was given. */
  record Machine(
      String osBuild,
      int physicalCores,
      int logicalProcessors,
      String cpuFlags,
      double loadAverageAtStart,
      String javaRuntimeVersion,
      String javaVmVersion,
      List<String> jvmArguments) {
    Machine {
      jvmArguments = List.copyOf(jvmArguments);
    }
  }

  /** The per-run record written beside a run's results. */
  record Meta(
      int schemaVersion,
      String createdAt,
      String command,
      List<String> arguments,
      boolean allowDirty,
      Source source,
      BenchmarkEnvironment environment,
      Machine machine,
      List<ModelDigest> models) {
    Meta {
      arguments = List.copyOf(arguments);
      models = List.copyOf(models);
    }
  }

  /** Splits {@code --allow-dirty} (a bare flag, anywhere) from the other arguments. */
  static Arguments arguments(String[] args) {
    List<String> remaining = new ArrayList<>();
    boolean allowDirty = false;
    for (String arg : args) {
      if (ALLOW_DIRTY.equals(arg)) {
        allowDirty = true;
      } else {
        remaining.add(arg);
      }
    }
    return new Arguments(remaining, allowDirty);
  }

  /**
   * A measuring command's provenance, taken before it loads anything: its arguments without {@code
   * --allow-dirty}, and the source tree it was checked against. {@link #record} writes the meta
   * record beside the result once the result exists.
   */
  static final class Run {
    private final String command;
    private final List<String> originalArguments;
    private final Arguments arguments;
    private final Source source;

    private Run(String command, String[] args, Arguments arguments, Source source) {
      this.command = command;
      this.originalArguments = List.of(args);
      this.arguments = arguments;
      this.source = source;
    }

    /** The command's own arguments, {@code --allow-dirty} removed. */
    String[] arguments() {
      return arguments.array();
    }

    boolean allowDirty() {
      return arguments.allowDirty();
    }

    Source source() {
      return source;
    }

    /** Writes the meta record for {@code result}, digesting each model file that exists. */
    Path record(Path result, List<Path> models) throws IOException {
      List<ModelDigest> digests = new ArrayList<>();
      for (Path model : models) {
        if (model != null && Files.isRegularFile(model)) {
          digests.add(digest(model));
        }
      }
      return recordDigests(result, digests);
    }

    /** Writes the meta record for {@code result} with digests the command already computed. */
    Path recordDigests(Path result, List<ModelDigest> models) throws IOException {
      Path meta =
          write(
              result,
              RunProvenance.meta(
                  command, originalArguments, arguments.allowDirty(), source, models));
      System.out.println("meta: " + meta.toAbsolutePath());
      return meta;
    }
  }

  /**
   * Starts a measuring command: splits off {@code --allow-dirty} and refuses a dirty or
   * unidentifiable tree unless it was given.
   *
   * @throws IllegalStateException when the tree is dirty or not found and the flag is absent
   */
  static Run begin(String command, String[] args) {
    Arguments arguments = arguments(args);
    Source source = requireMeasurable(arguments.allowDirty());
    return new Run(command, args, arguments, source);
  }

  /**
   * The source this harness runs from, refusing a dirty or unidentifiable tree unless allowed.
   *
   * @throws IllegalStateException when the tree is dirty or not found and {@code allowDirty} is
   *     false
   */
  static Source requireMeasurable(boolean allowDirty) {
    Source source = locate();
    return check(source, allowDirty);
  }

  static Source check(Source source, boolean allowDirty) {
    if (allowDirty) {
      return source;
    }
    if (source.dirty() == null) {
      throw new IllegalStateException(
          "cannot identify the source tree of this harness (no git work tree at the code source"
              + " or the working directory). Run from a checkout, name it with -D"
              + SOURCE_TREE_PROPERTY
              + "=DIR, or pass "
              + ALLOW_DIRTY
              + " to record the run as unverifiable.");
    }
    if (source.dirty()) {
      throw new IllegalStateException(
          "refusing to measure a dirty tree: "
              + source.workTree()
              + " at "
              + source.revision()
              + " has uncommitted or untracked changes "
              + source.changes()
              + ". A result from it is not reproducible from the commit it would name. Commit"
              + " or stash the changes, or pass "
              + ALLOW_DIRTY
              + " to record the run as dirty.");
    }
    return source;
  }

  static Source locate() {
    String configured = System.getProperty(SOURCE_TREE_PROPERTY);
    if (configured != null && !configured.isBlank()) {
      return inspect(Path.of(configured));
    }
    for (Path start : candidateStarts()) {
      Source source = inspect(start);
      if (source.dirty() != null) {
        return source;
      }
    }
    return new Source(null, null, null, List.of());
  }

  private static List<Path> candidateStarts() {
    List<Path> starts = new ArrayList<>();
    CodeSource codeSource = RunProvenance.class.getProtectionDomain().getCodeSource();
    if (codeSource != null && codeSource.getLocation() != null) {
      try {
        Path location = Path.of(codeSource.getLocation().toURI());
        Path start = Files.isDirectory(location) ? location : location.getParent();
        if (start != null) {
          starts.add(start);
        }
      } catch (URISyntaxException | IllegalArgumentException ignored) {
        // Not a file location: fall back to the working directory.
      }
    }
    starts.add(Path.of("").toAbsolutePath());
    return starts;
  }

  /** The git state of the work tree containing {@code start}. */
  static Source inspect(Path start) {
    if (start == null || !Files.isDirectory(start)) {
      return new Source(null, null, null, List.of());
    }
    String top = git(start, "rev-parse", "--show-toplevel");
    if (top == null) {
      return new Source(null, null, null, List.of());
    }
    Path workTree = Path.of(top.trim());
    String revision = git(workTree, "rev-parse", "HEAD");
    String status = git(workTree, "status", "--porcelain", "--untracked-files=normal");
    if (revision == null || status == null) {
      return new Source(workTree.toString(), null, null, List.of());
    }
    List<String> changes =
        status.lines().filter(line -> !line.isBlank()).limit(20).map(String::trim).toList();
    return new Source(workTree.toString(), revision.trim(), !changes.isEmpty(), changes);
  }

  private static String git(Path directory, String... arguments) {
    List<String> command = new ArrayList<>(List.of("git", "-C", directory.toString()));
    command.addAll(Arrays.asList(arguments));
    return run(command);
  }

  static Meta meta(
      String command,
      List<String> arguments,
      boolean allowDirty,
      Source source,
      List<ModelDigest> models) {
    return new Meta(
        SCHEMA_VERSION,
        Instant.now().toString(),
        command,
        arguments,
        allowDirty,
        source,
        BenchmarkEnvironment.capture(),
        captureMachine(),
        models);
  }

  /** The digest of a model file the run reads. */
  static ModelDigest digest(Path model) throws IOException {
    return new ModelDigest(
        model.toAbsolutePath().toString(), Hashing.sha256(model), Files.size(model));
  }

  /**
   * Where the meta record of a result goes: {@code DIR/meta.json} for a directory result, {@code
   * name.meta.json} beside a {@code name.json} file result, {@code name.meta.json} otherwise.
   */
  static Path metaPath(Path result) {
    if (Files.isDirectory(result)) {
      return result.resolve("meta.json");
    }
    Path fileName = result.getFileName();
    if (fileName == null) {
      throw new IllegalArgumentException("a result path needs a file name: " + result);
    }
    String name = fileName.toString();
    String stem = name.endsWith(".json") ? name.substring(0, name.length() - 5) : name;
    return result.resolveSibling(stem + ".meta.json");
  }

  static Path write(Path result, Meta meta) throws IOException {
    Path target = metaPath(result);
    Path parent = target.toAbsolutePath().getParent();
    if (parent != null) {
      Files.createDirectories(parent);
    }
    new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT).writeValue(target.toFile(), meta);
    return target;
  }

  static Machine captureMachine() {
    boolean mac = System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("mac");
    String osBuild;
    int physicalCores;
    String cpuFlags;
    if (mac) {
      osBuild = trimmed(run(List.of("sw_vers", "-buildVersion")));
      physicalCores = parseInt(run(List.of("sysctl", "-n", "hw.physicalcpu")));
      String features = trimmed(run(List.of("sysctl", "-n", "machdep.cpu.features")));
      String leaf7 = trimmed(run(List.of("sysctl", "-n", "machdep.cpu.leaf7_features")));
      // Apple silicon reports no machdep.cpu feature strings; the architecture field then says it.
      String joined = String.join(" ", features, leaf7).trim();
      cpuFlags = joined.isEmpty() ? "unknown" : joined;
    } else {
      osBuild = linuxPrettyName();
      List<String> cpuInfo = readLines(Path.of("/proc/cpuinfo"));
      physicalCores = linuxPhysicalCores(cpuInfo);
      cpuFlags =
          cpuInfo.stream()
              .filter(line -> line.startsWith("flags") || line.startsWith("Features"))
              .map(line -> line.substring(line.indexOf(':') + 1).trim())
              .findFirst()
              .orElse("unknown");
    }
    return new Machine(
        osBuild.isEmpty() ? "unknown" : osBuild,
        physicalCores,
        Runtime.getRuntime().availableProcessors(),
        cpuFlags,
        ManagementFactory.getOperatingSystemMXBean().getSystemLoadAverage(),
        System.getProperty("java.runtime.version"),
        System.getProperty("java.vm.version"),
        ManagementFactory.getRuntimeMXBean().getInputArguments());
  }

  /** Distinct (physical id, core id) pairs; 0 when the file does not say. */
  static int linuxPhysicalCores(List<String> cpuInfo) {
    Set<String> cores = new HashSet<>();
    String physical = "0";
    for (String line : cpuInfo) {
      int colon = line.indexOf(':');
      if (colon < 0) {
        continue;
      }
      String key = line.substring(0, colon).trim();
      String value = line.substring(colon + 1).trim();
      if (key.equals("physical id")) {
        physical = value;
      } else if (key.equals("core id")) {
        cores.add(physical + ":" + value);
      }
    }
    return cores.size();
  }

  private static String linuxPrettyName() {
    return readLines(Path.of("/etc/os-release")).stream()
        .filter(line -> line.startsWith("PRETTY_NAME="))
        .map(line -> line.substring("PRETTY_NAME=".length()).replace("\"", ""))
        .findFirst()
        .orElse("");
  }

  private static List<String> readLines(Path path) {
    try {
      return Files.isRegularFile(path)
          ? Files.readAllLines(path, StandardCharsets.UTF_8)
          : List.of();
    } catch (IOException ignored) {
      return List.of();
    }
  }

  private static String trimmed(String value) {
    return value == null ? "" : value.trim();
  }

  private static int parseInt(String value) {
    try {
      return value == null ? 0 : Integer.parseInt(value.trim());
    } catch (NumberFormatException ignored) {
      return 0;
    }
  }

  /** Runs a short command; its standard output on exit status 0, else null. */
  private static String run(List<String> command) {
    try {
      Process process =
          new ProcessBuilder(command).redirectError(ProcessBuilder.Redirect.DISCARD).start();
      byte[] output = process.getInputStream().readAllBytes();
      if (!process.waitFor(30, TimeUnit.SECONDS)) {
        process.destroyForcibly();
        return null;
      }
      return process.exitValue() == 0 ? new String(output, StandardCharsets.UTF_8) : null;
    } catch (IOException ignored) {
      return null;
    } catch (InterruptedException interrupted) {
      Thread.currentThread().interrupt();
      return null;
    }
  }
}
