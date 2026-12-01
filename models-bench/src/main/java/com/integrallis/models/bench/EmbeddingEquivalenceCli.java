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
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.integrallis.models.api.Pooling;
import com.integrallis.models.backend.purejava.GgufEmbeddingBackend;
import com.integrallis.models.backend.purejava.PureJavaBackend;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Tests that this runtime produces the same vectors as a reference implementation.
 *
 * <p>Embeds eight pinned probes — single token, long input, non-Latin script, code, rare tokens,
 * ordinary prose — and compares the vectors against ones a pinned reference build produced from the
 * same model bytes. Runs in seconds because the reference side is committed.
 *
 * <p>The claim rests on the reference being an independent implementation.
 *
 * <pre>{@code
 * ./gradlew :models-bench:run --args="embedding-equivalence --model /path/to/model.gguf"
 * }</pre>
 */
public final class EmbeddingEquivalenceCli {

  private static final int PASS = 0;
  private static final int FAIL = 1;
  private static final int USAGE = 2;

  private EmbeddingEquivalenceCli() {}

  /**
   * Runs the gate.
   *
   * @param arguments {@code --model <path>}, optionally {@code --report <path>}, and optionally
   *     {@code --probes <path> --reference <path>} to compare a caller's probe file against the
   *     reference generated from it instead of the committed pair
   * @return zero when the runtime reproduced the reference, non-zero otherwise
   * @throws IOException if the artifact or report path cannot be read or written
   */
  public static int run(String[] arguments) throws IOException {
    RunProvenance.Run provenance = RunProvenance.begin("embedding-equivalence", arguments);
    String[] args = provenance.arguments();
    Path artifact = null;
    Path report = null;
    Path probeFile = null;
    Path referenceFile = null;
    for (int index = 0; index < args.length; index++) {
      try {
        switch (args[index]) {
          case "--model" -> artifact = Path.of(requireValue(args, ++index, "--model"));
          case "--report" -> report = Path.of(requireValue(args, ++index, "--report"));
          case "--probes" -> probeFile = Path.of(requireValue(args, ++index, "--probes"));
          case "--reference" -> referenceFile = Path.of(requireValue(args, ++index, "--reference"));
          default -> {
            return usage("unknown argument: " + args[index]);
          }
        }
      } catch (IllegalArgumentException malformed) {
        // A misspelled flag or a shell expansion that produced nothing is a usage problem, and
        // should read as one rather than as a stack trace.
        return usage(malformed.getMessage());
      }
    }
    if (artifact == null) {
      return usage("--model is required");
    }
    if (!Files.isRegularFile(artifact)) {
      return usage("artifact does not exist: " + artifact);
    }

    if ((probeFile == null) != (referenceFile == null)) {
      return usage("--probes and --reference must be given together");
    }
    // A caller's probe file and the reference generated from it, or the committed pair. Either
    // way the reference must name both digests below, or nothing is compared.
    String probesRaw =
        probeFile == null
            ? EmbeddingEquivalence.loadProbesRaw()
            : Files.readString(probeFile, StandardCharsets.UTF_8);
    List<String> probes = probesRaw.lines().filter(line -> !line.isEmpty()).toList();

    // The reference is chosen by artifact digest, so a model can only ever be compared against
    // vectors generated from its own exact bytes.
    String artifactSha256 = Hashing.sha256(artifact);
    EmbeddingEquivalence.Reference reference =
        referenceFile == null
            ? EmbeddingEquivalence.referenceFor(artifactSha256).orElse(null)
            : EmbeddingEquivalence.parseReference(
                Files.readString(referenceFile, StandardCharsets.UTF_8), referenceFile.toString());
    if (reference != null && !reference.artifactSha256().equalsIgnoreCase(artifactSha256)) {
      return usage(
          "the reference was generated from other bytes"
              + System.lineSeparator()
              + "  artifact  "
              + artifactSha256
              + System.lineSeparator()
              + "  reference "
              + reference.artifactSha256());
    }
    if (reference == null) {
      return usage(
          "no committed reference matches this artifact"
              + System.lineSeparator()
              + "  artifact "
              + artifactSha256
              + System.lineSeparator()
              + "  generate one, see embedding-equivalence/README.md");
    }
    String probeSetSha256 = EmbeddingEquivalence.sha256(probesRaw);
    if (!probeSetSha256.equals(reference.probeSetSha256())) {
      return usage(
          "probe set has changed since the reference was generated; regenerate it (see"
              + " embedding-equivalence/README.md)");
    }

    List<float[]> measured = new ArrayList<>(probes.size());
    List<Double> millis = new ArrayList<>(probes.size());
    List<int[]> tokenIds = new ArrayList<>(probes.size());
    long start = System.nanoTime();
    try (PureJavaBackend backend = PureJavaBackend.load(artifact, GgufBatchedMatrixKernel.none());
        GgufEmbeddingBackend embedding =
            requestedPooling(GgufEmbeddingBackend.builder(backend), backend, reference)
                .normalize(reference.normalized())
                .build()) {
      if (embedding.dimension() != reference.embeddingDimension()) {
        System.err.printf(
            "dimension mismatch: reference is %d, backend reports %d%n",
            reference.embeddingDimension(), embedding.dimension());
        return FAIL;
      }
      for (String probe : probes) {
        tokenIds.add(backend.tokenizer().encode(probe));
        long probeStart = System.nanoTime();
        measured.add(embedding.embed(probe));
        millis.add((System.nanoTime() - probeStart) / 1_000_000.0);
      }
    }
    double elapsedSeconds = (System.nanoTime() - start) / 1_000_000_000.0;

    EmbeddingEquivalence.Result result =
        EmbeddingEquivalence.compare(reference.vectors(), measured, reference.normalized());

    printSummary(reference, probes, result, elapsedSeconds);
    if (report != null) {
      write(
          report,
          buildReport(
              reference, probes, result, artifact, artifactSha256, millis, measured, tokenIds));
      System.out.println("report: " + report.toAbsolutePath());
      provenance.record(report, List.of(artifact));
    }
    return result.passed() ? PASS : FAIL;
  }

  /**
   * Applies the reference's pooling only where pooling is the caller's to choose.
   *
   * <p>An encoder reads its pooling from its own metadata and rejects being told otherwise. That
   * still leaves the reference honest: the oracle read the same metadata, so a disagreement would
   * show up as vectors that do not match rather than as a setting quietly overridden.
   */
  private static GgufEmbeddingBackend.Builder requestedPooling(
      GgufEmbeddingBackend.Builder builder,
      PureJavaBackend backend,
      EmbeddingEquivalence.Reference reference) {
    return backend.supportsSequenceEmbedding()
        ? builder
        : builder.pooling(pooling(reference.pooling()));
  }

  private static void printSummary(
      EmbeddingEquivalence.Reference reference,
      List<String> probes,
      EmbeddingEquivalence.Result result,
      double elapsedSeconds) {
    System.out.printf(
        "%s vs %s %s | %d probes | %s pooling, dim %d%n",
        reference.model(),
        reference.oracleBackend(),
        reference.oracleVersion(),
        probes.size(),
        reference.pooling(),
        reference.embeddingDimension());
    for (int probe = 0; probe < probes.size(); probe++) {
      String text = probes.get(probe);
      System.out.printf(
          "  %.7f  %s%n",
          result.cosines().get(probe), text.length() <= 56 ? text : text.substring(0, 53) + "...");
    }
    System.out.printf(
        "min %.7f  mean %.7f  max component delta %.6f  floor %.4f%n",
        result.minimumCosine(),
        result.meanCosine(),
        result.maxComponentDelta(),
        EmbeddingEquivalence.MINIMUM_COSINE);
    if (reference.normalized()) {
      System.out.printf(
          "unit length: %s (max deviation %.2e, floor %.0e)%n",
          result.normalizationHeld() ? "held" : "BROKEN",
          result.maxNormDeviation(),
          EmbeddingEquivalence.MAX_NORM_DEVIATION);
    }
    System.out.printf(
        "%s in %.1fs%n", result.passed() ? "REPRODUCED" : "NOT REPRODUCED", elapsedSeconds);
  }

  private static ObjectNode buildReport(
      EmbeddingEquivalence.Reference reference,
      List<String> probes,
      EmbeddingEquivalence.Result result,
      Path artifact,
      String artifactSha256,
      List<Double> millis,
      List<float[]> measured,
      List<int[]> tokenIds)
      throws IOException {
    ObjectMapper mapper = new ObjectMapper();
    ObjectNode root = mapper.createObjectNode();
    root.put("workload", "oracle-equivalence-v1");
    root.put("model", reference.model());
    root.put("backend", "pure-java");
    root.put("artifactSha256", artifactSha256);
    root.put("artifactSizeBytes", Files.size(artifact));
    root.put("probeSetSha256", reference.probeSetSha256());
    root.put("probes", probes.size());
    root.put("embeddingDimension", reference.embeddingDimension());
    root.put("pooling", reference.pooling());
    root.put("normalized", reference.normalized());
    root.put("oracleBackend", reference.oracleBackend());
    root.put("oracleVersion", reference.oracleVersion());
    root.put("minimumOracleCosine", result.minimumCosine());
    root.put("meanOracleCosine", result.meanCosine());
    root.put("maxComponentDelta", result.maxComponentDelta());
    root.put("maxNormDeviation", result.maxNormDeviation());
    root.put("minimumOracleCosineFloor", EmbeddingEquivalence.MINIMUM_COSINE);
    root.put("maxNormDeviationFloor", EmbeddingEquivalence.MAX_NORM_DEVIATION);
    root.put("normalizationHeld", result.normalizationHeld());
    root.put("qualified", result.passed());

    // Raw per-probe timings, not percentiles. Eight samples cannot support a p95, and dressing
    // them up as one invites reading a throughput claim into evidence that carries none.
    ArrayNode perProbe = root.putArray("perProbe");
    for (int probe = 0; probe < probes.size(); probe++) {
      ObjectNode entry = perProbe.addObject();
      entry.put("probe", probes.get(probe));
      entry.put("cosine", result.cosines().get(probe));
      entry.put("embedMillis", millis.get(probe));
      entry.set("tokenIds", mapper.valueToTree(tokenIds.get(probe)));
      entry.set("vector", mapper.valueToTree(measured.get(probe)));
    }

    root.set("environment", mapper.valueToTree(BenchmarkEnvironment.capture()));
    return root;
  }

  private static void write(Path report, ObjectNode node) throws IOException {
    Path parent = report.toAbsolutePath().getParent();
    if (parent != null) {
      Files.createDirectories(parent);
    }
    ObjectMapper mapper = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);
    Files.writeString(report, mapper.writeValueAsString(node) + System.lineSeparator());
  }

  private static Pooling pooling(String value) {
    return switch (value) {
      case "last-token" -> Pooling.LAST_TOKEN;
      case "mean" -> Pooling.MEAN;
      case "cls" -> Pooling.CLS;
      default -> throw new IllegalArgumentException("unsupported pooling: " + value);
    };
  }

  private static int usage(String problem) {
    System.err.println(problem);
    System.err.println(
        "usage: embedding-equivalence --model <artifact.gguf> [--report <out.json>]"
            + " [--probes <probes.txt> --reference <reference.json>]");
    return USAGE;
  }

  private static String requireValue(String[] args, int index, String flag) {
    if (index >= args.length) {
      throw new IllegalArgumentException(flag + " requires a value");
    }
    return args[index];
  }

  /**
   * Entry point for running the gate directly.
   *
   * @param args see {@link #run(String[])}
   * @throws IOException if the artifact or report path cannot be read or written
   */
  public static void main(String[] args) throws IOException {
    System.exit(run(Arrays.copyOf(args, args.length)));
  }
}
