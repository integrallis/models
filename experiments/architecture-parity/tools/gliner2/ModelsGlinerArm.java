import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonGenerator;
import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import com.integrallis.models.backend.nativekernel.RustGlinerClassificationModel;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;

/**
 * Models arm of the GLiNER2 row. Adapted from experiments/gliner25-decide/GlinerWorker.java: the
 * same production loader, RustGlinerClassificationModel.load, here with default native discovery
 * (BundledNativeKernelLibrary), i.e. the route an application takes.
 *
 * <p>Models' only GLiNER2 surface is SchemaClassificationModel (classify); it has no entity/span
 * extraction API, so even a successful load could not answer the span cases. This worker records
 * the load outcome and, for every case, why no spans were produced. It never fabricates spans.
 *
 * <p>Arguments: snapshot directory, snapshot.json, cases.jsonl, output JSONL.
 */
public class ModelsGlinerArm {
  public static void main(String[] args) throws Exception {
    Path snapshot = Path.of(args[0]);
    var factory = new JsonFactory();
    String revision = null;
    int verified = -1;
    try (JsonParser p = factory.createParser(Path.of(args[1]).toFile())) {
      String path = null;
      String sha = null;
      long size = -1;
      while (p.nextToken() != null) {
        if (p.currentToken() == JsonToken.FIELD_NAME) {
          String key = p.currentName();
          p.nextToken();
          switch (key) {
            case "revision" -> revision = p.getText();
            case "path" -> path = p.getText();
            case "sha256" -> sha = p.getText();
            case "sizeBytes" -> size = p.getLongValue();
            case "files" -> verified = 0; // descend into the array: each object is one file
            default -> p.skipChildren();
          }
        } else if (p.currentToken() == JsonToken.END_OBJECT && path != null) {
          Path file = snapshot.resolve(path);
          if (Files.size(file) != size || !digest(file).equals(sha)) {
            throw new IllegalStateException("snapshot identity mismatch: " + file);
          }
          path = null;
          verified++;
        }
      }
    }
    if (verified < 1) {
      throw new IllegalStateException("snapshot manifest lists no files");
    }
    List<String> ids = new ArrayList<>();
    for (String line : Files.readAllLines(Path.of(args[2]), StandardCharsets.UTF_8)) {
      if (line.isBlank()) {
        continue;
      }
      try (JsonParser p = factory.createParser(line)) {
        p.nextToken();
        while (p.nextToken() == JsonToken.FIELD_NAME) {
          String key = p.currentName();
          p.nextToken();
          if (key.equals("id")) {
            ids.add(p.getText());
            break;
          }
          p.skipChildren();
        }
      }
    }
    String loadError = null;
    String loadStack = null;
    try (var model = RustGlinerClassificationModel.load(snapshot)) {
      loadError = null;
    } catch (Exception | Error failure) {
      loadError = failure.toString();
      var trace = new StringWriter();
      failure.printStackTrace(new PrintWriter(trace));
      loadStack = trace.toString();
    }
    String noSpanApi =
        "Models has no GLiNER2 entity/span extraction API; its only GLiNER2 surface is"
            + " SchemaClassificationModel.classify";
    try (var out = Files.newBufferedWriter(Path.of(args[3]), StandardCharsets.UTF_8);
        JsonGenerator g = factory.createGenerator(out)) {
      g.setRootValueSeparator(new com.fasterxml.jackson.core.io.SerializedString("\n"));
      g.writeStartObject();
      g.writeStringField("type", "ready");
      g.writeStringField("backend", "models-rust-ffm-gliner");
      g.writeStringField("loader", "RustGlinerClassificationModel.load(Path)");
      g.writeStringField("snapshotRevision", revision);
      g.writeNumberField("snapshotFilesVerified", verified);
      g.writeArrayFieldStart("device");
      g.writeString("cpu");
      g.writeEndArray();
      g.writeBooleanField("loaded", loadError == null);
      g.writeStringField("loadError", loadError);
      g.writeStringField("loadStack", loadStack);
      g.writeStringField("javaVersion", System.getProperty("java.version"));
      g.writeStringField("osArch", System.getProperty("os.name") + " " + System.getProperty("os.arch"));
      g.writeEndObject();
      for (String id : ids) {
        g.writeStartObject();
        g.writeStringField("id", id);
        g.writeStringField("error", loadError != null ? "load failed: " + loadError : noSpanApi);
        g.writeEndObject();
      }
      g.writeRaw("\n");
    }
  }

  static String digest(Path path) throws Exception {
    MessageDigest sha = MessageDigest.getInstance("SHA-256");
    try (var in = new DigestInputStream(Files.newInputStream(path), sha)) {
      in.transferTo(java.io.OutputStream.nullOutputStream());
    }
    return HexFormat.of().formatHex(sha.digest());
  }
}
