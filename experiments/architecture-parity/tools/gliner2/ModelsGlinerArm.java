import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonGenerator;
import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import com.integrallis.models.api.EntityExtractionModel;
import com.integrallis.models.backend.nativekernel.RustGlinerClassificationModel;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.List;

/**
 * Models arm of the GLiNER2 row: the production loader, RustGlinerClassificationModel.load(Path),
 * with default native discovery (BundledNativeKernelLibrary), i.e. the route an application takes,
 * and the public EntityExtractionModel.extract API at the reference's threshold, 0.5.
 *
 * <p>Offsets: Models returns Java String offsets (UTF-16 units); the reference returns Python
 * string offsets (code points). Each offset is converted with String.codePointCount before
 * writing, which is the identity on text without supplementary characters.
 *
 * <p>Spans are written sorted by (start, end, label), as reference_ner.py sorts them.
 *
 * <p>Arguments: snapshot directory, snapshot.json, cases.jsonl, output JSONL.
 */
public class ModelsGlinerArm {
  static final double THRESHOLD = 0.5;

  record Case(String id, String text, List<String> labels) {}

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
    List<Case> cases = new ArrayList<>();
    for (String line : Files.readAllLines(Path.of(args[2]), StandardCharsets.UTF_8)) {
      if (line.isBlank()) {
        continue;
      }
      try (JsonParser p = factory.createParser(line)) {
        p.nextToken();
        String id = null;
        String text = null;
        List<String> labels = new ArrayList<>();
        while (p.nextToken() == JsonToken.FIELD_NAME) {
          String key = p.currentName();
          p.nextToken();
          switch (key) {
            case "id" -> id = p.getText();
            case "text" -> text = p.getText();
            case "labels" -> {
              while (p.nextToken() != JsonToken.END_ARRAY) {
                labels.add(p.getText());
              }
            }
            default -> p.skipChildren();
          }
        }
        cases.add(new Case(id, text, labels));
      }
    }
    try (var out = Files.newBufferedWriter(Path.of(args[3]), StandardCharsets.UTF_8);
        JsonGenerator g = factory.createGenerator(out)) {
      g.setRootValueSeparator(new com.fasterxml.jackson.core.io.SerializedString("\n"));
      String loadError = null;
      String loadStack = null;
      RustGlinerClassificationModel model = null;
      try {
        model = RustGlinerClassificationModel.load(snapshot);
      } catch (Exception | Error failure) {
        loadError = failure.toString();
        var trace = new StringWriter();
        failure.printStackTrace(new PrintWriter(trace));
        loadStack = trace.toString();
      }
      g.writeStartObject();
      g.writeStringField("type", "ready");
      g.writeStringField("backend", "models-rust-ffm-gliner");
      g.writeStringField("loader", "RustGlinerClassificationModel.load(Path)");
      g.writeStringField("api", "EntityExtractionModel.extract(Request)");
      g.writeNumberField("threshold", THRESHOLD);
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
      try {
        for (Case c : cases) {
          g.writeStartObject();
          g.writeStringField("id", c.id());
          if (model == null) {
            g.writeStringField("error", "load failed: " + loadError);
          } else {
            try {
              var request =
                  new EntityExtractionModel.Request(
                      c.text(),
                      c.labels().stream().map(EntityExtractionModel.EntityType::new).toList(),
                      THRESHOLD);
              List<EntityExtractionModel.Entity> found =
                  new ArrayList<>(model.extract(request));
              found.sort(
                  Comparator.comparingInt(EntityExtractionModel.Entity::start)
                      .thenComparingInt(EntityExtractionModel.Entity::end)
                      .thenComparing(EntityExtractionModel.Entity::label));
              g.writeArrayFieldStart("spans");
              for (var entity : found) {
                g.writeStartObject();
                g.writeStringField("label", entity.label());
                g.writeNumberField("start", c.text().codePointCount(0, entity.start()));
                g.writeNumberField("end", c.text().codePointCount(0, entity.end()));
                g.writeStringField("text", entity.text());
                g.writeNumberField("score", entity.score());
                g.writeEndObject();
              }
              g.writeEndArray();
            } catch (RuntimeException failure) {
              g.writeStringField("error", failure.toString());
            }
          }
          g.writeEndObject();
        }
      } finally {
        if (model != null) {
          model.close();
        }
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
