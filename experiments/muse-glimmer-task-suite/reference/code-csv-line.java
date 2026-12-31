import java.util.*;
public class Solution {
  public static List<String> parseCsvLine(String line) {
    List<String> fields = new ArrayList<>();
    StringBuilder field = new StringBuilder();
    boolean quoted = false;
    for (int i = 0; i < line.length(); i++) {
      char c = line.charAt(i);
      if (quoted) {
        if (c == '"') {
          if (i + 1 < line.length() && line.charAt(i + 1) == '"') { field.append('"'); i++; } else quoted = false;
        } else field.append(c);
      } else if (c == '"') quoted = true;
      else if (c == ',') { fields.add(field.toString()); field.setLength(0); }
      else field.append(c);
    }
    fields.add(field.toString());
    return fields;
  }
}
