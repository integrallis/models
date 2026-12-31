import java.util.*;
public class Solution {
  public static Map<String, Integer> wordFrequency(String text) {
    Map<String, Integer> r = new HashMap<>();
    for (String w : text.toLowerCase().split("[^\\p{L}]+")) if (!w.isEmpty()) r.merge(w, 1, Integer::sum);
    return r;
  }
}
