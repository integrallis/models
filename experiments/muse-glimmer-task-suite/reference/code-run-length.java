public class Solution {
  public static String encode(String s) {
    StringBuilder out = new StringBuilder();
    for (int i = 0; i < s.length(); ) {
      int j = i;
      while (j < s.length() && s.charAt(j) == s.charAt(i)) j++;
      out.append(s.charAt(i)).append(j - i);
      i = j;
    }
    return out.toString();
  }
}
