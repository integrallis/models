public class Solution {
  public static int romanToInt(String s) {
    int total = 0;
    for (int i = 0; i < s.length(); i++) {
      int v = value(s.charAt(i));
      if (i + 1 < s.length() && v < value(s.charAt(i + 1))) total -= v; else total += v;
    }
    return total;
  }
  private static int value(char c) {
    return switch (c) { case 'I' -> 1; case 'V' -> 5; case 'X' -> 10; case 'L' -> 50; case 'C' -> 100; case 'D' -> 500; default -> 1000; };
  }
}
