public class Solution {
  public static long gcd(long a, long b) { while (b != 0) { long t = a % b; a = b; b = t; } return a; }
  public static long lcm(long a, long b) { return a == 0 || b == 0 ? 0 : a / gcd(a, b) * b; }
}
