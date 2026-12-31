import java.util.*;
public class Solution {
  public static List<Integer> primesUpTo(int n) {
    List<Integer> r = new ArrayList<>();
    if (n < 2) return r;
    boolean[] composite = new boolean[n + 1];
    for (int i = 2; i <= n; i++) {
      if (composite[i]) continue;
      r.add(i);
      for (long j = (long) i * i; j <= n; j += i) composite[(int) j] = true;
    }
    return r;
  }
}
