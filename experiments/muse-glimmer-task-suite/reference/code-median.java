import java.util.*;
public class Solution {
  public static double median(int[] values) {
    int[] a = values.clone();
    Arrays.sort(a);
    int n = a.length;
    return n % 2 == 1 ? a[n / 2] : (a[n / 2 - 1] + (double) a[n / 2]) / 2.0;
  }
}
