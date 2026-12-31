public class Solution {
  public static long[][] multiply(long[][] a, long[][] b) {
    long[][] r = new long[a.length][b[0].length];
    for (int i = 0; i < a.length; i++)
      for (int k = 0; k < b.length; k++)
        for (int j = 0; j < b[0].length; j++) r[i][j] += a[i][k] * b[k][j];
    return r;
  }
}
