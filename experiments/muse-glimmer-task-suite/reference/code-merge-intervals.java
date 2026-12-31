import java.util.*;
public class Solution {
  public static int[][] merge(int[][] intervals) {
    int[][] a = intervals.clone();
    Arrays.sort(a, Comparator.comparingInt(x -> x[0]));
    List<int[]> r = new ArrayList<>();
    for (int[] x : a) {
      if (!r.isEmpty() && r.get(r.size() - 1)[1] >= x[0]) r.get(r.size() - 1)[1] = Math.max(r.get(r.size() - 1)[1], x[1]);
      else r.add(new int[] {x[0], x[1]});
    }
    return r.toArray(new int[0][]);
  }
}
