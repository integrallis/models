import java.util.*;
public class Solution {
  public static List<Integer> flatten(List<List<Integer>> lists) {
    List<Integer> r = new ArrayList<>();
    for (List<Integer> l : lists) r.addAll(l);
    return r;
  }
}
