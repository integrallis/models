public class Solution {
  public static int binarySearch(int[] sorted, int key) {
    int lo = 0, hi = sorted.length - 1;
    while (lo <= hi) {
      int mid = (lo + hi) >>> 1;
      if (sorted[mid] == key) return mid;
      if (sorted[mid] < key) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
  }
}
