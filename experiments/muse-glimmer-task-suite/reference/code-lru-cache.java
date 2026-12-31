import java.util.*;
public class LruCache {
  private final int capacity;
  private final LinkedHashMap<Integer, Integer> map = new LinkedHashMap<>(16, 0.75f, true);
  public LruCache(int capacity) { this.capacity = capacity; }
  public int get(int key) { Integer v = map.get(key); return v == null ? -1 : v; }
  public void put(int key, int value) {
    map.put(key, value);
    if (map.size() > capacity) map.remove(map.keySet().iterator().next());
  }
}
