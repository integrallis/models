import java.util.*;
public class Solution {
  public static List<String> fizzBuzz(int n) {
    List<String> r = new ArrayList<>();
    for (int i = 1; i <= n; i++) r.add(i % 15 == 0 ? "FizzBuzz" : i % 3 == 0 ? "Fizz" : i % 5 == 0 ? "Buzz" : Integer.toString(i));
    return r;
  }
}
