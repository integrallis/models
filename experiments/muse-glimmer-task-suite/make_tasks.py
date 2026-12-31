"""Writes the frozen task suite as JSON (authored here, committed before any inference)."""
import json, sys

CODE_SYSTEM = ("You are an expert Java developer. Reply with exactly one ```java code block that "
               "contains the complete, compilable class requested, using only the Java standard "
               "library, and nothing else.")
GROUNDED_SYSTEM = ("Answer the question using only the context. If the context does not contain the "
                   "answer, reply with exactly INSUFFICIENT_CONTEXT and nothing else. Keep answers "
                   "to one or two sentences.")
JSON_SYSTEM = "Reply with exactly one JSON object and nothing else: no prose, no code fence."

HELPER = """
  static void check(boolean condition, String what) {
    if (!condition) throw new AssertionError(what);
  }
"""

def java_test(body, cls="SolutionTest"):
    return ("import java.util.*;\n\npublic class " + cls + " {\n" + HELPER +
            "  public static void main(String[] args) throws Exception {\n" + body +
            "\n    System.out.println(\"PASS\");\n  }\n}\n")

coding = [
 ("reverse-words", "Write `public class Solution` with `public static String reverseWords(String s)` that returns the words of s in reverse order, separated by single spaces, with no leading or trailing spaces. Words are maximal runs of non-space characters; s may contain several spaces between words.",
  'check(Solution.reverseWords("the sky  is blue").equals("blue is sky the"), "basic");\n    check(Solution.reverseWords("  hello world  ").equals("world hello"), "trim");\n    check(Solution.reverseWords("a").equals("a"), "single");'),
 ("palindrome", "Write `public class Solution` with `public static boolean isPalindrome(String s)` that returns true when s reads the same forwards and backwards after removing every character that is not a letter or digit and ignoring case.",
  'check(Solution.isPalindrome("A man, a plan, a canal: Panama"), "classic");\n    check(!Solution.isPalindrome("race a car"), "negative");\n    check(Solution.isPalindrome(""), "empty");\n    check(Solution.isPalindrome("0P0"), "digits");'),
 ("fizzbuzz", "Write `public class Solution` with `public static List<String> fizzBuzz(int n)` returning the strings for 1..n: \"FizzBuzz\" for multiples of 15, \"Fizz\" for other multiples of 3, \"Buzz\" for other multiples of 5, and the number itself otherwise.",
  'List<String> r = Solution.fizzBuzz(15);\n    check(r.size() == 15, "size");\n    check(r.get(0).equals("1") && r.get(2).equals("Fizz") && r.get(4).equals("Buzz") && r.get(14).equals("FizzBuzz"), "values");\n    check(Solution.fizzBuzz(0).isEmpty(), "zero");'),
 ("merge-intervals", "Write `public class Solution` with `public static int[][] merge(int[][] intervals)` that merges all overlapping closed intervals [start, end] and returns the merged intervals sorted by start. Intervals that touch (one ends where the next starts) are overlapping.",
  'int[][] r = Solution.merge(new int[][] {{8,10},{1,3},{2,6},{15,18}});\n    check(Arrays.deepEquals(r, new int[][] {{1,6},{8,10},{15,18}}), "basic");\n    check(Arrays.deepEquals(Solution.merge(new int[][] {{1,4},{4,5}}), new int[][] {{1,5}}), "touch");'),
 ("two-sum", "Write `public class Solution` with `public static int[] twoSum(int[] nums, int target)` returning the indices {i, j} with i < j of the two numbers that add up to target. Exactly one solution exists.",
  'check(Arrays.equals(Solution.twoSum(new int[] {2,7,11,15}, 9), new int[] {0,1}), "basic");\n    check(Arrays.equals(Solution.twoSum(new int[] {3,2,4}, 6), new int[] {1,2}), "middle");\n    check(Arrays.equals(Solution.twoSum(new int[] {3,3}, 6), new int[] {0,1}), "dup");'),
 ("roman-to-int", "Write `public class Solution` with `public static int romanToInt(String s)` converting a valid Roman numeral between 1 and 3999 to an integer.",
  'check(Solution.romanToInt("III") == 3, "III");\n    check(Solution.romanToInt("LVIII") == 58, "LVIII");\n    check(Solution.romanToInt("MCMXCIV") == 1994, "MCMXCIV");\n    check(Solution.romanToInt("MMMCMXCIX") == 3999, "max");'),
 ("lru-cache", "Write `public class LruCache` with a constructor `public LruCache(int capacity)` and methods `public int get(int key)` (returns -1 when absent) and `public void put(int key, int value)`. When a put would exceed capacity, evict the least recently used key; both get and put count as a use.",
  'LruCache c = new LruCache(2);\n    c.put(1, 1); c.put(2, 2);\n    check(c.get(1) == 1, "get1");\n    c.put(3, 3);\n    check(c.get(2) == -1, "evict2");\n    c.put(4, 4);\n    check(c.get(1) == -1, "evict1");\n    check(c.get(3) == 3 && c.get(4) == 4, "keep");\n    c.put(3, 30);\n    check(c.get(3) == 30, "update");'),
 ("balanced-brackets", "Write `public class Solution` with `public static boolean isBalanced(String s)` that returns true when every (, [ and { in s is closed by the matching bracket in the correct order. Characters other than brackets are ignored.",
  'check(Solution.isBalanced("([]{})"), "nested");\n    check(!Solution.isBalanced("([)]"), "crossed");\n    check(Solution.isBalanced("a(b)c"), "text");\n    check(!Solution.isBalanced("(("), "open");\n    check(Solution.isBalanced(""), "empty");'),
 ("word-frequency", "Write `public class Solution` with `public static Map<String, Integer> wordFrequency(String text)` that counts words, where a word is a maximal run of letters, compared in lower case.",
  'Map<String, Integer> r = Solution.wordFrequency("The cat and the hat. THE end!");\n    check(r.get("the") == 3, "the");\n    check(r.get("cat") == 1 && r.get("end") == 1, "others");\n    check(r.size() == 5, "size");'),
 ("binary-search", "Write `public class Solution` with `public static int binarySearch(int[] sorted, int key)` returning an index of key in the ascending array sorted, or -1 when key is absent. Use O(log n) time.",
  'int[] a = {1,3,5,7,9,11};\n    check(Solution.binarySearch(a, 7) == 3, "found");\n    check(Solution.binarySearch(a, 1) == 0 && Solution.binarySearch(a, 11) == 5, "ends");\n    check(Solution.binarySearch(a, 4) == -1, "absent");\n    check(Solution.binarySearch(new int[0], 4) == -1, "empty");'),
 ("fibonacci", "Write `public class Solution` with `public static long fib(int n)` returning the n-th Fibonacci number with fib(0) = 0 and fib(1) = 1, for 0 <= n <= 90, in linear time.",
  'check(Solution.fib(0) == 0 && Solution.fib(1) == 1 && Solution.fib(10) == 55, "small");\n    check(Solution.fib(90) == 2880067194370816120L, "large");'),
 ("flatten", "Write `public class Solution` with `public static List<Integer> flatten(List<List<Integer>> lists)` returning all elements of the inner lists in order.",
  'check(Solution.flatten(List.of(List.of(1,2), List.of(), List.of(3))).equals(List.of(1,2,3)), "basic");\n    check(Solution.flatten(List.of()).isEmpty(), "empty");'),
 ("gcd-lcm", "Write `public class Solution` with `public static long gcd(long a, long b)` and `public static long lcm(long a, long b)` for non-negative arguments, where gcd(0, 0) = 0 and lcm(a, 0) = 0.",
  'check(Solution.gcd(12, 18) == 6 && Solution.gcd(0, 5) == 5 && Solution.gcd(0, 0) == 0, "gcd");\n    check(Solution.lcm(4, 6) == 12 && Solution.lcm(7, 0) == 0, "lcm");\n    check(Solution.lcm(1000000007L, 998244353L) == 998244359987710471L, "big");'),
 ("primes-sieve", "Write `public class Solution` with `public static List<Integer> primesUpTo(int n)` returning all primes p with 2 <= p <= n in ascending order, using the sieve of Eratosthenes.",
  'check(Solution.primesUpTo(20).equals(List.of(2,3,5,7,11,13,17,19)), "20");\n    check(Solution.primesUpTo(1).isEmpty(), "1");\n    check(Solution.primesUpTo(100000).size() == 9592, "count");'),
 ("run-length", "Write `public class Solution` with `public static String encode(String s)` that run-length encodes s as each character followed by its count, e.g. \"aaabcc\" becomes \"a3b1c2\".",
  'check(Solution.encode("aaabcc").equals("a3b1c2"), "basic");\n    check(Solution.encode("").equals(""), "empty");\n    check(Solution.encode("zzzzzzzzzzzz").equals("z12"), "multidigit");'),
 ("transpose", "Write `public class Solution` with `public static int[][] transpose(int[][] m)` returning the transpose of the rectangular matrix m.",
  'check(Arrays.deepEquals(Solution.transpose(new int[][] {{1,2,3},{4,5,6}}), new int[][] {{1,4},{2,5},{3,6}}), "2x3");\n    check(Arrays.deepEquals(Solution.transpose(new int[][] {{7}}), new int[][] {{7}}), "1x1");'),
 ("median", "Write `public class Solution` with `public static double median(int[] values)` returning the median of a non-empty array: the middle value of the sorted values, or the mean of the two middle values when the length is even. Do not modify the argument.",
  'int[] a = {5, 1, 3};\n    check(Solution.median(a) == 3.0, "odd");\n    check(a[0] == 5 && a[1] == 1, "unmodified");\n    check(Solution.median(new int[] {4, 1, 2, 3}) == 2.5, "even");'),
 ("group-anagrams", "Write `public class Solution` with `public static List<List<String>> groupAnagrams(List<String> words)` grouping words that are anagrams of each other. The order of groups and of words inside a group does not matter.",
  'List<List<String>> r = Solution.groupAnagrams(List.of("eat","tea","tan","ate","nat","bat"));\n    Set<Set<String>> got = new HashSet<>();\n    for (List<String> g : r) got.add(new HashSet<>(g));\n    check(got.equals(Set.of(Set.of("eat","tea","ate"), Set.of("tan","nat"), Set.of("bat"))), "groups");'),
 ("csv-line", "Write `public class Solution` with `public static List<String> parseCsvLine(String line)` that splits one CSV line on commas. A field may be enclosed in double quotes, in which case it may contain commas, and a doubled double quote inside it stands for one double quote.",
  'check(Solution.parseCsvLine("a,b,c").equals(List.of("a","b","c")), "plain");\n    check(Solution.parseCsvLine("\\"x,y\\",z").equals(List.of("x,y","z")), "quoted");\n    check(Solution.parseCsvLine("\\"say \\"\\"hi\\"\\"\\",,end").equals(List.of("say \\"hi\\"","","end")), "escaped");'),
 ("matrix-multiply", "Write `public class Solution` with `public static long[][] multiply(long[][] a, long[][] b)` returning the matrix product a x b, where the column count of a equals the row count of b.",
  'long[][] r = Solution.multiply(new long[][] {{1,2},{3,4}}, new long[][] {{5,6},{7,8}});\n    check(Arrays.deepEquals(r, new long[][] {{19,22},{43,50}}), "2x2");\n    check(Arrays.deepEquals(Solution.multiply(new long[][] {{1,2,3}}, new long[][] {{1},{2},{3}}), new long[][] {{14}}), "1x3");'),
]

grounded = [
 ("g-glass", True, "Northstar Mutual auto glass claims must be reported through the Aurora portal within 30 calendar days. Windshield repair has a 75 dollar deductible.", "How many days do I have to report an auto glass claim?", ["30"]),
 ("g-deductible", True, "Northstar Mutual auto glass claims must be reported through the Aurora portal within 30 calendar days. Windshield repair has a 75 dollar deductible.", "What is the deductible for windshield repair?", ["75"]),
 ("g-portal", True, "Northstar Mutual auto glass claims must be reported through the Aurora portal within 30 calendar days.", "Through which portal are auto glass claims reported?", ["aurora"]),
 ("g-library", True, "The Brookvale public library opens at 9 am on weekdays and at 11 am on Saturdays. It is closed on Sundays.", "When does the library open on Saturdays?", ["11"]),
 ("g-ferry", True, "The Harbor Line ferry leaves Pier 4 every 40 minutes between 6 am and 10 pm. Bicycles ride free; cars cost 18 dollars.", "How much does it cost to take a car on the ferry?", ["18"]),
 ("g-recipe", True, "To make the house bread, combine 500 grams of flour, 350 grams of water, 10 grams of salt and 4 grams of yeast, then proof for 12 hours.", "How long is the bread proofed?", ["12"]),
 ("g-warranty", True, "The Kestrel K2 kettle carries a 3-year warranty on the heating element and a 1-year warranty on all other parts.", "How long is the warranty on the heating element?", ["3"]),
 ("g-abstain-price", False, "The Brookvale public library opens at 9 am on weekdays and at 11 am on Saturdays. It is closed on Sundays.", "How much does a library card cost?", []),
 ("g-abstain-ceo", False, "The Kestrel K2 kettle carries a 3-year warranty on the heating element and a 1-year warranty on all other parts.", "Who is the chief executive of Kestrel?", []),
 ("g-abstain-weekend", False, "The Harbor Line ferry leaves Pier 4 every 40 minutes between 6 am and 10 pm. Bicycles ride free; cars cost 18 dollars.", "What is the ferry schedule on public holidays?", []),
]

structured = [
 ("j-person", "Extract the person's name, age and city from this text as JSON with keys \"name\" (string), \"age\" (integer) and \"city\" (string):\n\nMaria Okafor, 34, moved to Lisbon last spring.",
  {"name": "Maria Okafor", "age": 34, "city": "Lisbon"}),
 ("j-order", "Return JSON with keys \"item\" (string), \"quantity\" (integer) and \"express\" (boolean) for this order:\n\nPlease send 3 boxes of green tea, express delivery.",
  {"item": "green tea", "quantity": 3, "express": True}),
 ("j-sum", "Return JSON with a single key \"total\" whose integer value is the sum of 17, 25 and 58.", {"total": 100}),
 ("j-sentiment", "Classify the sentiment of this review as \"positive\", \"negative\" or \"neutral\" and return JSON with keys \"sentiment\" and \"stars\" (integer 1-5 as stated in the review):\n\nTwo stars. The battery died after a week and support never answered.",
  {"sentiment": "negative", "stars": 2}),
 ("j-date", "Return JSON with keys \"year\", \"month\" and \"day\" (all integers) for the date written as 7 March 2025.", {"year": 2025, "month": 3, "day": 7}),
 ("j-country", "Return JSON with keys \"country\" (string) and \"capital\" (string) for the country whose capital is Canberra.", {"country": "Australia", "capital": "Canberra"}),
]

multiturn = [
 ("m-name", [("user", "My name is Teodora and I am planning a trip to Kyoto."), ("assistant", "Nice to meet you, Teodora. Kyoto is a wonderful choice."), ("user", "What is my name, and which city am I visiting? Answer in one sentence.")], ["teodora", "kyoto"]),
 ("m-number", [("user", "Remember the number 4817."), ("assistant", "Got it: 4817."), ("user", "What number did I ask you to remember? Reply with the number only.")], ["4817"]),
 ("m-arith", [("user", "I have 12 apples."), ("assistant", "Okay, you have 12 apples."), ("user", "I give away 5 and buy 9 more. How many apples do I have now? Reply with the number only.")], ["16"]),
 ("m-correction", [("user", "My flight is on Tuesday."), ("assistant", "Noted, your flight is on Tuesday."), ("user", "Sorry, I was wrong: it is on Thursday. On which day is my flight? Answer in one word.")], ["thursday"]),
]

tasks = []
for tid, prompt, body in coding:
    cls = "LruCache" if tid == "lru-cache" else "Solution"
    tasks.append({"id": "code-" + tid, "category": "coding", "maxTokens": 768,
                  "messages": [{"role": "system", "content": CODE_SYSTEM}, {"role": "user", "content": prompt}],
                  "scoring": {"type": "java", "className": cls, "test": java_test(body)}})
for tid, answerable, ctx, q, must in grounded:
    tasks.append({"id": tid, "category": "grounded", "maxTokens": 128,
                  "messages": [{"role": "system", "content": GROUNDED_SYSTEM},
                               {"role": "user", "content": "Context:\n" + ctx + "\n\nQuestion: " + q}],
                  "scoring": {"type": "grounded", "answerable": answerable, "mustContain": must}})
for tid, prompt, expected in structured:
    tasks.append({"id": tid, "category": "structured", "maxTokens": 160,
                  "messages": [{"role": "system", "content": JSON_SYSTEM}, {"role": "user", "content": prompt}],
                  "scoring": {"type": "json", "expected": expected}})
for tid, turns, must in multiturn:
    tasks.append({"id": tid, "category": "multi-turn", "maxTokens": 96,
                  "messages": [{"role": r, "content": c} for r, c in turns],
                  "scoring": {"type": "contains", "mustContain": must}})
assert len(tasks) == 40
json.dump({"suite": "muse-glimmer-573-v1", "tasks": tasks}, open(sys.argv[1], "w"), indent=2)
print(len(tasks))
