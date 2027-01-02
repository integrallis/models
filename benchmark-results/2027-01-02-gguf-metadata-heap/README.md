# GGUF metadata heap: boxed vs compact arrays (#592, D5)

Question: how much heap does one parsed uint8 metadata array retain before and after #592?
Before it, `GgufHeaderParser.readArray` built one `GgufMetadataValue` record per element. After
it, numeric and bool arrays keep the file's bytes and string arrays keep a `String[]`, under a
budget of half the maximum heap.

Method (`run.sh 617b906f 85ef9c57`): build `backend-java`'s main sources at both refs with
`javac`, compile `GgufMetadataHeapProbe` (backend-java test sources) against each, write a GGUF
holding a single 16 MiB or 80 MiB uint8 array, and parse it in a fresh JVM at `-Xmx96m` and
`-Xmx2g`. `retainedHeapBytes` is used heap after three `System.gc()` calls with the parsed file
still reachable, minus the same before the parse. The raw output is `raw/heap.txt`. Host, OS and
JDK are printed at its top. This measures heap, not time, so the laptop run is fine for it.

Results, quoted from `raw/heap.txt`:

| ref | heap | 16 MiB array | 80 MiB array |
|---|---|---|---|
| 617b906f (before) | -Xmx96m | `OutOfMemoryError` | `OutOfMemoryError` |
| 617b906f (before) | -Xmx2g | retained 337144592 bytes | `OutOfMemoryError` |
| 85ef9c57 (after) | -Xmx96m | retained 18002104 bytes | `MalformedGgufException` (over the 50331648-byte budget) |
| 85ef9c57 (after) | -Xmx2g | retained 18002016 bytes | retained 85110960 bytes |

For the 16 MiB array (16777216 bytes), that is 20.1 bytes of heap per file byte before and
1.07 after. The regression test is `GgufMetadataHeapTest`, which forks a JVM at `-Xmx96m`.
