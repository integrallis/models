gemma-embedding: ggml-org/embeddinggemma-300M-GGUF embeddinggemma-300M-Q8_0.gguf @ 0f741b5a6585
(sha256 b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63), oracle llama.cpp 7dfa2410
llama-embedding, mean pooling, L2-normalized, CPU (--device none -ngl 0). Host: Hetzner cpx62.
Pass rule (frozen): cosine >= 0.999 on every one of the four prompts.

Prompts (probes.txt): the protocol's four, one per line, because llama-embedding and the
embedding-equivalence gate both read one prompt per line: completion.txt and code.txt with each
newline replaced by a single space, question.txt and question-de.txt as they are. No chat template
(an embedding model has none).

top level  Models at fix/tokenizer-user-defined-raw (models-commit.txt): PASS
           min cosine 0.9996092, mean 0.9996587; all four prompts tokenize identically to llama.cpp.
before/    Models at main 57ecdff8: FAIL. Code prompt cosine 0.9849158; Models encoded the
           five-space run as four U+2581 pieces then "▁//" (ids 236743 x4, 973), llama.cpp as the
           USER_DEFINED five-space token 141 then "//" (715). The other three prompts were >= 0.99960.
           before/ was compared against the same reference with its pooling field still reading
           "cls" (llama_to_reference.py hardcodes it); the field is a label and does not change the
           comparison. reference.json now says "mean", which is what llama-embedding ran.

Reproduce:
  llama-embedding -m <gguf> -f probes.txt --pooling mean --embd-output-format array \
    --embd-normalize 2 --verbose-prompt -c 2048 -ngl 0 --device none > llama.stdout
  python3 -I llama_to_reference.py llama.stdout probes.txt <sha256> 7dfa2410 \
    "EmbeddingGemma-300M GGUF Q8_0" reference.json tokens.json
  models-bench embedding-equivalence --model <gguf> --probes probes.txt --reference reference.json
