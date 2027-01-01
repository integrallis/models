#!/usr/bin/env python3
"""How tokenizers deserializes the two Metaspace spellings in DeBERTa-v3 tokenizer.json files (#355).

mxbai-rerank-xsmall-v1 writes {add_prefix_space: true, prepend_scheme: always}; nli-deberta-v3-xsmall
writes {prepend_scheme: always, split: true}. Prints each variant's canonical re-serialization and
pre-tokenization, and whether tokenizers accepts it. Needs the pinned tokenizers (0.20.3).
"""
import json

import tokenizers

VARIANTS = {
    "add_prefix_space true, prepend always (mxbai)": {"add_prefix_space": True, "prepend_scheme": "always"},
    "prepend always, split true (nli)": {"prepend_scheme": "always", "split": True},
    "prepend always, no split key": {"prepend_scheme": "always"},
    "prepend always, split false": {"prepend_scheme": "always", "split": False},
    "add_prefix_space false, prepend always": {"add_prefix_space": False, "prepend_scheme": "always"},
}
TEXTS = ["Hello world", "  two  spaces", "x▁y z", "Die Katze schläft."]

print("tokenizers", tokenizers.__version__)
results = {}
for name, fields in VARIANTS.items():
    pre = dict({"type": "Metaspace", "replacement": "▁"}, **fields)
    document = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": None, "pre_tokenizer": pre, "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": {"[UNK]": 0}, "unk_token": "[UNK]"},
    }
    try:
        tokenizer = tokenizers.Tokenizer.from_str(json.dumps(document))
    except Exception as refused:  # tokenizers raises a plain Exception for a bad variant
        print("REFUSED  ", name, "-", str(refused).splitlines()[0])
        continue
    canonical = json.loads(tokenizer.to_str())["pre_tokenizer"]
    results[name] = [tokenizer.pre_tokenizer.pre_tokenize_str(text) for text in TEXTS]
    print("ACCEPTED ", name, "-> canonical", json.dumps(canonical, ensure_ascii=False))
baseline = results["add_prefix_space true, prepend always (mxbai)"]
for name, output in results.items():
    print("EQUAL  " if output == baseline else "DIFFERS", name)
