"""Tokenize probe files with BAAI/bge-m3's own tokenizer.json (Hugging Face `tokenizers`).

Usage: python -I hf_tokenize.py <tokenizer.json> <probes.txt> <out.json>
Writes [{"probe", "tokenIds"}] in the format compare_tokens.py reads as the second file.
add_special_tokens=True gives <s> ... </s>, the sentence-transformers input.
"""
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer


def main(tokenizer_json, probes, out):
    tokenizer = Tokenizer.from_file(tokenizer_json)
    texts = [line for line in Path(probes).read_text(encoding="utf-8").splitlines() if line]
    rows = [{"probe": t, "tokenIds": tokenizer.encode(t, add_special_tokens=True).ids}
            for t in texts]
    Path(out).write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
