#!/usr/bin/env python3
"""Transformers oracle for the N-label DeBERTa head parity check (#355).

Usage: oracle.py MODEL_DIRECTORY
Needs torch==2.2.2, transformers==4.46.3, sentencepiece, numpy<2. Writes transformers-reference.json
beside this script: token IDs and every logit for each pair in pairs.json.
"""

import hashlib
import json
import pathlib
import sys

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    directory = pathlib.Path(sys.argv[1])
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = AutoModelForSequenceClassification.from_pretrained(directory, torch_dtype=torch.float32)
    model.eval()
    labels = [model.config.id2label[index] for index in range(model.config.num_labels)]
    pairs = json.loads((HERE / "pairs.json").read_text(encoding="utf-8"))["pairs"]
    rows = []
    with torch.no_grad():
        for pair in pairs:
            encoded = tokenizer(
                pair["premise"], pair["hypothesis"], truncation=True, max_length=512,
                return_tensors="pt",
            )
            logits = model(**encoded).logits[0].tolist()
            untruncated = len(tokenizer(pair["premise"], pair["hypothesis"])["input_ids"])
            rows.append(
                {
                    "tokens": encoded["input_ids"][0].tolist(),
                    "untruncatedTokens": untruncated,
                    "logits": logits,
                    "prediction": labels[max(range(len(logits)), key=logits.__getitem__)],
                }
            )
    reference = {
        "referenceRuntime": "transformers %s, torch %s, tokenizer class %s"
        % (transformers.__version__, torch.__version__, type(tokenizer).__name__),
        "labels": labels,
        "files": {
            name: {"bytes": (directory / name).stat().st_size, "sha256": sha256(directory / name)}
            for name in ("config.json", "tokenizer.json", "model.safetensors")
        },
        "pairs": rows,
    }
    (HERE / "transformers-reference.json").write_text(
        json.dumps(reference, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
