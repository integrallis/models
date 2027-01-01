#!/usr/bin/env python3
"""Unquantized reference arm for the Qwen3-Reranker margins (#355, #583 review). See README.md.

Usage: reference.py CHECKPOINT_DIRECTORY
Needs torch==2.2.2, transformers==4.51.3, numpy<2. Scores, in float32, the exact token IDs that
llama-server produced for every pair of the frozen set and both post-hoc probe sets, and writes
reference-margins.json: per pair, the yes and no logits at the last position and m = yes - no.
"""

import hashlib
import json
import pathlib
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
SETS = {
    "frozen": HERE.parent / "llama-server-tokens.json",
    "probe": HERE.parent / "posthoc-probe" / "probe" / "llama-server-tokens.json",
    "probe2": HERE.parent / "posthoc-probe" / "probe2" / "llama-server-tokens.json",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    directory = pathlib.Path(sys.argv[1])
    torch.manual_seed(0)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = AutoModelForCausalLM.from_pretrained(directory, torch_dtype=torch.float32)
    model.eval()
    yes = tokenizer.convert_tokens_to_ids("yes")
    no = tokenizer.convert_tokens_to_ids("no")
    rows = []
    with torch.no_grad():
        for name, path in SETS.items():
            pairs = json.loads(path.read_text(encoding="utf-8"))["pairs"]
            for pair in pairs:
                ids = torch.tensor([pair["tokens"]], dtype=torch.long)
                logits = model(input_ids=ids).logits[0, -1]
                rows.append(
                    {
                        "set": name,
                        "query": pair["query"],
                        "index": pair["index"],
                        "yes": float(logits[yes]),
                        "no": float(logits[no]),
                        "margin": float(logits[yes]) - float(logits[no]),
                    }
                )
    result = {
        "referenceRuntime": "transformers %s, torch %s, float32 compute, %s weights"
        % (transformers.__version__, torch.__version__, "bfloat16-stored"),
        "checkpoint": "Qwen/Qwen3-Reranker-0.6B@e61197ed45024b0ed8a2d74b80b4d909f1255473",
        "modelSha256": sha256(directory / "model.safetensors"),
        "parameterDtypes": sorted({str(p.dtype) for p in model.parameters()}),
        "yesTokenId": yes,
        "noTokenId": no,
        "pairs": rows,
    }
    (HERE / "reference-margins.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
