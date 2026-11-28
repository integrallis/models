"""Turn llama-embedding output into an embedding-equivalence reference and an oracle token dump.

Usage:
  python3 -I llama_to_reference.py <llama stdout> <probes file> <artifact sha256> <oracle commit>
      <model display name> <reference out.json> <tokens out.json>

The stdout must come from `llama-embedding --verbose-prompt --embd-output-format array`:
per-prompt token listings ("<id> -> '<piece>'") followed by one JSON array of vectors on the
last line. Token ids are what llama.cpp actually fed the model for each prompt.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

TOKEN_LINE = re.compile(r"^\s*(\d+) -> '")


def main(stdout, probes, artifact_sha, oracle, model, reference_out, tokens_out):
    lines = Path(stdout).read_text(encoding="utf-8").rstrip("\n").splitlines()
    vectors = json.loads(lines[-1])
    prompts, current = [], None
    for line in lines[:-1]:
        match = TOKEN_LINE.match(line)
        if match:
            if current is None:
                current = []
                prompts.append(current)
            current.append(int(match.group(1)))
        elif not line.strip():
            current = None
    raw = Path(probes).read_text(encoding="utf-8")
    texts = [line for line in raw.splitlines() if line]
    if not (len(texts) == len(vectors) == len(prompts)):
        raise SystemExit(f"count mismatch: {len(texts)} probes, {len(vectors)} vectors, "
                         f"{len(prompts)} token listings")
    reference = {
        "oracleBackend": "llama.cpp",
        "oracleVersion": oracle,
        "model": model,
        "artifactSha256": artifact_sha,
        "probeSetSha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "pooling": "cls",
        "normalized": True,
        "embeddingDimension": len(vectors[0]),
        "vectors": vectors,
    }
    Path(reference_out).write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    Path(tokens_out).write_text(
        json.dumps([{"probe": t, "tokenIds": p} for t, p in zip(texts, prompts)],
                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
