"""Embed probe files with the original BAAI/bge-m3 PyTorch checkpoint (CPU, float32).

Usage:
  python -I pytorch_reference.py <BAAI/bge-m3 snapshot dir> <probes.txt> <gguf sha256>
      <reference out.json> <tokens out.json> [model display name, default "BGE-M3 GGUF Q8_0"]

Two independent routes through the same checkpoint, one probe at a time (batch size 1, so no
padding enters any attention mask):
  * sentence-transformers: SentenceTransformer(dir) as BAAI configures it (modules.json:
    Transformer -> Pooling(cls) -> Normalize), encode(..., normalize_embeddings=True).
  * transformers: AutoModel + AutoTokenizer, last_hidden_state[:, 0] (the <s> position), L2.
Both must agree before the vectors are written; their worst disagreement is printed.

The reference is written in the embedding-equivalence gate format so the existing gate
(`models-bench embedding-equivalence --probes --reference`) compares this runtime against it.
`artifactSha256` is the GGUF's digest because the gate refuses a reference naming other bytes;
the vectors themselves come from BAAI's float32 pytorch_model.bin, recorded in `oracleVersion`.
"""
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy
import sentence_transformers
import tokenizers
import torch
import transformers
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer


def main(model_dir, probes, gguf_sha, reference_out, tokens_out, model_name="BGE-M3 GGUF Q8_0"):
    torch.set_grad_enabled(False)
    raw = Path(probes).read_text(encoding="utf-8")
    texts = [line for line in raw.splitlines() if line]

    st = SentenceTransformer(model_dir, device="cpu")
    st.eval()
    st_vectors = [st.encode([t], batch_size=1, convert_to_numpy=True,
                            normalize_embeddings=True)[0].astype(numpy.float32) for t in texts]

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    hf_vectors, token_rows = [], []
    for t in texts:
        enc = tok(t, return_tensors="pt", add_special_tokens=True)
        cls = model(**enc).last_hidden_state[0, 0]
        hf_vectors.append(torch.nn.functional.normalize(cls, dim=0).numpy().astype(numpy.float32))
        token_rows.append({"probe": t, "tokenIds": enc["input_ids"][0].tolist()})

    worst = max(float(numpy.max(numpy.abs(a - b))) for a, b in zip(st_vectors, hf_vectors))
    worst_cos = min(float(numpy.dot(a, b)) for a, b in zip(st_vectors, hf_vectors))
    print(f"sentence-transformers vs transformers CLS+L2: max |delta| {worst:.3g}, "
          f"min cosine {worst_cos:.9f}")
    if worst > 1e-5:
        raise SystemExit("the two PyTorch routes disagree; not writing a reference")

    versions = {
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
        "tokenizers": tokenizers.__version__, "numpy": numpy.__version__,
        "torch_threads": torch.get_num_threads(), "machine": platform.machine(),
    }
    print(json.dumps(versions))
    reference = {
        "oracleBackend": "pytorch sentence-transformers (BAAI/bge-m3 float32, CPU)",
        "oracleVersion": "BAAI/bge-m3@5617a9f61b028005a4858fdac845db406aefb181",
        "model": model_name,
        "artifactSha256": gguf_sha,
        "probeSetSha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "pooling": "cls",
        "normalized": True,
        "embeddingDimension": int(st_vectors[0].shape[0]),
        "oracleEnvironment": versions,
        "vectors": [[float(x) for x in v] for v in st_vectors],
    }
    Path(reference_out).write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    Path(tokens_out).write_text(json.dumps(token_rows, ensure_ascii=False, indent=1) + "\n",
                                encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
