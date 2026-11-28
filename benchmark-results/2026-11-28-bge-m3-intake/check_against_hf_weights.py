"""Check the GGUF's embedding tables against BAAI/bge-m3's own weights (rows from hf_tensor_rows.py).

Usage: python3 -I check_against_hf_weights.py <bge-m3-Q8_0.gguf> <hf-rows.json> <tokenizer.json>
           > hf-weights-check.txt

What it settles, for the converter rather than for either runtime:
  * position offset: GGUF position_embd row i must equal HF position_embeddings row i + 2
    (XLM-RoBERTa: padding_idx 1, positions start at padding_idx + 1). Both are F32, so exact.
  * token-type row: GGUF token_types (one row) must equal HF token_type_embeddings row 0.
  * vocabulary alignment: GGUF token_embd row k (Q8_0, dequantized) against HF word_embeddings
    row k, by cosine; a fairseq/sentencepiece id shift would pair unrelated rows.
  * vocabulary text and scores: every GGUF tokenizer.ggml.tokens / scores entry against
    tokenizer.json's model.vocab at the same id; differences are listed, not hidden.
Minimal GGUF reader (stdlib only): metadata is skipped, tensor infos and F32/Q8_0 rows are read.
"""
import json
import math
import struct
import sys

TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read_gguf_tensors(path):
    f = open(path, "rb")
    magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", f.read(24))
    assert magic == 0x46554747 and version == 3, (hex(magic), version)

    def string():
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8")

    def skip(value_type):
        if value_type == 8:
            string()
        elif value_type == 9:
            element_type, count = struct.unpack("<IQ", f.read(12))
            if element_type == 8:
                for _ in range(count):
                    string()
            else:
                f.seek(TYPE_SIZES[element_type] * count, 1)
        else:
            f.seek(TYPE_SIZES[value_type], 1)

    alignment = 32
    vocab = {}
    for _ in range(n_kv):
        key = string()
        (value_type,) = struct.unpack("<I", f.read(4))
        if key == "general.alignment":
            (alignment,) = struct.unpack("<I", f.read(4))
        elif key == "tokenizer.ggml.tokens":
            _, count = struct.unpack("<IQ", f.read(12))
            vocab["tokens"] = [string() for _ in range(count)]
        elif key in ("tokenizer.ggml.scores", "tokenizer.ggml.token_type"):
            element_type, count = struct.unpack("<IQ", f.read(12))
            vocab[key] = struct.unpack(f"<{count}{'f' if element_type == 6 else 'i'}",
                                       f.read(4 * count))
        else:
            skip(value_type)
    tensors = {}
    for _ in range(n_tensors):
        name = string()
        (dims,) = struct.unpack("<I", f.read(4))
        shape = struct.unpack(f"<{dims}Q", f.read(8 * dims))
        ggml_type, offset = struct.unpack("<IQ", f.read(12))
        tensors[name] = (shape, ggml_type, offset)
    data_start = (f.tell() + alignment - 1) // alignment * alignment
    return f, tensors, data_start, vocab


def row(f, tensors, data_start, name, index):
    shape, ggml_type, offset = tensors[name]
    width = shape[0]
    if ggml_type == 0:  # F32
        f.seek(data_start + offset + index * width * 4)
        return list(struct.unpack(f"<{width}f", f.read(width * 4)))
    if ggml_type == 8:  # Q8_0: 32 values per 34-byte block (f16 scale, 32 int8)
        blocks = width // 32
        f.seek(data_start + offset + index * blocks * 34)
        out = []
        for _ in range(blocks):
            (scale,) = struct.unpack("<e", f.read(2))
            out.extend(scale * q for q in struct.unpack("<32b", f.read(32)))
        return out
    raise SystemExit(f"{name}: unsupported ggml type {ggml_type}")


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def main(gguf, hf_rows, tokenizer_json):
    f, tensors, data_start, vocab = read_gguf_tensors(gguf)
    hf = json.load(open(hf_rows, encoding="utf-8"))
    print(f"HF revision {hf['revision']}")
    for name in ("position_embd.weight", "token_types.weight", "token_embd.weight"):
        shape, ggml_type, _ = tensors[name]
        print(f"GGUF {name} shape {list(shape)} type {ggml_type}")
    pos = hf["tensors"]["embeddings.position_embeddings.weight"]
    print(f"HF position_embeddings shape {pos['shape']}")
    failures = 0
    for hf_row in sorted(map(int, pos["rows"])):
        expected = pos["rows"][str(hf_row)]
        for gguf_row in (hf_row - 2, hf_row):
            if 0 <= gguf_row < tensors["position_embd.weight"][0][1]:
                ours = row(f, tensors, data_start, "position_embd.weight", gguf_row)
                exact = ours == expected
                print(f"  GGUF pos row {gguf_row:5d} vs HF row {hf_row:5d}: "
                      f"{'bit-identical' if exact else 'differs'} "
                      f"(max |delta| {max(abs(a - b) for a, b in zip(ours, expected)):.3g})")
                if gguf_row == hf_row - 2 and not exact:
                    failures += 1
    types = hf["tensors"]["embeddings.token_type_embeddings.weight"]["rows"]["0"]
    ours = row(f, tensors, data_start, "token_types.weight", 0)
    print(f"  GGUF token_types vs HF token_type_embeddings row 0: "
          f"{'bit-identical' if ours == types else 'differs'}")
    failures += ours != types
    words = hf["tensors"]["embeddings.word_embeddings.weight"]["rows"]
    for k in sorted(map(int, words)):
        c = cosine(row(f, tensors, data_start, "token_embd.weight", k), words[str(k)])
        print(f"  GGUF token_embd row {k:6d} (Q8_0) vs HF word_embeddings row {k:6d}: cosine {c:.6f}")
        failures += c < 0.999
    hf_vocab = json.load(open(tokenizer_json, encoding="utf-8"))["model"]["vocab"]
    tokens, scores = vocab["tokens"], vocab["tokenizer.ggml.scores"]
    types = vocab["tokenizer.ggml.token_type"]
    print(f"vocabulary: GGUF {len(tokens)} entries, tokenizer.json {len(hf_vocab)} entries")
    failures += len(tokens) != len(hf_vocab)
    text_diffs = [i for i, (t, (p, _)) in enumerate(zip(tokens, hf_vocab)) if t != p]
    score_diffs = [i for i, (s, (_, h)) in enumerate(zip(scores, hf_vocab))
                   if abs(s - h) > 1e-6 * max(1.0, abs(h))]
    print(f"  id->text differences: {len(text_diffs)}")
    for i in text_diffs:
        print(f"    id {i}: GGUF {tokens[i]!r} (type {types[i]}) vs tokenizer.json {hf_vocab[i][0]!r}")
    print(f"  id->score differences (> 1e-6 relative): {len(score_diffs)}")
    for i in score_diffs[:20]:
        print(f"    id {i} {tokens[i]!r}: GGUF {scores[i]} vs tokenizer.json {hf_vocab[i][1]}")
    print("ALL CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
