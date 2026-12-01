"""Count how many float32 values in BAAI/bge-m3's pytorch_model.bin are exactly float16-representable.

Usage: python -I f16_exactness.py <pytorch_model.bin> > f16-exactness.txt

Explains why the FP16 GGUF can agree with the float32 PyTorch reference to ~1e-7: if every weight
survives a float32 -> float16 -> float32 round trip, the FP16 file carries the checkpoint without
loss and the remaining difference is accumulation order alone.
"""
import sys

import torch


def main(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    total = exact = 0
    inexact = []
    for name, tensor in state.items():
        if not tensor.is_floating_point():
            print(f"skip non-float {name} {tensor.dtype}")
            continue
        t = tensor.float()
        same = int((t.half().float() == t).sum())
        total += t.numel()
        exact += same
        if same != t.numel():
            inexact.append((name, t.numel() - same, t.numel()))
    print(f"tensors {len(state)}, float values {total}, float16-exact {exact}")
    for name, bad, n in inexact:
        print(f"  {name}: {bad} of {n} values not float16-exact")
    print("ALL FLOAT16-EXACT" if exact == total else f"{total - exact} VALUES NOT FLOAT16-EXACT")


if __name__ == "__main__":
    main(*sys.argv[1:])
