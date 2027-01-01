#!/usr/bin/env python3
"""Checks that cls.output.weight rows 0 and 1 of the Q8_0 GGUF are token_embd rows of yes and no.

The conversion builds cls.output from the tied LM head's yes and no rows (conversion/qwen.py
_get_cls_out_tensor); both tensors are Q8_0 quantized per 32-value block from the same source
rows, so matching rows must be byte-identical. Usage: head_rows_check.py GGUF YES_ID NO_ID
"""
import struct
import sys

Q8_0_BLOCK = 34  # f16 scale + 32 int8 values


def tensors(data):
    position = 4

    def read(fmt):
        nonlocal position
        value = struct.unpack_from("<" + fmt, data, position)[0]
        position += struct.calcsize("<" + fmt)
        return value

    def string():
        nonlocal position
        length = read("Q")
        value = data[position:position + length].decode("utf-8")
        position += length
        return value

    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def skip(kind):
        if kind == 8:
            string()
        elif kind == 9:
            element = read("I")
            for _ in range(read("Q")):
                skip(element)
        else:
            read(scalar[kind])

    read("I")
    count = read("Q")
    alignment = 32
    for _ in range(read("Q")):
        key = string()
        kind = read("I")
        if key == "general.alignment":
            alignment = read("I")
        else:
            skip(kind)
    infos = {}
    for _ in range(count):
        name = string()
        dims = [read("Q") for _ in range(read("I"))]
        kind = read("I")
        infos[name] = (dims, kind, read("Q"))
    base = (position + alignment - 1) // alignment * alignment
    return infos, base


def main():
    path, yes, no = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with open(path, "rb") as handle:
        data = handle.read()
    infos, base = tensors(data)
    width = infos["cls.output.weight"][0][0]
    row = width // 32 * Q8_0_BLOCK
    head = base + infos["cls.output.weight"][2]
    embed = base + infos["token_embd.weight"][2]
    for label, index, token in (("yes", 0, yes), ("no", 1, no)):
        same = data[head + index * row: head + (index + 1) * row] == data[embed + token * row: embed + (token + 1) * row]
        print("cls.output row %d == token_embd row %d (%s): %s" % (index, token, label, same))


if __name__ == "__main__":
    main()
