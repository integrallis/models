"""Read selected rows of tensors from BAAI/bge-m3's pytorch_model.bin by HTTP range requests.

Usage: python3 -I hf_tensor_rows.py <revision> <out.json> <tensor>:<row>[,<row>...] ...

pytorch_model.bin is a zip of a pickle (data.pkl) plus one raw little-endian storage per tensor.
The zip directory and data.pkl are read through ranged GETs; the pickle is loaded with stub
classes (no torch, nothing executed from it beyond building tuples), and only the requested rows
are fetched -- a few KB each instead of the 2.27 GB file.
"""
import io
import json
import pickle
import struct
import sys
import urllib.request
import zipfile

URL = "https://huggingface.co/BAAI/bge-m3/resolve/{rev}/pytorch_model.bin"


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request) as response:
            self.size = int(response.headers["Content-Length"])
            self.url = response.url  # follow the CDN redirect once

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(request) as response:
            data = response.read()
        self.pos += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


class Storage:
    def __init__(self, key, dtype):
        self.key, self.dtype = key, dtype


class TensorRef:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, size, stride


def rebuild_tensor(storage, offset, size, stride, *rest):
    return TensorRef(storage, offset, tuple(size), tuple(stride))


class StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return rebuild_tensor
        if module == "collections" and name == "OrderedDict":
            return dict
        if name.endswith("Storage"):
            return name
        raise pickle.UnpicklingError(f"refusing {module}.{name}")

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        return Storage(pid[2], pid[1])


def main(revision, out, *requests):
    archive = zipfile.ZipFile(io.BufferedReader(RangeFile(URL.format(rev=revision)), 1 << 20))
    names = archive.namelist()
    prefix = names[0].split("/")[0]
    state = StubUnpickler(io.BytesIO(archive.read(f"{prefix}/data.pkl"))).load()
    result = {"revision": revision, "tensors": {}}
    for request in requests:
        name, rows = request.split(":")
        tensor = state[name]
        if tensor.storage.dtype != "FloatStorage" or tensor.stride[1] != 1:
            raise SystemExit(f"{name}: unsupported {tensor.storage.dtype} stride {tensor.stride}")
        width = tensor.size[1]
        entry = {"shape": list(tensor.size), "rows": {}}
        with archive.open(f"{prefix}/data/{tensor.storage.key}") as storage:
            for row in map(int, rows.split(",")):
                storage.seek((tensor.offset + row * tensor.stride[0]) * 4)
                entry["rows"][str(row)] = list(struct.unpack(f"<{width}f", storage.read(width * 4)))
        result["tensors"][name] = entry
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(result, handle)


if __name__ == "__main__":
    main(*sys.argv[1:])
