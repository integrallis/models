#!/usr/bin/env python3
"""Collect the llama.cpp oracle for the Qwen3-Reranker parity check (#355).

Starts an upstream llama-server in rerank mode on the pinned GGUF, then writes its raw responses:

  llama-server-rerank.json  one POST /rerank response per query in pairs.json
  llama-server-tokens.json  POST /tokenize of every rendered pair prompt, the way the server
                            renders it (format_rerank_template, parse_special, no added specials)

Standard library only. Usage:

  oracle.py --server ~/Code/llama.cpp/build-rerank-oracle/bin/llama-server \
            --model ~/.jvllm/models/qwen3-reranker-0.6b-q8_0.gguf
"""

import argparse
import json
import pathlib
import struct
import subprocess
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
TEMPLATE_KEY = "tokenizer.chat_template.rerank"


def rerank_template(model):
    """Reads tokenizer.chat_template.rerank from the GGUF header."""
    with open(model, "rb") as handle:
        data = handle.read(64 * 1024 * 1024)
    position = 4

    def read(fmt):
        nonlocal position
        value = struct.unpack_from("<" + fmt, data, position)[0]
        position += struct.calcsize("<" + fmt)
        return value

    def read_string():
        nonlocal position
        length = read("Q")
        value = data[position : position + length].decode("utf-8")
        position += length
        return value

    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def read_value(kind):
        if kind == 8:
            return read_string()
        if kind == 9:
            element = read("I")
            return [read_value(element) for _ in range(read("Q"))]
        return read(scalar[kind])

    read("I")  # version
    read("Q")  # tensor count
    for _ in range(read("Q")):
        key = read_string()
        value = read_value(read("I"))
        if key == TEMPLATE_KEY:
            return value
    raise SystemExit("no " + TEMPLATE_KEY + " in " + str(model))


def post(port, path, body):
    request = urllib.request.Request(
        "http://127.0.0.1:%d%s" % (port, path),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=18355)
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args()

    pairs = json.loads((HERE / "pairs.json").read_text(encoding="utf-8"))
    template = rerank_template(arguments.model)
    command = [
        arguments.server,
        "-m", arguments.model,
        "--rerank",
        "--port", str(arguments.port),
        "--host", "127.0.0.1",
        "-c", "8192",
        "-t", str(arguments.threads),
        "-np", "1",
    ]
    log = open(HERE / "llama-server.log", "w", encoding="utf-8")
    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            try:
                with urllib.request.urlopen(
                    "http://127.0.0.1:%d/health" % arguments.port, timeout=5
                ) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            raise SystemExit("llama-server did not become healthy")

        reranked = []
        tokens = []
        for entry in pairs["queries"]:
            request = {
                "query": entry["query"],
                "documents": entry["documents"],
                "top_n": len(entry["documents"]),
            }
            response = post(arguments.port, "/rerank", request)
            # The server echoes the model path; keep only the file name out of the committed record.
            response["model"] = pathlib.Path(response.get("model", "")).name
            reranked.append({"request": request, "response": response})
            for index, document in enumerate(entry["documents"]):
                prompt = template.replace("{query}", entry["query"], 1).replace(
                    "{document}", document, 1
                )
                request = {"content": prompt, "add_special": False, "parse_special": True}
                tokens.append(
                    {
                        "query": entry["query"],
                        "index": index,
                        "tokens": post(arguments.port, "/tokenize", request)["tokens"],
                    }
                )
        (HERE / "llama-server-rerank.json").write_text(
            json.dumps(
                {
                    "command": ["llama-server", "-m", pathlib.Path(arguments.model).name]
                    + command[3:],
                    "queries": reranked,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (HERE / "llama-server-tokens.json").write_text(
            json.dumps({"pairs": tokens}, indent=1) + "\n", encoding="utf-8"
        )
    finally:
        server.terminate()
        server.wait(timeout=60)
        log.close()


if __name__ == "__main__":
    main()
