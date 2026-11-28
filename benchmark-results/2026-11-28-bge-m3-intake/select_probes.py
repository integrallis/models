"""Deterministically select parity probes from google/wmt24pp (Apache-2.0).

Usage: python3 -I select_probes.py <dir with en-*.jsonl at revision fd7405c0...> > probes.txt

English: the first two qualifying source segments per domain, read from en-de_DE.jsonl.
Each other language: the first qualifying target segment per domain from its own file.
Qualifying: not is_bad_source, domain != canary, no newline or tab in the chosen text,
20 <= len(text) <= 300 characters.
"""
import json
import sys
from pathlib import Path

LANGS = ["de_DE", "fr_FR", "es_MX", "ru_RU", "ar_EG", "zh_CN", "ja_JP", "ko_KR", "hi_IN"]


def qualifying(path, field):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        text = row[field]
        if row["is_bad_source"] or row["domain"] == "canary":
            continue
        if "\n" in text or "\r" in text or "\t" in text:
            continue
        if not 20 <= len(text) <= 300:
            continue
        yield row["domain"], text


def first_per_domain(rows, per_domain):
    taken = {}
    for domain, text in rows:
        bucket = taken.setdefault(domain, [])
        if len(bucket) < per_domain:
            bucket.append(text)
    return [text for domain in sorted(taken) for text in taken[domain]]


def main(directory):
    out = first_per_domain(qualifying(Path(directory) / "en-de_DE.jsonl", "source"), 2)
    for lang in LANGS:
        out += first_per_domain(qualifying(Path(directory) / f"en-{lang}.jsonl", "target"), 1)
    sys.stdout.write("".join(text + "\n" for text in out))


if __name__ == "__main__":
    main(sys.argv[1])
