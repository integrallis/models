"""Build the ten GLiNER2 parity sentences from the WNUT-17 test split (CC-BY 4.0).

Selection rule, fixed before any model ran: the first ten sentences of
leondz/emerging_entities_17 emerging.test.annotated at commit e52a2d2a71ac, in file order,
tokens joined by one ASCII space exactly as stored (no detokenization). Labels are the six
WNUT-17 entity types, lower-cased: person, location, group, creative work, corporation, product.
Gold tags are carried along for reference only; parity compares the two engines, not accuracy.
"""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_URL = ('https://raw.githubusercontent.com/leondz/emerging_entities_17/'
              'e52a2d2a71ac1a051ca2d532eef28653c5c02603/emerging.test.annotated')
SOURCE_SHA256 = '2aa79b764e56ec9264a1b30fdd9b70195bd00ff400b62edd8f399d5f13c178f0'
LABELS = ['person', 'location', 'group', 'creative work', 'corporation', 'product']
COUNT = 10


def sentences(text):
    current = []
    for line in text.splitlines():
        if not line.strip():
            if current:
                yield current
                current = []
            continue
        token, tag = line.split('\t')
        current.append((token, tag))
    if current:
        yield current


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True, help='downloaded emerging.test.annotated')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = args.source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise SystemExit('source digest mismatch: ' + SOURCE_URL)
    rows = []
    for index, sentence in enumerate(sentences(data.decode('utf-8'))):
        if index == COUNT:
            break
        rows.append(dict(id=f'wnut17-test-{index:02d}', text=' '.join(t for t, _ in sentence),
                         labels=LABELS, goldTags=[g for _, g in sentence]))
    if len(rows) != COUNT:
        raise SystemExit('fewer than ten sentences')
    args.output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


if __name__ == '__main__':
    main()
