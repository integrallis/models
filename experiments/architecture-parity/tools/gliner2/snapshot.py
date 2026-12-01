"""Pin or verify every file of the fastino/gliner2-base-v1 snapshot (size + SHA-256).

  snapshot.py write  --snapshot DIR --output snapshot.json   (once, when the pin is created)
  snapshot.py verify --snapshot DIR --manifest snapshot.json (before every run)

The file list is every inference file at the pinned revision; the model card's README, SKILL.md
and images are not read by either engine and are not pinned.
"""
import argparse
import hashlib
import json
from pathlib import Path

REPOSITORY = 'fastino/gliner2-base-v1'
REVISION = 'f9634218e53580c56edf0de97ca1a7d3f1c2354e'
FILES = {
    'added_tokens.json': 'tokenizer',
    'config.json': 'configuration',
    'encoder_config/config.json': 'configuration',
    'model.safetensors': 'extraction-model',
    'special_tokens_map.json': 'tokenizer',
    'spm.model': 'tokenizer',
    'tokenizer.json': 'tokenizer',
    'tokenizer_config.json': 'tokenizer',
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(directory, output):
    files = [dict(path=name, role=role, sha256=digest(Path(directory) / name),
                  sizeBytes=(Path(directory) / name).stat().st_size) for name, role in sorted(FILES.items())]
    manifest = dict(id='fastino_gliner2_base_v1_f32',
                    sourceUri=f'https://huggingface.co/{REPOSITORY}', revision=REVISION, files=files)
    Path(output).write_text(json.dumps(manifest, indent=2) + '\n')


def verify(directory, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    for entry in manifest['files']:
        path = Path(directory) / entry['path']
        if path.stat().st_size != entry['sizeBytes'] or digest(path) != entry['sha256']:
            raise ValueError('snapshot identity mismatch: ' + entry['path'])
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['write', 'verify'])
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if args.mode == 'write':
        write(args.snapshot, args.output)
    else:
        verify(args.snapshot, args.manifest)
        print('snapshot verified')
