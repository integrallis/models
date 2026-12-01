"""Reference arm: the publisher's gliner2 package (PyPI) on CPU in float32, entity extraction.

Adapted from experiments/gliner25-decide/reference_worker.py: the same load call
(AutoExtractor.from_pretrained, local files only, standard attention, CPU) and the same
placement/dtype attestation, but the extraction API instead of classification, because the
protocol row compares predicted spans and labels.

Every case calls extract_entities(text, labels, threshold=0.5, include_confidence=True,
include_spans=True); 0.5 is the package's default threshold (gliner2/inference/runtime.py).
"""
import argparse
import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with python -I
from snapshot import verify  # noqa: E402

THRESHOLD = 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    manifest = verify(args.snapshot, args.manifest)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from gliner2 import AutoExtractor
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        model = AutoExtractor.from_pretrained(str(args.snapshot), local_files_only=True,
                                             attention_backend='standard', map_location='cpu')
        model.eval()
    placements = sorted({str(p.device) for p in model.parameters()})
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    if placements != ['cpu'] or dtypes != ['torch.float32']:
        raise ValueError(('unexpected placement/dtype', placements, dtypes))
    versions = {name: importlib.metadata.version(name)
                for name in ['gliner2', 'torch', 'transformers', 'tokenizers', 'safetensors', 'numpy']}
    rows = [dict(type='ready', backend='publisher-gliner2', modelClass=type(model).__name__,
                 snapshot=manifest, device=placements, dtype=dtypes, threads=torch.get_num_threads(),
                 versions=versions, python=platform.python_version(), machine=platform.machine(),
                 system=platform.platform(), threshold=THRESHOLD)]
    cases = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    for case in cases:
        with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
            result = model.extract_entities(case['text'], case['labels'], threshold=THRESHOLD,
                                            include_confidence=True, include_spans=True)
        spans = []
        for label, found in result['entities'].items():
            for entity in found:
                spans.append(dict(label=label, start=entity['start'], end=entity['end'],
                                  text=entity['text'], score=entity['confidence']))
        spans.sort(key=lambda s: (s['start'], s['end'], s['label']))
        rows.append(dict(id=case['id'], spans=spans, raw=result))
    args.output.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows))


if __name__ == '__main__':
    main()
