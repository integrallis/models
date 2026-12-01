"""Apply the frozen GLiNER2 rule: identical predicted spans and labels on all ten sentences, and
every score within 1e-3 of the reference. Fails closed on any missing, extra or errored case.
"""
import argparse
import json
import math
from pathlib import Path

SCORE_TOLERANCE = 1e-3  # frozen in experiments/architecture-parity/README.md


def load(path, ids):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ready, rows = rows[0], rows[1:]
    if ready.get('type') != 'ready' or ready.get('device') != ['cpu']:
        raise ValueError(f'{path}: missing CPU ready record')
    by_id = {row['id']: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(ids):
        raise ValueError(f'{path}: missing/extra/duplicate cases')
    return ready, by_id


def compare(cases_path, candidate_path, reference_path):
    ids = [json.loads(l)['id'] for l in Path(cases_path).read_text().splitlines() if l.strip()]
    candidate_ready, candidate = load(candidate_path, ids)
    reference_ready, reference = load(reference_path, ids)
    cases = []
    agreeing = 0
    max_delta = None
    for case_id in ids:
        a, b = candidate[case_id], reference[case_id]
        if 'error' in b:
            raise ValueError(f'reference failed on {case_id}: {b["error"]}')
        if 'error' in a:
            cases.append(dict(id=case_id, agree=False, reason='candidate produced no output',
                              candidateError=a['error'], referenceSpans=len(b['spans'])))
            continue
        key = lambda s: (s['label'], s['start'], s['end'], s['text'])
        left = {key(s): s['score'] for s in a['spans']}
        right = {key(s): s['score'] for s in b['spans']}
        same = set(left) == set(right)
        deltas = [abs(left[k] - right[k]) for k in set(left) & set(right)]
        finite = all(math.isfinite(v) for v in list(left.values()) + list(right.values()))
        case_max = max(deltas) if deltas else 0.0
        if deltas:
            max_delta = case_max if max_delta is None else max(max_delta, case_max)
        agree = same and finite and case_max <= SCORE_TOLERANCE
        agreeing += agree
        cases.append(dict(id=case_id, agree=agree, identicalSpansAndLabels=same, maxScoreDelta=case_max,
                          onlyCandidate=sorted(set(left) - set(right)),
                          onlyReference=sorted(set(right) - set(left))))
    return dict(row='GLiNER2', rule='identical spans and labels on 10/10 sentences, every score within 1e-3',
                scoreTolerance=SCORE_TOLERANCE, sentences=len(ids), sentencesAgreeing=agreeing,
                maxScoreDelta=max_delta, candidateLoaded=candidate_ready.get('loaded'),
                candidateLoadError=candidate_ready.get('loadError'),
                referenceVersions=reference_ready.get('versions'),
                verdict='PASS' if agreeing == len(ids) else 'FAIL', cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['cases', 'candidate', 'reference', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.cases, args.candidate, args.reference)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f"{report['verdict']}: {report['sentencesAgreeing']}/{report['sentences']} sentences agree; "
          f"max score delta {report['maxScoreDelta']}; Models loaded={report['candidateLoaded']}")
    raise SystemExit(0 if report['verdict'] == 'PASS' else 1)
