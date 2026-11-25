"""Freeze source splits using only FashionIQ image fingerprints, never labels.

Scope is FashionIQ validation galleries only; CIRR remains outside this audit.
Conservatively exclude *all* exact and radius-4 dHash candidates. A near match
is not asserted to be a semantic duplicate. The policy is fixed before scores.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from _bootstrap import ROOT
from zsconesep.data import validate_source_pair, resolve_image, sha256, Triplet, component_split
from zsconesep.contamination import screen
from zsconesep.io import write_json


def prepare(manifests, images, targets, output):
    if output.resolve() == manifests.resolve() or (output / 'source_train.json').exists():
        raise ValueError('Use a fresh output directory; frozen source manifests cannot be overwritten')
    train, val = [json.loads((manifests / f'{role}.json').read_text()) for role in ('source_train', 'source_val')]
    validate_source_pair(train, val)
    if (train.get('noise') or {}).get('requested_ratio', 0):
        raise ValueError('Screen before injecting controlled noise')
    target = json.loads(targets.read_text())
    if (target.get('benchmark') != 'FashionIQ' or target.get('split') != 'val'
        or target.get('complete_validation_galleries') is not True or not target.get('fingerprints')):
        raise ValueError('Complete audited FashionIQ validation image fingerprints required')
    cached = json.loads((manifests / 'integrity.json').read_text())['fingerprints']
    ids = sorted({r[k] for m in (train, val) for r in m['triplets'] for k in ('reference', 'target')})
    source = {}
    for i, identifier in enumerate(ids, 1):
        if identifier not in cached or sha256(resolve_image(images, identifier)) != cached[identifier]['sha256']:
            raise ValueError('Source image no longer matches its cached strict-decode audit: '+identifier)
        source[identifier] = cached[identifier]
        if i % 5000 == 0:
            print(f'Source immutable-byte verification: {i}/{len(ids)}', flush=True)
    report = screen(source, target['fingerprints'], radius=4)
    excluded = {r['source'] for r in report['matches']}
    rows = [Triplet(**r) for m in (train, val) for r in m['triplets']]
    kept = [r for r in rows if r.reference not in excluded and r.target not in excluded]
    aliases = {k: v['pixels'] for k, v in source.items()}
    first, second = component_split(kept, fraction=train['requested_val_fraction'], seed=train['seed'], aliases=aliases)
    output.mkdir(parents=True, exist_ok=True)
    report.update({'scope': ['FashionIQ/val'], 'policy': 'exclude_all_exact_and_radius4_near_candidates',
                   'near_candidates_are_confirmed_duplicates': False,
                   'source_fingerprints': source,
                   'target_image_fingerprints_path': str(targets.resolve()),
                   'target_image_fingerprints_sha256': sha256(targets),
                   'input_manifest_sha256': {role: sha256(manifests/f'{role}.json') for role in ('source_train','source_val')},
                   'excluded_source_images': sorted(excluded), 'removed_triplets': len(rows)-len(kept)})
    write_json(output/'image-screen.json', report)
    outputs = []
    for original, role, records in [(train, 'source_train', first), (val, 'source_val', second)]:
        result = {**original, 'role': role, 'triplets': [asdict(r) for r in records],
                  'actual_count': len(records), 'actual_fraction': len(records)/len(kept), 'noise': None,
                  'contamination_screening': 'conservative_exclusions_applied', 'evaluation_scope': ['FashionIQ/val'],
                  'excluded_image_ids': sorted(excluded), 'removed_triplets': len(rows)-len(kept)}
        outputs.append(result)
        write_json(output/f'{role}.json', result)
    validate_source_pair(*outputs)
    review = {'status': 'conservative_exclusions_applied', 'scope': ['FashionIQ/val'],
              'policy': report['policy'], 'screen_report_path': str((output/'image-screen.json').resolve()),
              'screen_report_sha256': sha256(output/'image-screen.json'),
              'manifest_sha256': {role: sha256(output/f'{role}.json') for role in ('source_train', 'source_val')},
              'excluded_source_images': len(excluded), 'removed_triplets': len(rows)-len(kept),
              'limitations': report['limitations']+' Only FashionIQ val galleries screened; no CIRR or full-dataset certification.'}
    write_json(output/'contamination-review.json', review)
    print(json.dumps({**review, 'source_train': len(first), 'source_val': len(second)}, indent=2), flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['manifests', 'images', 'targets', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    a=p.parse_args()
    prepare(a.manifests, a.images, a.targets, a.output)

if __name__=='__main__':
    main()
