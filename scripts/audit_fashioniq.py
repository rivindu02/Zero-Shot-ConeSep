"""Audit a supplied FashionIQ val dataset, without training or loading models.

Compare labels/splits to a pinned official checkout, strictly decode/hash every
validation gallery image, and save image-only fingerprints separately. No target
captions/labels are used to form or tune LAION training data.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
from _bootstrap import ROOT
from zsconesep.benchmarks import load_fashioniq
from zsconesep.data import fingerprint, sha256
from zsconesep.io import write_json


def audit(root, official, output):
    output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=official, text=True).strip()
    remote = subprocess.check_output(['git', 'remote', 'get-url', 'origin'], cwd=official, text=True).strip()
    if remote.removesuffix('.git').rstrip('/') != 'https://github.com/XiaoxiaoGuo/fashion-iq':
        raise ValueError('Reference checkout is not the official FashionIQ origin')
    report = {'root': str(root.resolve()), 'official_commit': commit, 'official_remote': remote,
              'split': 'val', 'benchmark': 'FashionIQ', 'compatible': False,
              'metadata': {}, 'categories': {}, 'errors': [], 'training_performed': False,
              'zero_shot_condition': 'LAION-only training/selection and independent image contamination screening required',
              'foundation_pretraining_contamination': 'not verifiable from these assets',
              'image_pixel_equivalence_to_original_downloads': 'unverified; local decode and hashes only'}
    images = {}
    for category in ('dress', 'shirt', 'toptee'):
        for folder, prefix in [('image_splits', 'split'), ('captions', 'cap')]:
            relative = f'{folder}/{prefix}.{category}.val.json'
            try:
                raw = (root / relative).read_bytes()
                ref = subprocess.check_output(['git', 'show', commit+':'+relative], cwd=official)
                same = json.loads(raw) == json.loads(ref)
                report['metadata'][relative] = {'sha256': sha256(root / relative), 'official_json_equal': same}
                if not same:
                    report['errors'].append('Nonofficial validation metadata: '+relative)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                report['errors'].append(relative+': '+str(error))
        try:
            collection = load_fashioniq(root, category)
            report['categories'][category] = {'gallery': len(collection['gallery']), 'queries': len(collection['queries'])}
            corrections = root / f'captions/correction_dict_{category}.json'
            report['metadata'][str(corrections.relative_to(root))] = {
                'sha256': sha256(corrections), 'scope': 'evaluation only; ConeSep caption corrections, not official FashionIQ labels'}
            for identifier, path in collection['gallery'].items():
                if identifier in images and images[identifier] != path:
                    raise ValueError('Ambiguous cross-category image: '+identifier)
                images[identifier] = path
        except (OSError, KeyError, ValueError) as error:
            report['errors'].append(category+': '+str(error))
    fingerprints = {}
    for i, (identifier, path) in enumerate(sorted(images.items()), 1):
        try:
            fingerprints[identifier] = fingerprint(Path(path))
        except (OSError, ValueError) as error:
            report['errors'].append(identifier+': '+str(error))
        if i % 500 == 0:
            print(f'FashionIQ strict decode/fingerprint: {i}/{len(images)}', flush=True)
    report['unique_gallery_images'] = len(images)
    report['strict_decode_passed'] = len(fingerprints)
    report['compatible'] = not report['errors'] and len(report['categories']) == 3 and len(fingerprints) == len(images)
    # A separate, labels-free artifact is the only target input for source screening.
    image_report = output / 'fashioniq-image-fingerprints.json'
    write_json(image_report, {'benchmark': 'FashionIQ', 'split': 'val', 'root': str(root.resolve()),
        'complete_validation_galleries': report['compatible'], 'fingerprints': fingerprints})
    report['image_fingerprints_sha256'] = sha256(image_report)
    write_json(output / 'fashioniq-audit.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fashioniq', type=Path, required=True)
    p.add_argument('--official', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = audit(args.fashioniq, args.official, args.output)
    print(json.dumps(report, indent=2), flush=True)
    if not report['compatible']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
