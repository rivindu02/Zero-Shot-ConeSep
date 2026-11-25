"""Protocol exception regressions; synthetic fixtures are not experiments."""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from PIL import Image
from zsconesep import runtime as rt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import train_source
import evaluate_model


def fixture(root):
    base = {'schema_version': 1, 'dataset': 'LAION-CIR-Combined', 'annotation_sha256': 'a'*64,
            'seed': 42, 'requested_val_fraction': .25, 'noise': None}
    rows = [{'uid': str(i), 'reference': f'{2*i:07}', 'target': f'{2*i+1:07}',
             'modification': 'synthetic test fixture'} for i in range(4)]
    for role, selected in [('source_train', rows[:3]), ('source_val', rows[3:])]:
        (root / f'{role}.json').write_text(json.dumps({**base, 'role': role, 'triplets': selected}))
        for row in selected:
            for key in ('reference', 'target'):
                Image.new('RGB', (3, 4)).save(root / (row[key] + '.png'))
    return types.SimpleNamespace(config=ROOT / 'configs/zero_shot/cuda_dev.json', manifests=root,
                                 images=root, project=ROOT, persist=root)


class DevelopmentModeTests(unittest.TestCase):
    def test_exception_requires_explicit_bounded_development_configuration(self):
        cfg = json.loads((ROOT / 'configs/zero_shot/cuda_dev.json').read_text())
        train_source.validate_config(cfg)
        for changes in ({'screening_exception': None}, {'max_source_train_triplets': None},
                        {'epochs': 20}, {'benchmark_evaluation_allowed': True},
                        {'target_data_access_during_training': True}, {'accelerator': 'tpu'}):
            with self.assertRaises(ValueError):
                train_source.validate_config({**cfg, **changes})

    def test_development_waives_only_screening_and_records_pending_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = fixture(root)
            with patch.object(rt, 'check_smoke', return_value={'verified': True}):
                _, _, _, report = train_source.preflight(args)
            self.assertEqual(report['blockers'], [])
            self.assertTrue(report['development_only'])
            self.assertEqual(report['contamination_screening'], 'pending')
            self.assertFalse(report['benchmark_evaluation_allowed'])
            self.assertFalse((root / 'contamination-review.json').exists())
            with patch.object(rt, 'check_smoke', side_effect=ValueError('smoke pending')):
                _, _, _, report = train_source.preflight(args)
            self.assertEqual(report['blockers'], ['smoke pending'])
            args.config = ROOT / 'configs/zero_shot/cuda_small.json'
            with patch.object(rt, 'check_smoke', return_value={'verified': True}):
                _, _, _, report = train_source.preflight(args)
            self.assertEqual(len(report['blockers']), 1)
            self.assertIn('contamination', report['blockers'][0])

    def test_development_checkpoint_cannot_enter_benchmark_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection = root / 'selection.json'
            selection.write_text(json.dumps({'source_only': True, 'same_checkpoint_for_both_targets': True,
                'selection_metric': 'source_val_R@10', 'development_only': True,
                'benchmark_evaluation_allowed': False}))
            with self.assertRaisesRegex(ValueError, 'Unscreened development'):
                evaluate_model.freeze_selection(selection, root)
