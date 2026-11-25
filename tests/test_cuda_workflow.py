"""CUDA routing/guards on CPU; opt-in tiny device replay, never an experiment."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from zsconesep import runtime as rt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import train_source


class CudaRoutingTests(unittest.TestCase):
    def test_legacy_bert_aliases_are_recorded_and_collisions_fail(self):
        module = rt.smoke_module(ROOT)
        shapes, renames = module.normalized_bert_layout({
            'bert.LayerNorm.gamma': [768], 'bert.LayerNorm.beta': [768], 'other': [2]})
        self.assertEqual(shapes, {'bert.LayerNorm.weight': [768], 'bert.LayerNorm.bias': [768], 'other': [2]})
        self.assertEqual(renames['bert.LayerNorm.gamma'], 'bert.LayerNorm.weight')
        with self.assertRaisesRegex(ValueError, 'Colliding'):
            module.normalized_bert_layout({'bert.LayerNorm.gamma': [768], 'bert.LayerNorm.weight': [768]})

    def test_backend_and_precision_must_agree(self):
        cfg = json.loads((ROOT / 'configs/zero_shot/cuda_small.json').read_text())
        train_source.validate_config(cfg)
        for change in ({'accelerator': 'tpu'}, {'precision': 'fp32_native_candidate'},
                       {'accelerator': 'cpu'}, {'physical_batch_size': 1}):
            with self.assertRaises(ValueError):
                train_source.validate_config({**cfg, **change})

    def test_offline_cuda_smoke_records_revision_without_audit_stage(self):
        module = rt.smoke_module(ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'environment_audit').mkdir()
            (root / 'environment_audit/bert-assets.json').write_text('{}')
            argv = ['smoke', '--accelerator', 'cuda', '--stage', 'smoke',
                    '--project', str(ROOT), '--persist', str(root)]
            def passed(args, report, path):
                report['model_forward_backward_verified'] = True
            with patch.object(sys, 'argv', argv), patch.object(module, 'smoke', side_effect=passed), \
                 patch.object(module.subprocess, 'check_output', return_value=module.PIN), \
                 patch.object(module.subprocess, 'run') as run:
                run.return_value.returncode = 0
                module.main()
            self.assertEqual(rt.check_smoke(ROOT, root, 'cuda')['upstream_commit'], module.PIN)

    def test_tpu_smoke_cannot_authorize_cuda_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = root / 'environment_audit'
            audit.mkdir()
            report = {'stage_status': 'passed', 'model_forward_backward_verified': True,
                      'accelerator': 'tpu', 'upstream_commit': rt.smoke_module(ROOT).PIN,
                      'smoke_program_sha256': rt.sha256(ROOT / 'scripts/tpu_model_smoke.py')}
            (audit / 'real-model-smoke.json').write_text(json.dumps(report))
            with self.assertRaises(FileNotFoundError):
                rt.check_smoke(ROOT, root, 'cuda')
            (audit / 'real-model-smoke-cuda.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'CUDA model smoke required'):
                rt.check_smoke(ROOT, root, 'cuda')
            report['accelerator'] = 'cuda'
            (audit / 'real-model-smoke-cuda.json').write_text(json.dumps(report))
            self.assertEqual(rt.check_smoke(ROOT, root, 'cuda'), report)


@unittest.skipUnless(os.environ.get('CONESEP_TEST_CUDA') == '1' and importlib.util.find_spec('torch'),
                     'Opt-in CUDA replay requires CONESEP_TEST_CUDA=1 and PyTorch')
class CudaReplayTests(unittest.TestCase):
    def test_device_rng_optimizer_reload_and_inventory_on_reference_torch(self):
        import torch
        self.assertTrue(torch.cuda.is_available())
        with tempfile.TemporaryDirectory() as tmp:
            gen = torch.Generator().manual_seed(42)
            rt.verify_rng_roundtrip(gen, 'cuda')
            rt.verify_optimizer_resume(gen, Path(tmp), 'cuda')
            self.assertEqual(rt.runtime_inventory('cuda')['accelerator'], 'cuda')
            self.assertGreater(rt.memory_inventory('cuda')['max_memory_allocated'], 0)

    def test_full_checkpoint_replays_model_optimizer_scheduler_and_loader_rng(self):
        import torch
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.visual_encoder = torch.nn.Linear(3, 3)
                self.visual_encoder.requires_grad_(False)
                self.head = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(.3))
            def forward(self, x):
                return self.head(self.visual_encoder(x))
        with tempfile.TemporaryDirectory() as tmp:
            rt.seed_all(42)
            model = Model().cuda()
            gen = torch.Generator().manual_seed(42)
            opt = torch.optim.AdamW(model.head.parameters(), lr=.001)
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda epoch: 1.)
            def update():
                opt.zero_grad()
                model(torch.rand(4, 3, device='cuda')).square().sum().backward()
                opt.step()
                return rt.portable_state(model), torch.randperm(8, generator=gen)
            update()
            path = Path(tmp) / 'latest.pt'
            cfg = {'accelerator': 'cuda'}
            rt.save_training_state(path, model, opt, scheduler, gen, epoch=0, step=1,
                                   best=10., config=cfg, provenance={}, accelerator='cuda')
            expected, expected_order = update()
            rt.restore_training_state(path, model, opt, scheduler, gen, cfg, {}, 'cuda')
            actual, actual_order = update()
            self.assertTrue(torch.equal(expected_order, actual_order))
            self.assertTrue(all(torch.equal(expected[k], actual[k]) for k in expected))
            with self.assertRaisesRegex(ValueError, 'provenance differs'):
                rt.restore_training_state(path, model, opt, scheduler, gen, {}, {}, 'cuda')
