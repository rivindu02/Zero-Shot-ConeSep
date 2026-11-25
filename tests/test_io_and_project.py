import ast
import importlib.util
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from zsconesep.io import atomic_write, write_json

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


class IOTests(unittest.TestCase):
    def test_score_export_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.save(folder/"scores.npy", [[10.,9.,8.], [10.,8.,9.]])
            metadata = {"gallery_ids": ["a","b","c"], "target_ids": ["b","b"],
                        "reference_ids": ["a","a"], "subsets": [["a","b"],["a","b"]]}
            (folder/"metadata.json").write_text(json.dumps(metadata))
            subprocess.run([sys.executable, str(ROOT/"scripts/evaluate_scores.py"),
                            "--scores", str(folder/"scores.npy"), "--metadata", str(folder/"metadata.json"),
                            "--benchmark", "cirr_val", "--output", str(folder/"metrics"),
                            "--checkpoint-sha256", "0"*64], capture_output=True, text=True, check=True)
            result = json.loads((folder/"metrics.json").read_text())
            self.assertEqual(result["metrics"]["R@1"], 50.)
            self.assertEqual(result["metrics"]["combined"], 100.)
            self.assertTrue((folder/"metrics.csv").is_file())

    def test_math_audit_cli_emits_json(self):
        completed = subprocess.run([sys.executable, str(ROOT/"scripts/math_audit.py")],
                                   capture_output=True, text=True, check=True)
        report = json.loads(completed.stdout)
        self.assertFalse(report["upstream_zero_selected_noisy_mask_feasible"])
        self.assertFalse(report["upstream_fidelity_all_below_boundary_is_finite"])

    def test_data_cli_with_explicit_synthetic_fixtures(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = []
            for i in range(12):
                Image.new("RGB", (8,8), (i*17, 0, 0)).save(folder/f"{i:07}.png")
            for i in range(0,12,2):
                rows.append({"ref_image_id": i, "tgt_image_id": i+1, "relative_cap": "synthetic unit test only"})
            annotations = folder/"annotations.json"
            annotations.write_text(json.dumps(rows))
            completed = subprocess.run([sys.executable, str(ROOT/"scripts/data.py"), "prepare",
                                        "--annotations", str(annotations), "--variant", "LAION-CIR-Combined",
                                        "--images", str(folder), "--output", str(folder/"output")],
                                       capture_output=True, text=True, check=True)
            counts = json.loads(completed.stdout)
            self.assertEqual(counts["train"]+counts["val"], 6)
            from zsconesep.data import validate_source_pair
            validate_source_pair(json.loads((folder/"output/source_train.json").read_text()),
                                 json.loads((folder/"output/source_val.json").read_text()))

    def test_atomic_failure_preserves_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.json"
            write_json(path, {"valid": True})
            def broken(temporary):
                temporary.write_text("incomplete")
                raise RuntimeError("interrupted")
            with self.assertRaises(RuntimeError):
                atomic_write(path, broken)
            self.assertEqual(json.loads(path.read_text()), {"valid": True})
            self.assertFalse(list(Path(tmp).glob("*.partial")))

    def test_source_snapshot_is_syntactically_complete(self):
        source = ROOT / "docs/upstream_snapshots/ConeSep.py.txt"
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ConeSep")
        self.assertIn("forward", {n.name for n in cls.body if isinstance(n, ast.FunctionDef)})
        self.assertEqual(len(source.read_text().splitlines()), 533)

    def test_notebooks_have_valid_python_cells(self):
        notebooks = list((ROOT/"notebooks").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 6)
        for path in notebooks:
            notebook = json.loads(path.read_text())
            self.assertEqual(notebook["nbformat"], 4)
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]), filename=path.name)


@unittest.skipUnless(HAS_TORCH, "PyTorch unavailable locally; execute on CPU Colab/server")
class TorchTests(unittest.TestCase):
    def test_upstream_fidelity_and_sinkhorn_functions(self):
        # Execute actual upstream function ASTs without importing LAVIS/sklearn/CUDA.
        import torch
        tree = ast.parse((ROOT/"docs/upstream_snapshots/ConeSep.py.txt").read_text())
        wanted = {"fidelity_measure", "sinkhorn_log_domain_torch", "query_oriented_learning"}
        isolated = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted], type_ignores=[])
        namespace = {"torch": torch}
        exec(compile(isolated, "upstream_isolated", "exec"), namespace)
        sim = torch.diag(torch.tensor([.1,.5,1.]))
        values = namespace["fidelity_measure"](sim, 0.)
        self.assertTrue(torch.isfinite(values).all())
        self.assertAlmostEqual(values.max().item(), .1875)
        cost = torch.zeros(4,8)
        mask = torch.ones(4,8, dtype=torch.int64)
        plan = namespace["sinkhorn_log_domain_torch"](torch.full((4,),.25), torch.full((8,),.125), cost, mask)
        self.assertEqual(plan.shape, (4,8))
        torch.testing.assert_close(plan.sum(1), torch.full((4,),.25))
        self.assertTrue(torch.isfinite(plan).all())

    def test_prompt_shape_and_backprop_diagnostic(self):
        import torch
        # Shape contract / tensor autograd only, not a BLIP-2 model smoke test.
        prompt = torch.nn.Parameter(torch.randn(1,32,768))
        self.assertEqual(prompt.shape, (1,32,768))
        loss = prompt.square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(prompt.grad).all())

    def test_checkpoint_resume_matches_next_update(self):
        import torch
        from zsconesep.io import save_checkpoint, load_checkpoint
        torch.manual_seed(42)
        model = torch.nn.Linear(3,2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        generator = torch.Generator().manual_seed(5)
        def step(m, o):
            x = torch.randn(4,3)
            loss = m(x).square().mean()
            o.zero_grad()
            loss.backward()
            o.step()
        step(model,optimizer)
        scheduler.step()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"resume.pt"
            save_checkpoint(path, model=model, optimizer=optimizer, scheduler=scheduler, scaler=None,
                            epoch=0, step=1, best_source_metric=10., config={"source":"laion"},
                            initialization={"type":"synthetic_unit_test"}, loader_generator=generator)
            expected_rng = (random.random(), np.random.rand(), torch.rand(1))
            step(model, optimizer)
            expected = {k:v.clone() for k,v in model.state_dict().items()}
            restored = torch.nn.Linear(3,2)
            opt = torch.optim.AdamW(restored.parameters(), lr=.01)
            sched = torch.optim.lr_scheduler.StepLR(opt, 1)
            payload = load_checkpoint(path, model=restored, optimizer=opt, scheduler=sched, scaler=None,
                                      expected_config={"source":"laion"}, loader_generator=generator)
            actual_rng = (random.random(), np.random.rand(), torch.rand(1))
            self.assertEqual(expected_rng[:2], actual_rng[:2])
            torch.testing.assert_close(expected_rng[2], actual_rng[2])
            step(restored,opt)
            for k,v in restored.state_dict().items():
                torch.testing.assert_close(v, expected[k])
            self.assertEqual(payload["global_step"], 1)
            with self.assertRaisesRegex(ValueError,"configuration"):
                load_checkpoint(path, model=restored, optimizer=opt, scheduler=sched, scaler=None,
                                expected_config={"source":"CIRR"}, loader_generator=generator)


if __name__ == "__main__":
    unittest.main()
