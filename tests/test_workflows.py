"""Protocol/metadata/resume regression tests; fixtures are not experiment results."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from zsconesep import runtime as rt
from zsconesep.benchmarks import load_cirr, load_fashioniq, safe_path, source_collection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_source
import evaluate_model
from review_contamination import review_and_split


def manifests():
    base = {"schema_version": 1, "dataset": "LAION-CIR-Combined", "annotation_sha256": "a"*64,
            "seed": 42, "requested_val_fraction": .25, "noise": None}
    rows = [{"uid": str(i), "reference": f"{i*2:07}", "target": f"{i*2+1:07}",
             "modification": "synthetic fixture only"} for i in range(12)]
    return [{**base, "role": "source_train", "triplets": rows[:9]},
            {**base, "role": "source_val", "triplets": rows[9:]}]


class WorkflowTests(unittest.TestCase):
    def make_fashion(self, root):
        (root / "captions").mkdir(parents=True)
        (root / "image_splits").mkdir()
        (root / "images").mkdir()
        for name in ("ref", "target", "distractor"):
            Image.new("RGB", (3, 4)).save(root / f"images/{name}.png")
        for category in ("dress", "shirt", "toptee"):
            (root / f"image_splits/split.{category}.val.json").write_text(json.dumps(["ref", "target", "distractor"]))
            (root / f"captions/cap.{category}.val.json").write_text(json.dumps([
                {"candidate": "ref", "target": "target", "captions": ["BLU, Top", "Longer!"]}]))
            (root / f"captions/correction_dict_{category}.json").write_text(json.dumps({"blu": "blue"}))

    def make_cirr(self, root, split):
        (root / "captions").mkdir(parents=True, exist_ok=True)
        (root / "image_splits").mkdir(exist_ok=True)
        ids = ["ref", "target", "other", "last", "five", "six"]
        for name in ids:
            Image.new("RGB", (3, 4)).save(root / f"{name}.png")
        (root / f"image_splits/split.rc2.{split}.json").write_text(json.dumps({n: f"./{n}.png" for n in ids}))
        row = {"pairid": 42, "reference": "ref", "caption": "fixture", "img_set": {"members": ids}}
        if split == "val":
            row["target_hard"] = "target"
        (root / f"captions/cap.rc2.{split}.json").write_text(json.dumps([row]))

    def test_fashion_retains_full_gallery_and_both_corrected_captions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_fashion(root)
            data = load_fashioniq(root, "dress")
            self.assertEqual(len(data["gallery"]), 3)  # includes unused distractor
            self.assertEqual(data["queries"][0]["text"], "blue top and longer")
            (root / "images/distractor.png").unlink()
            with self.assertRaises(FileNotFoundError):
                load_fashioniq(root, "dress")

    def test_cirr_reads_only_selected_split_and_preserves_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_cirr(root, "test1")
            data = load_cirr(root, "test1")
            self.assertEqual(data["queries"][0]["uid"], "42")
            self.assertNotIn("target", data["queries"][0])
            self.assertEqual(len(data["gallery"]), 6)
            self.assertFalse((root / "captions/cap.rc2.train.json").exists())

    def test_cirr_rejects_duplicate_pairs_and_invalid_subsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_cirr(root, "val")
            file = root / "captions/cap.rc2.val.json"
            rows = json.loads(file.read_text())
            file.write_text(json.dumps(rows*2))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_cirr(root, "val")
            rows[0]["img_set"]["members"] = ["ref"]*6
            file.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "subset"):
                load_cirr(root, "val")

    def test_image_paths_cannot_escape_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "escapes"):
                safe_path(Path(tmp), "../secret.png")

    def test_test1_submission_schema_and_rank_exclusion(self):
        ids = ["ref", "b", "a", "c", "d"]
        rank = rt.ranked_ids(np.array([100., 2., 2., 1., 0.]), ids, "ref", 50)
        self.assertEqual(rank, ["b", "a", "c", "d"])
        subset = rt.ranked_ids(np.array([100., 2., 2., 1., 0.]), ids, "ref", 3, ["ref", "a", "c", "d"])
        rows = [{"uid": "42", "ranking": rank, "subset_ranking": subset}]
        self.assertEqual(evaluate_model.submission(rows), {"version": "rc2", "metric": "recall", "42": rank})
        self.assertEqual(evaluate_model.submission(rows, True)["42"], ["a", "c", "d"])
        with self.assertRaises(ValueError):
            evaluate_model.submission(rows*2)

    def test_fashion_aggregation_requires_all_categories_same_checkpoint(self):
        reports = [{"category": c, "checkpoint_sha256": "a"*64, "metrics": {"R@10": 10.*i, "R@50": 30.*i}}
                   for i, c in enumerate(("dress", "shirt", "toptee"), 1)]
        self.assertEqual(evaluate_model.aggregate_fashioniq(reports)["average"], 40.)
        reports[1]["checkpoint_sha256"] = "b"*64
        with self.assertRaises(ValueError):
            evaluate_model.aggregate_fashioniq(reports)

    def test_frozen_selection_refuses_changed_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"fixture-not-real-weights")
            selection = root / "selection.json"
            data = {"checkpoint": str(checkpoint), "sha256": rt.sha256(checkpoint), "source_only": True,
                    "same_checkpoint_for_both_targets": True, "selection_metric": "source_val_R@10"}
            selection.write_text(json.dumps(data))
            evaluate_model.freeze_selection(selection, root)
            checkpoint.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                evaluate_model.freeze_selection(selection, root)
            data["sha256"] = rt.sha256(checkpoint)
            selection.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "already frozen"):
                evaluate_model.freeze_selection(selection, root)

    def test_training_config_rejects_unsafe_protocol_and_infeasible_batch(self):
        cfg = json.loads((ROOT / "configs/zero_shot/small.json").read_text())
        train_source.validate_config(cfg)
        for change in [{"target_data_access_during_training": True}, {"precision": "bf16"},
                       {"omega": .1}, {"workers": 2}, {"gradient_accumulation": 4}]:
            with self.assertRaises(ValueError):
                train_source.validate_config({**cfg, **change})

    def test_preflight_reports_smoke_and_screening_blockers_without_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for m in manifests():
                (root / f"{m['role']}.json").write_text(json.dumps(m))
                for row in m["triplets"]:
                    for k in ("reference", "target"):
                        Image.new("RGB", (3, 4)).save(root / f"{row[k]}.png")
            args = types.SimpleNamespace(config=ROOT / "configs/zero_shot/small.json", manifests=root,
                                         images=root, project=ROOT, persist=root)
            with patch.object(rt, "check_smoke", side_effect=ValueError("smoke pending")):
                _, _, _, report = train_source.preflight(args)
            self.assertEqual(report["status"], "blocked")
            self.assertEqual(len(report["blockers"]), 2)
            self.assertFalse(report["training_executed"])

    def test_review_requires_explicit_decisions_and_resplits_disjointly(self):
        train, val = manifests()
        fingerprints = {r[k]: {"pixels": r[k]} for m in (train, val) for r in m["triplets"] for k in ("reference", "target")}
        report = {"source_fingerprints": fingerprints, "matches": [
            {"source": "0000000", "target": "CIRR/x", "kind": "exact_bytes"},
            {"source": "0000002", "target": "FashionIQ/y", "kind": "near_candidate"}]}
        with self.assertRaisesRegex(ValueError, "Every near"):
            review_and_split(train, val, report, {})
        a, b = review_and_split(train, val, report, {"0000002|FashionIQ/y": "different"})
        from zsconesep.data import validate_source_pair
        validate_source_pair(a, b)
        self.assertEqual(len(a["triplets"])+len(b["triplets"]), 11)
        self.assertFalse(any(r["reference"] == "0000000" for m in (a, b) for r in m["triplets"]))

    def test_source_validation_gallery_includes_every_unique_image(self):
        _, val = manifests()
        data = source_collection(val, Path("/fixture"))
        self.assertEqual(len(data["gallery"]), 6)
        with self.assertRaises(ValueError):
            source_collection(manifests()[0], Path("/fixture"))

    def test_notebook_sync_payload_matches_files(self):
        for number in ("04", "05"):
            path = next((ROOT / "notebooks").glob(f"{number}_*.ipynb"))
            nb = json.loads(path.read_text())
            sync = next(c for c in nb["cells"] if c.get("id", "").endswith("-sync"))
            tree = ast.parse("".join(sync["source"]))
            node = next(n for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "FILES")
            for relative, source in ast.literal_eval(node.value).items():
                self.assertEqual((ROOT / relative).read_text(), source, relative)

    def test_evaluation_preflight_cli_needs_no_model_or_tpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_fashion(root / "fiq")
            self.make_cirr(root / "cirr", "val")
            process = subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_model.py"),
                "--persist", str(root), "--selection", str(root / "not-trained.json"),
                "--fashioniq", str(root / "fiq"), "--cirr", str(root / "cirr"),
                "--output", str(root / "output")], capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads((root / "output/preflight.json").read_text())
            self.assertFalse(report["inference_executed"])
            self.assertFalse(report["selection_exists"])
            self.assertEqual(len(report["collections"]), 4)
            self.assertFalse((root / "output/frozen-selection.json").exists())


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable locally; real TPU tests remain required")
class CheckpointWorkflowTests(unittest.TestCase):
    def test_non_eva_resume_replays_next_cpu_update_with_optimizer_and_rng(self):
        import torch
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.visual_encoder = torch.nn.Linear(3, 3)
                for p in self.visual_encoder.parameters():
                    p.requires_grad_(False)
                self.head = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(.3))
            def forward(self, x):
                return self.head(self.visual_encoder(x))
        with tempfile.TemporaryDirectory() as tmp, patch.object(rt, "accelerator_rng", return_value=(torch.get_rng_state, torch.set_rng_state)):
            rt.seed_all(42)
            model = Model()
            gen = torch.Generator().manual_seed(42)
            opt = torch.optim.AdamW(model.head.parameters(), lr=.001)
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda epoch: 1.)
            def update():
                opt.zero_grad()
                model(torch.rand(4, 3)).square().sum().backward()
                opt.step()
                return rt.cpu_tree(model.state_dict())
            update()
            path = Path(tmp) / "latest.pt"
            rt.save_training_state(path, model, opt, scheduler, gen, epoch=0, step=1, best=10., config={}, provenance={})
            expected = update()
            rt.restore_training_state(path, model, opt, scheduler, gen, {}, {})
            actual = update()
            self.assertTrue(all(torch.equal(expected[k], actual[k]) for k in expected))
            with self.assertRaisesRegex(ValueError, "provenance differs"):
                rt.restore_training_state(path, model, opt, scheduler, gen, {"changed": True}, {})


if __name__ == "__main__":
    unittest.main()
