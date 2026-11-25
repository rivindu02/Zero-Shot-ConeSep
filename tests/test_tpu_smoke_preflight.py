"""CPU-only tests for the smoke candidate's source/asset preflight, not TPU results."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tpu_model_smoke_candidate", ROOT / "scripts/tpu_model_smoke.py")
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)


class ModelPreflightTests(unittest.TestCase):
    def eva_fixture(self):
        return json.loads((ROOT / "tests/fixtures/eva_checkpoint_layout.json").read_text())

    def approve_eva(self, expected, loaded, **overrides):
        context = {"module": "lavis.models.eva_vit", "depth": 39, "width": 1408, **overrides}
        return candidate.approved_eva_unused_keys(expected, loaded, **context)

    def test_actual_eva_layout_accepts_only_the_17_observed_unused_tensors(self):
        f = self.eva_fixture()
        self.assertEqual(len(f["expected_shapes"]), 511)
        self.assertEqual(self.approve_eva(f["expected_shapes"], f["checkpoint_shapes"]), f["observed_unexpected"])

    def test_eva_rule_rejects_an_additional_unknown_key(self):
        f = self.eva_fixture()
        f["checkpoint_shapes"]["blocks.40.attn.proj.weight"] = [1408, 1408]
        self.assertEqual(self.approve_eva(f["expected_shapes"], f["checkpoint_shapes"]), [])

    def test_eva_rule_rejects_missing_or_mismatched_required_weights(self):
        for replacement in (None, [1, 1]):
            f = self.eva_fixture()
            if replacement is None:
                del f["checkpoint_shapes"]["blocks.0.attn.proj.weight"]
            else:
                f["checkpoint_shapes"]["blocks.0.attn.proj.weight"] = replacement
            self.assertEqual(self.approve_eva(f["expected_shapes"], f["checkpoint_shapes"]), [])

    def test_eva_rule_rejects_different_unused_tensor_shapes(self):
        f = self.eva_fixture()
        f["checkpoint_shapes"]["head.weight"] = [1000, 1408]
        self.assertEqual(self.approve_eva(f["expected_shapes"], f["checkpoint_shapes"]), [])

    def test_eva_rule_cannot_apply_to_a_different_model(self):
        f = self.eva_fixture()
        for context in ({"module": "another.VisionTransformer"}, {"depth": 40}, {"width": 1024}):
            self.assertEqual(self.approve_eva(f["expected_shapes"], f["checkpoint_shapes"], **context), [])

    def test_embedded_notebook_program_matches_maintained_script(self):
        nb = json.loads((ROOT / "notebooks/03_zero_shot_smoke_test.ipynb").read_text())
        cell = next(c for c in nb["cells"] if c.get("id") == "real-model-pipeline")
        tree = ast.parse("".join(cell["source"]))
        assignment = next(n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SMOKE_PROGRAM" for t in n.targets))
        embedded = ast.literal_eval(assignment.value).lstrip("\n")
        self.assertEqual(embedded, (ROOT / "scripts/tpu_model_smoke.py").read_text())
        ast.parse(embedded)

    def test_narrow_port_of_actual_upstream_methods(self):
        source = (ROOT / "docs/upstream_snapshots/ConeSep.py.txt").read_text()
        cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "ConeSep")
        for name, count in [("robust_infoNCE", 4), ("targe_oriented_learning", 2)]:
            node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
            original = ast.get_source_segment(source, node)
            adapted, changes = candidate.portable_method_source(original, name)
            self.assertEqual(len(changes), count)
            ast.parse(adapted)
            self.assertNotIn(".cuda()", adapted)
            if name == "robust_infoNCE":
                self.assertIn("torch.float32", adapted)
                self.assertIn("self.temp", adapted)
                self.assertIn(".log()", adapted)
                self.assertIn("max(-1)", adapted)

    def test_port_rejects_unknown_source(self):
        with self.assertRaisesRegex(ValueError, "Unexpected source"):
            candidate.portable_method_source("def robust_infoNCE(self, query, target):\n    return query.sum()", "robust_infoNCE")

    def make_source(self, root, bert_source="bert-base-uncased"):
        for relative, names in {
            "lavis/models/blip2_models/blip2.py": ["init_tokenizer", "init_Qformer", "init_vision_encoder", "load_from_pretrained"],
            "lavis/models/eva_vit.py": ["create_eva_vit_g"],
            "lavis/models/base_model.py": ["load_checkpoint_from_config", "load_checkpoint"],
        }.items():
            path = root / "third_party/ConeSep" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(f"def {name}():\n    " + (
                f"return BertFactory.from_pretrained({bert_source!r})" if name in {"init_tokenizer", "init_Qformer"} else "return None")
                for name in names))

    def test_metadata_only_audit_pins_alias_and_file_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_source(root)
            entries = [types.SimpleNamespace(rfilename=name, size=100) for name in
                       ["config.json", "vocab.txt", "tokenizer_config.json", "model.safetensors", "LICENSE"]]
            info = types.SimpleNamespace(id=candidate.BERT_REPO, sha="a"*40, siblings=entries)
            api = types.SimpleNamespace(model_info=lambda *a, **kw: info)
            fake_hub = types.SimpleNamespace(HfApi=lambda: api)
            report = {}
            with patch.dict("sys.modules", {"huggingface_hub": fake_hub}), patch.object(candidate.subprocess, "check_output", return_value=candidate.PIN):
                candidate.audit(types.SimpleNamespace(project=root), report)
            self.assertEqual(report["bert"]["revision"], "a"*40)
            self.assertEqual(report["bert"]["total_bytes"], 500)
            self.assertFalse(report["bert"]["downloaded"])
            self.assertEqual(len(report["initialization_source"]), 7)

    def test_unexpected_bert_alias_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_source(root)
            fake_hub = types.SimpleNamespace(HfApi=lambda: types.SimpleNamespace(
                model_info=lambda *a, **kw: types.SimpleNamespace(id="unknown/other-model", sha="a"*40)))
            with patch.dict("sys.modules", {"huggingface_hub": fake_hub}), patch.object(candidate.subprocess, "check_output", return_value=candidate.PIN):
                with self.assertRaisesRegex(ValueError, "alias destination"):
                    candidate.audit(types.SimpleNamespace(project=root), {})

    def test_author_cache_path_is_explicitly_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_source(root, "/root/bert-base-uncased")
            entries = [types.SimpleNamespace(rfilename=name, size=100) for name in
                       ["config.json", "vocab.txt", "tokenizer_config.json", "model.safetensors"]]
            info = types.SimpleNamespace(id=candidate.BERT_REPO, sha="a"*40, siblings=entries)
            fake_hub = types.SimpleNamespace(HfApi=lambda: types.SimpleNamespace(model_info=lambda *a, **kw: info))
            report = {}
            with patch.dict("sys.modules", {"huggingface_hub": fake_hub}), patch.object(candidate.subprocess, "check_output", return_value=candidate.PIN):
                candidate.audit(types.SimpleNamespace(project=root), report)
            self.assertEqual(report["bert"]["original_sources"], ["/root/bert-base-uncased"])
            self.assertFalse(report["bert_source_adaptation"]["authors_local_cache_contents_verified"])

    def test_arbitrary_local_bert_path_is_rejected_before_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_source(root, "/root/unknown-checkpoint")
            fake_hub = types.SimpleNamespace(HfApi=lambda: self.fail("Metadata must not be queried"))
            with patch.dict("sys.modules", {"huggingface_hub": fake_hub}), patch.object(candidate.subprocess, "check_output", return_value=candidate.PIN):
                with self.assertRaisesRegex(ValueError, "Unexpected initial BERT sources"):
                    candidate.audit(types.SimpleNamespace(project=root), {})

    def test_fetch_uses_pinned_revision_and_records_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = {"bert": {"repo_id": candidate.BERT_REPO, "revision": "b"*40,
                               "files": [{"name": "vocab.txt", "size_bytes": 3}]}}
            def download(**kwargs):
                self.assertEqual(kwargs["revision"], "b"*40)
                folder = Path(kwargs["local_dir"])
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / kwargs["filename"]
                path.write_bytes(b"abc")
                return str(path)
            with patch.dict("sys.modules", {"huggingface_hub": types.SimpleNamespace(hf_hub_download=download)}):
                candidate.fetch_bert(types.SimpleNamespace(persist=root), report)
            self.assertTrue(report["bert"]["downloaded"])
            self.assertEqual(report["bert"]["assets"][0]["sha256"], candidate.hashlib.sha256(b"abc").hexdigest())


if __name__ == "__main__":
    unittest.main()
