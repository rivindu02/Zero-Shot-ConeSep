"""Regression checks for recovering corrupted metadata without changing splits."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_server_assets import recover_metadata, publish_backbones
from sync_drive_assets import WEIGHTS


class ServerAssetTests(unittest.TestCase):
    def fixture(self, root):
        raw = root / "incoming-drive"
        data = raw / "datasets/laion"
        manifests = raw / "manifests/combined-seed42"
        data.mkdir(parents=True)
        manifests.mkdir(parents=True)
        rows = [{"ref_image_id": i, "tgt_image_id": i+1, "relative_cap": "synthetic fixture"} for i in range(0, 8, 2)]
        clean = [rows[0], rows[2], rows[3]]
        (data / "laion_combined_info.cleaned.json").write_text(json.dumps(rows))
        digest = hashlib.sha256(json.dumps(clean).encode()).hexdigest()
        canonical = [{"uid": f"LAION-CIR-Combined:{i}", "reference": str(r["ref_image_id"]).zfill(7),
                      "target": str(r["tgt_image_id"]).zfill(7), "modification": r["relative_cap"]} for i, r in enumerate(clean)]
        common = {"schema_version": 1, "dataset": "LAION-CIR-Combined", "annotation_sha256": digest, "noise": None}
        for role, triplets in [("source_train", canonical[:2]), ("source_val", canonical[2:])]:
            (manifests / f"{role}.json").write_text(json.dumps({**common, "role": role, "triplets": triplets}))
        (manifests / "integrity.json").write_text(json.dumps({"corrupt": [{"id": "0000002", "error": "fixture"}]}))
        return manifests

    def test_recovery_matches_sealed_hash_and_preserves_original_and_split_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = self.fixture(root)
            before = {p.name: p.read_bytes() for p in original.glob("*.json")}
            raw = root / "incoming-drive/datasets/laion/laion_combined_info.cleaned.json"
            raw_bytes = raw.read_bytes()
            recover_metadata(root)
            self.assertEqual(raw.read_bytes(), raw_bytes)
            for name, content in before.items():
                self.assertEqual((root / "manifests/combined-seed42" / name).read_bytes(), content)
            report = json.loads((root / "logs/source-metadata-recovery.json").read_text())
            self.assertTrue(report["exact_frozen_hash_matched"])
            self.assertFalse(report["saved_split_regenerated"])
            self.assertEqual(report["remaining_rows"], 3)
            self.assertEqual(len(report["excluded_triplets"]), 1)

    def test_recovery_refuses_a_different_frozen_annotation_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = self.fixture(root)
            for p in (original / "source_train.json", original / "source_val.json"):
                payload = json.loads(p.read_text())
                payload["annotation_sha256"] = "0"*64
                p.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "frozen manifest hash"):
                recover_metadata(root)
            self.assertFalse((root / "datasets/laion/laion_combined_info.cleaned.json").exists())

    def test_publish_rejects_modified_bytes_even_when_the_size_is_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "incoming-drive/environment_audit"
            raw.mkdir(parents=True)
            (root / "logs").mkdir()
            assets, records = {}, {}
            for url in sorted(WEIGHTS):
                name = url.rsplit("/", 1)[-1]
                relative = f"cache/torch/hub/checkpoints/{name}"
                path = root / "incoming-drive" / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"modified")
                digest = hashlib.sha256(b"original").hexdigest()  # identical length
                assets[url] = {"path": f"/colab/{name}", "size_bytes": 8, "sha256": digest}
                records[relative] = {"id": "fixture", "size_bytes": 8, "sha256": digest}
            (raw / "general-backbone-assets.json").write_text(json.dumps({"assets": assets}))
            (root / "logs/drive-transfers.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "not verified"):
                publish_backbones(root)
            self.assertFalse((root / "environment_audit/general-backbone-assets.json").exists())


if __name__ == "__main__":
    unittest.main()
