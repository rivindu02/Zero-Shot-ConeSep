import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
import numpy as np
from PIL import Image
from zsconesep.data import (Triplet, load_laion, resolve_image, load_image, integrity,
                           component_split, inject_noise, conservative_transform,
                           assert_source_manifest, validate_source_pair, SourceTriplets)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "annotations.json"

    def test_all_schemas(self):
        self.path.write_text(json.dumps([{"ref_image_id": 1, "tgt_image_id": "2", "relative_cap": "make red"}]))
        for variant in ["Template", "Combined"]:
            self.assertEqual(load_laion(self.path, "LAION-CIR-"+variant)[0].reference, "0000001")
        self.path.write_text(json.dumps({"1": {"tgt_image_id": "2", "relative_cap": "add dog"}}))
        self.assertEqual(load_laion(self.path, "LAION-CIR-LLM")[0].target, "0000002")

    def test_schema_rejection(self):
        for bad in [[], [{"reference": "1"}], {"1": {}}, [5], [{"ref_image_id": True, "tgt_image_id": 2, "relative_cap": "x"}]]:
            self.path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                load_laion(self.path, "LAION-CIR-Combined")

    def test_safe_path(self):
        for value in ["../secrets", "/root/a", "1.0", "-1", "１２"]:
            with self.assertRaises(ValueError):
                resolve_image(self.root, value)

    def test_decode_and_integrity(self):
        Image.new("RGBA", (11, 7), (255, 0, 0, 100)).save(self.root / "0000001.png")
        self.assertEqual(load_image(self.root / "0000001.png").mode, "RGB")
        rows = [Triplet("a", "0000001", "x", "0000002")]
        report = integrity(rows, self.root)
        self.assertEqual(report["missing"], ["0000002"])
        (self.root / "0000002.png").write_bytes(b"broken")
        self.assertEqual(len(integrity(rows, self.root)["corrupt"]), 1)

    def test_duplicates_and_transform(self):
        for i in (1, 2):
            Image.new("RGB", (11, 7), "red").save(self.root / f"{i:07}.png")
        row = Triplet("a", "0000001", "x", "0000002")
        r = integrity([row, row], self.root)
        self.assertEqual(r["duplicate_triplets"], 1)
        self.assertEqual(r["fingerprints"]["0000001"]["pixels"], r["fingerprints"]["0000002"]["pixels"])
        transformed = conservative_transform(load_image(self.root / "0000001.png"))
        self.assertEqual(transformed.shape, (3, 224, 224))
        self.assertTrue(np.isfinite(transformed).all())

    def test_component_split(self):
        rows = [Triplet(str(i), str(i*2), "x", str(i*2+1)) for i in range(10)]
        rows.append(Triplet("linked", "0", "y", "2"))
        train, val = component_split(rows, .2, 42)
        self.assertEqual((train, val), component_split(rows, .2, 42))
        ids = lambda r: {getattr(t, k) for t in r for k in ("reference", "target")}
        self.assertFalse(ids(train) & ids(val))
        self.assertEqual(len(train)+len(val), len(rows))

    def test_duplicate_aliases_stay_together(self):
        rows = [Triplet("a", "1", "x", "2"), Triplet("b", "3", "x", "4"), Triplet("c", "5", "x", "6")]
        train, val = component_split(rows, .5, 5, {"1": "same", "3": "same"})
        self.assertEqual(any(t.uid == "a" for t in val), any(t.uid == "b" for t in val))

    def test_giant_component_fails(self):
        with self.assertRaisesRegex(ValueError, "one connected"):
            component_split([Triplet("a", "1", "x", "2"), Triplet("b", "2", "x", "3")], .2, 42)

    def test_noise_masks(self):
        rows = [Triplet(str(i), str(i), str(i), str(i+1)) for i in range(60)]
        out, report = inject_noise(rows, .5, 3)
        self.assertEqual((out, report), inject_noise(rows, .5, 3))
        self.assertEqual(sum(report["selected_mask"]), 30)
        self.assertEqual(report["changed_mask"], [a != b for a, b in zip(rows, out)])
        self.assertEqual(inject_noise(rows, 0, 3)[0], rows)
        self.assertNotEqual(out, inject_noise(rows, .5, 4)[0])

    def test_target_guard_and_dataset(self):
        m = {"schema_version": 1, "annotation_sha256": "hash", "dataset": "LAION-CIR-Combined", "role": "source_train",
             "triplets": [asdict(Triplet("a", "0000001", "red", "0000002"))]}
        for i in (1, 2):
            Image.new("RGB", (7, 7)).save(self.root / f"{i:07}.png")
        self.assertEqual(SourceTriplets(m, self.root)[0]["text_input"], "red")
        for bad in [dict(m, dataset="FashionIQ"), dict(m, dataset="CIRR"), dict(m, role="target_eval")]:
            with self.assertRaises(ValueError):
                assert_source_manifest(bad)
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_source_pair(m, dict(m, role="source_val"))


if __name__ == "__main__":
    unittest.main()
