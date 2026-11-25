"""Official-split metadata adapters, without importing torch or training loaders."""
from __future__ import annotations
import json
from pathlib import Path
import string


def safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Image path escapes dataset root: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def fashion_image(root: Path, category: str, identifier: str) -> Path:
    if not isinstance(identifier, str) or not identifier or Path(identifier).name != identifier:
        raise ValueError("Invalid FashionIQ image ID")
    candidates = [f"{folder}/{identifier}{ext}" for folder in
                  (f"resized_image/{category}", f"images/{category}", "images")
                  for ext in (".jpg", ".png", ".jpeg")]
    found = [safe_path(root, name) for name in candidates if (root / name).is_file()]
    if not found:
        raise FileNotFoundError(f"FashionIQ {category}/{identifier}: expected resized_image/category or images")
    if len(found) != 1:
        raise ValueError(f"Ambiguous image layout: {found}")
    return found[0]


def validate_collection(collection: dict, *, labelled: bool) -> dict:
    gallery, queries = collection["gallery"], collection["queries"]
    if not gallery or not queries:
        raise ValueError("Empty gallery or queries")
    if len(gallery) != len(set(gallery)):
        raise ValueError("Duplicate gallery ID")
    query_ids = [q["uid"] for q in queries]
    if len(set(query_ids)) != len(query_ids) or any(x in {"version", "metric"} for x in query_ids):
        raise ValueError("Duplicate or reserved query IDs")
    for q in queries:
        if q["reference"] not in gallery or not isinstance(q["text"], str) or not q["text"].strip():
            raise ValueError("Invalid reference or caption")
        if labelled and (q.get("target") not in gallery or q["target"] == q["reference"]):
            raise ValueError("Invalid annotated target")
        if not labelled and "target" in q:
            raise ValueError("Test queries cannot contain target labels")
        if "subset" in q:
            members = q["subset"]
            if len(members) != len(set(members)) or len(members) < 4 or any(x not in gallery for x in members):
                raise ValueError("Invalid CIRR subset")
            if q["reference"] not in members or (labelled and q["target"] not in members):
                raise ValueError("CIRR subset omitted reference or target")
    return collection


def load_fashioniq(root: Path, category: str) -> dict:
    if category not in {"dress", "shirt", "toptee"}:
        raise ValueError("Unknown FashionIQ category")
    split = root / f"image_splits/split.{category}.val.json"
    captions = root / f"captions/cap.{category}.val.json"
    correction = root / f"captions/correction_dict_{category}.json"
    ids = json.loads(split.read_text())
    if not isinstance(ids, list) or len(ids) != len(set(ids)):
        raise ValueError("FashionIQ official gallery must be a unique list")
    # Retain the official ConeSep evaluation caption corrections and both captions.
    corrections = json.loads(correction.read_text())
    if not isinstance(corrections, dict) or any(not isinstance(v, str) for v in corrections.values()):
        raise ValueError("Invalid upstream correction dictionary")
    def clean(text):
        words = text.lower().translate(str.maketrans({k: " " for k in string.punctuation})).strip().split()
        return " ".join(corrections.get(w, w) for w in words)
    rows = json.loads(captions.read_text())
    queries = []
    for i, row in enumerate(rows):
        if len(row["captions"]) != 2:
            raise ValueError("FashionIQ requires both captions")
        queries.append({"uid": str(i), "reference": row["candidate"], "target": row["target"],
                        "text": " and ".join(clean(s) for s in row["captions"])})
    return validate_collection({"benchmark": "fashioniq", "split": "val", "category": category,
        "gallery": {name: str(fashion_image(root, category, name)) for name in ids}, "queries": queries,
        "metadata_files": [str(split), str(captions), str(correction)]}, labelled=True)


def load_cirr(root: Path, split: str) -> dict:
    if split not in {"val", "test1"}:
        raise ValueError("Only CIRR val and test1 may be evaluated")
    paths = root / f"image_splits/split.rc2.{split}.json"
    captions = root / f"captions/cap.rc2.{split}.json"
    mapping = json.loads(paths.read_text())
    if not isinstance(mapping, dict):
        raise ValueError("Expected official CIRR image-ID/path mapping")
    rows = json.loads(captions.read_text())
    queries = []
    for i, row in enumerate(rows):
        q = {"uid": str(row["pairid"]) if split == "test1" else str(row.get("pairid", i)),
             "reference": row["reference"], "text": row["caption"], "subset": row["img_set"]["members"]}
        if split == "val":
            q["target"] = row["target_hard"]
        elif "target_hard" in row or "target" in row:
            raise ValueError("Unexpected public target labels in CIRR test1")
        queries.append(q)
    return validate_collection({"benchmark": "cirr", "split": split,
        "gallery": {name: str(safe_path(root, rel)) for name, rel in mapping.items()},
        "queries": queries, "metadata_files": [str(paths), str(captions)]}, labelled=split == "val")


def source_collection(manifest: dict, image_root: Path) -> dict:
    from .data import assert_source_manifest, resolve_image
    assert_source_manifest(manifest, "source_val")
    rows = manifest["triplets"]
    ids = sorted({r[k] for r in rows for k in ("reference", "target")})
    return validate_collection({"benchmark": "source", "split": "source_val",
        "gallery": {name: str(resolve_image(image_root, name)) for name in ids},
        "queries": [{"uid": str(r["uid"]), "reference": r["reference"], "target": r["target"],
                     "text": r["modification"]} for r in rows]}, labelled=True)
