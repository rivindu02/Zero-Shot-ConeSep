"""Strict adapters for the schemas inspected in the official ZS-CIR loaders."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SOURCE_DATASETS = frozenset({"LAION-CIR-Template", "LAION-CIR-LLM", "LAION-CIR-Combined"})


@dataclass(frozen=True)
class Triplet:
    uid: str
    reference: str
    modification: str
    target: str


def image_id(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"Image ID must be an integer or digit string: {value!r}")
    value = str(value)
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"Unsafe/non-numeric LAION image ID: {value!r}")
    return value.zfill(7)


def load_laion(path: Path, variant: str) -> list[Triplet]:
    if variant not in SOURCE_DATASETS:
        raise ValueError(f"Unsupported source dataset {variant!r}")
    raw = json.loads(Path(path).read_text())
    if variant == "LAION-CIR-LLM":
        if not isinstance(raw, dict):
            raise ValueError("LLM annotations must be a dictionary keyed by reference ID")
        rows = [(k, k, v) for k, v in raw.items()]
    else:
        if not isinstance(raw, list):
            raise ValueError("Template/Combined annotations must be a list")
        rows = [(str(i), None, v) for i, v in enumerate(raw)]
    out = []
    for uid, key, row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Row {uid}: expected an object")
        required = {"relative_cap", "tgt_image_id"} | ({"ref_image_id"} if key is None else set())
        if required - row.keys():
            raise ValueError(f"Row {uid}: missing {sorted(required - row.keys())}")
        caption = row["relative_cap"]
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Row {uid}: relative_cap must be nonempty text")
        out.append(Triplet(f"{variant}:{uid}", image_id(row['ref_image_id'] if key is None else key),
                           caption, image_id(row['tgt_image_id'])))
    if not out:
        raise ValueError("Empty source annotation file")
    return out


def resolve_image(root: Path, identifier: str) -> Path:
    root = Path(root).resolve()
    path = (root / f"{image_id(identifier)}.png").resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image resolves outside dataset root: {path}")
    return path


def load_image(path: Path) -> Image.Image:
    # Strict decode: never silently accept truncated images or skip samples.
    with Image.open(path) as image:
        image.load()
        return image.convert("RGB")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(path: Path) -> dict:
    image = load_image(path)
    # Pixel hash catches metadata/reencoding differences with identical RGB pixels.
    pixels = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    thumb = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = (thumb[:, 1:] > thumb[:, :-1]).ravel()
    dhash = sum(int(bit) << i for i, bit in enumerate(bits))
    return {"sha256": sha256(path), "pixels": pixels, "dhash": f"{dhash:016x}", "size": list(image.size)}


def integrity(triplets: list[Triplet], root: Path) -> dict:
    images = sorted({t.reference for t in triplets} | {t.target for t in triplets})
    report = {"triplets": len(triplets), "unique_images": len(images), "missing": [],
              "corrupt": [], "fingerprints": {}, "duplicate_triplets": 0}
    counts = Counter((t.reference, t.modification, t.target) for t in triplets)
    report["duplicate_triplets"] = sum(n - 1 for n in counts.values())
    for identifier in images:
        path = resolve_image(root, identifier)
        if not path.is_file():
            report["missing"].append(identifier)
            continue
        try:
            report["fingerprints"][identifier] = fingerprint(path)
        except (OSError, UnidentifiedImageError, ValueError) as e:
            report["corrupt"].append({"id": identifier, "error": str(e)})
    return report


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def component_split(triplets: list[Triplet], fraction: float, seed: int,
                    aliases: dict[str, str] | None = None) -> tuple[list[Triplet], list[Triplet]]:
    """Keep reference/target connected components and duplicate identities together.

    aliases maps image IDs to content-hash identities (from the integrity report).
    A giant component is reported as an error, never silently split by triplet.
    """
    if not 0 < fraction < 1 or len(triplets) < 2:
        raise ValueError("Need at least two triplets and validation fraction in (0,1)")
    aliases = aliases or {}
    identity = lambda x: aliases.get(x, x)
    uf = UnionFind()
    for t in triplets:
        uf.union(identity(t.reference), identity(t.target))
    groups = {}
    for t in triplets:
        groups.setdefault(uf.find(identity(t.reference)), []).append(t)
    if len(groups) < 2:
        raise ValueError("Only one connected component: image-disjoint validation is impossible")
    groups = [groups[k] for k in sorted(groups)]
    random.Random(seed).shuffle(groups)
    # Greedy whole-component selection, retaining at least one training component.
    desired = len(triplets) * fraction
    val, train = [], []
    for group in groups[:-1]:
        if not val or abs(len(val) + len(group) - desired) < abs(len(val) - desired):
            val.extend(group)
        else:
            train.extend(group)
    train.extend(groups[-1])
    return train, val


def inject_noise(triplets: list[Triplet], ratio: float, seed: int) -> tuple[list[Triplet], dict]:
    """Upstream-style three-way reference/caption/target shuffle, with exact audit.

    A shuffle can leave selected examples unchanged. Report both masks; never
    claim nominal selection fraction is the actual semantic noise fraction.
    """
    if not 0 <= ratio <= 1:
        raise ValueError("Noise ratio must be in [0,1]")
    rng = random.Random(seed)
    ids = rng.sample(range(len(triplets)), int(ratio * len(triplets)))
    cuts = [0, len(ids) // 3, 2 * len(ids) // 3, len(ids)]
    out = list(triplets)
    operations = []
    for field, start, end in zip(("reference", "modification", "target"), cuts[:-1], cuts[1:]):
        group = ids[start:end]
        donors = list(group)
        rng.shuffle(donors)
        for i, donor in zip(group, donors):
            out[i] = replace(out[i], **{field: getattr(triplets[donor], field)})
            operations.append({"row": i, "field": field, "donor": donor})
    selected = set(ids)
    return out, {"seed": seed, "requested_ratio": ratio,
                 "selected_mask": [i in selected for i in range(len(out))],
                 "changed_mask": [a != b for a, b in zip(out, triplets)], "operations": operations}


def assert_source_manifest(manifest: dict, role: str | None = None) -> None:
    if manifest.get("dataset") not in SOURCE_DATASETS or manifest.get("role") not in {"source_train", "source_val"}:
        raise ValueError("Zero-shot training/selection accepts only external source manifests")
    if role is not None and manifest["role"] != role:
        raise ValueError(f"Expected {role}, got {manifest['role']}")
    if manifest.get("schema_version") != 1 or not manifest.get("annotation_sha256"):
        raise ValueError("Missing schema/provenance in source manifest")
    if not isinstance(manifest.get("triplets"), list) or not manifest["triplets"]:
        raise ValueError("Source manifest has no triplets")
    for row in manifest["triplets"]:
        if set(row) != {"uid", "reference", "target", "modification"}:
            raise ValueError("Invalid canonical triplet fields")
        Triplet(**row)
        image_id(row["reference"])
        image_id(row["target"])
        if not isinstance(row["modification"], str) or not row["modification"].strip():
            raise ValueError("Empty source modification")


def validate_source_pair(train: dict, val: dict) -> None:
    assert_source_manifest(train, "source_train")
    assert_source_manifest(val, "source_val")
    if train["dataset"] != val["dataset"] or train["annotation_sha256"] != val["annotation_sha256"]:
        raise ValueError("Source train/val provenance differs")
    def ids(m):
        return {r[k] for r in m["triplets"] for k in ("reference", "target")}
    if ids(train) & ids(val):
        raise ValueError("Source training and validation images overlap")


class SourceTriplets:
    """Map-style PyTorch-compatible dataset without a torch import at module load."""
    def __init__(self, manifest: dict, root: Path, transform: Callable | None = None):
        assert_source_manifest(manifest)
        self.triplets = [Triplet(**r) for r in manifest["triplets"]]
        self.root, self.transform = Path(root), transform

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, index):
        row = self.triplets[index]
        ref = load_image(resolve_image(self.root, row.reference))
        target = load_image(resolve_image(self.root, row.target))
        if self.transform:
            ref, target = self.transform(ref), self.transform(target)
        return {"image": ref, "target": target, "text_input": row.modification, "uid": row.uid}


def conservative_transform(image: Image.Image, size: int = 224) -> np.ndarray:
    """Explicit alternative preprocessing, NOT upstream targetpad reproduction.

    Letterbox preserves all spatial content; no color jitter, flips, random crops.
    Returns CHW float32 with CLIP normalization used in upstream preprocessing.
    """
    image = ImageOps.pad(image.convert("RGB"), (size, size), method=Image.Resampling.BICUBIC, color=0)
    a = np.asarray(image, dtype=np.float32) / 255.0
    a = (a - np.array([.48145466, .4578275, .40821073], dtype=np.float32)) / np.array([.26862954, .26130258, .27577711], dtype=np.float32)
    return a.transpose(2, 0, 1).copy()
