"""Publish verified Drive assets and recover the exact already-frozen source split."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from _bootstrap import ROOT
from zsconesep.data import load_laion, sha256, validate_source_pair, load_image
from zsconesep.io import atomic_write, write_json
from sync_drive_assets import BASE_URL, WEIGHTS


def recover_metadata(root):
    incoming = root / "incoming-drive"
    original = incoming / "manifests/combined-seed42"
    train, val = [json.loads((original / f"{role}.json").read_text()) for role in ("source_train", "source_val")]
    validate_source_pair(train, val)
    if (train.get("noise") or {}).get("requested_ratio", 0.) != 0.:
        raise ValueError("This recovery is defined only for the saved source split without injected noise")
    rows = json.loads((incoming / "datasets/laion/laion_combined_info.cleaned.json").read_text())
    integrity = json.loads((original / "integrity.json").read_text())
    bad = {r["id"] for r in integrity["corrupt"]}
    kept, excluded = [], []
    for i, row in enumerate(rows):
        if {str(row[k]).zfill(7) for k in ("ref_image_id", "tgt_image_id")} & bad:
            excluded.append({"original_index": i, "triplet": row})
        else:
            kept.append(row)
    # Exact notebook01 serialization. Accept only the hash sealed by both manifests.
    content = json.dumps(kept).encode()
    actual = hashlib.sha256(content).hexdigest()
    if actual != train["annotation_sha256"]:
        raise ValueError("Reconstructed cleaned annotations do not match the frozen manifest hash; no split regenerated")
    destination = root / "datasets/laion/laion_combined_info.cleaned.json"
    with tempfile.TemporaryDirectory() as temporary:
        candidate = Path(temporary) / "annotations.json"
        candidate.write_bytes(content)
        canonical = {r.uid: asdict(r) for r in load_laion(candidate, train["dataset"])}
    frozen = {r["uid"]: r for m in (train, val) for r in m["triplets"]}
    if canonical != frozen or len(frozen) != sum(len(m["triplets"]) for m in (train, val)):
        raise ValueError("Canonical recovered triplets differ from the saved source split")
    atomic_write(destination, lambda tmp: tmp.write_bytes(content))
    output = root / "manifests/combined-seed42"
    output.mkdir(parents=True, exist_ok=True)
    for src in original.glob("*.json"):
        dst = output / src.name
        if dst.exists() and sha256(dst) != sha256(src):
            raise ValueError(f"Existing server manifest differs: {dst}")
        if not dst.exists():
            atomic_write(dst, lambda tmp, src=src: shutil.copyfile(src, tmp))
    report = {"raw_drive_annotations_sha256": sha256(incoming / "datasets/laion/laion_combined_info.cleaned.json"),
        "recovered_annotations_sha256": actual, "exact_frozen_hash_matched": True,
        "input_rows": len(rows), "remaining_rows": len(kept), "excluded_triplets": excluded,
        "corrupt_images": integrity["corrupt"], "source_train": len(train["triplets"]),
        "source_val": len(val["triplets"]), "saved_split_regenerated": False,
        "raw_drive_files_preserved": True,
        "manifest_sha256": {role: sha256(output / f"{role}.json") for role in ("source_train", "source_val")}}
    write_json(root / "datasets/laion/corrupt_image_exclusions.json", report)
    write_json(root / "logs/source-metadata-recovery.json", report)
    print("Recovered exact frozen annotations:", len(kept), "rows; SHA256", actual, flush=True)
    return train, val, integrity


def publish_backbones(root):
    raw = root / "incoming-drive/environment_audit/general-backbone-assets.json"
    report = json.loads(raw.read_text())
    records = json.loads((root / "logs/drive-transfers.json").read_text())
    if set(report["assets"]) != WEIGHTS:
        raise ValueError("Unexpected backbone provenance")
    for url, asset in report["assets"].items():
        name = url.rsplit("/", 1)[-1]
        relative = f"cache/torch/hub/checkpoints/{name}"
        src = root / "incoming-drive" / relative
        transferred = records[relative]
        if (transferred["sha256"] != asset["sha256"] or transferred["size_bytes"] != asset["size_bytes"]
            or src.stat().st_size != asset["size_bytes"] or sha256(src) != asset["sha256"]):
            raise ValueError(f"Backbone transfer was not verified against Colab provenance: {name}")
        dst = root / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            if dst.resolve() != src.resolve():
                raise ValueError(f"Server cache path already points at a different asset: {dst}")
        else:
            dst.symlink_to(src)
        asset["original_colab_path"] = asset["path"]
        asset["path"] = str(dst)
        asset["drive_transfer_id"] = transferred["id"]
    report["original_manifest_sha256"] = sha256(raw)
    report["model_initialization_verified"] = False
    report["server_paths_rebased_without_changing_checkpoint_bytes"] = True
    write_json(root / "environment_audit/general-backbone-assets.json", report)
    print("Verified BLIP-2 and EVA caches published; no model initialized.", flush=True)


def extract_and_verify(root, train, val, integrity, workers):
    record = json.loads((root / "logs/drive-transfers.json").read_text())["datasets/laion/laion_cir_combined.tar.gz"]
    archive = root / "incoming-drive/datasets/laion/laion_cir_combined.tar.gz"
    if archive.stat().st_size != record["size_bytes"]:
        raise ValueError("Archive size changed after transfer")
    target = root / "datasets/laion/images"
    marker = root / "datasets/laion/extraction.json"
    if target.exists():
        previous = json.loads(marker.read_text())
        if previous["archive_sha256"] != record["sha256"]:
            raise ValueError("Existing extracted dataset came from a different archive")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(target.parent).free
        limit = min(20*1024**3, free - 1024**3)
        if limit <= 0:
            raise ValueError("Insufficient free storage for extraction")
        total, files, pngs = 0, 0, 0
        with tempfile.TemporaryDirectory(prefix="laion-extract-", dir=root / "tmp") as tmp:
            with tarfile.open(archive, "r|gz") as stream:
                for member in stream:
                    path = PurePosixPath(member.name)
                    if path.is_absolute() or ".." in path.parts or not (member.isdir() or member.isfile()):
                        raise ValueError(f"Unsafe archive member: {member.name}")
                    if path.parts and path.parts[0] != "laion_cir_combined":
                        raise ValueError(f"Unexpected archive layout: {member.name}")
                    total += member.size
                    if total > limit:
                        raise ValueError("Archive expansion exceeded the disk budget")
                    stream.extract(member, tmp, filter="data")
                    files += int(member.isfile())
                    pngs += int(member.isfile() and path.suffix.lower() == ".png")
                    if files and files % 5000 == 0:
                        print("Extracted files:", files, flush=True)
            if pngs != integrity["unique_images"]:
                raise ValueError(f"Archive image count {pngs} differs from original audit {integrity['unique_images']}")
            (Path(tmp) / "laion_cir_combined").rename(target)
        write_json(marker, {"archive_sha256": record["sha256"], "archive_bytes": record["size_bytes"],
                            "uncompressed_bytes": total, "files": files, "png_images": pngs,
                            "retained_source_images_verified": False})
    ids = sorted({r[k] for m in (train, val) for r in m["triplets"] for k in ("reference", "target")})
    fingerprints = integrity["fingerprints"]
    def verify(name):
        if name not in fingerprints or sha256(target / f"{name}.png") != fingerprints[name]["sha256"]:
            raise ValueError(f"Retained source image differs from the original strict-decode audit: {name}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(verify, ids), 1):
            if i % 5000 == 0:
                print("Verified retained source image hashes:", i, "/", len(ids), flush=True)
    for name in ids[:8]:
        load_image(target / f"{name}.png")
    result = json.loads(marker.read_text())
    result.update({"retained_source_images_verified": True, "retained_source_images": len(ids),
                   "source_train": len(train["triplets"]), "source_val": len(val["triplets"]),
                   "images": str(target), "corrupt_archive_images_excluded_by_frozen_manifests": len(integrity["corrupt"]),
                   "contamination_screening": "pending; not inferred from transfer checks"})
    write_json(marker, result)
    print("Dataset extracted and retained images match original audit:", target, flush=True)


def fetch_bert(root):
    from huggingface_hub import hf_hub_download
    report = json.loads((root / "incoming-drive/environment_audit/real-model-smoke.json").read_text())
    plan = report["bert"]
    allowed = {"model.safetensors", "config.json", "vocab.txt", "tokenizer_config.json", "tokenizer.json", "LICENSE", "README.md"}
    if (plan["repo_id"] != "google-bert/bert-base-uncased" or not re.fullmatch(r"[0-9a-f]{40}", plan["revision"])
        or sum(f["size_bytes"] for f in plan["files"]) > 600*1024**2
        or any(f["name"] not in allowed for f in plan["files"])):
        raise ValueError("Unapproved BERT initialization asset plan")
    print("Fetching missing general BERT cache, MiB:", sum(f["size_bytes"] for f in plan["files"])/1024**2, flush=True)
    assets = []
    for f in plan["files"]:
        path = Path(hf_hub_download(repo_id=plan["repo_id"], revision=plan["revision"], filename=f["name"],
                                   local_dir=root / "cache/bert-base-uncased"))
        if path.stat().st_size != f["size_bytes"]:
            raise ValueError(f"BERT file size differs from audited plan: {path}")
        assets.append({**f, "path": str(path), "sha256": sha256(path)})
    write_json(root / "environment_audit/bert-assets.json", {**plan, "downloaded": True,
        "local_directory": str(root / "cache/bert-base-uncased"), "assets": assets,
        "source_audit_sha256": sha256(root / "incoming-drive/environment_audit/real-model-smoke.json"),
        "model_initialization_verified": False, "authors_local_cache_contents_verified": False})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stage", choices=["metadata", "publish", "extract", "bert", "all"], default="metadata")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if not 1 <= args.workers <= 8:
        p.error("Use between one and eight CPU verification workers")
    if args.stage in {"metadata", "all", "extract"}:
        train, val, integrity = recover_metadata(args.root)
    if args.stage in {"publish", "all"}:
        publish_backbones(args.root)
    if args.stage in {"extract", "all"}:
        extract_and_verify(args.root, train, val, integrity, args.workers)
    if args.stage in {"bert", "all"}:
        fetch_bert(args.root)


if __name__ == "__main__":
    main()
