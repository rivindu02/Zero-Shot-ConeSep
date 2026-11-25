"""Image-only screen and reviewed source re-split; no target captions are read."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from _bootstrap import ROOT
from zsconesep.data import (validate_source_pair, fingerprint, resolve_image, component_split,
                           Triplet, sha256)
from zsconesep.contamination import screen
from zsconesep.io import write_json


def review_and_split(train, val, report, decisions, seed=42, val_fraction=.1):
    validate_source_pair(train, val)
    # Repartitioning a noised manifest would lose the original corruption history.
    if (train.get("noise") or {}).get("requested_ratio", 0.) != 0.:
        raise ValueError("Apply contamination exclusions before injecting controlled noise")
    near = {f"{r['source']}|{r['target']}" for r in report["matches"] if r["kind"] == "near_candidate"}
    if set(decisions) != near or any(v not in {"duplicate", "different"} for v in decisions.values()):
        raise ValueError("Every near candidate needs exactly one explicit duplicate/different decision")
    excluded = {r["source"] for r in report["matches"] if r["kind"] != "near_candidate" or
                decisions[f"{r['source']}|{r['target']}"] == "duplicate"}
    rows = [Triplet(**r) for m in (train, val) for r in m["triplets"]]
    if len({r.uid for r in rows}) != len(rows):
        raise ValueError("Duplicate source triplet IDs")
    kept = [r for r in rows if r.reference not in excluded and r.target not in excluded]
    aliases = {k: fp["pixels"] for k, fp in report["source_fingerprints"].items()}
    first, second = component_split(kept, val_fraction, seed, aliases)
    outputs = []
    for original, role, records in [(train, "source_train", first), (val, "source_val", second)]:
        outputs.append({**original, "role": role, "seed": seed, "requested_val_fraction": val_fraction,
            "triplets": [asdict(r) for r in records], "actual_count": len(records),
            "actual_fraction": len(records)/len(kept), "noise": None,
            "contamination_screening": "reviewed_and_exclusions_applied",
            "excluded_image_ids": sorted(excluded), "removed_triplets": len(rows)-len(kept)})
    validate_source_pair(*outputs)
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["screen", "apply"])
    p.add_argument("--manifests", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--fashioniq-images", type=Path)
    p.add_argument("--cirr-images", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--decisions", type=Path)
    p.add_argument("--radius", type=int, default=4)
    args = p.parse_args()
    if args.output.resolve() == args.manifests.resolve():
        raise ValueError("Use a separate screened output directory; original source manifests must remain intact")
    args.output.mkdir(parents=True, exist_ok=True)
    train, val = [json.loads((args.manifests / f"{role}.json").read_text()) for role in ("source_train", "source_val")]
    validate_source_pair(train, val)
    original_hashes = {role: sha256(args.manifests / f"{role}.json") for role in ("source_train", "source_val")}
    report_path = args.output / "image-screen.json"
    if args.stage == "screen":
        target = {}
        for benchmark, root in [("FashionIQ", args.fashioniq_images), ("CIRR", args.cirr_images)]:
            if root is None or not root.is_dir():
                raise ValueError(f"Provide the complete local {benchmark} image directory")
            images = [path for path in sorted(root.rglob("*")) if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
            if not images:
                raise ValueError(f"No {benchmark} images found")
            for path in images:
                target[f"{benchmark}/{path.relative_to(root)}"] = fingerprint(path)
        ids = sorted({r[k] for m in (train, val) for r in m["triplets"] for k in ("reference", "target")})
        source = {name: fingerprint(resolve_image(args.images, name)) for name in ids}
        report = screen(source, target, args.radius)
        report.update({"source_fingerprints": source, "target_fingerprints": target,
                       "input_manifest_sha256": original_hashes, "benchmarks": ["FashionIQ", "CIRR"]})
        write_json(report_path, report)
        pending = {f"{r['source']}|{r['target']}": "REVIEW" for r in report["matches"] if r["kind"] == "near_candidate"}
        template = args.output / "decisions-template.json"
        if not template.exists():
            write_json(template, pending)
        print(f"Screen complete: {len(report['matches'])} matches. Copy decisions-template.json to decisions.json and review each pair.")
    else:
        report = json.loads(report_path.read_text())
        if report["input_manifest_sha256"] != original_hashes:
            raise ValueError("Source manifests changed since screening")
        for name, expected in report["source_fingerprints"].items():
            if sha256(resolve_image(args.images, name)) != expected["sha256"]:
                raise ValueError(f"Source image changed since screening: {name}")
        if args.decisions is None:
            raise ValueError("Provide --decisions, including an explicit empty JSON object when no near matches exist")
        decisions = json.loads(args.decisions.read_text())
        outputs = review_and_split(train, val, report, decisions, seed=train.get("seed", 42),
                                   val_fraction=train.get("requested_val_fraction", .1))
        for m in outputs:
            write_json(args.output / f"{m['role']}.json", m)
        write_json(args.output / "contamination-review.json", {
            "status": "reviewed_and_exclusions_applied", "benchmarks": report["benchmarks"],
            "screen_report_path": str(report_path.resolve()),
            "screen_report_sha256": sha256(report_path), "decisions_sha256": sha256(args.decisions),
            "manifest_sha256": {role: sha256(args.output / f"{role}.json") for role in ("source_train", "source_val")},
            "limitations": report["limitations"], "complete_target_images_supplied_by_user": True})
        print("Reviewed source splits ready:", args.output)


if __name__ == "__main__":
    main()
