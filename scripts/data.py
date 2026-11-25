"""Inspect, verify, split and visualize real external annotations; no download."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from _bootstrap import ROOT
from zsconesep.data import (SOURCE_DATASETS, component_split, inject_noise, integrity,
                           load_laion, load_image, resolve_image, sha256)
from zsconesep.io import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["inspect", "prepare", "visualize"])
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--variant", choices=sorted(SOURCE_DATASETS), required=True)
    p.add_argument("--images", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "results" / "source")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=.1)
    p.add_argument("--noise-ratio", type=float, default=0.)
    args = p.parse_args()
    rows = load_laion(args.annotations, args.variant)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {"schema_version": 1, "dataset": args.variant,
                "annotation_sha256": sha256(args.annotations), "seed": args.seed,
                "annotation_count": len(rows), "requested_val_fraction": args.val_fraction}
    if args.action == "inspect":
        summary = {**metadata, "unique_images": len({r.reference for r in rows} | {r.target for r in rows}),
                   "example": asdict(rows[0]), "actual_downloaded_images_checked": False}
        write_json(args.output / "annotation_inspection.json", summary)
        print(json.dumps(summary, indent=2))
        return
    if args.images is None:
        p.error("--images is required for prepare/visualize")
    if args.action == "visualize":
        from PIL import Image, ImageDraw, ImageOps
        canvas = Image.new("RGB", (800, 290 * min(8, len(rows))), "white")
        draw = ImageDraw.Draw(canvas)
        for i, row in enumerate(rows[:8]):
            for x, identifier in [(0, row.reference), (400, row.target)]:
                canvas.paste(ImageOps.contain(load_image(resolve_image(args.images, identifier)), (390, 240)), (x, i*290))
            draw.text((5, i*290+245), row.modification[:100], fill="black")
        canvas.save(args.output / "samples.png")
        return
    report = integrity(rows, args.images)
    write_json(args.output / "integrity.json", report)
    if report["missing"] or report["corrupt"]:
        raise SystemExit("Dataset incomplete: see integrity.json. No source split emitted.")
    aliases = {k: v["pixels"] for k, v in report["fingerprints"].items()}
    train, val = component_split(rows, args.val_fraction, args.seed, aliases)
    train, noise = inject_noise(train, args.noise_ratio, args.seed)
    for role, records in [("source_train", train), ("source_val", val)]:
        manifest = {**metadata, "role": role, "triplets": [asdict(t) for t in records],
                    "actual_count": len(records), "actual_fraction": len(records)/len(rows),
                    "split_method": "connected_components_with_pixel_hash_aliases",
                    "image_root_at_preparation": str(args.images.resolve()),
                    "contamination_screening": "not_yet_performed",
                    "noise": noise if role == "source_train" else None}
        write_json(args.output / f"{role}.json", manifest)
    write_json(args.output / "corruption.json", noise)
    print(json.dumps({"train": len(train), "val": len(val), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
