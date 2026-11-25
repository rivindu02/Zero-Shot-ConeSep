"""Screen source integrity fingerprints against target image fingerprints only."""
import argparse
import json
from pathlib import Path
from _bootstrap import ROOT
from zsconesep.contamination import screen
from zsconesep.data import fingerprint
from zsconesep.io import write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--source-integrity", type=Path, required=True)
p.add_argument("--target-images", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--radius", type=int, default=4)
args = p.parse_args()
source = json.loads(args.source_integrity.read_text())["fingerprints"]
target = {}
for path in sorted(args.target_images.rglob("*")):
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
        target[str(path.relative_to(args.target_images))] = fingerprint(path)
if not source or not target:
    raise SystemExit("Source and target image sets must both be nonempty")
report = screen(source, target, args.radius)
report.update({"source_images": len(source), "target_images": len(target),
               "action": "review_and_remove_confirmed_contaminants_then_regenerate_source_splits"})
write_json(args.output, report)
print(f"Wrote {len(report['matches'])} exact/near candidate records to {args.output}")
