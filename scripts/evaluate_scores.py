"""Export metrics from precomputed embeddings/scores; not a target data loader."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from _bootstrap import ROOT
from zsconesep.metrics import recall, subset_recall
from zsconesep.io import write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--scores", type=Path, required=True, help="NumPy [queries,gallery] .npy")
p.add_argument("--metadata", type=Path, required=True, help="gallery_ids,target_ids,reference_ids, optional subsets")
p.add_argument("--benchmark", choices=["fashioniq", "cirr_val"], required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--checkpoint-sha256", required=True)
args = p.parse_args()
if len(args.checkpoint_sha256) != 64 or any(c not in "0123456789abcdef" for c in args.checkpoint_sha256):
    p.error("--checkpoint-sha256 must be the 64-character lowercase hash of the selected checkpoint")
metadata = json.loads(args.metadata.read_text())
scores = np.load(args.scores, allow_pickle=False)
metrics = recall(scores, metadata["gallery_ids"], metadata["target_ids"], metadata["reference_ids"],
                 ks=(10,50) if args.benchmark == "fashioniq" else (1,5,10,50))
if args.benchmark == "cirr_val":
    metrics.update(subset_recall(scores, metadata["gallery_ids"], metadata["target_ids"], metadata["reference_ids"], metadata["subsets"]))
    metrics["combined"] = (metrics["R@5"] + metrics["Rsub@1"])/2
else:
    if metadata.get("category") not in {"dress","shirt","toptee"}:
        raise SystemExit("FashionIQ score file must identify one official category")
report = {"benchmark": args.benchmark, "checkpoint_sha256": args.checkpoint_sha256,
          "category": metadata.get("category"), "metrics": metrics,
          "warning": "Metrics are valid only if input scores/metadata follow the official split/gallery protocol."}
write_json(args.output.with_suffix(".json"), report)
with args.output.with_suffix(".csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["benchmark","category","checkpoint_sha256","metric","percent"])
    writer.writerows([args.benchmark, metadata.get("category"), args.checkpoint_sha256, k, v] for k,v in metrics.items())
print(json.dumps(report, indent=2))
