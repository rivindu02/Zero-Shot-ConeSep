"""Frozen source-selected ConeSep inference; full galleries, cache and CIRR export."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import traceback
from _bootstrap import ROOT
from zsconesep import runtime as rt
from zsconesep.benchmarks import load_fashioniq, load_cirr
from zsconesep.data import sha256
from zsconesep.io import write_json, atomic_write


def freeze_selection(selection_path, output):
    selection = json.loads(selection_path.read_text())
    if (selection.get("source_only") is not True or selection.get("same_checkpoint_for_both_targets") is not True
        or selection.get("selection_metric") != "source_val_R@10"):
        raise ValueError("Evaluation requires a source-only selected checkpoint")
    if selection.get("development_only") or selection.get("benchmark_evaluation_allowed") is False:
        raise ValueError("Unscreened development checkpoints cannot be used for benchmark evaluation")
    checkpoint = Path(selection["checkpoint"])
    if sha256(checkpoint) != selection["sha256"]:
        raise ValueError("Selected checkpoint checksum mismatch")
    frozen = {"checkpoint_sha256": selection["sha256"], "selection_manifest_sha256": sha256(selection_path),
              "source_only": True, "pilot": selection.get("pilot", True), "same_checkpoint_for_both_targets": True}
    path = output / "frozen-selection.json"
    if path.is_file() and json.loads(path.read_text()) != frozen:
        raise ValueError("Evaluation checkpoint already frozen; cannot switch it after viewing target results")
    write_json(path, frozen)
    return selection, checkpoint


def submission(predictions, subset=False):
    key = "subset_ranking" if subset else "ranking"
    payload = {"version": "rc2", "metric": "recall_subset" if subset else "recall"}
    for row in predictions:
        if row["uid"] in payload:
            raise ValueError("Duplicate/reserved test query ID")
        ranking = row[key]
        if not ranking or len(ranking) > (3 if subset else 50) or len(ranking) != len(set(ranking)):
            raise ValueError("Invalid submission ranking")
        payload[row["uid"]] = ranking
    if len(json.dumps(payload).encode()) > 5_242_880:
        raise ValueError("CIRR submission exceeds official 5 MiB limit")
    return payload


def export_metrics(path, report):
    write_json(path.with_suffix(".json"), report)
    def writer(tmp):
        with tmp.open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["benchmark", "split", "category", "checkpoint_sha256", "metric", "percent"])
            out.writerows([report["benchmark"], report["split"], report.get("category"),
                           report["checkpoint_sha256"], k, v] for k, v in report["metrics"].items())
    atomic_write(path.with_suffix(".csv"), writer)


def aggregate_fashioniq(reports):
    if {r["category"] for r in reports} != {"dress", "shirt", "toptee"} or len(reports) != 3:
        raise ValueError("Need all three distinct FashionIQ categories")
    if len({r["checkpoint_sha256"] for r in reports}) != 1:
        raise ValueError("FashionIQ category checkpoints differ")
    metrics = {k: sum(r["metrics"][k] for r in reports)/3 for k in ("R@10", "R@50")}
    metrics["average"] = (metrics["R@10"]+metrics["R@50"])/2
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=ROOT)
    p.add_argument("--persist", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--fashioniq", type=Path, required=True)
    p.add_argument("--cirr", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--cirr-split", choices=["val", "test1"], default="val")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        # Preflight needs neither torch nor a TPU and downloads nothing.
        collections = [load_fashioniq(args.fashioniq, c) for c in ("dress", "shirt", "toptee")]
        collections.append(load_cirr(args.cirr, args.cirr_split))
        report = {"status": "metadata_ready", "inference_executed": False,
                  "selection_exists": args.selection.is_file(),
                  "collections": [{"benchmark": c["benchmark"], "split": c["split"],
                                   "category": c.get("category"), "gallery": len(c["gallery"]),
                                   "queries": len(c["queries"])} for c in collections]}
        write_json(args.output / "preflight.json", report)
        print(json.dumps(report, indent=2), flush=True)
        if not args.execute:
            return
        import torch
        selected, checkpoint = freeze_selection(args.selection, args.output)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state.get("config", {}).get("protocol") == "unscreened_source_development":
            raise ValueError("Unscreened development checkpoints cannot be used for benchmark evaluation")
        if state.get("format_version") != 3 or rt.digest(state["provenance"]) != selected["provenance_digest"]:
            raise ValueError("Selected checkpoint training provenance differs")
        if state["provenance"]["manifest_sha256"] != selected["manifest_sha256"]:
            raise ValueError("Selected checkpoint source manifest hashes differ")
        if any(state.get(k) != selected.get(k) for k in ("completed_epoch", "selection_metric", "value")):
            raise ValueError("Selected checkpoint epoch/criterion differs from selection record")
        accelerator = state["config"]["accelerator"]
        model, transform, caption, init = rt.construct(args.project, args.persist, args.output / "initialization.json", accelerator)
        for field, current in {
            "initializer_sha256": sha256(args.project / "scripts/tpu_model_smoke.py"),
            "runtime_sha256": sha256(Path(rt.__file__)),
            "backbone_manifest_sha256": sha256(args.persist / "environment_audit/general-backbone-assets.json"),
            "upstream_commit": init["upstream_commit"], "bert": init["bert"], "preprocess": rt.PREPROCESS,
        }.items():
            if state["provenance"].get(field) != current:
                raise ValueError(f"Inference initialization differs from training: {field}")
        rt.apply_state(model, state["model"])
        del state
        for param in model.parameters():
            param.requires_grad_(False)
        fashion_reports = []
        for collection in collections:
            label = f"{collection['benchmark']}-{collection.get('category', collection['split'])}"
            print("Frozen inference:", label, flush=True)
            result = rt.retrieval(model, transform, caption, collection, batch_size=args.batch_size,
                                  cache_dir=args.persist / "cache/gallery-features", model_key=selected["sha256"])
            report = {"benchmark": collection["benchmark"], "split": collection["split"],
                      "category": collection.get("category"), "checkpoint_sha256": selected["sha256"],
                      "pilot": selected.get("pilot", True), "metrics": result["metrics"],
                      "query_count": result["query_count"], "gallery_size": result["gallery_size"],
                      "cache_key": result["cache_key"], "preprocessing": rt.PREPROCESS,
                      "metadata_files": result["identity"]["metadata_sha256"],
                      "runtime": rt.runtime_inventory(accelerator), "accelerator_memory_bytes": rt.memory_inventory(accelerator),
                      "validation_metrics_are_test_server_results": False}
            write_json(args.output / f"{label}-predictions.json", result["predictions"])
            if collection["benchmark"] == "cirr" and collection["split"] == "test1":
                write_json(args.output / "cirr-test1-recall.json", submission(result["predictions"]))
                write_json(args.output / "cirr-test1-recall-subset.json", submission(result["predictions"], subset=True))
            export_metrics(args.output / label, report)
            if collection["benchmark"] == "fashioniq":
                fashion_reports.append(report)
            print(json.dumps(report, indent=2), flush=True)
        export_metrics(args.output / "fashioniq-overall", {"benchmark": "fashioniq", "split": "val",
            "checkpoint_sha256": selected["sha256"], "pilot": selected.get("pilot", True),
            "metrics": aggregate_fashioniq(fashion_reports)})
    except Exception:
        write_json(args.output / "failure.json", {"traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
