"""CPU-only snapshot of existing supervised and zero-shot FashionIQ results.

Reads JSON reports only; never loads weights, trains, or changes selections.
Run again after evaluation completes to refresh the snapshot.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import time

CATEGORIES = ("dress", "shirt", "toptee")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervised-root", type=Path, required=True)
    parser.add_argument("--zero-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-for-evaluation", action="store_true",
                        help="Wait without using a GPU, then refresh after evaluation completes or fails")
    args = parser.parse_args()
    if args.wait_for_evaluation:
        while json.loads((args.zero_root/"logs/comparison-pilot-status.json").read_text())["state"] not in ("completed", "failed"):
            time.sleep(30)
    evidence, rows, inventory, checks = {}, [], [], []

    def read(path):
        raw = path.read_bytes()
        value = json.loads(raw)
        evidence[str(path)] = {"sha256": hashlib.sha256(raw).hexdigest(), "data": value}
        return value

    def add(run, protocol, arm, category, metrics, path, settings):
        r10, r50 = metrics["R@10"], metrics["R@50"]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 100
                   for v in (r10, r50)) or r10 > r50:
            raise ValueError("Invalid recall: " + str(path))
        rows.append(dict(run=run, protocol=protocol, arm=arm, category=category,
                         R10=r10, R50=r50, AVG=(r10+r50)/2, **settings,
                         source_path=str(path), source_sha256=evidence[str(path)]["sha256"]))

    supervised = args.supervised_root / "runs/targeted_unlearning"
    for run in sorted(supervised.iterdir()):
        if not run.is_dir():
            continue
        design_path = run / "reports/experiment_design.json"
        if not design_path.exists():
            continue
        design = read(design_path)
        settings = design["settings"]
        inventory.append(dict(run=run.name, training_rows=design["training_rows"],
                              categories=design["categories"], settings=settings,
                              completed_arms=[arm for arm in ("baseline", "conesep")
                                              if (run/arm/"final_metrics.json").exists()]))
        for arm in ("baseline", "conesep"):
            metrics_path = run / arm / "final_metrics.json"
            if not metrics_path.exists():
                continue
            result = read(metrics_path)
            signature_matches = result["experiment_signature"] == design["experiment_signature"]
            if not signature_matches:
                inventory[-1].setdefault("metadata_warnings", []).append(arm+": final metric signature differs from current design")
            # Keep smoke/pilot metadata in the evidence, but use full-category
            # references in the main comparison. Never mix arms across versions.
            if run.name not in ("paper_server_v1", "paper_server_v2"):
                continue
            if not signature_matches:
                raise ValueError("Supervised experiment signature mismatch: "+str(metrics_path))
            environment = read(run/arm/"environment.json")
            cfg = environment["config"]
            for key in ("epochs", "batch_size"):
                if settings[key] != cfg[key]:
                    raise ValueError("Supervised budget metadata mismatch")
            expected = design["training_rows"] // settings["batch_size"] * settings["epochs"]
            if result["completed_steps"] != expected:
                raise ValueError("Supervised final step count mismatch")
            common = dict(training_rows=design["training_rows"], epochs=cfg["epochs"],
                          physical_batch=cfg["batch_size"], injected_noise=cfg["sigma"],
                          completed_steps=result["completed_steps"])
            for category in CATEGORIES:
                add(run.name, "target_supervised", arm, category,
                    result["metrics"][category], metrics_path, common)
            means = {key: sum(result["metrics"][c][key] for c in CATEGORIES)/3
                     for key in ("R@10", "R@50")}
            if any(abs(means[k]-result["metrics"]["mean"][k]) > 1e-9 for k in means):
                raise ValueError("Supervised category mean mismatch")
            if abs(sum(means.values())/2-result["metrics"]["AVG"]) > 1e-9:
                raise ValueError("Supervised AVG mismatch")
            add(run.name, "target_supervised", arm, "mean", means, metrics_path, common)
            checks.append(run.name + "/" + arm + ": signature, budget and aggregate checks passed")

    root = args.zero_root / "results/comparison/pilot"
    read(args.zero_root/"environment_audit/fashioniq/fashioniq-audit.json")
    status = read(args.zero_root/"logs/comparison-pilot-status.json")
    frozen = read(root/"frozen-pair.json")
    for arm in ("baseline", "conesep"):
        cfg = read(args.zero_root/"project/configs/comparison"/(arm+"_pilot.json"))
        selection = read(args.zero_root/"checkpoints/comparison"/(arm+"_pilot")/"selected-checkpoint.json")
        common = dict(training_rows=cfg["max_source_train_triplets"], epochs=cfg["epochs"],
                      physical_batch=cfg["physical_batch_size"], injected_noise=cfg["injected_noise_ratio"],
                      completed_steps=256)
        completed = read(args.zero_root/"checkpoints/comparison"/(arm+"_pilot")/"epoch-003.json")
        if completed["step"] != common["completed_steps"]:
            raise ValueError("Unexpected zero-shot training budget")
        metrics = []
        for category in CATEGORIES:
            path = root/arm/(category+".json")
            if not path.exists():
                continue
            result = read(path)
            if (result["checkpoint_sha256"] != frozen["checkpoints"][arm]
                    or result["checkpoint_sha256"] != selection["sha256"]
                    or not result["source_only_selection"] or result["split"] != "val"
                    or result["method"] != arm or result["category"] != category):
                raise ValueError("Zero-shot frozen evaluation mismatch")
            add("laion_pilot", "benchmark_zero_shot", arm, category, result["metrics"], path, common)
            metrics.append(result["metrics"])
        if len(metrics) == 3:
            overall_path = root/arm/"overall.json"
            if overall_path.exists():
                overall = read(overall_path)
                means = {key: sum(v[key] for v in metrics)/3 for key in ("R@10", "R@50")}
                if any(abs(means[k]-overall["metrics"][k]) > 1e-9 for k in means):
                    raise ValueError("Zero-shot overall mismatch")
                add("laion_pilot", "benchmark_zero_shot", arm, "mean", means, overall_path, common)
        checks.append("laion_pilot/"+arm+": "+str(len(metrics))+" categories verified against frozen checkpoint")
    if (root/"comparison.json").exists():
        read(root/"comparison.json")

    notes = [
        "FashionIQ validation retrieval recall (%), not official test scores or classification accuracy.",
        "The two protocols have different source data, training budgets, batch sizes, precision and objectives; cross-protocol gaps are descriptive, not causal effects of zero-shot training.",
        "Supervised baseline is a NO-TARGETED-UNLEARNING control retaining robust, query-oriented and target-oriented losses. It is not the plain contrastive zero-shot baseline.",
        "Supervised ConeSep is a separate shape-safe loss reimplementation with numerical guards; zero-shot ConeSep uses the original upstream loss path. Numerical equivalence is not established.",
        "Supervised v1 uses 18,000 FashionIQ rows, 5 epochs, batch 4, AMP and 20% nominal injected shuffle corruption (3,595 actually changed rows). v2 uses 15 epochs and batch 8.",
        "Zero-shot pilot uses 128 LAION rows, 4 epochs, batch 2, FP32, no injected corruption and source-validation checkpoint selection. Natural pseudo-triplet noise is unmeasured.",
        "Current evaluators use the same dataset root, category galleries, both corrected captions, reference exclusion and max-over-query-token scores. Historical supervised input hashes and numerical cross-evaluator parity are not established.",
        "Supervised checkpoints are final last.pt checkpoints; zero-shot checkpoints are selected by LAION R@10. No target scores were used to change the zero-shot models.",
        "Missing category results and means stay pending. v1 and v2 remain separate; a v2 baseline is never paired with a v1 ConeSep.",
        "A single pilot seed cannot establish statistical significance or full-data performance. Foundation pretraining overlap remains unknown.",
    ]
    deltas = []
    for run in sorted({r["run"] for r in rows}):
        for category in (*CATEGORIES, "mean"):
            pair = {r["arm"]: r for r in rows if r["run"] == run and r["category"] == category}
            if set(pair) == {"baseline", "conesep"}:
                deltas.append(dict(run=run, category=category,
                                   **{k:pair["conesep"][k]-pair["baseline"][k] for k in ("R10", "R50", "AVG")}))
    args.output.mkdir(parents=True, exist_ok=True)
    inspected_files = [args.supervised_root/"src/conesep_colab"/name
                       for name in ("backbone.py", "data.py", "evaluate.py", "losses.py", "train.py")]
    inspected_files += [Path(__file__), args.zero_root/"project/scripts/evaluate_comparison.py",
                        args.zero_root/"project/src/zsconesep/runtime.py"]
    summary = dict(snapshot_utc=datetime.now(timezone.utc).isoformat(), pipeline_status=status,
                   rows=rows, within_run_conesep_minus_control_percentage_points=deltas,
                   supervised_inventory=inventory, checks=checks, limitations=notes,
                   current_inspected_code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                                  for p in inspected_files})
    for name, value in (("combined.json", summary), ("source-evidence.json", evidence)):
        (args.output/name).write_text(json.dumps(value, indent=2)+"\n")
    with (args.output/"combined.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    esc = html.escape
    table = "<tr><th>Run / protocol</th><th>Arm</th><th>Category</th><th>R@10</th><th>R@50</th><th>AVG</th></tr>"
    for row in rows:
        table += "<tr>"+"".join("<td>"+esc(str(v))+"</td>" for v in
                    (row["run"]+" / "+row["protocol"], row["arm"], row["category"],
                     *[f"{row[k]:.2f}" for k in ("R10", "R50", "AVG")]))+"</tr>"
    document = """<!doctype html><meta charset="utf-8"><title>FashionIQ supervised and zero-shot comparison</title>
<style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px;color:#17212b}table{border-collapse:collapse;font-size:14px}td,th{padding:9px;border:1px solid #ccd3da;text-align:left}th{background:#eef3f7}li{margin:10px 0}</style>
<h1>FashionIQ supervised and zero-shot comparison</h1>"""
    document += "<p>Snapshot: "+esc(summary["snapshot_utc"])+". Pipeline: "+esc(str(status["state"]))+" / "+esc(str(status["stage"]))+".</p>"
    document += "<p>Pending results are omitted; a mean is included only after all three categories and the overall artifact exist.</p><table>"+table+"</table>"
    document += "<h2>Interpretation and limitations</h2><ul>"+"".join("<li>"+esc(n)+"</li>" for n in notes)+"</ul>"
    document += "<h2>Verified metadata checks</h2><ul>"+"".join("<li>"+esc(n)+"</li>" for n in checks)+"</ul>"
    (args.output/"comparison.html").write_text(document)
    print(json.dumps({"output":str(args.output),"rows":len(rows),"pipeline":status,
                      "checks":checks,"overall_rows":[r for r in rows if r["category"]=="mean"]}, indent=2))


if __name__ == "__main__":
    main()
