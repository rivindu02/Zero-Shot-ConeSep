"""Matched E3/E4 source-only comparison, FashionIQ-val zero-shot scope v1.

Separate from the active legacy/development trainer. Preflight is the default.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import time
import traceback
from _bootstrap import ROOT
from zsconesep.data import validate_source_pair, SourceTriplets, sha256, resolve_image
from zsconesep.io import write_json
from zsconesep.benchmarks import source_collection
from zsconesep import runtime as rt
from zsconesep import baseline
from train_source import validate_config as validate_common


def validate_config(cfg):
    methods = {'baseline': ('E3', 'symmetric_infonce_max_query_v1', 0),
               'conesep': ('E4', 'upstream_equations_cuda_fp32_no_autocast_original_robust_mask', 2)}
    if (cfg.get('protocol') != 'external_source_zero_shot_fashioniq_val_v1'
        or cfg.get('method') not in methods or cfg.get('evaluation_scope') != ['FashionIQ/val']
        or cfg.get('source_dataset') != 'LAION-CIR-Combined' or cfg.get('accelerator') != 'cuda'
        or cfg.get('same_source_checkpoint_for_both') is not True):
        raise ValueError('Only the explicit LAION-only E3/E4 FashionIQ-val comparison is supported')
    experiment, loss_mode, warmup = methods[cfg['method']]
    if (cfg.get('experiment'), cfg.get('loss_mode'), cfg.get('warmup_epochs')) != (experiment, loss_mode, warmup):
        raise ValueError('Method, objective, experiment and warmup must agree')
    # Reuse common source/optimizer/batch/precision safety checks, without
    # routing the baseline through any ConeSep forward branch.
    validate_common({**cfg, 'protocol': 'benchmark_level_zero_shot', 'experiment': 'E4', 'warmup_epochs': 2})


def preflight(args):
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    train_path, val_path = args.manifests / "source_train.json", args.manifests / "source_val.json"
    train, val = (json.loads(p.read_text()) for p in (train_path, val_path))
    validate_source_pair(train, val)
    if cfg["source_dataset"] != train["dataset"]:
        raise ValueError("Configured source dataset differs from the actual manifest")
    noise = train.get("noise") or {}
    if noise.get("requested_ratio", 0.) != cfg["injected_noise_ratio"]:
        raise ValueError("Prepared training manifest noise ratio differs from configuration")
    if not args.images.is_dir():
        raise ValueError("Source images absent; re-extract the Drive archive after runtime expiry")
    ids = sorted({r[k] for m in (train, val) for r in m["triplets"] for k in ("reference", "target")})
    missing = [i for i in ids if not resolve_image(args.images, i).is_file()]
    if missing:
        raise ValueError(f"Source images missing: {missing[:8]}")
    hashes = {"source_train": sha256(train_path), "source_val": sha256(val_path)}
    blockers = []
    try:
        smoke = rt.check_smoke(args.project, args.persist, cfg["accelerator"])
    except (OSError, KeyError, ValueError) as error:
        smoke = None
        blockers.append(str(error))
    screening = args.manifests / "contamination-review.json"
    review = json.loads(screening.read_text()) if screening.is_file() else {}
    screening_status = review.get('status', 'pending')
    if (review.get('status') != 'conservative_exclusions_applied' or review.get('manifest_sha256') != hashes
        or review.get('scope') != ['FashionIQ/val'] or not review.get('screen_report_sha256')):
        blockers.append('Prepare the shared image-only FashionIQ-val-screened source split first')
    else:
        screen_path = Path(review['screen_report_path'])
        if sha256(screen_path) != review['screen_report_sha256']:
            raise ValueError('Screen report changed')
        screen = json.loads(screen_path.read_text())
        target_file = Path(screen['target_image_fingerprints_path'])
        if sha256(target_file) != screen['target_image_fingerprints_sha256']:
            raise ValueError('Target image-only fingerprint artifact changed')
        excluded = set(screen['excluded_source_images'])
        for name in ids:
            if (name in excluded or name not in screen['source_fingerprints'] or
                sha256(resolve_image(args.images, name)) != screen['source_fingerprints'][name]['sha256']):
                raise ValueError('Source image differs from screened manifest: '+name)
    if cfg['method'] == 'baseline':
        baseline_smoke_path = args.persist / 'environment_audit/comparison-baseline-smoke.json'
        baseline_smoke = json.loads(baseline_smoke_path.read_text()) if baseline_smoke_path.is_file() else {}
        if (not baseline_smoke.get('passed') or baseline_smoke.get('baseline_sha256') != sha256(Path(baseline.__file__))
            or baseline_smoke.get('initializer_sha256') != sha256(args.project/'scripts/tpu_model_smoke.py')):
            blockers.append('Run the real-model baseline forward/backward/retrieval-parity smoke')
    n = min(len(train["triplets"]), cfg["max_source_train_triplets"] or len(train["triplets"]))
    if n < cfg["physical_batch_size"]:
        raise ValueError("Training subset smaller than physical batch")
    report = {"status": "blocked" if blockers else "ready_for_runtime_probe", "blockers": blockers,
              "configuration": cfg, "manifest_sha256": hashes, "available_train": len(train["triplets"]),
              "used_train": n, "source_val": len(val["triplets"]), "steps_per_epoch": n//cfg["physical_batch_size"],
              "dropped_per_epoch": n % cfg["physical_batch_size"], "single_device": True,
              "training_executed": False, "smoke_verified": bool(smoke),
              "development_only": False,
              "contamination_screening": screening_status,
              "benchmark_evaluation_allowed": True, "evaluation_scope": cfg["evaluation_scope"],
              "estimated_checkpoint_space": "Q-Former/non-EVA tensors plus AdamW states; measured at initialization. Keep space for latest, best and atomic temporary copies."}
    return cfg, train, val, report


def train_run(args, cfg, train, val, preflight_report):
    import torch
    if preflight_report["blockers"]:
        raise ValueError("; ".join(preflight_report["blockers"]))
    accelerator = cfg["accelerator"]
    args.output.mkdir(parents=True, exist_ok=True)
    model, transform, caption, initialization = rt.construct(args.project, args.persist, args.output / "initialization.json", accelerator)
    if cfg['method'] == 'baseline':
        baseline.configure(model)
        initialization['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    initialization['effective_trainable_parameters'] = {name: p.requires_grad for name,p in model.named_parameters()}
    write_json(args.output/'initialization.json', initialization)
    rt.seed_all(cfg["seed"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    rt.verify_rng_roundtrip(generator, accelerator)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg["learning_rate"], betas=(.9, .98), eps=1e-7, weight_decay=.05)
    # A constant learning rate is explicit for this source protocol, not an invented upstream scheduler.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.)
    rt.verify_optimizer_resume(generator, args.output, accelerator)
    selected = dict(train)
    selected["triplets"] = train["triplets"][:preflight_report["used_train"]]
    dataset = SourceTriplets(selected, args.images, transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg["physical_batch_size"], shuffle=True,
        drop_last=True, num_workers=0, generator=generator)
    provenance = {"manifest_sha256": preflight_report["manifest_sha256"],
                  "source_image_sha256": {name: sha256(resolve_image(args.images, name)) for name in sorted(
                      {r[k] for m in (train, val) for r in m["triplets"] for k in ("reference", "target")})},
                  "upstream_commit": initialization["upstream_commit"],
                  "initializer_sha256": sha256(args.project / "scripts/tpu_model_smoke.py"),
                  "trainer_sha256": sha256(Path(__file__)),
                  "baseline_sha256": sha256(Path(baseline.__file__)),
                  "common_validator_sha256": sha256(args.project/"scripts/train_source.py"),
                  "evaluation_scope": cfg["evaluation_scope"], "runtime_sha256": sha256(Path(rt.__file__)),
                  "backbone_manifest_sha256": sha256(args.persist / "environment_audit/general-backbone-assets.json"),
                  "bert": initialization["bert"], "preprocess": rt.PREPROCESS,
                  "contamination_screening": preflight_report["contamination_screening"],
                  "development_only": preflight_report["development_only"],
                  "screening_exception": cfg.get("screening_exception"),
                  "contamination_review_sha256": (sha256(args.manifests / "contamination-review.json")
                      if preflight_report["contamination_screening"] == "conservative_exclusions_applied" else None)}
    start, step, best = 0, 0, -1.
    latest = args.output / "latest.pt"
    if args.resume:
        state = rt.restore_training_state(latest, model, optimizer, scheduler, generator, cfg, provenance, accelerator)
        start, step, best = state["completed_epoch"]+1, state["global_step"], state["best_source_metric"]
    elif latest.exists() or (args.output / "selected-checkpoint.json").exists():
        raise ValueError("Run already exists; use --resume or a fresh output directory")
    weight_bytes = sum(v.numel()*v.element_size() for k, v in model.state_dict().items() if not k.startswith("visual_encoder."))
    write_json(args.output / "run.json", {"config": cfg, "provenance": provenance,
        "non_eva_weight_bytes": weight_bytes, "estimated_resume_bytes": weight_bytes*3,
        "estimated_peak_checkpoint_disk_bytes": weight_bytes*(11 if cfg.get("checkpoint_every_epochs", 0) else 8),
        "precision": "fp32", "parity_with_CUDA_AMP_verified": False, "runtime": rt.runtime_inventory(accelerator),
        "single_device": accelerator, "physical_in_batch_candidates": cfg["physical_batch_size"],
        "per_device_batch_size": cfg["physical_batch_size"], "gradient_accumulation": 1,
        "actual_trainable_parameters": initialization["trainable_parameters"]})
    collection = source_collection(val, args.images)
    for epoch in range(start, cfg["epochs"]):
        tick = time.monotonic()
        model.train()
        model.epoch = epoch
        seen, total_loss = [], 0.
        for batch in loader:
            samples = {"image": batch["image"].to(accelerator), "target": batch["target"].to(accelerator),
                       "text_input": [caption(text) for text in batch["text_input"]]}
            optimizer.zero_grad(set_to_none=True)
            if cfg['method'] == 'baseline':
                losses = baseline.forward(model, samples)
            else:
                losses = model(samples, torch.device(accelerator), epoch < cfg['warmup_epochs'], cfg['omega'],
                               cfg['target_forgetting_weight'], cfg['target_oriented_weight'], cfg['query_oriented_weight'])
            loss = sum(losses.values())
            if not bool(torch.isfinite(loss).detach().cpu().item()):
                raise ValueError("Nonfinite upstream loss; no silent numerical repair performed")
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            if not gradients or not bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all().cpu().item()):
                raise ValueError("Missing or nonfinite gradients")
            optimizer.step()
            step += 1
            total_loss += float(loss.detach().cpu())
            seen.extend(batch["uid"])
            print(json.dumps({"epoch": epoch, "step": step, "loss": float(loss.detach().cpu())}), flush=True)
        print(json.dumps({'stage':'source_validation','epoch':epoch,
            'gallery_images':len(collection['gallery']),'queries':len(collection['queries'])}), flush=True)
        result = rt.retrieval(model, transform, caption, collection, batch_size=cfg["eval_batch_size"])
        metric = result["metrics"]["R@10"]
        scheduler.step()
        improved = metric > best
        if improved:
            best = metric
        if improved:
            # Publish a new immutable generation before advancing the resume state.
            # An interruption cannot leave the prior selection pointing at changed bytes.
            best_path = args.output / f"source-best-{epoch:03}-{time.time_ns()}.pt"
            inference_state = {"format_version": 3, "model": rt.portable_state(model),
                               "config": cfg, "provenance": provenance, "completed_epoch": epoch,
                               "selection_metric": "source_val_R@10", "value": best}
            rt.atomic_write(best_path, lambda tmp: torch.save(inference_state, tmp))
            best_hash = sha256(best_path)
            write_json(args.output / "selected-checkpoint.json", {"checkpoint": str(best_path),
                "sha256": best_hash, "selection_metric": "source_val_R@10", "value": best,
                "completed_epoch": epoch, "manifest_sha256": preflight_report["manifest_sha256"],
                "source_only": True, "same_checkpoint_for_both_targets": True,
                "development_only": preflight_report["development_only"],
                "contamination_screening": preflight_report["contamination_screening"],
                "benchmark_evaluation_allowed": preflight_report["benchmark_evaluation_allowed"],
                "evaluation_scope": cfg["evaluation_scope"], "method": cfg["method"],
                "pilot": cfg["max_source_train_triplets"] is not None,
                "provenance_digest": rt.digest(provenance)})
            del inference_state
        checkpoint_hash = rt.save_training_state(latest, model, optimizer, scheduler, generator,
            epoch=epoch, step=step, best=best, config=cfg, provenance=provenance, accelerator=accelerator)
        interval = cfg.get("checkpoint_every_epochs", 0)
        if interval and (epoch+1) % interval == 0:
            import shutil
            rt.atomic_write(args.output / "periodic.pt", lambda tmp: shutil.copyfile(latest, tmp))
        # Keep current and previous best generations for interruption recovery.
        best_generations = sorted(args.output.glob("source-best-*.pt"), key=lambda p: p.stat().st_mtime_ns)
        for old in best_generations[:-2]:
            old.unlink()
        write_json(args.output / f"epoch-{epoch:03}.json", {"epoch": epoch, "step": step,
            "mean_loss": total_loss/len(loader), "source_val": result["metrics"], "best": best,
            "trained_uids": seen, "dropped_count": len(dataset)-len(seen),
            "elapsed_seconds": time.monotonic()-tick, "latest_sha256": checkpoint_hash,
            "accelerator_memory_bytes": rt.memory_inventory(accelerator)})
        print(f"Epoch {epoch}: source R@10={metric:.3f}; best={best:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--persist", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/comparison/conesep_pilot.json")
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Hold a per-run advisory lock before writing metadata or allocating VRAM.
    import fcntl
    lock = (args.output / '.run.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another process is using this output directory; do not start a duplicate')
    if args.execute and not args.resume and (args.output/'latest.pt').exists():
        raise SystemExit('Checkpoint exists; use --resume')
    try:
        cfg, train, val, report = preflight(args)
        write_json(args.output / "preflight.json", report)
        print(json.dumps(report, indent=2), flush=True)
        if args.execute:
            train_run(args, cfg, train, val, report)
    except Exception:
        write_json(args.output / "failure.json", {"traceback": traceback.format_exc(), "execution_requested": args.execute})
        raise


if __name__ == "__main__":
    main()
