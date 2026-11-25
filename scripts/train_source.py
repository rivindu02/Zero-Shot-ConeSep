"""Source-only single-device CUDA/native TPU FP32 candidates. Preflight is the default; no downloads."""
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


def validate_config(cfg):
    development = cfg.get("protocol") == "unscreened_source_development"
    if development:
        if (cfg.get("experiment") != "E4_development_only" or cfg.get("accelerator") != "cuda"
            or cfg.get("screening_exception") != "user_authorized_development_only"
            or cfg.get("benchmark_evaluation_allowed") is not False
            or cfg.get("max_source_train_triplets") != 128 or cfg.get("epochs") != 4
            or cfg.get("physical_batch_size") != 2):
            raise ValueError("Unscreened development is limited to the named CUDA batch2/128-row/four-epoch pilot; benchmark evaluation is disabled")
    if ((not development and (cfg.get("protocol") != "benchmark_level_zero_shot" or cfg.get("experiment") != "E4"))
        or cfg.get("initialization") != "general_BLIP2_pretrain_only"
        or cfg.get("initialization_supervised_weights_allowed") is not False
        or cfg.get("target_data_access_during_training") is not False):
        raise ValueError("Only external-source full ConeSep E4 is implemented by this trainer")
    backend_precision = {"tpu": "fp32_native_candidate", "cuda": "fp32_cuda_candidate"}
    if (cfg.get("accelerator") not in backend_precision or
        cfg.get("precision") != backend_precision.get(cfg.get("accelerator")) or cfg.get("gradient_accumulation") != 1):
        raise ValueError("Only the explicit FP32 candidate with accumulation=1 is verified by this workflow")
    for key in ("physical_batch_size", "epochs", "warmup_epochs", "seed", "workers"):
        if not isinstance(cfg.get(key), int) or isinstance(cfg[key], bool):
            raise ValueError(f"Expected integer {key}")
    if cfg["physical_batch_size"] < 2 or cfg["epochs"] < 1 or cfg["warmup_epochs"] != 2 or cfg["workers"] != 0:
        raise ValueError("Need batch>=2, epochs>=1, original two-epoch NBL and workers=0 for epoch replay")
    if cfg["contrastive_candidates_per_microbatch"] != cfg["physical_batch_size"]:
        raise ValueError("Contrastive candidates must equal physical single-device batch")
    if not 0 < cfg["learning_rate"] < 1 or not 0 < cfg["omega"] < 1:
        raise ValueError("Invalid learning rate or noisy-selected fraction omega")
    if int(cfg["physical_batch_size"]*cfg["omega"]) < 1:
        raise ValueError("BTU mask has an infeasible last column with zero selected noisy rows")
    if cfg["selection_metric"] != "source_val_R@10":
        raise ValueError("Checkpoint selection must use source validation R@10")
    if not isinstance(cfg.get("checkpoint_every_epochs", 0), int) or cfg.get("checkpoint_every_epochs", 0) < 0:
        raise ValueError("Invalid periodic checkpoint interval")
    if not isinstance(cfg.get("eval_batch_size"), int) or cfg["eval_batch_size"] < 1:
        raise ValueError("Evaluation batch must be positive")
    limit = cfg.get("max_source_train_triplets")
    if limit is not None and (not isinstance(limit, int) or limit < cfg["physical_batch_size"]):
        raise ValueError("Pilot limit must contain at least one complete physical batch")
    for key in ("target_forgetting_weight", "target_oriented_weight", "query_oriented_weight"):
        if not isinstance(cfg.get(key), (float, int)) or not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"Invalid loss weight: {key}")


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
    if (review.get("status") != "reviewed_and_exclusions_applied" or review.get("manifest_sha256") != hashes
        or set(review.get("benchmarks", [])) != {"FashionIQ", "CIRR"} or not review.get("screen_report_sha256")):
        if cfg.get("protocol") != "unscreened_source_development":
            blockers.append("Complete image-only FashionIQ/CIRR contamination screening/review for these exact manifests")
        screening_status = "pending"
    else:
        screening_status = "reviewed_and_exclusions_applied"
        screen_path = Path(review["screen_report_path"])
        if sha256(screen_path) != review["screen_report_sha256"]:
            raise ValueError("Image screening report changed")
        fingerprints = json.loads(screen_path.read_text())["source_fingerprints"]
        for name in ids:
            if name not in fingerprints or sha256(resolve_image(args.images, name)) != fingerprints[name]["sha256"]:
                raise ValueError(f"Source image differs from reviewed screen: {name}")
    n = min(len(train["triplets"]), cfg["max_source_train_triplets"] or len(train["triplets"]))
    if n < cfg["physical_batch_size"]:
        raise ValueError("Training subset smaller than physical batch")
    report = {"status": "blocked" if blockers else "ready_for_runtime_probe", "blockers": blockers,
              "configuration": cfg, "manifest_sha256": hashes, "available_train": len(train["triplets"]),
              "used_train": n, "source_val": len(val["triplets"]), "steps_per_epoch": n//cfg["physical_batch_size"],
              "dropped_per_epoch": n % cfg["physical_batch_size"], "single_device": True,
              "training_executed": False, "smoke_verified": bool(smoke),
              "development_only": cfg.get("protocol") == "unscreened_source_development",
              "contamination_screening": screening_status,
              "benchmark_evaluation_allowed": cfg.get("protocol") != "unscreened_source_development",
              "estimated_checkpoint_space": "Q-Former/non-EVA tensors plus AdamW states; measured at initialization. Keep space for latest, best and atomic temporary copies."}
    return cfg, train, val, report


def train_run(args, cfg, train, val, preflight_report):
    import torch
    if preflight_report["blockers"]:
        raise ValueError("; ".join(preflight_report["blockers"]))
    accelerator = cfg["accelerator"]
    args.output.mkdir(parents=True, exist_ok=True)
    model, transform, caption, initialization = rt.construct(args.project, args.persist, args.output / "initialization.json", accelerator)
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
                  "trainer_sha256": sha256(Path(__file__)), "runtime_sha256": sha256(Path(rt.__file__)),
                  "backbone_manifest_sha256": sha256(args.persist / "environment_audit/general-backbone-assets.json"),
                  "bert": initialization["bert"], "preprocess": rt.PREPROCESS,
                  "contamination_screening": preflight_report["contamination_screening"],
                  "development_only": preflight_report["development_only"],
                  "screening_exception": cfg.get("screening_exception"),
                  "contamination_review_sha256": (sha256(args.manifests / "contamination-review.json")
                      if preflight_report["contamination_screening"] == "reviewed_and_exclusions_applied" else None)}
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
            losses = model(samples, torch.device(accelerator), epoch < cfg["warmup_epochs"], cfg["omega"],
                           cfg["target_forgetting_weight"], cfg["target_oriented_weight"], cfg["query_oriented_weight"])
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
    parser.add_argument("--config", type=Path, default=ROOT / "configs/zero_shot/small.json")
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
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
