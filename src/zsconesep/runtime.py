"""Single-device FP32 research candidate shared by notebooks 04/05.

Imports torch only inside runtime functions so metadata/tests remain CPU-only.
No alternate architecture, target-aware selection or silent numeric repair.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import numpy as np
from .data import sha256, load_image
from .io import atomic_write, write_json

PREPROCESS = "upstream_targetpad_1.25_224_caption_eval_fp32_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def smoke_module(project):
    path = project / "scripts/tpu_model_smoke.py"
    spec = importlib.util.spec_from_file_location("conesep_audited_initializer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_smoke(project, persist, accelerator="tpu"):
    report = json.loads((persist / ("environment_audit/real-model-smoke-cuda.json" if accelerator == "cuda" else "environment_audit/real-model-smoke.json")).read_text())
    if accelerator == "cuda" and report.get("accelerator") != "cuda":
        raise ValueError("CUDA model smoke required")
    if not report.get("model_forward_backward_verified") or report.get("stage_status") != "passed":
        raise ValueError(f"Complete real-model {accelerator} smoke successfully first")
    if report.get("smoke_program_sha256") != sha256(project / "scripts/tpu_model_smoke.py"):
        raise ValueError("Initializer changed since smoke; rerun notebook03 smoke with the updated notebook")
    if report.get("upstream_commit") != smoke_module(project).PIN:
        raise ValueError("Smoke provenance revision mismatch")
    return report


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def runtime_inventory(accelerator="tpu"):
    import importlib.metadata as metadata
    import platform
    import torch
    versions = {}
    for name in ("torch", "torchvision", "torch_tpu", "libtpu", "transformers", "timm", "numpy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not_installed"
    return {"python": platform.python_version(), "packages": versions,
            "accelerator": accelerator,
            "device_count": torch.cuda.device_count() if accelerator == "cuda" else torch.accelerator.device_count(),
            "device_name": torch.cuda.get_device_name() if accelerator == "cuda" else "native TPU",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_runtime": torch.version.cuda, "used_device_count": 1}


def memory_inventory(accelerator="tpu"):
    import torch
    result = {}
    memory = torch.cuda if accelerator == "cuda" else getattr(torch.accelerator, "memory", None)
    for name in ("memory_allocated", "max_memory_allocated", "memory_reserved", "max_memory_reserved"):
        fn = getattr(memory, name, None)
        try:
            result[name] = int(fn()) if callable(fn) else "API unavailable"
        except (RuntimeError, NotImplementedError) as error:
            result[name] = str(error)
    return result


def construct(project, persist, output, accelerator="tpu"):
    import torch
    from types import SimpleNamespace
    initializer = smoke_module(project)
    root = project / "third_party/ConeSep"
    import subprocess
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != initializer.PIN:
        raise ValueError("Wrong upstream commit")
    subprocess.run(["git", "-c", "core.filemode=false", "diff", "--exit-code", "HEAD"], cwd=root,
                   check=True, stdout=subprocess.DEVNULL)
    source = check_smoke(project, persist, accelerator)
    report = {"bert": source["bert"], "bert_source_adaptation": source.get("bert_source_adaptation"),
              "upstream_commit": initializer.PIN, "benchmark_results": False}
    model = initializer.initialize_model(SimpleNamespace(project=project, persist=persist, accelerator=accelerator), report, output)
    prep_spec = importlib.util.spec_from_file_location("conesep_targetpad", root / "data_utils.py")
    prep = importlib.util.module_from_spec(prep_spec)
    prep_spec.loader.exec_module(prep)
    from lavis.processors.blip_processors import BlipCaptionProcessor
    torch.set_float32_matmul_precision("highest")
    model = model.to(torch.device(accelerator))
    return model, prep.targetpad_transform(1.25, 224), BlipCaptionProcessor(), report


def accelerator_rng(accelerator="tpu"):
    if accelerator == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        return torch.cuda.get_rng_state, torch.cuda.set_rng_state
    """Public native TorchTPU getter; setter remains torch.tpu.set_rng_state."""
    import torch
    getter = getattr(getattr(torch.accelerator, "random", None), "get_rng_state", None)
    setter = getattr(torch.tpu, "set_rng_state", None)
    if not callable(getter) or not callable(setter):
        raise ValueError("Native accelerator RNG state APIs unavailable; exact resume cannot be promised")
    return getter, setter


def capture_rng(generator, accelerator="tpu"):
    import torch
    get, _ = accelerator_rng(accelerator)
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "cpu": torch.get_rng_state(), accelerator: get().cpu().clone(), "loader": generator.get_state()}


def restore_rng(state, generator, accelerator="tpu"):
    import torch
    _, set_state = accelerator_rng(accelerator)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    set_state(state[accelerator])
    generator.set_state(state["loader"])


def verify_rng_roundtrip(generator, accelerator="tpu"):
    import torch
    state = capture_rng(generator, accelerator)
    try:
        a = torch.rand(16, device=accelerator).cpu()
        restore_rng(state, generator, accelerator)
        b = torch.rand(16, device=accelerator).cpu()
        if not torch.equal(a, b):
            raise ValueError("Native TPU RNG replay mismatch")
    finally:
        restore_rng(state, generator, accelerator)


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def portable_state(model):
    # The frozen EVA parameters are reconstructed from audited immutable assets.
    if any(p.requires_grad for p in model.visual_encoder.parameters()):
        raise ValueError("Cannot omit an unfrozen visual encoder")
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if not k.startswith("visual_encoder.")}


def apply_state(model, state):
    expected = {k for k in model.state_dict() if not k.startswith("visual_encoder.")}
    if set(state) != expected:
        raise ValueError("Checkpoint keys differ outside the separately reconstructed frozen EVA")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or any(not k.startswith("visual_encoder.") for k in result.missing_keys):
        raise ValueError("Checkpoint state mismatch")


def save_training_state(path, model, optimizer, scheduler, generator, *, epoch, step, best, config, provenance, accelerator="tpu"):
    import torch
    payload = {"format_version": 2, "resume_boundary": "completed_epoch", "model": portable_state(model),
               "optimizer": cpu_tree(optimizer.state_dict()), "scheduler": scheduler.state_dict(),
               "scaler": None, "precision": "fp32", "rng": capture_rng(generator, accelerator),
               "completed_epoch": epoch, "global_step": step, "best_source_metric": best,
               "config": config, "provenance": provenance}
    atomic_write(path, lambda tmp: torch.save(payload, tmp))
    return sha256(path)


def restore_training_state(path, model, optimizer, scheduler, generator, config, provenance, accelerator="tpu"):
    import torch
    # Only load trusted locally generated resume files: they include Python RNG objects.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if (state.get("format_version") != 2 or state.get("resume_boundary") != "completed_epoch"
            or state["config"] != config or state["provenance"] != provenance):
        raise ValueError("Resume format/configuration/data/initialization provenance differs")
    apply_state(model, state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    restore_rng(state["rng"], generator, accelerator)
    return state


def verify_optimizer_resume(generator, output, accelerator="tpu"):
    """Exercise native AdamW serialization/reload and compare the next update."""
    import torch
    # A small device module verifies optimizer/RNG transport before a large run.
    probe = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(.25)).to(accelerator)
    opt = torch.optim.AdamW(probe.parameters(), lr=.001)
    gen_state = capture_rng(generator, accelerator)
    try:
        def update():
            opt.zero_grad(set_to_none=True)
            loss = probe(torch.rand(3, 4, device=accelerator)).square().sum()
            loss.backward()
            opt.step()
            return [p.detach().cpu().clone() for p in probe.parameters()]
        update()
        payload = {"model": cpu_tree(probe.state_dict()), "optimizer": cpu_tree(opt.state_dict()),
                   "rng": capture_rng(generator, accelerator)}
        path = output / "optimizer-resume-probe.pt"
        atomic_write(path, lambda tmp: torch.save(payload, tmp))
        expected = update()
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        probe.load_state_dict(loaded["model"])
        opt.load_state_dict(loaded["optimizer"])
        restore_rng(loaded["rng"], generator, accelerator)
        actual = update()
        if not all(torch.equal(a, b) for a, b in zip(expected, actual)):
            raise ValueError("Native optimizer/RNG resume update parity failed")
        write_json(output / "resume-probe.json", {"passed": True, "scope": "small native AdamW/dropout module; real ConeSep epoch reload still requires observation"})
    finally:
        restore_rng(gen_state, generator, accelerator)


def collection_identity(collection):
    return {"benchmark": collection["benchmark"], "split": collection["split"],
            "category": collection.get("category"),
            "gallery": [(name, sha256(Path(path))) for name, path in collection["gallery"].items()],
            "queries": collection["queries"],
            "metadata_sha256": {str(p): sha256(Path(p)) for p in collection.get("metadata_files", [])}}


def ranked_ids(scores, ids, reference, count, subset=None):
    values = np.asarray(scores)
    if values.shape != (len(ids),) or not np.isfinite(values).all():
        raise ValueError("Invalid retrieval scores")
    allowed = set(subset) if subset is not None else set(ids)
    order = np.argsort(-values, kind="stable")
    return [ids[i] for i in order if ids[i] != reference and ids[i] in allowed][:count]


def retrieval(model, transform, caption, collection, *, batch_size=2, gallery_chunk=256,
              cache_dir=None, model_key=None):
    """Full official gallery, max over target query tokens, bounded score memory."""
    import torch
    from .metrics import recall, subset_recall
    accelerator = next(model.parameters()).device
    ids = list(collection["gallery"])
    paths = collection["gallery"]
    model.eval()
    identity = collection_identity(collection)
    key = digest({"model": model_key, "data": identity, "preprocess": PREPROCESS,
                  "feature_shape": [len(ids), 256, 32], "dtype": "float32"})
    array_path = Path(cache_dir) / f"{key}.npy" if cache_dir is not None else None
    meta_path = array_path.with_suffix(".json") if array_path else None
    if array_path:
        array_path.parent.mkdir(parents=True, exist_ok=True)
    if array_path and array_path.is_file() and meta_path.is_file():
        metadata = json.loads(meta_path.read_text())
        if metadata["key"] != key or sha256(array_path) != metadata["sha256"]:
            raise ValueError("Gallery cache checksum/identity mismatch")
        gallery = np.load(array_path, mmap_mode="r", allow_pickle=False)
        if gallery.shape != (len(ids), 256, 32) or gallery.dtype != np.float32:
            raise ValueError("Gallery cache shape/dtype mismatch")
    else:
        tmp = array_path.with_suffix(".partial.npy") if array_path else None
        gallery = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(ids), 256, 32)) if tmp else np.empty((len(ids), 256, 32), np.float32)
        with torch.no_grad():
            for start in range(0, len(ids), batch_size):
                images = torch.stack([transform(load_image(Path(paths[n]))) for n in ids[start:start+batch_size]]).to(accelerator)
                features = model.extract_retrieval_target(images).float().cpu().numpy()
                if features.shape != (len(images), 256, 32) or not np.isfinite(features).all():
                    raise ValueError("Invalid gallery features")
                gallery[start:start+len(images)] = features
        if tmp:
            gallery.flush()
            del gallery
            os.replace(tmp, array_path)
            write_json(meta_path, {"key": key, "sha256": sha256(array_path), "identity": identity,
                                  "preprocess": PREPROCESS, "model_key": model_key})
            gallery = np.load(array_path, mmap_mode="r", allow_pickle=False)
    sums, predictions, count = {}, [], 0
    with torch.no_grad():
        for start in range(0, len(collection["queries"]), batch_size):
            rows = collection["queries"][start:start+batch_size]
            images = torch.stack([transform(load_image(Path(paths[r["reference"]]))) for r in rows]).to(accelerator)
            query = model.extract_retrieval_compose(images, [caption(r["text"]) for r in rows])
            if tuple(query.shape) != (len(rows), 1, 1, 256):
                raise ValueError(f"Unexpected query shape: {query.shape}")
            query = query[:, 0, 0, :].float().cpu().numpy()
            scores = np.empty((len(rows), len(ids)), np.float32)
            for j in range(0, len(ids), gallery_chunk):
                scores[:, j:j+gallery_chunk] = np.einsum("bd,gdq->bgq", query, gallery[j:j+gallery_chunk]).max(-1)
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite retrieval scores")
            if "target" in rows[0]:
                ks = (10, 50) if collection["benchmark"] == "fashioniq" else (1, 5, 10, 50)
                metrics = recall(scores, ids, [r["target"] for r in rows], [r["reference"] for r in rows], ks)
                if "subset" in rows[0]:
                    metrics.update(subset_recall(scores, ids, [r["target"] for r in rows],
                                               [r["reference"] for r in rows], [r["subset"] for r in rows]))
                for k, v in metrics.items():
                    sums[k] = sums.get(k, 0.) + v * len(rows)
            for row, score in zip(rows, scores):
                pred = {"uid": row["uid"], "ranking": ranked_ids(score, ids, row["reference"], 50)}
                if "subset" in row:
                    pred["subset_ranking"] = ranked_ids(score, ids, row["reference"], 3, row["subset"])
                predictions.append(pred)
            count += len(rows)
    metrics = {k: v/count for k, v in sums.items()}
    if "Rsub@1" in metrics:
        metrics["combined"] = (metrics["R@5"] + metrics["Rsub@1"])/2
    return {"metrics": metrics, "predictions": predictions, "gallery_size": len(ids),
            "query_count": count, "cache_key": key, "identity": identity}
