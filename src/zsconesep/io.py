"""Atomic metadata/checkpoint writes. Resume is at completed epoch boundaries."""
from __future__ import annotations
import json
import os
import random
import tempfile
from pathlib import Path
import numpy as np


def atomic_write(path: Path, writer) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    os.close(descriptor)
    try:
        writer(Path(temporary))
        with open(temporary, "rb") as f:
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def write_json(path: Path, value) -> None:
    atomic_write(path, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n"))


def save_checkpoint(path: Path, *, model, optimizer, scheduler, scaler, epoch: int,
                    step: int, best_source_metric: float, config: dict, initialization: dict,
                    loader_generator=None) -> None:
    import torch
    payload = {"format_version": 1, "resume_boundary": "completed_epoch", "model": model.state_dict(),
               "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict() if scheduler else None,
               "scaler": scaler.state_dict() if scaler else None, "completed_epoch": epoch,
               "global_step": step, "best_source_metric": best_source_metric, "config": config,
               "initialization": initialization, "rng": {"python": random.getstate(),
               "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
               "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
               "loader": loader_generator.get_state() if loader_generator else None}}
    # Native TPU/XLA RNG must be added/tested before accelerator resume is supported.
    if next(model.parameters()).device.type not in {"cpu", "cuda"}:
        raise ValueError("TPU checkpoint RNG capture has not been validated; refusing incomplete resume state")
    atomic_write(path, lambda p: torch.save(payload, p))


def load_checkpoint(path: Path, *, model, optimizer, scheduler, scaler, expected_config: dict,
                    loader_generator=None) -> dict:
    import torch
    # Our own trusted resume files contain Python/NumPy RNG objects, not only tensors.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1 or payload.get("resume_boundary") != "completed_epoch":
        raise ValueError("Unsupported checkpoint format or resume boundary")
    if payload["config"] != expected_config:
        raise ValueError("Resume configuration mismatch; create a separately recorded experiment")
    for key, obj in (("scheduler", scheduler), ("scaler", scaler)):
        if (payload[key] is None) != (obj is None):
            raise ValueError(f"Resume {key} presence mismatch")
    if (payload["rng"]["loader"] is None) != (loader_generator is None):
        raise ValueError("DataLoader generator presence mismatch")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    if scheduler:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler:
        scaler.load_state_dict(payload["scaler"])
    random.setstate(payload["rng"]["python"])
    np.random.set_state(payload["rng"]["numpy"])
    torch.set_rng_state(payload["rng"]["torch"])
    if payload["rng"]["cuda"] is not None:
        if not torch.cuda.is_available():
            raise ValueError("Cannot exactly restore CUDA RNG state on a CPU runtime")
        torch.cuda.set_rng_state_all(payload["rng"]["cuda"])
    if loader_generator:
        loader_generator.set_state(payload["rng"]["loader"])
    return payload
