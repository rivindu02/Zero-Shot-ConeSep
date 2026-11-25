"""Prepare an upstream CUDA supervised reference command; execution is opt-in."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from _bootstrap import ROOT

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--config", type=Path, required=True)
p.add_argument("--dataset-root", type=Path, required=True)
p.add_argument("--execute", action="store_true", help="Run supervised reference training after environment verification")
args = p.parse_args()
cfg = json.loads(args.config.read_text())
if cfg["protocol"] != "supervised_reference":
    p.error("This wrapper cannot launch zero-shot experiments")
dataset = cfg["dataset"]
output = ROOT / "checkpoints/supervised" / dataset
upstream = ROOT / "third_party/ConeSep"
cmd = [sys.executable, "train.py", "--dataset", dataset, f"--{dataset}_path", str(args.dataset_root.resolve())+"/",
       "--model_dir", str(output), "--num_epochs", str(cfg["epochs"]), "--batch_size", str(cfg["batch_size"]),
       "--lr", str(cfg["learning_rate"]), "--noise_ratio", str(cfg["injected_noise_ratio"]), "--seed", str(cfg["seed"]),
       "--num_workers", str(cfg["workers"])]
print("CUDA upstream reference command (not a TPU/zero-shot command):")
print(f"cd {shlex.quote(str(upstream))}\n{shlex.join(cmd)}")
print("May download multi-GB backbone assets; verify source config/asset sizes before --execute.")
if args.execute:
    if not (upstream / "train.py").exists() or not args.dataset_root.is_dir():
        raise SystemExit("Missing checkout or supervised dataset; no training started")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("Unmodified upstream requires CUDA. Use TPU probe; model port remains pending.")
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, cwd=upstream, check=True)
