"""Verify the isolated server environment, CUDA autograd and original imports.

No model is instantiated and no pretrained assets or datasets are downloaded.
This does not establish ConeSep model forward/backward or benchmark parity.
"""
from __future__ import annotations
import argparse
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
from _bootstrap import ROOT
from zsconesep.io import write_json
from zsconesep.data import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results/server-environment.json")
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    report = {"status": "started", "hostname": platform.node(), "python": sys.version,
              "executable": sys.executable, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "model_initialization_verified": False, "model_forward_backward_verified": False,
              "pretrained_downloads": False, "packages": {}}
    try:
        for name in ("torch", "torchvision", "torchaudio", "numpy", "transformers", "timm",
                     "huggingface-hub", "tokenizers", "fairscale", "omegaconf"):
            report["packages"][name] = metadata.version(name)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in this environment")
        report["cuda"] = {"runtime": torch.version.cuda, "visible_device_count": torch.cuda.device_count(),
                          "device_name": torch.cuda.get_device_name(0),
                          "compute_capability": list(torch.cuda.get_device_capability(0)),
                          "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory}
        torch.manual_seed(42)
        with torch.cuda.device(0):
            layer = torch.nn.Linear(32, 16).cuda()
            before = layer.weight.detach().clone()
            optimizer = torch.optim.AdamW(layer.parameters(), lr=.001)
            x = torch.randn(8, 32, device="cuda")
            loss = layer(x).square().mean()
            loss.backward()
            if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in layer.parameters()):
                raise ValueError("CUDA arithmetic/autograd produced nonfinite values")
            optimizer.step()
            torch.cuda.synchronize()
            if torch.equal(before, layer.weight):
                raise ValueError("CUDA optimizer failed to update parameters")
            report["cuda_arithmetic_autograd_optimizer_passed"] = True
            report["probe_loss"] = float(loss.detach().cpu())
            report["probe_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        upstream = ROOT / "third_party/ConeSep"
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
        report["upstream_commit"] = commit
        report["core_sha256"] = sha256(upstream / "lavis/models/blip2_models/ConeSep.py")
        if commit != "bd4bf629ebe68045c1a54dcc61e4a3ea65f8759b" or report["core_sha256"] != "513672a3a2a5d19ddcda03ecfe4bc7237a37031f02ce24fe3e097936dbbc2ba3":
            raise ValueError("Original ConeSep source provenance differs")
        subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=upstream, check=True)
        sys.path.insert(0, str(upstream))
        from lavis.models.blip2_models.ConeSep import ConeSep
        report["original_conesep_import_passed"] = True
        report["class_module"] = ConeSep.__module__
        report["status"] = "passed"
    except Exception:
        report["status"] = "failed"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        write_json(args.output, report)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
