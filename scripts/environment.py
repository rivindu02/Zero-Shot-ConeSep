"""Probe environment without installing packages or assuming an accelerator."""
import importlib.metadata
import importlib.util
import json
import platform
import subprocess
import sys
from _bootstrap import ROOT
from zsconesep.io import write_json

report = {"python": sys.version, "platform": platform.platform(), "packages": {}}
for package in ["torch", "torchvision", "torch_tpu", "torch-xla", "libtpu", "transformers", "timm", "salesforce-lavis", "numpy", "Pillow"]:
    try:
        report["packages"][package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        report["packages"][package] = None
if importlib.util.find_spec("torch"):
    import torch
    report["cuda_build"] = torch.version.cuda
    report["cuda_available"] = torch.cuda.is_available()
    report["gpus"] = [{"name": torch.cuda.get_device_name(i), "vram_bytes": torch.cuda.get_device_properties(i).total_memory}
                      for i in range(torch.cuda.device_count())]
try:
    completed = subprocess.run(["lspci"], capture_output=True, text=True, check=False)
    report["tpu_pci"] = [s for s in completed.stdout.splitlines() if "google" in s.lower()]
except FileNotFoundError:
    report["tpu_pci"] = "lspci unavailable; TPU presence not inferred"
report["note"] = "Run tpu_probe.py for actual TPU allocation. Package presence is insufficient."
write_json(ROOT / "results/environment.json", report)
print(json.dumps(report, indent=2))
