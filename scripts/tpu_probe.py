"""Small native TorchTPU or legacy XLA arithmetic/backprop test, NOT model training."""
import argparse
import importlib.metadata
import json
import time
from _bootstrap import ROOT
from zsconesep.io import write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--backend", choices=["native", "xla"], default="native")
args = p.parse_args()
import torch
if args.backend == "native":
    import torch_tpu  # registers native tpu dispatcher
    device = torch.device("tpu")
else:
    import os
    os.environ.setdefault("PJRT_DEVICE", "TPU")
    import torch_xla.core.xla_model as xm
    device = xm.xla_device()
start = time.monotonic()
torch.manual_seed(42)
x = torch.randn(16, 16, device=device, requires_grad=True)
loss = (x @ x.T).square().mean()
loss.backward()
if args.backend == "xla":
    xm.mark_step()
assert torch.isfinite(x.grad).all().cpu().item(), "Nonfinite TPU gradient"
report = {"backend": args.backend, "torch": torch.__version__, "device": str(device),
          "loss": loss.detach().cpu().item(), "elapsed_seconds": time.monotonic()-start,
          "status": "arithmetic_probe_passed", "conesep_forward_backward_verified": False}
write_json(ROOT / "results/tpu_probe.json", report)
print(json.dumps(report, indent=2))
