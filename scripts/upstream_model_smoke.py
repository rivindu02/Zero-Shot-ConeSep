"""Real upstream model smoke test, CUDA reference only; no synthetic benchmark results."""
import argparse
import json
from pathlib import Path
import sys
from _bootstrap import ROOT
from zsconesep.io import write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--allow-large-downloads", action="store_true",
               help="Allow upstream initialization to fetch general BLIP-2/EVA/BERT assets (multi-GB; exact total unverified)")
p.add_argument("--allow-missing", nargs="*", default=[])
p.add_argument("--allow-unexpected", nargs="*", default=[])
args = p.parse_args()
if not args.allow_large_downloads:
    raise SystemExit("No weights downloaded. First inspect results/upstream_audit.json and initialization URLs; then explicitly use --allow-large-downloads.")
upstream = ROOT / "third_party/ConeSep"
if not (upstream / "lavis").exists():
    raise SystemExit("Run fetch_upstream.py and audit_upstream.py first")
import torch
if not torch.cuda.is_available():
    raise SystemExit("Real-model TPU port is not validated; this is a CUDA reference smoke test")
import yaml
cfg = yaml.safe_load((upstream / "lavis/configs/models/blip2/blip2_pretrain.yaml").read_text())["model"]
allowed_url = "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained.pth"
if cfg.get("load_finetuned", True) or cfg.get("finetuned") or cfg.get("pretrained") != allowed_url:
    raise SystemExit("Unverified/finetuned initialization rejected")
sys.path.insert(0, str(upstream))
from lavis.models import load_model_and_preprocess

report = {"synthetic_smoke_only": True, "initialization": cfg, "loads": [], "completed": False}
original = torch.nn.Module.load_state_dict
def checked_load(module, state_dict, strict=True, **kwargs):
    expected = module.state_dict()
    missing = sorted(set(expected) - state_dict.keys())
    unexpected = sorted(set(state_dict) - expected.keys())
    shapes = {k: [list(expected[k].shape), list(state_dict[k].shape)] for k in expected.keys() & state_dict.keys()
              if expected[k].shape != state_dict[k].shape}
    report["loads"].append({"module": type(module).__name__, "missing": missing, "unexpected": unexpected, "shape_mismatches": shapes})
    write_json(ROOT / "results/model_smoke.json", report)
    if shapes or set(missing)-set(args.allow_missing) or set(unexpected)-set(args.allow_unexpected):
        raise ValueError("Unapproved checkpoint incompatibility; inspect results/model_smoke.json")
    return original(module, state_dict, strict=strict, **kwargs)
torch.nn.Module.load_state_dict = checked_load
try:
    model, _, processors = load_model_and_preprocess(name="ConeSep", model_type="pretrain", is_eval=False, device="cuda")
finally:
    torch.nn.Module.load_state_dict = original
model.prompt_load()
assert model.negative_tokens.shape == (1, 32, 768)
report["parameters"] = {name: {"shape": list(param.shape), "trainable": param.requires_grad}
                        for name, param in model.named_parameters()}
samples = {"image": torch.randn(2, 3, 224, 224, device="cuda"),
           "target": torch.randn(2, 3, 224, 224, device="cuda"),
           "text_input": [processors["eval"](t) for t in ["make it red", "add a second object"]]}
report["phases"] = []
for warmup in [True, False]:
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        losses = model(samples, "cuda", warmup, .5, .5, .5, .8)
        loss = sum(losses.values())
    if not torch.isfinite(loss):
        raise ValueError(f"Nonfinite {'warmup' if warmup else 'BTU'} loss")
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError("Nonfinite upstream gradients")
    report["phases"].append({"warmup": warmup, "losses": {k: v.detach().float().item() for k, v in losses.items()}})
report["completed"] = True
report["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated()
write_json(ROOT / "results/model_smoke.json", report)
print("Synthetic real-model reference forward/backward passed; no benchmark experiment performed.")
