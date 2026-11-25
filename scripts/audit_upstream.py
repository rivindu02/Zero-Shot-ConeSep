"""Static audit and equation-to-source map; never downloads or imports LAVIS."""
import argparse
import ast
import json
from pathlib import Path
from _bootstrap import ROOT
from zsconesep.data import sha256
from zsconesep.io import write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--checkout", type=Path, default=ROOT / "third_party/ConeSep")
args = p.parse_args()
checkout = args.checkout
snapshot = ROOT / "docs/upstream_snapshots/ConeSep.py.txt"
core = checkout / "lavis/models/blip2_models/ConeSep.py"
source = core if core.exists() else snapshot
tree = ast.parse(source.read_text())
locations = {n.name: {"start": n.lineno, "end": n.end_lineno}
             for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
report = {"source": str(source), "sha256": sha256(source), "full_checkout": core.exists(),
          "functions": locations, "initialization_config": None,
          "model_execution_verified": False}
cfg = checkout / "lavis/configs/models/blip2/blip2_pretrain.yaml"
if cfg.exists():
    import yaml
    config = yaml.safe_load(cfg.read_text())
    report["initialization_config"] = config
    model = config["model"]
    if model.get("load_finetuned", True) or model.get("finetuned"):
        raise SystemExit("Pretrain configuration enables finetuned weights; zero-shot initialization rejected")
    report["backbone_url_matches_lavis_reference"] = model.get("pretrained") == "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained.pth"
write_json(ROOT / "results/upstream_audit.json", report)
print(json.dumps(report, indent=2))
