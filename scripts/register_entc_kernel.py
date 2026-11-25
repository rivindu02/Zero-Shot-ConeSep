"""Register the isolated entc kernel with explicit GPU/cache settings."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--gpu", type=int, default=2)
args = p.parse_args()
root = Path("/mnt/minura/tmp/zero-shot-conesep-ravindu")
if Path(sys.prefix) != root / "env" or args.gpu < 0:
    raise ValueError("Use the dedicated entc Python environment and a nonnegative physical GPU index")
subprocess.run([sys.executable, "-m", "ipykernel", "install", "--prefix", sys.prefix,
                "--name", "conesep-cuda", "--display-name", "ConeSep CUDA (Python 3.10)"], check=True)
path = root / "env/share/jupyter/kernels/conesep-cuda/kernel.json"
spec = json.loads(path.read_text())
spec["env"] = {"CUDA_VISIBLE_DEVICES": str(args.gpu), "TORCH_HOME": str(root / "cache/torch"),
               "HF_HOME": str(root / "cache/huggingface"), "PIP_CACHE_DIR": str(root / "cache/pip"),
               "TMPDIR": str(root / "tmp"), "PYTHONPATH": str(root / "project/src"),
               "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"}
path.write_text(json.dumps(spec, indent=2)+"\n")
print("Kernel configured for physical GPU", args.gpu, "at", path)
