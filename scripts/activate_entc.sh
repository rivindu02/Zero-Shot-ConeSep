# Source this file on entc: source /mnt/minura/tmp/zero-shot-conesep-ravindu/project/scripts/activate_entc.sh
# Dedicated project environment; no system/other-project packages are changed.
export CONESEP_SERVER_ROOT=/mnt/minura/tmp/zero-shot-conesep-ravindu
export PATH="$CONESEP_SERVER_ROOT/env/bin:$PATH"
export PIP_CACHE_DIR="$CONESEP_SERVER_ROOT/cache/pip"
export CONDA_PKGS_DIRS="$CONESEP_SERVER_ROOT/cache/conda"
export TMPDIR="$CONESEP_SERVER_ROOT/tmp"
export TORCH_HOME="$CONESEP_SERVER_ROOT/cache/torch"
export HF_HOME="$CONESEP_SERVER_ROOT/cache/huggingface"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$CONESEP_SERVER_ROOT/project/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$CONESEP_SERVER_ROOT/project" || return
