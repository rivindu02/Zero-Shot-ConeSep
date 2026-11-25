#!/usr/bin/env bash
# Matched, screened E3/E4 comparison. Separate from the legacy active pilot.
set -euo pipefail
stage="${1:-preflight}"
method="${2:-baseline}"
gpu="${3:-1}"
preset="${4:-pilot}"
case "$stage" in preflight|train|resume|eval-preflight|eval) ;; *) echo 'Stage must be preflight, train, resume, eval-preflight or eval'; exit 2 ;; esac
case "$method" in baseline|conesep|pair) ;; *) echo 'Method must be baseline, conesep or pair'; exit 2 ;; esac
case "$preset" in pilot|full) ;; *) echo 'Preset must be pilot or full'; exit 2 ;; esac
source /mnt/minura/tmp/zero-shot-conesep-ravindu/project/scripts/activate_entc.sh
export CUDA_VISIBLE_DEVICES="$gpu"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
extra=()
case "$stage" in train|resume|eval)
    # Current availability, not a reservation. The flock below also prevents
    # this comparison's two methods racing on the same physical GPU.
    python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable')
free,total=torch.cuda.mem_get_info()
if free < 9*1024**3:
    raise SystemExit(f'Only {free/1024**3:.2f} GiB GPU memory is free; need 9 GiB. Finish the existing run before starting another copy.')
PY
    extra+=(--execute)
    ;;
esac
if [[ "$stage" == resume ]]; then extra+=(--resume); fi
if [[ "$stage" == eval || "$stage" == eval-preflight ]]; then
    if [[ "$method" != pair ]]; then echo 'Evaluation method must be pair'; exit 2; fi
    command=(python scripts/evaluate_comparison.py --persist "$CONESEP_SERVER_ROOT"
        --baseline-run "$CONESEP_SERVER_ROOT/checkpoints/comparison/baseline_$preset"
        --conesep-run "$CONESEP_SERVER_ROOT/checkpoints/comparison/conesep_$preset"
        --fashioniq /home/ravindu/rashmika/ConeSep_Server/data/fashioniq
        --audit "$CONESEP_SERVER_ROOT/environment_audit/fashioniq/fashioniq-audit.json"
        --output "$CONESEP_SERVER_ROOT/results/comparison/$preset" "${extra[@]}")
else
    if [[ "$method" == pair ]]; then echo 'Training method must be baseline or conesep'; exit 2; fi
    command=(python scripts/train_comparison.py --persist "$CONESEP_SERVER_ROOT"
        --config "configs/comparison/${method}_$preset.json"
        --manifests "$CONESEP_SERVER_ROOT/manifests/fashioniq-val-screened-seed42"
        --images "$CONESEP_SERVER_ROOT/datasets/laion/images"
        --output "$CONESEP_SERVER_ROOT/checkpoints/comparison/${method}_$preset" "${extra[@]}")
fi
if [[ "$stage" == train || "$stage" == resume || "$stage" == eval ]]; then
    # Separate output locks in Python guard files; this lock guards GPU races.
    exec flock -n -E 75 "$CONESEP_SERVER_ROOT/.comparison-gpu-$gpu.lock" "${command[@]}"
else
    exec "${command[@]}"
fi
