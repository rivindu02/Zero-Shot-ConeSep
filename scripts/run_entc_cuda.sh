#!/usr/bin/env bash
# Server-only entry point. No package installs, downloads or target-based selection.
set -euo pipefail
stage="${1:-preflight}"
gpu="${2:-1}"
preset="${3:-small}"
case "$stage" in smoke|preflight|train|resume) ;; *) echo 'Usage: bash scripts/run_entc_cuda.sh {smoke|preflight|train|resume} [physical_GPU=1] [small|medium|full|dev]'; exit 2 ;; esac
case "$preset" in small|medium|full|dev) ;; *) echo 'Preset must be small, medium, full or dev'; exit 2 ;; esac
source /mnt/minura/tmp/zero-shot-conesep-ravindu/project/scripts/activate_entc.sh
export CUDA_VISIBLE_DEVICES="$gpu"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ "$stage" == smoke ]]; then
    exec python scripts/tpu_model_smoke.py --accelerator cuda --stage smoke \
        --project "$CONESEP_SERVER_ROOT/project" --persist "$CONESEP_SERVER_ROOT" \
        --images "$CONESEP_SERVER_ROOT/datasets/laion/images"
fi
manifests="${CONESEP_MANIFESTS:-$CONESEP_SERVER_ROOT/manifests/combined-screened-seed42}"
# An unscreened split can be inspected, but the trainer refuses to execute it.
if [[ ! -d "$manifests" ]]; then
    manifests="$CONESEP_SERVER_ROOT/manifests/combined-seed42"
fi
run_default="$CONESEP_SERVER_ROOT/checkpoints/zero_shot/cuda_$preset"
if [[ "$preset" == dev ]]; then
    manifests="${CONESEP_MANIFESTS:-$CONESEP_SERVER_ROOT/manifests/combined-seed42}"
    run_default="$CONESEP_SERVER_ROOT/checkpoints/development/cuda_unscreened_pilot"
fi
extra=()
if [[ "$stage" == train || "$stage" == resume ]]; then extra+=(--execute); fi
if [[ "$stage" == resume ]]; then extra+=(--resume); fi
exec python scripts/train_source.py --persist "$CONESEP_SERVER_ROOT" \
    --config "configs/zero_shot/cuda_$preset.json" --manifests "$manifests" \
    --images "$CONESEP_SERVER_ROOT/datasets/laion/images" \
    --output "${CONESEP_RUN_DIR:-$run_default}" "${extra[@]}"
