#!/usr/bin/env bash
# User-selected matched pilot, sequential training then frozen-pair evaluation.
set -euo pipefail
source /mnt/minura/tmp/zero-shot-conesep-ravindu/project/scripts/activate_entc.sh
comparison_gpu="${1:-1}"
current_stage=starting
write_status() {
    python - "$1" "$2" "$3" "$comparison_gpu" <<'PY'
import os,sys,time
from pathlib import Path
from zsconesep.io import write_json
root=Path(os.environ['CONESEP_SERVER_ROOT'])
write_json(root/'logs/comparison-pilot-status.json',{
    'state':sys.argv[1], 'stage':sys.argv[2], 'exit_code':int(sys.argv[3]),
    'physical_gpu':sys.argv[4], 'updated_unix_time':time.time(),
    'training_rows_per_model':128, 'epochs_per_model':4,
    'evaluation_scope':['FashionIQ/val'],
    'results':str(root/'results/comparison/pilot/comparison.json')})
PY
}
trap 'failure_status=$?; write_status failed "$current_stage" "$failure_status"; exit "$failure_status"' ERR
for comparison_method in baseline conesep; do
    current_stage="$comparison_method"
    write_status running "$current_stage" 0
    comparison_run="$CONESEP_SERVER_ROOT/checkpoints/comparison/${comparison_method}_pilot"
    if [[ -f "$comparison_run/epoch-003.json" && -f "$comparison_run/selected-checkpoint.json" ]]; then
        echo "$comparison_method source training already complete; selection will be verified before evaluation"
        continue
    fi
    comparison_action=train
    if [[ -f "$comparison_run/latest.pt" ]]; then comparison_action=resume; fi
    bash scripts/run_entc_comparison.sh "$comparison_action" "$comparison_method" "$comparison_gpu" pilot \
        2>&1 | tee -a "$CONESEP_SERVER_ROOT/logs/comparison-${comparison_method}-pilot.log"
done
current_stage=evaluation
write_status running "$current_stage" 0
bash scripts/run_entc_comparison.sh eval pair "$comparison_gpu" pilot \
    2>&1 | tee -a "$CONESEP_SERVER_ROOT/logs/comparison-evaluation-pilot.log"
write_status completed finished 0
