#!/usr/bin/env bash
# Background transfer only; no model initialization, GPU allocation or training.
set -uo pipefail
source /mnt/minura/tmp/zero-shot-conesep-ravindu/project/scripts/activate_entc.sh
python scripts/sync_drive_assets.py --root "$CONESEP_SERVER_ROOT" --reuse-inventory --execute \
    > "$CONESEP_SERVER_ROOT/logs/drive-sync-large.log" 2>&1
transfer_status=$?
printf '%s\n' "$transfer_status" > "$CONESEP_SERVER_ROOT/logs/drive-sync-large.exitcode"
exit "$transfer_status"
