#!/usr/bin/env bash
set -uo pipefail
source /mnt/minura/tmp/zero-shot-conesep-ravindu/project/scripts/activate_entc.sh
asset_stage="${1:?Specify extract or bert}"
case "$asset_stage" in
    extract|bert) ;;
    *) exit 2 ;;
esac
python scripts/prepare_server_assets.py --root "$CONESEP_SERVER_ROOT" --stage "$asset_stage" \
    > "$CONESEP_SERVER_ROOT/logs/server-assets-$asset_stage.log" 2>&1
stage_status=$?
printf '%s\n' "$stage_status" > "$CONESEP_SERVER_ROOT/logs/server-assets-$asset_stage.exitcode"
exit "$stage_status"
