#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
BACKUP_DIR="artifacts/fsd_v3/backups/prev_good"

if [[ ! -f "$BACKUP_DIR/tesla_fsd_v3_8cam_fp16.onnx" ]]; then
  echo "[Rollback] No v3.0 backup found in $BACKUP_DIR — restoring last committed ONNX from git HEAD..."
  git checkout HEAD -- artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx artifacts/fsd_v3/tesla_fsd_v3_8cam_report.json
  echo "[Rollback] Restored from git HEAD."
  exit 0
fi

for f in \
  tesla_fsd_v3_8cam_fp16.onnx \
  tesla_fsd_v3_8cam_fp32.onnx \
  tesla_fsd_v3_8cam.pt \
  tesla_fsd_v3_8cam_report.json; do
  if [[ -f "$BACKUP_DIR/$f" ]]; then
    cp -f "$BACKUP_DIR/$f" "artifacts/fsd_v3/$f"
    echo "[Rollback] Restored artifacts/fsd_v3/$f"
  fi
done
echo "[Rollback] Done! Relaunch simulator to test previous known-good FSD v3.0 model."
