#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== FSD v2.3 Closed-Loop Feedback Fine-Tune (Sanitized & Backup-Protected) ==="
echo "Auto-includes (Group-Budgeted Sampler):"
echo "  - Midtown Manhattan base + DAgger R2 (65% guaranteed epoch budget)"
echo "  - Sanitized Bug Reports & Rescues    (22% budget, <=2.2m on-road hygiene filter)"
echo "  - Sanitized Live Feedback Stream     (13% budget, <=2.2m on-road hygiene filter)"
echo "  - 1,905 Real Multi-City              (real_weight = 1.25)"
echo ""

# Always snapshot the previous known-good model before overwriting!
BACKUP_DIR="artifacts/fsd_v2/backups/prev_good"
mkdir -p "$BACKUP_DIR"
for f in \
  artifacts/fsd_v2/tesla_fsd_v2_3_8cam_fp16.onnx \
  artifacts/fsd_v2/tesla_fsd_v2_3_8cam_fp32.onnx \
  artifacts/fsd_v2/tesla_fsd_v2_3_8cam.pt \
  artifacts/fsd_v2/tesla_fsd_v2_3_8cam_report.json; do
  if [[ -f "$f" ]]; then
    cp -f "$f" "$BACKUP_DIR/$(basename "$f")"
  fi
done
echo "[Backup] Saved previous model snapshot to $BACKUP_DIR (run scripts/rollback_fsd_model.sh to revert anytime)"
echo ""

WARM_START="artifacts/fsd_v2/tesla_fsd_v2_3_8cam.pt"
LR="1.2e-4"
if [[ ! -f "$WARM_START" ]]; then
  WARM_START="artifacts/fsd_v2/tesla_fsd_v2_2_8cam_best.pt"
  LR="2.2e-4"
  echo "[Warm-Start] Starting fresh v2.3 training from clean base checkpoint: $WARM_START (lr=$LR)"
fi

MANIFESTS=(data/godot_fsd_v2_3_midtown/manifest.jsonl)
if [[ -f data/godot_fsd_v2_3_r2/manifest.jsonl ]]; then
  MANIFESTS+=(data/godot_fsd_v2_3_r2/manifest.jsonl)
fi
if [[ -f data/godot_fsd_v2_3_twoway/manifest.jsonl ]]; then
  MANIFESTS+=(data/godot_fsd_v2_3_twoway/manifest.jsonl)
fi

uv run python -u -m autopilot.train_fsd_v2_3_manhattan \
  --sim-manifests "${MANIFESTS[@]}" \
  --warm-start "$WARM_START" \
  --real-weight 1.25 \
  --lr "$LR" \
  --epochs "${1:-6}" \
  --freeze-stem 7 \
  --seq-len 4 \
  --draws-per-epoch 960
