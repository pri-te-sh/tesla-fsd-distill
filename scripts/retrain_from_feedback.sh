#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== FSD v2.3 Closed-Loop Feedback Fine-Tune ==="
echo "Auto-includes:"
echo "  - Midtown Manhattan base (data/godot_fsd_v2_3_midtown)"
echo "  - Student DAgger R2      (data/godot_fsd_v2_3_r2)"
echo "  - Bug Reports & Rescues  (data/fsd_bug_reports   @ 8.0x priority)"
echo "  - Live Feedback Stream   (data/fsd_live_feedback @ 3.2x priority)"
echo "  - 1,905 Real Multi-City  (real_weight = 1.25)"
echo ""

MANIFESTS=(data/godot_fsd_v2_3_midtown/manifest.jsonl)
if [[ -f data/godot_fsd_v2_3_r2/manifest.jsonl ]]; then
  MANIFESTS+=(data/godot_fsd_v2_3_r2/manifest.jsonl)
fi

uv run python -u -m autopilot.train_fsd_v2_3_manhattan \
  --sim-manifests "${MANIFESTS[@]}" \
  --warm-start artifacts/fsd_v2/tesla_fsd_v2_3_8cam.pt \
  --real-weight 1.25 \
  --lr 1.6e-4 \
  --epochs "${1:-6}" \
  --freeze-stem 7 \
  --seq-len 4 \
  --draws-per-epoch 960
