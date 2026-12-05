#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== Tesla FSD v5.0 (Geometric BEV + Motion + TL Localization) End-to-End Feedback Retrain ==="
echo "Auto-includes (Group-Budgeted Sampler):"
echo "  - Clean Midtown Manhattan v5.0 Geo-BEV base (guaranteed epoch budget)"
echo "  - Student DAgger v5.0 recovery dataset      (if present)"
echo "  - Sanitized Bug Reports & Rescues           (<=2.2m on-road hygiene filter)"
echo "  - Sanitized Live Feedback Stream            (<=2.2m on-road hygiene filter)"
echo "  - 1,905+ Real Multi-City Co-Training        (real_weight = 0.75)"
echo ""

EXTRA_ARGS=()
if [[ -f data/godot_fsd_v5_dagger/manifest.jsonl ]]; then
  EXTRA_ARGS+=(data/godot_fsd_v5_dagger/manifest.jsonl)
fi
if [[ -f data/fsd_bug_reports/manifest.jsonl ]]; then
  EXTRA_ARGS+=(data/fsd_bug_reports/manifest.jsonl)
fi
if [[ -f data/fsd_live_feedback/manifest.jsonl ]]; then
  EXTRA_ARGS+=(data/fsd_live_feedback/manifest.jsonl)
fi

INIT_ARGS=()
LR="1.8e-4"
if [[ -f artifacts/fsd_v5/tesla_fsd_v5_8cam.pt ]]; then
  INIT_ARGS=(--init-weights artifacts/fsd_v5/tesla_fsd_v5_8cam.pt)
else
  LR="3.5e-4"
fi

uv run python -u -m autopilot.train_fsd_v5 \
  --sim-manifest data/godot_fsd_v5_midtown/manifest.jsonl \
  ${EXTRA_ARGS:+--extra-manifests "${EXTRA_ARGS[@]}"} \
  "${INIT_ARGS[@]}" \
  --epochs "${1:-8}" \
  --lr "$LR" \
  --freeze-stem 2 \
  --seq-len 6 \
  --batch-size 6 \
  --samples-per-epoch 1080 \
  --real-weight 0.75
