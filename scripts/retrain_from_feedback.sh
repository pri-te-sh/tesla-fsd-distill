#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== Tesla FSD v3.0 Pure End-to-End Neural Feedback Retrain (Sanitized & Backup-Protected) ==="
echo "Auto-includes (Group-Budgeted Sampler):"
echo "  - Clean Midtown Manhattan v3.0 base   (65% guaranteed epoch budget)"
echo "  - Sanitized Bug Reports & Rescues     (22% budget, <=2.2m on-road hygiene filter)"
echo "  - Sanitized Live Feedback Stream      (13% budget, <=2.2m on-road hygiene filter)"
echo "  - 1,905+ Real Multi-City Co-Training  (real_weight = 0.85)"
echo ""

EXTRA_ARGS=()
if [[ -f data/godot_fsd_v3_dagger/manifest.jsonl ]]; then
  EXTRA_ARGS+=(data/godot_fsd_v3_dagger/manifest.jsonl)
fi
if [[ -f data/fsd_bug_reports/manifest.jsonl ]]; then
  EXTRA_ARGS+=(data/fsd_bug_reports/manifest.jsonl)
fi
if [[ -f data/fsd_live_feedback/manifest.jsonl ]]; then
  EXTRA_ARGS+=(data/fsd_live_feedback/manifest.jsonl)
fi

INIT_ARGS=()
LR="1.6e-4"
if [[ -f artifacts/fsd_v3/tesla_fsd_v3_8cam.pt ]]; then
  INIT_ARGS=(--init-weights artifacts/fsd_v3/tesla_fsd_v3_8cam.pt)
else
  LR="3.5e-4"
fi

uv run python -u -m autopilot.train_fsd_v3 \
  --sim-manifest data/godot_fsd_v3_midtown/manifest.jsonl \
  ${EXTRA_ARGS:+--extra-manifests "${EXTRA_ARGS[@]}"} \
  "${INIT_ARGS[@]}" \
  --epochs "${1:-8}" \
  --lr "$LR" \
  --freeze-stem 3 \
  --seq-len 4 \
  --samples-per-epoch 1280 \
  --real-weight 0.85
