#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

clear || true
echo "=================================================================="
echo "  TESLA FSD v2.3 — ONE-CLICK RETRAIN & AUTO-RELAUNCH SIMULATOR"
echo "=================================================================="
echo "Repo: $REPO_ROOT"
echo ""
echo "[1/3] Waiting for simulator window to close cleanly so Apple MPS gets full GPU..."
sleep 2

# Ensure no lingering Godot sim holds GPU memory before training
pkill -f "sim/godot_tesla_world" 2>/dev/null || true
sleep 1

echo ""
echo "[2/3] Running penalized FSD v2.3 retrain (Midtown + R2 + Bug Reports 8x + Live Feedback 3.2x + 1,905 Real)..."
echo ""

if ./scripts/retrain_from_feedback.sh "${1:-6}"; then
  echo ""
  echo "=================================================================="
  echo "  [3/3] TRAINING COMPLETE! Relaunching Midtown Manhattan Sim..."
  echo "=================================================================="
  osascript -e 'display notification "New FSD v2.3 ONNX model exported — reopening Midtown Manhattan simulator!" with title "Tesla FSD Retrain Complete"' 2>/dev/null || true
  afplay /System/Library/Sounds/Glass.aiff 2>/dev/null &
  nohup /Applications/Godot.app/Contents/MacOS/Godot --path "$REPO_ROOT/sim/godot_tesla_world" --windowed --resolution 1280x800 >/tmp/godot_fsd_relaunch.log 2>&1 &
  sleep 2
  echo "Simulator launched with updated model, odometer, and verified Mistake Improvement Score!"
else
  echo ""
  echo "=================================================================="
  echo "  [ERROR] Training exited with an error. Review the log above."
  echo "=================================================================="
  osascript -e 'display notification "FSD retrain encountered an error — check Terminal." with title "Tesla FSD Retrain Failed"' 2>/dev/null || true
  read -r -p "Press Enter to close..."
fi
