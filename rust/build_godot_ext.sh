#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CRATE_DIR="$ROOT_DIR/rust/fsd_runtime"

cd "$CRATE_DIR"
if [[ "$(uname -s)" == "Darwin" ]]; then
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
  cargo build --release
  mkdir -p "$ROOT_DIR/sim/godot_tesla_world/bin/macos"
  cp target/release/libfsd_runtime.dylib "$ROOT_DIR/sim/godot_tesla_world/bin/macos/libfsd_runtime.dylib"
  ORT_SRC="$(find "$ROOT_DIR/.venv" -name 'libonnxruntime*.dylib' 2>/dev/null | head -n 1 || true)"
  if [[ -n "$ORT_SRC" ]]; then
    cp "$ORT_SRC" "$ROOT_DIR/sim/godot_tesla_world/bin/macos/libonnxruntime.dylib"
  fi
  echo "Installed macOS Rust GDExtension -> sim/godot_tesla_world/bin/macos/libfsd_runtime.dylib"
else
  cargo build --release
  mkdir -p "$ROOT_DIR/sim/godot_tesla_world/bin/linux"
  cp target/release/libfsd_runtime.so "$ROOT_DIR/sim/godot_tesla_world/bin/linux/libfsd_runtime.so"
  ORT_SRC="$(find "$ROOT_DIR/.venv" -name 'libonnxruntime.so*' 2>/dev/null | head -n 1 || true)"
  if [[ -n "$ORT_SRC" ]]; then
    cp "$ORT_SRC" "$ROOT_DIR/sim/godot_tesla_world/bin/linux/libonnxruntime.so"
  fi
  echo "Installed Linux Rust GDExtension -> sim/godot_tesla_world/bin/linux/libfsd_runtime.so"
fi
