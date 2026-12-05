#!/usr/bin/env bash
# Tesla FSD Distill — One-Click Simulator Launcher (macOS & Linux)
# Works both from a git clone AND from a standalone GitHub Release zip!
#
# Usage:
#   ./run_sim.sh                         # Launches with FSD v5.2 (default); press [K] in-sim to switch models
#   ./run_sim.sh --model=v4              # Start directly on FSD v4.0 (v5.2, v4, v3, v2.3, v2.2, v2.1, v2.0)
#   ./run_sim.sh --model=/path/to/m.onnx # Start with any custom ONNX model

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ORT_VERSION="1.32.0"

if [[ -f "$SCRIPT_DIR/project.godot" ]]; then
  SIM_DIR="$SCRIPT_DIR"
  REPO_ROOT="$SCRIPT_DIR"
elif [[ -f "$SCRIPT_DIR/sim/godot_tesla_world/project.godot" ]]; then
  SIM_DIR="$SCRIPT_DIR/sim/godot_tesla_world"
  REPO_ROOT="$SCRIPT_DIR"
else
  echo "Error: Could not find project.godot next to run_sim.sh or in sim/godot_tesla_world/."
  exit 1
fi

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

download_ort_lib() {
  local target_dir="$1"
  local target_file="$2"
  local py_tag="$3"
  mkdir -p "$target_dir"

  # 1. Reuse existing local .venv or Homebrew ONNX Runtime if present
  local existing=""
  if [[ -d "$REPO_ROOT/.venv" ]]; then
    existing="$(find "$REPO_ROOT/.venv" -name 'libonnxruntime*.dylib' -o -name 'libonnxruntime.so*' 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -z "$existing" && "$OS_NAME" == "Darwin" && -f "/opt/homebrew/lib/libonnxruntime.dylib" ]]; then
    existing="/opt/homebrew/lib/libonnxruntime.dylib"
  fi
  if [[ -n "$existing" && -f "$existing" ]]; then
    cp "$existing" "$target_file"
    echo "[TeslaFSD] Copied local ONNX Runtime -> $target_file"
    return 0
  fi

  # 2. Fetch official ONNX Runtime wheel from PyPI (no virtualenv required)
  echo "[TeslaFSD] Downloading official ONNX Runtime v${ORT_VERSION} (${py_tag})..."
  python3 - "$ORT_VERSION" "$py_tag" "$target_file" <<'PY'
import json, sys, tempfile, urllib.request, zipfile, pathlib
ver, plat_substr, dst = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
meta = json.loads(urllib.request.urlopen(f"https://pypi.org/pypi/onnxruntime/{ver}/json", timeout=30).read())
urls = [u["url"] for u in meta["urls"] if u["packagetype"] == "bdist_wheel" and plat_substr in u["filename"]]
if not urls:
    raise SystemExit(f"No ONNX Runtime {ver} wheel found matching '{plat_substr}'")
with tempfile.TemporaryDirectory() as td:
    whl = pathlib.Path(td) / "ort.whl"
    urllib.request.urlretrieve(urls[0], whl)
    with zipfile.ZipFile(whl) as zf:
        members = [m for m in zf.namelist() if ("libonnxruntime" in m and (m.endswith(".dylib") or ".so" in m) and "providers" not in m)]
        if not members:
            raise SystemExit("Could not locate libonnxruntime inside wheel")
        # Prefer the versioned shared lib (e.g. libonnxruntime.1.32.0.dylib)
        members.sort(key=len, reverse=True)
        dst.write_bytes(zf.read(members[0]))
print(f"[TeslaFSD] Installed ONNX Runtime -> {dst}")
PY
}

if [[ "$OS_NAME" == "Darwin" ]]; then
  BIN_DIR="$SIM_DIR/bin/macos"
  EXT_LIB="$BIN_DIR/libfsd_runtime.dylib"
  ORT_LIB="$BIN_DIR/libonnxruntime.dylib"

  if [[ ! -f "$ORT_LIB" ]]; then
    PY_TAG="macosx"
    if [[ "$ARCH_NAME" == "arm64" ]]; then
      PY_TAG="arm64.whl"
    else
      PY_TAG="x86_64.whl"
    fi
    download_ort_lib "$BIN_DIR" "$ORT_LIB" "$PY_TAG"
  fi

  if [[ ! -f "$EXT_LIB" && -x "$REPO_ROOT/rust/build_godot_ext.sh" ]]; then
    echo "[TeslaFSD] Native Rust GDExtension missing for $ARCH_NAME — building via Cargo..."
    "$REPO_ROOT/rust/build_godot_ext.sh"
  fi

  # Clear Apple Gatekeeper quarantine flag on downloaded binaries (silent no-op if already clean)
  if [[ -d "$BIN_DIR" ]] && command -v xattr >/dev/null 2>&1; then
    xattr -dr com.apple.quarantine "$BIN_DIR" 2>/dev/null || true
  fi
  export ORT_DYLIB_PATH="$ORT_LIB"
else
  BIN_DIR="$SIM_DIR/bin/linux"
  EXT_LIB="$BIN_DIR/libfsd_runtime.so"
  ORT_LIB="$BIN_DIR/libonnxruntime.so"

  if [[ ! -f "$ORT_LIB" ]]; then
    PY_TAG="manylinux"
    if [[ "$ARCH_NAME" == "aarch64" ]]; then
      PY_TAG="aarch64.whl"
    else
      PY_TAG="x86_64.whl"
    fi
    download_ort_lib "$BIN_DIR" "$ORT_LIB" "$PY_TAG"
  fi

  if [[ ! -f "$EXT_LIB" && -x "$REPO_ROOT/rust/build_godot_ext.sh" ]]; then
    echo "[TeslaFSD] Native Rust GDExtension missing — building via Cargo..."
    "$REPO_ROOT/rust/build_godot_ext.sh"
  fi
  export ORT_DYLIB_PATH="$ORT_LIB"
fi

# Locate Godot 4.7 binary
GODOT_BIN="${GODOT_BIN:-}"
if [[ -z "$GODOT_BIN" ]]; then
  for cand in \
    "/Applications/Godot.app/Contents/MacOS/Godot" \
    "$HOME/Applications/Godot.app/Contents/MacOS/Godot" \
    "$SCRIPT_DIR/Godot.app/Contents/MacOS/Godot" \
    "$(command -v godot4 2>/dev/null || true)" \
    "$(command -v godot 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      GODOT_BIN="$cand"
      break
    fi
  done
fi

if [[ -z "$GODOT_BIN" ]]; then
  echo ""
  echo "Godot 4.7 was not found on your machine."
  echo "Download Godot 4.7 (Standard, free & portable): https://godotengine.org/download/"
  if [[ "$OS_NAME" == "Darwin" ]]; then
    echo "Drag Godot.app into /Applications/ (or set GODOT_BIN=/path/to/Godot) and re-run ./run_sim.sh."
  else
    echo "Place 'godot' on your PATH (or set GODOT_BIN=/path/to/godot) and re-run ./run_sim.sh."
  fi
  exit 1
fi

echo "[TeslaFSD] Launching Godot Simulator -> $SIM_DIR"
echo "[TeslaFSD] Controls: [P] Engage FSD  |  [K] Switch Model / Load .onnx  |  [M] Nav Map  |  [N] 48x48 World View"
if [[ $# -gt 0 ]]; then
  exec "$GODOT_BIN" --path "$SIM_DIR" -- "$@"
else
  exec "$GODOT_BIN" --path "$SIM_DIR"
fi
