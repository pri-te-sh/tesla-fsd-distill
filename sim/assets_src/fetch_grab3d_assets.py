#!/usr/bin/env python3
"""Fetch curated CC0 1.0 Public Domain 3D assets from Grab3D (https://grab3d.com)
for the Midtown Manhattan Godot 4.7.2 FSD simulator.

Downloads:
  - 8 Realistic Rigged NYC Pedestrians (Walk & Run animations)
  - 11 Realistic Urban Street Kit NYC Props (hydrants, bus shelters, benches, trash cans,
    parking meters, mailboxes, newspaper stands, planters, bollards, subway entrance, kiosk)
  - 4 Real 3D Urban Trees & Hedges (oak, maple, birch, hedge row)

Raw downloads go into `sim/assets_src/grab3d_raw/` (gitignored) before our Blender
headless optimizer exports lightweight 60-FPS-ready GLBs into `sim/godot_tesla_world/assets/models/grab3d/`.
"""

from __future__ import annotations

import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "sim/assets_src/grab3d_raw"

# (category, slug, prefer_rigged, prefer_light)
ASSETS: list[tuple[str, str, bool, bool]] = [
    # Realistic Rigged NYC Pedestrians (Walk & Run clips!)
    ("characters", "business-woman", True, False),
    ("characters", "man-in-t-shirt", True, False),
    ("characters", "teen-girl", True, False),
    ("characters", "hiker", True, False),
    ("characters", "guitarist", True, False),
    ("characters", "judge", True, False),
    ("characters", "mechanic", True, False),
    ("characters", "female-pilot", True, False),
    # Realistic Urban Street Kit Props
    ("city", "fire-hydrant", False, True),
    ("city", "bus-stop-shelter", False, True),
    ("city", "trash-can", False, True),
    ("city", "park-bench", False, True),
    ("city", "parking-meter", False, True),
    ("city", "mailbox", False, True),
    ("city", "newspaper-stand", False, True),
    ("city", "street-planter", False, True),
    ("city", "bollard", False, True),
    # NYC Corner Street-Level Structures
    ("buildings", "subway-station-entrance", False, True),
    ("buildings", "newsstand-kiosk", False, True),
    # Urban Park & Sidewalk Trees / Hedges
    ("nature", "oak-tree", False, True),
    ("nature", "maple-tree", False, True),
    ("nature", "birch-tree", False, True),
    ("nature", "hedge-row", False, True),
]

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) DecisionVisionLLM/1.0"}


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def download_asset(spec: tuple[str, str, bool, bool]) -> tuple[str, bool, str]:
    cat, slug, prefer_rigged, prefer_light = spec
    out_dir = RAW_DIR / cat
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{slug}.glb"
    if out_path.exists() and out_path.stat().st_size > 10_000:
        mb = out_path.stat().st_size / (1024 * 1024)
        return (f"{cat}/{slug}", True, f"cached ({mb:.2f} MB)")

    page_url = f"https://grab3d.com/models/{cat}/{slug}/"
    try:
        html = fetch_text(page_url)
    except Exception as e:
        return (f"{cat}/{slug}", False, f"page error: {e}")

    links = sorted(set(re.findall(r'/dl/[^"\'\s]+\.glb', html)))
    if not links:
        return (f"{cat}/{slug}", False, "no .glb download link found on page")

    chosen = None
    if prefer_rigged:
        for l in links:
            if "rigged" in l:
                chosen = l
                break
    if chosen is None and prefer_light:
        for l in links:
            if "-light.glb" in l:
                chosen = l
                break
    if chosen is None:
        # Prefer standard non-rigged base glb
        for l in links:
            if l.endswith(f"/{slug}.glb"):
                chosen = l
                break
    if chosen is None:
        chosen = links[0]

    dl_url = f"https://grab3d.com{chosen}"
    try:
        req = urllib.request.Request(dl_url, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        out_path.write_bytes(data)
        mb = len(data) / (1024 * 1024)
        return (f"{cat}/{slug}", True, f"downloaded {chosen} ({mb:.2f} MB)")
    except Exception as e:
        return (f"{cat}/{slug}", False, f"dl error ({dl_url}): {e}")


def main() -> None:
    print(f"Fetching {len(ASSETS)} CC0 GLB assets from Grab3D into {RAW_DIR} ...")
    ok_cnt = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for name, ok, msg in ex.map(download_asset, ASSETS):
            status = "OK  " if ok else "FAIL"
            print(f"  [{status}] {name:38s} -> {msg}")
            if ok:
                ok_cnt += 1
    print(f"\nDone: {ok_cnt}/{len(ASSETS)} assets ready.")
    if ok_cnt < len(ASSETS):
        sys.exit(1)


if __name__ == "__main__":
    main()
