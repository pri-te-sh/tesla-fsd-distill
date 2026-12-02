"""Merge CARLA + Argoverse 2 + Yaak L2D + OpenScene/nuPlan into one canonical Tesla 8-camera manifest."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

TESLA_8_CAMERAS: list[str] = [
    "front_center",
    "front_left",
    "front_right",
    "side_left",
    "side_right",
    "rear_left",
    "rear_right",
    "rear_center",
]


def stitch_av2_rear(rear_left_path: Path, rear_right_path: Path, dest: Path) -> str:
    """Create a synthetic rear_center view for Argoverse 2 by blending rear_left + rear_right."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(rear_left_path) as rl, Image.open(rear_right_path) as rr:
            rl = rl.convert("RGB").resize((160, 240), Image.Resampling.BILINEAR)
            rr = rr.convert("RGB").resize((160, 240), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (320, 240))
            canvas.paste(rl, (0, 0))
            canvas.paste(rr, (160, 0))
            canvas.save(dest, format="JPEG", quality=86)
    return dest.as_posix()


def map_cameras_to_tesla8(rec: dict[str, Any], out_dir: Path) -> dict[str, str]:
    ds = rec.get("dataset", "carla")
    cams = rec["cameras"]

    if ds == "openscene_nuplan":
        return {
            "front_center": cams["CAM_F0"],
            "front_left": cams["CAM_L0"],
            "front_right": cams["CAM_R0"],
            "side_left": cams["CAM_L1"],
            "side_right": cams["CAM_R1"],
            "rear_left": cams["CAM_L2"],
            "rear_right": cams["CAM_R2"],
            "rear_center": cams["CAM_B0"],
        }
    if ds == "argoverse2":
        rear_dest = out_dir / "stitched_rear" / f"{rec['id']}_rear_center.jpg"
        rear_center = stitch_av2_rear(
            Path(cams["ring_rear_left"]), Path(cams["ring_rear_right"]), rear_dest
        )
        return {
            "front_center": cams["ring_front_center"],
            "front_left": cams["ring_front_left"],
            "front_right": cams["ring_front_right"],
            "side_left": cams["ring_side_left"],
            "side_right": cams["ring_side_right"],
            "rear_left": cams["ring_rear_left"],
            "rear_right": cams["ring_rear_right"],
            "rear_center": rear_center,
        }
    if ds == "yaak_l2d":
        return {
            "front_center": cams["front_left"],
            "front_left": cams["left_forward"],
            "front_right": cams["right_forward"],
            "side_left": cams["left_backward"],
            "side_right": cams["right_backward"],
            "rear_left": cams["left_backward"],
            "rear_right": cams["right_backward"],
            "rear_center": cams["rear"],
        }
    # CARLA 4-cam fallback
    return {
        "front_center": cams["front"],
        "front_left": cams["front_left"],
        "front_right": cams["front_right"],
        "side_left": cams["front_left"],
        "side_right": cams["front_right"],
        "rear_left": cams["rear"],
        "rear_right": cams["rear"],
        "rear_center": cams["rear"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Unify multi-camera datasets into Tesla 8-cam manifest")
    parser.add_argument("--out-dir", type=Path, default=Path("data/unified_8cam"))
    args = parser.parse_args()

    sources = [
        ("argoverse2", Path("data/argoverse2/manifest.jsonl")),
        ("yaak_l2d", Path("data/yaak_l2d/manifest.jsonl")),
        ("openscene_nuplan", Path("data/openscene/manifest.jsonl")),
        ("carla", Path("data/autopilot/manifest.jsonl")),
    ]

    unified: list[dict[str, Any]] = []
    counts = defaultdict(lambda: defaultdict(int))

    for ds_name, path in sources:
        if not path.exists():
            print(f"[skip] Not found: {path}")
            continue
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for r in rows:
            r.setdefault("dataset", ds_name)
            mapped = map_cameras_to_tesla8(r, args.out_dir)
            if not all(Path(p).exists() for p in mapped.values()):
                continue
            unified.append(
                {
                    "id": f"{ds_name}__{r['id']}",
                    "split": r["split"],
                    "dataset": ds_name,
                    "cameras": mapped,
                    "speed_kmh": float(r["speed_kmh"]),
                    "gt_steer": float(r["gt_steer"]),
                    "gt_throttle": float(r["gt_throttle"]),
                    "gt_brake": float(r["gt_brake"]),
                    "gt_steering": r["gt_steering"],
                    "gt_pedal": r["gt_pedal"],
                }
            )
            counts[ds_name][r["split"]] += 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = args.out_dir / "manifest.jsonl"
    with out_manifest.open("w", encoding="utf-8") as f:
        for r in unified:
            f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(unified)} unified 8-camera frames -> {out_manifest}")
    for ds_name, split_counts in counts.items():
        print(f"  {ds_name:18s}: train={split_counts['train']:3d}, test={split_counts['test']:3d}")


if __name__ == "__main__":
    main()
