"""Download balanced 8-camera real-world OpenScene / nuPlan Mini frames and auto-clean tarballs."""

from __future__ import annotations

import argparse
import io
import json
import math
import pickle
import random
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image
from tqdm import tqdm

from autopilot.schema import STEERING_CLASSES, discretize_pedal, discretize_steering

META_URL = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_mini.tgz"
CAM_SHARD_URL = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_mini_camera/openscene_sensor_mini_camera_1.tgz"

NUPLAN_CAMERAS: list[str] = [
    "CAM_F0",
    "CAM_L0",
    "CAM_R0",
    "CAM_L1",
    "CAM_R1",
    "CAM_L2",
    "CAM_R2",
    "CAM_B0",
]

WHEELBASE_M = 2.85
MAX_WHEEL_RAD = math.radians(32.0)


def download_with_progress(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"[skip] Already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with (
            tmp.open("wb") as f,
            tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar,
        ):
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)


def quat_to_yaw(q: Any) -> float:
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def pick_balanced(candidates: list[dict[str, Any]], target: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_steer: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_steer[c["gt_steering"]].append(c)
    for bucket in by_steer.values():
        rng.shuffle(bucket)

    chosen: list[dict[str, Any]] = []
    used: set[str] = set()
    per_bucket = max(1, target // len(STEERING_CLASSES))
    for cls in STEERING_CLASSES:
        for item in by_steer[cls][:per_bucket]:
            if item["token"] not in used:
                used.add(item["token"])
                chosen.append(item)

    if len(chosen) < target:
        rest = [c for c in candidates if c["token"] not in used]
        rng.shuffle(rest)
        rest.sort(key=lambda x: (0 if x["gt_steering"] != "straight" else 1))
        chosen.extend(rest[: target - len(chosen)])

    return chosen[:target]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare 250 balanced 8-camera OpenScene / nuPlan Mini frames"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/openscene"))
    parser.add_argument("--train-frames", type=int, default=200)
    parser.add_argument("--test-frames", type=int, default=50)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-tmp", action="store_true")
    args = parser.parse_args()

    tmp_dir = args.data_dir / "tmp"
    meta_tgz = tmp_dir / "meta.tgz"
    cam_tgz = tmp_dir / "cam1.tgz"

    download_with_progress(META_URL, meta_tgz)
    download_with_progress(CAM_SHARD_URL, cam_tgz)

    print("Indexing camera files inside cam1.tgz...")
    available_cam_paths: set[str] = set()
    available_logs: set[str] = set()
    with tarfile.open(cam_tgz, "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".jpg"):
                # openscene-v1.1/sensor_blobs/mini/<log>/<CAM>/<file>.jpg
                parts = m.name.split("sensor_blobs/mini/")
                if len(parts) == 2:
                    rel = parts[1]
                    available_cam_paths.add(rel)
                    available_logs.add(rel.split("/", 1)[0])
    print(f"Found {len(available_logs)} real-world nuPlan logs ({len(available_cam_paths)} JPEGs) in shard 1")

    # Parse matching log pickles from meta.tgz
    logs_sorted = sorted(available_logs)
    rng = random.Random(args.seed)
    rng.shuffle(logs_sorted)
    n_test_logs = max(1, int(round(len(logs_sorted) * 0.25)))
    test_log_set = set(logs_sorted[:n_test_logs])
    train_log_set = set(logs_sorted[n_test_logs:])

    train_cands: list[dict[str, Any]] = []
    test_cands: list[dict[str, Any]] = []

    with tarfile.open(meta_tgz, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".pkl"):
                continue
            log_name = Path(m.name).stem
            if log_name not in available_logs:
                continue
            frames = pickle.load(tf.extractfile(m))
            if not frames or len(frames) < 5:
                continue

            # Precompute unwrapped yaws and timestamps for clean steering/accel estimates
            ts_s = np.array([f["timestamp"] * 1e-6 for f in frames], dtype=np.float64)
            yaws = np.unwrap(
                np.array([quat_to_yaw(f["ego2global_rotation"]) for f in frames], dtype=np.float64)
            )
            for i in range(1, len(frames) - 1):
                f = frames[i]
                cams = f.get("cams", {})
                if not all(c in cams and cams[c]["data_path"] in available_cam_paths for c in NUPLAN_CAMERAS):
                    continue

                dyn = f.get("ego_dynamic_state", [0.0, 0.0, 0.0, 0.0])
                vx = float(dyn[0])
                vy = float(dyn[1])
                ax = float(dyn[2])
                speed_mps = math.hypot(vx, vy)
                dt = max(ts_s[i + 1] - ts_s[i - 1], 1e-2)
                yaw_rate = (yaws[i + 1] - yaws[i - 1]) / dt

                if speed_mps < 0.8:
                    steer = 0.0
                else:
                    curvature = yaw_rate / speed_mps
                    wheel_angle = math.atan(WHEELBASE_M * curvature)
                    steer = float(np.clip(-wheel_angle / MAX_WHEEL_RAD, -1.0, 1.0))

                if speed_mps < 0.4 and ax <= 0.15:
                    brake, throttle = 0.6, 0.0
                elif ax <= -0.6:
                    brake, throttle = float(np.clip(-ax / 3.5, 0.12, 1.0)), 0.0
                elif ax >= 0.45:
                    throttle, brake = float(np.clip(ax / 2.5, 0.22, 1.0)), 0.0
                else:
                    throttle, brake = (0.1 if speed_mps > 2.0 else 0.0), 0.0

                item = {
                    "token": str(f["token"]),
                    "log_name": log_name,
                    "map_location": str(f.get("map_location", "")),
                    "timestamp": int(f["timestamp"]),
                    "cam_rel_paths": {c: cams[c]["data_path"] for c in NUPLAN_CAMERAS},
                    "speed_kmh": round(speed_mps * 3.6, 2),
                    "gt_steer": round(steer, 5),
                    "gt_throttle": round(throttle, 4),
                    "gt_brake": round(brake, 4),
                    "gt_steering": discretize_steering(steer),
                    "gt_pedal": discretize_pedal(throttle, brake),
                }
                if log_name in test_log_set:
                    test_cands.append(item)
                elif log_name in train_log_set:
                    train_cands.append(item)

    print(f"Matched 8-camera candidates -> train: {len(train_cands)}, test: {len(test_cands)}")
    train_sel = pick_balanced(train_cands, args.train_frames, seed=args.seed)
    test_sel = pick_balanced(test_cands, args.test_frames, seed=args.seed + 1)

    # Build lookup map: tar_rel_path -> list of dest Paths to write
    extract_map: dict[str, Path] = {}
    all_records: list[dict[str, Any]] = []
    for split_name, selected in (("train", train_sel), ("test", test_sel)):
        frames_root = args.data_dir / "frames" / split_name
        frames_root.mkdir(parents=True, exist_ok=True)
        for idx, item in enumerate(selected):
            fid = f"{split_name}_{idx:04d}_{item['token'][:10]}"
            cam_paths: dict[str, str] = {}
            for cam in NUPLAN_CAMERAS:
                rel = item["cam_rel_paths"][cam]
                dest = frames_root / f"{fid}_{cam}.jpg"
                cam_paths[cam] = dest.as_posix()
                extract_map[rel] = dest
            all_records.append(
                {
                    "id": fid,
                    "split": split_name,
                    "dataset": "openscene_nuplan",
                    "log_name": item["log_name"],
                    "map_location": item["map_location"],
                    "timestamp": item["timestamp"],
                    "cameras": cam_paths,
                    "speed_kmh": item["speed_kmh"],
                    "gt_steer": item["gt_steer"],
                    "gt_throttle": item["gt_throttle"],
                    "gt_brake": item["gt_brake"],
                    "gt_steering": item["gt_steering"],
                    "gt_pedal": item["gt_pedal"],
                }
            )

    print(f"Extracting and resizing {len(extract_map)} JPEGs from cam1.tgz...")
    extracted = 0
    with tarfile.open(cam_tgz, "r:gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".jpg"):
                continue
            parts = m.name.split("sensor_blobs/mini/")
            if len(parts) != 2:
                continue
            dest = extract_map.get(parts[1])
            if dest is None:
                continue
            raw = tf.extractfile(m).read()
            with Image.open(io.BytesIO(raw)) as img:
                img = img.convert("RGB").resize(
                    (args.width, args.height), Image.Resampling.BILINEAR
                )
                img.save(dest, format="JPEG", quality=86)
            extracted += 1
            if extracted >= len(extract_map):
                break

    manifest_path = args.data_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    if not args.keep_tmp:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"Cleaned temporary archives in {tmp_dir}")

    print(f"\nWrote {len(all_records)} synchronized 8-camera OpenScene/nuPlan frames -> {manifest_path}")
    for split_name in ("train", "test"):
        sub = [r for r in all_records if r["split"] == split_name]
        s_dist: dict[str, int] = {}
        p_dist: dict[str, int] = {}
        for r in sub:
            s_dist[r["gt_steering"]] = s_dist.get(r["gt_steering"], 0) + 1
            p_dist[r["gt_pedal"]] = p_dist.get(r["gt_pedal"], 0) + 1
        print(f"  {split_name:5s} ({len(sub):3d}): steering={s_dist} | pedal={p_dist}")


if __name__ == "__main__":
    main()
