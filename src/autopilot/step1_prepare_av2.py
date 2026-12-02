"""Download synchronized 9-camera real-world Argoverse 2 Sensor frames from public AWS S3.

No login, no AWS credentials, and no multi-GB tarballs required: fetches ego pose
(`city_SE3_egovehicle.feather`) to derive exact speed, steering angle, and accel/braking,
then downloads only the selected synchronized 9-camera JPEGs (7 surround ring + 2 front stereo).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow.feather as feather
from PIL import Image
from tqdm import tqdm

from autopilot.schema import discretize_pedal, discretize_steering

S3_BASE = "https://argoverse.s3.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

AV2_CAMERAS: list[str] = [
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
    "stereo_front_left",
    "stereo_front_right",
]

WHEELBASE_M = 2.85  # Tesla Model 3/Y / standard sedan wheelbase (m)
MAX_WHEEL_RAD = math.radians(32.0)  # Normalize road-wheel angle to [-1, +1]


def list_s3_prefixes(client: httpx.Client, prefix: str, max_keys: int = 100) -> list[str]:
    resp = client.get(
        f"{S3_BASE}/",
        params={"list-type": "2", "prefix": prefix, "delimiter": "/", "max-keys": str(max_keys)},
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    return [
        el.text.rstrip("/").split("/")[-1]
        for el in root.findall("s3:CommonPrefixes/s3:Prefix", S3_NS)
        if el.text
    ]


def list_camera_timestamps(
    client: httpx.Client, av2_split: str, log_id: str, cam: str
) -> list[int]:
    prefix = f"datasets/av2/sensor/{av2_split}/{log_id}/sensors/cameras/{cam}/"
    resp = client.get(
        f"{S3_BASE}/",
        params={"list-type": "2", "prefix": prefix, "max-keys": "1000"},
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    ts_list: list[int] = []
    for el in root.findall("s3:Contents/s3:Key", S3_NS):
        if el.text and el.text.endswith(".jpg"):
            stem = el.text.rsplit("/", 1)[-1][:-4]
            if stem.isdigit():
                ts_list.append(int(stem))
    ts_list.sort()
    return ts_list


def quat_to_yaw(qw: np.ndarray, qx: np.ndarray, qy: np.ndarray, qz: np.ndarray) -> np.ndarray:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return np.arctan2(siny_cosp, cosy_cosp)


def load_log_kinematics(
    client: httpx.Client, av2_split: str, log_id: str
) -> dict[str, np.ndarray]:
    url = f"{S3_BASE}/datasets/av2/sensor/{av2_split}/{log_id}/city_SE3_egovehicle.feather"
    resp = client.get(url)
    resp.raise_for_status()
    tbl = feather.read_table(io.BytesIO(resp.content))

    ts = tbl["timestamp_ns"].to_numpy().astype(np.int64)
    tx = tbl["tx_m"].to_numpy().astype(np.float64)
    ty = tbl["ty_m"].to_numpy().astype(np.float64)
    qw = tbl["qw"].to_numpy().astype(np.float64)
    qx = tbl["qx"].to_numpy().astype(np.float64)
    qy = tbl["qy"].to_numpy().astype(np.float64)
    qz = tbl["qz"].to_numpy().astype(np.float64)
    yaw = np.unwrap(quat_to_yaw(qw, qx, qy, qz))

    return {"ts": ts, "tx": tx, "ty": ty, "yaw": yaw}


def estimate_controls_at(kin: dict[str, np.ndarray], target_ts: int) -> dict[str, float]:
    """Compute smooth speed, steering [-1..1], throttle [0..1], and brake [0..1] from 6-DOF pose."""
    ts = kin["ts"]
    idx = int(np.searchsorted(ts, target_ts))
    idx = max(0, min(len(ts) - 1, idx))

    # Look ~0.35s backward and forward for smooth velocity, yaw-rate, and accel
    win_ns = 350_000_000
    i_prev = max(0, int(np.searchsorted(ts, target_ts - win_ns)))
    i_next = min(len(ts) - 1, int(np.searchsorted(ts, target_ts + win_ns)))
    dt = max((ts[i_next] - ts[i_prev]) * 1e-9, 1e-3)

    dx = kin["tx"][i_next] - kin["tx"][i_prev]
    dy = kin["ty"][i_next] - kin["ty"][i_prev]
    speed_mps = math.hypot(dx, dy) / dt

    # Compute acceleration from first half vs second half speed
    dt1 = max((ts[idx] - ts[i_prev]) * 1e-9, 1e-3)
    dt2 = max((ts[i_next] - ts[idx]) * 1e-9, 1e-3)
    v1 = math.hypot(kin["tx"][idx] - kin["tx"][i_prev], kin["ty"][idx] - kin["ty"][i_prev]) / dt1
    v2 = math.hypot(kin["tx"][i_next] - kin["tx"][idx], kin["ty"][i_next] - kin["ty"][idx]) / dt2
    accel_mps2 = (v2 - v1) / max(0.5 * (dt1 + dt2), 1e-3)

    # Yaw rate in ENU: CCW (+dyaw) is LEFT turn -> map LEFT to negative steer, RIGHT to positive
    dyaw = kin["yaw"][i_next] - kin["yaw"][i_prev]
    yaw_rate = dyaw / dt
    if speed_mps < 0.8:
        steer = 0.0
    else:
        curvature = yaw_rate / speed_mps  # rad / m
        wheel_angle = math.atan(WHEELBASE_M * curvature)
        steer = float(np.clip(-wheel_angle / MAX_WHEEL_RAD, -1.0, 1.0))

    # Map longitudinal acceleration to throttle/brake proxies (0..1)
    if speed_mps < 0.4 and accel_mps2 <= 0.15:
        brake = 0.6  # Stopped at light/intersection
        throttle = 0.0
    elif accel_mps2 <= -0.6:
        brake = float(np.clip(-accel_mps2 / 3.5, 0.12, 1.0))
        throttle = 0.0
    elif accel_mps2 >= 0.45:
        throttle = float(np.clip(accel_mps2 / 2.5, 0.22, 1.0))
        brake = 0.0
    else:
        throttle = 0.1 if speed_mps > 2.0 else 0.0
        brake = 0.0

    return {
        "speed_kmh": round(speed_mps * 3.6, 2),
        "accel_mps2": round(accel_mps2, 3),
        "yaw_rate_rad_s": round(yaw_rate, 4),
        "gt_steer": round(steer, 5),
        "gt_throttle": round(throttle, 4),
        "gt_brake": round(brake, 4),
    }


def download_jpeg(
    client: httpx.Client, url: str, dest: Path, width: int, height: int
) -> None:
    if dest.exists() and dest.stat().st_size > 1000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = client.get(url)
    resp.raise_for_status()
    with Image.open(io.BytesIO(resp.content)) as img:
        img = img.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        img.save(dest, format="JPEG", quality=86)


def scan_logs_for_candidates(
    client: httpx.Client, av2_split: str, log_ids: list[str], sample_every_n: int = 12
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for log_id in tqdm(log_ids, desc=f"Scan AV2 logs ({av2_split})"):
        try:
            kin = load_log_kinematics(client, av2_split, log_id)
            cam_ts: dict[str, np.ndarray] = {}
            missing = False
            for cam in AV2_CAMERAS:
                ts_list = list_camera_timestamps(client, av2_split, log_id, cam)
                if len(ts_list) < 10:
                    missing = True
                    break
                cam_ts[cam] = np.asarray(ts_list, dtype=np.int64)
            if missing:
                continue

            ref_ts = cam_ts["ring_front_center"]
            # Trim 0.5s from ends so kinematic window stays inside pose bounds
            start_i = min(10, len(ref_ts) // 4)
            end_i = max(start_i + 1, len(ref_ts) - 10)
            for idx in range(start_i, end_i, sample_every_n):
                t0 = int(ref_ts[idx])
                matched_ts: dict[str, int] = {}
                max_skew_ms = 0.0
                for cam in AV2_CAMERAS:
                    arr = cam_ts[cam]
                    pos = int(np.searchsorted(arr, t0))
                    cand_idxs = [p for p in (pos - 1, pos) if 0 <= p < len(arr)]
                    best_p = min(cand_idxs, key=lambda p: abs(int(arr[p]) - t0))
                    skew_ms = abs(int(arr[best_p]) - t0) / 1e6
                    max_skew_ms = max(max_skew_ms, skew_ms)
                    matched_ts[cam] = int(arr[best_p])
                if max_skew_ms > 60.0:
                    continue

                ctrl = estimate_controls_at(kin, t0)
                candidates.append(
                    {
                        "av2_split": av2_split,
                        "log_id": log_id,
                        "timestamp_ns": t0,
                        "cam_ts": matched_ts,
                        "max_cam_skew_ms": round(max_skew_ms, 1),
                        **ctrl,
                        "gt_steering": discretize_steering(ctrl["gt_steer"]),
                        "gt_pedal": discretize_pedal(ctrl["gt_throttle"], ctrl["gt_brake"]),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] skipped log {log_id}: {exc}")
    return candidates


def pick_balanced(candidates: list[dict[str, Any]], target: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_steer: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_steer[c["gt_steering"]].append(c)
    for bucket in by_steer.values():
        rng.shuffle(bucket)

    chosen: list[dict[str, Any]] = []
    used: set[tuple[str, int]] = set()
    per_bucket = max(1, target // 5)
    for cls in ("hard_left", "slight_left", "straight", "slight_right", "hard_right"):
        for item in by_steer[cls][:per_bucket]:
            k = (item["log_id"], item["timestamp_ns"])
            if k not in used:
                used.add(k)
                chosen.append(item)

    if len(chosen) < target:
        rest = [c for c in candidates if (c["log_id"], c["timestamp_ns"]) not in used]
        rng.shuffle(rest)
        rest.sort(key=lambda x: (0 if x["gt_steering"] != "straight" else 1))
        chosen.extend(rest[: target - len(chosen)])

    return chosen[:target]


def download_selected_frames(
    client: httpx.Client,
    selected: list[dict[str, Any]],
    split_name: str,
    out_dir: Path,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    frames_root = out_dir / "frames" / split_name
    jobs: list[tuple[str, Path]] = []
    records: list[dict[str, Any]] = []

    for i, item in enumerate(selected):
        short_log = item["log_id"][:8]
        fid = f"{split_name}_{i:04d}_{short_log}_{item['timestamp_ns']}"
        cam_paths: dict[str, str] = {}
        for cam in AV2_CAMERAS:
            ts = item["cam_ts"][cam]
            url = (
                f"{S3_BASE}/datasets/av2/sensor/{item['av2_split']}/{item['log_id']}"
                f"/sensors/cameras/{cam}/{ts}.jpg"
            )
            dest = frames_root / f"{fid}_{cam}.jpg"
            cam_paths[cam] = dest.as_posix()
            jobs.append((url, dest))

        records.append(
            {
                "id": fid,
                "split": split_name,
                "dataset": "argoverse2",
                "log_id": item["log_id"],
                "timestamp_ns": item["timestamp_ns"],
                "max_cam_skew_ms": item["max_cam_skew_ms"],
                "cameras": cam_paths,
                "speed_kmh": item["speed_kmh"],
                "accel_mps2": item["accel_mps2"],
                "yaw_rate_rad_s": item["yaw_rate_rad_s"],
                "gt_steer": item["gt_steer"],
                "gt_throttle": item["gt_throttle"],
                "gt_brake": item["gt_brake"],
                "gt_steering": item["gt_steering"],
                "gt_pedal": item["gt_pedal"],
            }
        )

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(
            tqdm(
                pool.map(
                    lambda job: download_jpeg(client, job[0], job[1], width, height),
                    jobs,
                ),
                total=len(jobs),
                desc=f"9-cam JPEGs ({split_name})",
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download synchronized 9-camera Argoverse 2 frames from public S3"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/argoverse2"))
    parser.add_argument("--train-logs", type=int, default=30)
    parser.add_argument("--val-logs", type=int, default=12)
    parser.add_argument("--train-frames", type=int, default=200)
    parser.add_argument("--test-frames", type=int, default=50)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        train_log_ids = list_s3_prefixes(
            client, "datasets/av2/sensor/train/", max_keys=args.train_logs
        )[: args.train_logs]
        val_log_ids = list_s3_prefixes(
            client, "datasets/av2/sensor/val/", max_keys=args.val_logs
        )[: args.val_logs]
        print(
            f"Discovered {len(train_log_ids)} train logs and {len(val_log_ids)} val logs on Argoverse 2 S3"
        )

        train_cands = scan_logs_for_candidates(client, "train", train_log_ids)
        val_cands = scan_logs_for_candidates(client, "val", val_log_ids)
        print(f"Candidate frames -> train: {len(train_cands)}, test: {len(val_cands)}")

        train_sel = pick_balanced(train_cands, args.train_frames, seed=args.seed)
        test_sel = pick_balanced(val_cands, args.test_frames, seed=args.seed + 1)

        train_recs = download_selected_frames(
            client, train_sel, "train", args.data_dir, args.width, args.height
        )
        test_recs = download_selected_frames(
            client, test_sel, "test", args.data_dir, args.width, args.height
        )

    all_recs = train_recs + test_recs
    manifest_path = args.data_dir / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r) + "\n")

    print(
        f"\nWrote {len(all_recs)} synchronized 9-camera frames ({len(all_recs)*9} JPEGs) -> {manifest_path}"
    )
    for split_name, subset in (("train", train_recs), ("test", test_recs)):
        s_dist: dict[str, int] = {}
        p_dist: dict[str, int] = {}
        for r in subset:
            s_dist[r["gt_steering"]] = s_dist.get(r["gt_steering"], 0) + 1
            p_dist[r["gt_pedal"]] = p_dist.get(r["gt_pedal"], 0) + 1
        print(f"  {split_name:5s} ({len(subset):3d}): steering={s_dist} | pedal={p_dist}")


if __name__ == "__main__":
    main()
