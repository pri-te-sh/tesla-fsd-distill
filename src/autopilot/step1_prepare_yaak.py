"""Download balanced 6-camera real-world Yaak L2D EV frames via Parquet + ffmpeg HTTP seeking.

Zero multi-GB MP4 downloads: reads episode video offsets + CAN telemetry via Parquet HTTP
range-reads, selects balanced turning/braking/accelerating frames across disjoint train/test
episodes, and extracts synchronized 6-camera JPEGs directly from Hugging Face MP4s via ffmpeg.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

from autopilot.schema import STEERING_CLASSES, discretize_pedal, discretize_steering

HF_BASE = "https://huggingface.co/datasets/yaak-ai/L2D/resolve/main"
YAAK_CAMERAS: list[str] = [
    "front_left",
    "left_forward",
    "right_forward",
    "left_backward",
    "right_backward",
    "rear",
]


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str, client: httpx.Client) -> None:
        self.url = url
        self.client = client
        head = client.head(url)
        head.raise_for_status()
        self.size = int(head.headers["content-length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.pos
        if size <= 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + size - 1, self.size - 1)
        resp = self.client.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        resp.raise_for_status()
        data = resp.content
        self.pos += len(data)
        return data


def extract_frame_ffmpeg(
    mp4_url: str, timestamp_sec: float, dest: Path, width: int, height: int
) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{timestamp_sec:.3f}",
        "-i",
        mp4_url,
        "-frames:v",
        "1",
        "-vf",
        f"scale={width}:{height}",
        "-q:v",
        "3",
        "-y",
        str(dest),
    ]
    res = subprocess.run(cmd, check=False, capture_output=True)
    return res.returncode == 0 and dest.exists() and dest.stat().st_size > 1000


def load_episode_video_index(client: httpx.Client) -> dict[int, dict[str, tuple[int, int, float]]]:
    """Read episode -> {cam: (chunk_idx, file_idx, from_ts)} from meta/episodes."""
    ep_url = f"{HF_BASE}/meta/episodes/chunk-000/file-000.parquet"
    pf = pq.ParquetFile(HttpRangeFile(ep_url, client))
    cols = ["episode_index"]
    for cam in YAAK_CAMERAS:
        key = f"videos/observation.images.{cam}"
        cols.extend([f"{key}/chunk_index", f"{key}/file_index", f"{key}/from_timestamp"])

    mapping: dict[int, dict[str, tuple[int, int, float]]] = {}
    for rg in range(min(2, pf.num_row_groups)):
        tbl = pf.read_row_group(rg, columns=cols)
        eps = tbl["episode_index"].to_pylist()
        cam_data = {
            cam: (
                tbl[f"videos/observation.images.{cam}/chunk_index"].to_pylist(),
                tbl[f"videos/observation.images.{cam}/file_index"].to_pylist(),
                tbl[f"videos/observation.images.{cam}/from_timestamp"].to_pylist(),
            )
            for cam in YAAK_CAMERAS
        }
        for i, ep_id in enumerate(eps):
            mapping[int(ep_id)] = {
                cam: (int(cam_data[cam][0][i]), int(cam_data[cam][1][i]), float(cam_data[cam][2][i]))
                for cam in YAAK_CAMERAS
            }
    return mapping


def pick_balanced_frames(
    candidates: list[dict[str, Any]], target: int, seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_steer: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_steer[c["gt_steering"]].append(c)
    for bucket in by_steer.values():
        rng.shuffle(bucket)

    chosen: list[dict[str, Any]] = []
    used: set[tuple[int, int]] = set()
    per_bucket = max(1, target // len(STEERING_CLASSES))
    for cls in STEERING_CLASSES:
        for item in by_steer[cls][:per_bucket]:
            k = (item["episode_index"], item["frame_index"])
            if k not in used:
                used.add(k)
                chosen.append(item)

    if len(chosen) < target:
        rest = [c for c in candidates if (c["episode_index"], c["frame_index"]) not in used]
        rng.shuffle(rest)
        rest.sort(key=lambda x: (0 if x["gt_pedal"] == "brake" else 1))
        chosen.extend(rest[: target - len(chosen)])

    return chosen[:target]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download balanced 6-camera Yaak L2D real-world EV frames"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/yaak_l2d"))
    parser.add_argument("--train-frames", type=int, default=200)
    parser.add_argument("--test-frames", type=int, default=50)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        print("Reading Yaak L2D episode video index...")
        ep_video_map = load_episode_video_index(client)

        print("Reading Yaak L2D CAN telemetry (data/chunk-000/file-000.parquet)...")
        data_url = f"{HF_BASE}/data/chunk-000/file-000.parquet"
        pf = pq.ParquetFile(HttpRangeFile(data_url, client))
        tbl = pf.read_row_group(
            0,
            columns=[
                "episode_index",
                "frame_index",
                "timestamp",
                "action.continuous",
                "observation.state.vehicle",
                "observation.state.lighting",
                "observation.state.road",
                "observation.state.precipitation",
            ],
        )

    eps = tbl["episode_index"].to_pylist()
    fidxs = tbl["frame_index"].to_pylist()
    tss = tbl["timestamp"].to_pylist()
    acts = np.asarray(tbl["action.continuous"].to_pylist(), dtype=np.float32)
    veh = np.asarray(tbl["observation.state.vehicle"].to_pylist(), dtype=np.float32)
    lights = tbl["observation.state.lighting"].to_pylist()
    roads = tbl["observation.state.road"].to_pylist()
    precips = tbl["observation.state.precipitation"].to_pylist()

    # Keep episodes present in video index and split disjointly into train/test episodes
    valid_eps = sorted({int(e) for e in eps if int(e) in ep_video_map})
    rng = random.Random(args.seed)
    rng.shuffle(valid_eps)
    n_test_eps = max(10, int(round(len(valid_eps) * 0.2)))
    test_ep_set = set(valid_eps[:n_test_eps])
    train_ep_set = set(valid_eps[n_test_eps:])

    # Subsample every 15th frame (1.5s apart) for diversity across 480 episodes
    train_cands: list[dict[str, Any]] = []
    test_cands: list[dict[str, Any]] = []
    for i in range(0, len(eps), 15):
        ep_id = int(eps[i])
        if ep_id not in ep_video_map:
            continue
        gas = float(np.clip(acts[i, 0], 0.0, 1.0))
        brake = float(np.clip(acts[i, 1], 0.0, 1.0))
        steer = float(np.clip(acts[i, 2], -1.0, 1.0))
        speed_kmh = float(veh[i, 0])
        item = {
            "episode_index": ep_id,
            "frame_index": int(fidxs[i]),
            "rel_ts": float(tss[i]),
            "speed_kmh": round(speed_kmh, 2),
            "gt_steer": round(steer, 5),
            "gt_throttle": round(gas, 4),
            "gt_brake": round(brake, 4),
            "gt_steering": discretize_steering(steer),
            "gt_pedal": discretize_pedal(gas, brake),
            "lighting": str(lights[i]),
            "road": str(roads[i]),
            "precipitation": str(precips[i]),
        }
        if ep_id in test_ep_set:
            test_cands.append(item)
        elif ep_id in train_ep_set:
            train_cands.append(item)

    train_sel = pick_balanced_frames(train_cands, args.train_frames, seed=args.seed)
    test_sel = pick_balanced_frames(test_cands, args.test_frames, seed=args.seed + 1)

    all_records: list[dict[str, Any]] = []
    for split_name, selected in (("train", train_sel), ("test", test_sel)):
        frames_root = args.data_dir / "frames" / split_name
        jobs: list[tuple[str, float, Path]] = []
        pending_recs: list[dict[str, Any]] = []

        for idx, item in enumerate(selected):
            ep_id = item["episode_index"]
            fid = f"{split_name}_{idx:04d}_ep{ep_id}_f{item['frame_index']}"
            cam_paths: dict[str, str] = {}
            for cam in YAAK_CAMERAS:
                c_idx, f_idx, from_ts = ep_video_map[ep_id][cam]
                mp4_url = (
                    f"{HF_BASE}/videos/observation.images.{cam}"
                    f"/chunk-{c_idx:03d}/file-{f_idx:03d}.mp4"
                )
                abs_ts = from_ts + item["rel_ts"]
                dest = frames_root / f"{fid}_{cam}.jpg"
                cam_paths[cam] = dest.as_posix()
                jobs.append((mp4_url, abs_ts, dest))

            pending_recs.append(
                {
                    "id": fid,
                    "split": split_name,
                    "dataset": "yaak_l2d",
                    "episode_index": ep_id,
                    "frame_index": item["frame_index"],
                    "cameras": cam_paths,
                    "speed_kmh": item["speed_kmh"],
                    "gt_steer": item["gt_steer"],
                    "gt_throttle": item["gt_throttle"],
                    "gt_brake": item["gt_brake"],
                    "gt_steering": item["gt_steering"],
                    "gt_pedal": item["gt_pedal"],
                    "lighting": item["lighting"],
                    "road": item["road"],
                    "precipitation": item["precipitation"],
                }
            )

        with ThreadPoolExecutor(max_workers=10) as pool:
            results = list(
                tqdm(
                    pool.map(
                        lambda job: extract_frame_ffmpeg(
                            job[0], job[1], job[2], args.width, args.height
                        ),
                        jobs,
                    ),
                    total=len(jobs),
                    desc=f"Yaak 6-cam JPEGs ({split_name})",
                )
            )

        # Keep only frames where all 6 cameras extracted cleanly
        for r in pending_recs:
            if all(Path(p).exists() and Path(p).stat().st_size > 1000 for p in r["cameras"].values()):
                all_records.append(r)

    manifest_path = args.data_dir / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    print(f"\nWrote {len(all_records)} synchronized 6-camera Yaak L2D frames -> {manifest_path}")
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
