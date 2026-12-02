"""Step 1: Fast columnar Parquet range-read of 4-camera CARLA driving frames (skips LiDAR)."""

from __future__ import annotations

import argparse
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

from autopilot.schema import (
    CAMERA_NAMES,
    STEERING_CLASSES,
    discretize_pedal,
    discretize_steering,
)

DATASET_ID = "immanuelpeter/carla-autopilot-multimodal-dataset"
PARQUET_API = f"https://datasets-server.huggingface.co/parquet?dataset={DATASET_ID}"
META_COLS = [
    "run_id",
    "frame",
    "speed_kmh",
    "throttle",
    "steer",
    "brake",
    "nearby_vehicles_50m",
    "map_name",
    "weather_precipitation",
]
IMG_COLS = [f"image_{c}" for c in CAMERA_NAMES]


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable HTTP byte-range reader so PyArrow reads only needed Parquet columns."""

    def __init__(self, url: str, client: httpx.Client) -> None:
        self.url = url
        self.client = client
        head = client.head(url)
        head.raise_for_status()
        self.size = int(head.headers["content-length"])
        self.pos = 0
        self.bytes_read = 0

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
        self.bytes_read += len(data)
        return data


def save_resized_jpeg(img_cell: dict[str, Any], dest: Path, width: int, height: int) -> None:
    if dest.exists() and dest.stat().st_size > 1000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = img_cell["bytes"]
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = img.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        img.save(dest, format="JPEG", quality=88)


def scan_split_metadata(
    client: httpx.Client, shard_urls: list[str], split_name: str
) -> list[dict[str, Any]]:
    """Read ONLY scalar metadata columns across all shards (<1 MB total, ~5 seconds)."""
    catalog: list[dict[str, Any]] = []
    for shard_idx, url in enumerate(tqdm(shard_urls, desc=f"Scan meta ({split_name})")):
        rf = HttpRangeFile(url, client)
        pf = pq.ParquetFile(rf)
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=META_COLS)
            n = tbl.num_rows
            cols = {c: tbl[c].to_pylist() for c in META_COLS}
            for row_in_rg in range(n):
                steer = float(cols["steer"][row_in_rg])
                throttle = float(cols["throttle"][row_in_rg])
                brake = float(cols["brake"][row_in_rg])
                catalog.append(
                    {
                        "url": url,
                        "shard_idx": shard_idx,
                        "rg_idx": rg_idx,
                        "row_in_rg": row_in_rg,
                        "run_id": str(cols["run_id"][row_in_rg]),
                        "frame": int(cols["frame"][row_in_rg]),
                        "speed_kmh": round(float(cols["speed_kmh"][row_in_rg]), 2),
                        "gt_steer": round(steer, 5),
                        "gt_throttle": round(throttle, 4),
                        "gt_brake": round(brake, 4),
                        "gt_steering": discretize_steering(steer),
                        "gt_pedal": discretize_pedal(throttle, brake),
                        "nearby_vehicles_50m": int(cols["nearby_vehicles_50m"][row_in_rg]),
                        "map_name": str(cols["map_name"][row_in_rg]),
                        "weather_precipitation": round(
                            float(cols["weather_precipitation"][row_in_rg]), 2
                        ),
                    }
                )
    return catalog


def select_balanced_rows(
    catalog: list[dict[str, Any]], target_frames: int, seed: int
) -> list[dict[str, Any]]:
    """Prioritize turning/braking diversity while capping total downloaded row groups."""
    rng = random.Random(seed)
    by_steer: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in catalog:
        by_steer[item["gt_steering"]].append(item)
    for items in by_steer.values():
        rng.shuffle(items)

    chosen: list[dict[str, Any]] = []
    # Take up to target/5 from each steering bucket first so turns aren't drowned out by straight driving
    per_bucket = max(1, target_frames // len(STEERING_CLASSES))
    used_ids: set[tuple[int, int, int]] = set()

    for cls in STEERING_CLASSES:
        for item in by_steer[cls][:per_bucket]:
            key = (item["shard_idx"], item["rg_idx"], item["row_in_rg"])
            if key not in used_ids:
                used_ids.add(key)
                chosen.append(item)

    # Top up remaining quota prioritizing braking & turning examples, then remaining frames
    if len(chosen) < target_frames:
        leftovers = [
            item
            for item in catalog
            if (item["shard_idx"], item["rg_idx"], item["row_in_rg"]) not in used_ids
        ]
        rng.shuffle(leftovers)
        leftovers.sort(
            key=lambda x: (
                0 if x["gt_steering"] != "straight" else (1 if x["gt_pedal"] == "brake" else 2)
            )
        )
        chosen.extend(leftovers[: target_frames - len(chosen)])

    return chosen[:target_frames]


def materialize_4cam_frames(
    client: httpx.Client,
    selected: list[dict[str, Any]],
    split_name: str,
    out_dir: Path,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Fetch ONLY the 4 RGB image columns for selected row groups (skips LiDAR & seg)."""
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for item in selected:
        grouped[(item["url"], item["rg_idx"])].append(item)

    frames_root = out_dir / "frames" / split_name
    records: list[dict[str, Any]] = []
    total_mb = 0.0

    for (url, rg_idx), items in tqdm(
        grouped.items(), desc=f"Fetch 4-cam RGB ({split_name})"
    ):
        # Skip network fetch if all JPEGs for this row group already exist
        all_cached = True
        for item in items:
            fid = f"{split_name}_s{item['shard_idx']}_rg{rg_idx}_r{item['row_in_rg']}_{item['run_id']}_f{item['frame']}"
            if any(
                not (frames_root / f"{fid}_{cam}.jpg").exists() for cam in CAMERA_NAMES
            ):
                all_cached = False
                break

        tbl = None
        if not all_cached:
            rf = HttpRangeFile(url, client)
            pf = pq.ParquetFile(rf)
            tbl = pf.read_row_group(rg_idx, columns=IMG_COLS)
            total_mb += rf.bytes_read / 1e6

        for item in items:
            fid = f"{split_name}_s{item['shard_idx']}_rg{rg_idx}_r{item['row_in_rg']}_{item['run_id']}_f{item['frame']}"
            cam_paths: dict[str, str] = {}
            for cam in CAMERA_NAMES:
                dest = frames_root / f"{fid}_{cam}.jpg"
                if tbl is not None:
                    cell = tbl[f"image_{cam}"][item["row_in_rg"]].as_py()
                    save_resized_jpeg(cell, dest, width, height)
                cam_paths[cam] = dest.as_posix()

            rec = {
                "id": fid,
                "split": split_name,
                "run_id": item["run_id"],
                "frame": item["frame"],
                "cameras": cam_paths,
                "speed_kmh": item["speed_kmh"],
                "gt_steer": item["gt_steer"],
                "gt_throttle": item["gt_throttle"],
                "gt_brake": item["gt_brake"],
                "gt_steering": item["gt_steering"],
                "gt_pedal": item["gt_pedal"],
                "nearby_vehicles_50m": item["nearby_vehicles_50m"],
                "map_name": item["map_name"],
                "weather_precipitation": item["weather_precipitation"],
            }
            records.append(rec)

    print(f"  [{split_name}] Downloaded {total_mb:.1f} MB RGB columns (skipped LiDAR/seg)")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch balanced 4-camera CARLA frames via columnar Parquet range-reads"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/autopilot"))
    parser.add_argument("--train-frames", type=int, default=200)
    parser.add_argument("--test-frames", type=int, default=50)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        pq_info = client.get(PARQUET_API).json()
        train_urls = [
            f["url"] for f in pq_info["parquet_files"] if f["split"] == "train"
        ]
        test_urls = [
            f["url"] for f in pq_info["parquet_files"] if f["split"] == "test"
        ]

        train_meta = scan_split_metadata(client, train_urls, "train")
        test_meta = scan_split_metadata(client, test_urls, "test")

        train_sel = select_balanced_rows(train_meta, args.train_frames, seed=args.seed)
        test_sel = select_balanced_rows(test_meta, args.test_frames, seed=args.seed + 1)

        train_recs = materialize_4cam_frames(
            client, train_sel, "train", args.data_dir, args.width, args.height
        )
        test_recs = materialize_4cam_frames(
            client, test_sel, "test", args.data_dir, args.width, args.height
        )

    all_recs = train_recs + test_recs
    manifest_path = args.data_dir / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r) + "\n")

    print(f"\nWrote {len(all_recs)} 4-camera frames ({len(all_recs)*4} JPEGs) -> {manifest_path}")
    for split_name, subset in (("train", train_recs), ("test", test_recs)):
        s_dist: dict[str, int] = {}
        p_dist: dict[str, int] = {}
        for r in subset:
            s_dist[r["gt_steering"]] = s_dist.get(r["gt_steering"], 0) + 1
            p_dist[r["gt_pedal"]] = p_dist.get(r["gt_pedal"], 0) + 1
        print(f"  {split_name:5s} ({len(subset):3d}): steering={s_dist} | pedal={p_dist}")


if __name__ == "__main__":
    main()
