"""Step 2 (8-Camera): Label unified 1,000-frame 8-cam dataset via OpenRouter (with Ollama fallback)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from tqdm import tqdm

from autopilot.schema import build_driving_questions
from autopilot.step1_unify_datasets import TESLA_8_CAMERAS
from autopilot.step2_teacher_label import parse_decision_answers


def make_surround_mosaic_jpeg_b64(cam_paths: dict[str, str], tile_w: int = 240, tile_h: int = 160) -> str:
    """Compose a compact labeled 2x4 surround contact sheet of all 8 Tesla cameras."""
    grid_order = [
        ("FRONT-LEFT", "front_left"),
        ("FRONT-CENTER", "front_center"),
        ("FRONT-RIGHT", "front_right"),
        ("REAR-CENTER", "rear_center"),
        ("SIDE-LEFT", "side_left"),
        ("REAR-LEFT", "rear_left"),
        ("REAR-RIGHT", "rear_right"),
        ("SIDE-RIGHT", "side_right"),
    ]
    canvas = Image.new("RGB", (tile_w * 4, tile_h * 2), color=(15, 18, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, cam_key) in enumerate(grid_order):
        r, c = divmod(idx, 4)
        with Image.open(cam_paths[cam_key]) as img:
            tile = img.convert("RGB").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        x0, y0 = c * tile_w, r * tile_h
        canvas.paste(tile, (x0, y0))
        draw.rectangle([x0, y0, x0 + 110, y0 + 18], fill=(0, 0, 0))
        draw.text((x0 + 4, y0 + 3), label, fill=(255, 255, 255))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=84)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_front_b64(front_path: str) -> str:
    with Image.open(front_path) as img:
        img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def query_openrouter_8cam(
    client: httpx.Client,
    url: str,
    model: str,
    row: dict[str, Any],
    questions: dict[str, Any],
    max_retries: int = 4,
) -> tuple[dict[str, Any], float]:
    front_b64 = encode_front_b64(row["cameras"]["front_center"])
    mosaic_b64 = make_surround_mosaic_jpeg_b64(row["cameras"])

    payload = {
        "model": model,
        "state": [
            {
                "type": "text",
                "text": (
                    f"Real-time 8-camera Tesla-style surround snapshot (source: {row['dataset']}). "
                    f"Current vehicle speed: {row['speed_kmh']:.1f} km/h. "
                    "Image 1 is the main forward camera. Image 2 is a labeled 2x4 surround-view grid "
                    "showing all 8 exterior cameras (front-left/center/right, side-left/right, rear-left/right/center)."
                ),
            },
            {"type": "text", "text": "Image 1 — Main Front Camera:"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{front_b64}"}},
            {"type": "text", "text": "Image 2 — Full 8-Camera Surround Grid:"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{mosaic_b64}"}},
        ],
        "questions": questions,
    }
    backoff = 2.0
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        resp = client.post(url, json=payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code in (429, 502, 503, 504):
            if attempt == max_retries:
                raise RuntimeError(f"RATE_LIMITED:{resp.status_code}:{resp.text[:250]}")
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else backoff
            time.sleep(min(wait_s, 12.0))
            backoff = min(backoff * 2.0, 12.0)
            continue
        if resp.status_code == 401:
            raise SystemExit("OpenRouter 401 Unauthorized: check OPENROUTER_API_KEY in .env")
        if resp.status_code >= 400:
            raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json(), latency_ms
    raise RuntimeError("RATE_LIMITED:exhausted")


def query_ollama_8cam(
    client: httpx.Client,
    host: str,
    model: str,
    row: dict[str, Any],
    questions: dict[str, Any],
) -> tuple[dict[str, Any], float]:
    front_b64 = encode_front_b64(row["cameras"]["front_center"])
    mosaic_b64 = make_surround_mosaic_jpeg_b64(row["cameras"])
    payload = {
        "model": model,
        "state": (
            f"8-camera surround driving view ({row['dataset']}). Speed: {row['speed_kmh']:.1f} km/h. "
            "Image 1 is main front camera; Image 2 is 2x4 surround mosaic of all 8 cameras."
        ),
        "images": [front_b64, mosaic_b64],
        "questions": questions,
        "keep_alive": "15m",
    }
    t0 = time.perf_counter()
    resp = client.post(f"{host.rstrip('/')}/v1/systemone", json=payload)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    return resp.json(), latency_ms


def seed_cached_carla_labels(
    rows: list[dict[str, Any]],
    carla_labels_path: Path,
    existing: dict[str, dict[str, Any]],
    out_path: Path,
) -> int:
    """Reuse previously labeled CARLA OpenRouter labels so we don't re-query 250 frames."""
    if not carla_labels_path.exists():
        return 0
    carla_by_id: dict[str, dict[str, Any]] = {}
    for line in carla_labels_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            carla_by_id[f"carla__{rec['id']}"] = rec

    added = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as out_f:
        for row in rows:
            if row["id"] in existing:
                continue
            cached = carla_by_id.get(row["id"])
            if cached is None:
                continue
            merged = {
                **row,
                "teacher_model": cached.get("teacher_model", "perplexity/pplx-decider-v1.3:free"),
                "teacher_latency_ms": cached.get("teacher_latency_ms", 330.0),
                "teacher_steering_choice": cached["teacher_steering_choice"],
                "teacher_steering_probs": cached["teacher_steering_probs"],
                "teacher_pedal_choice": cached["teacher_pedal_choice"],
                "teacher_pedal_probs": cached["teacher_pedal_probs"],
                "teacher_hazard_prob": cached["teacher_hazard_prob"],
                "teacher_risk_score": cached["teacher_risk_score"],
                "teacher_risk_probs": cached["teacher_risk_probs"],
            }
            out_f.write(json.dumps(merged) + "\n")
            existing[row["id"]] = merged
            added += 1
    return added


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Label 1,000 unified 8-cam frames")
    parser.add_argument("--manifest", type=Path, default=Path("data/unified_8cam/manifest.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/unified_8cam/teacher_labels.jsonl"))
    parser.add_argument("--carla-cache", type=Path, default=Path("data/autopilot/teacher_labels.jsonl"))
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("OPENROUTER_MODEL", "perplexity/pplx-decider-v1.3:free"),
    )
    parser.add_argument(
        "--url",
        type=str,
        default=os.getenv("OPENROUTER_DECISIONS_URL", "https://openrouter.ai/api/alpha/decisions"),
    )
    parser.add_argument("--delay-sec", type=float, default=0.15)
    parser.add_argument("--ollama-fallback", action="store_true", default=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        rows = rows[: args.limit]

    existing: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["id"]] = rec
        print(f"Resuming: {len(existing)} already labeled in {args.output}")

    seeded = seed_cached_carla_labels(rows, args.carla_cache, existing, args.output)
    if seeded:
        print(f"Reused {seeded} cached CARLA OpenRouter labels (saved {seeded} API calls!)")

    todo = [r for r in rows if r["id"] not in existing]
    print(f"Remaining frames to label: {len(todo)} (total={len(rows)})")

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "d1-omni:600m")
    questions = build_driving_questions()

    or_headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/pri-te-sh/DecisionVisionLLM",
        "X-Title": "DecisionVisionLLM Tesla8 Distillation",
    }

    use_ollama_fallback = not bool(api_key)
    consecutive_rate_limits = 0

    with (
        httpx.Client(headers=or_headers, timeout=90.0) as or_client,
        httpx.Client(headers={"Content-Type": "application/json"}, timeout=90.0) as ol_client,
        args.output.open("a", encoding="utf-8") as out_f,
    ):
        for row in tqdm(todo, desc="8-cam teacher"):
            teacher_used = args.model
            if not use_ollama_fallback:
                try:
                    raw, latency_ms = query_openrouter_8cam(
                        or_client, args.url, args.model, row, questions
                    )
                    consecutive_rate_limits = 0
                    if args.delay_sec > 0:
                        time.sleep(args.delay_sec)
                except RuntimeError as exc:
                    if "RATE_LIMITED" in str(exc) and args.ollama_fallback:
                        consecutive_rate_limits += 1
                        print(f"\n[fallback] OpenRouter rate-limited ({exc}); falling back to local Ollama {ollama_model}")
                        if consecutive_rate_limits >= 2:
                            use_ollama_fallback = True
                        raw, latency_ms = query_ollama_8cam(
                            ol_client, ollama_host, ollama_model, row, questions
                        )
                        teacher_used = ollama_model
                    else:
                        raise
            else:
                raw, latency_ms = query_ollama_8cam(
                    ol_client, ollama_host, ollama_model, row, questions
                )
                teacher_used = ollama_model

            parsed = parse_decision_answers(raw)
            rec = {
                **row,
                "teacher_model": teacher_used,
                "teacher_latency_ms": round(latency_ms, 2),
                **parsed,
            }
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            existing[row["id"]] = rec

    all_recs = [existing[r["id"]] for r in rows if r["id"] in existing]
    test_recs = [r for r in all_recs if r["split"] == "test"]
    by_teacher = Counter(r["teacher_model"] for r in all_recs)
    lats = [r["teacher_latency_ms"] for r in all_recs if r.get("teacher_latency_ms")]
    summary = {
        "total_labeled": len(all_recs),
        "test_count": len(test_recs),
        "teacher_counts": dict(by_teacher),
        "teacher_test_steering_acc": round(
            sum(1 for r in test_recs if r["teacher_steering_choice"] == r["gt_steering"])
            / max(1, len(test_recs)),
            4,
        ),
        "teacher_test_pedal_acc": round(
            sum(1 for r in test_recs if r["teacher_pedal_choice"] == r["gt_pedal"])
            / max(1, len(test_recs)),
            4,
        ),
        "teacher_latency_median_ms": round(statistics.median(lats), 1) if lats else None,
    }
    summary_path = args.output.with_name("teacher_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n8-Cam Teacher Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
