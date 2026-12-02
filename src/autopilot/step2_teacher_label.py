"""Step 2: Label 4-camera driving frames using OpenRouter Decisions API (pplx-decider-v1.3:free)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from tqdm import tqdm

from autopilot.schema import (
    CAMERA_NAMES,
    PEDAL_CLASSES,
    RISK_LEVELS,
    STEERING_CLASSES,
    build_driving_questions,
)

CAMERA_LABELS = {
    "front": "Front road-facing camera",
    "front_left": "Front-left pillar / fender camera",
    "front_right": "Front-right pillar / fender camera",
    "rear": "Rear backup camera",
}


def image_to_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_openrouter_state(row: dict[str, Any]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Synchronized 4-camera vehicle snapshot. Current speed: {row['speed_kmh']:.1f} km/h. "
                "The four images below are ordered: Front, Front-Left, Front-Right, and Rear."
            ),
        }
    ]
    for cam in CAMERA_NAMES:
        blocks.append({"type": "text", "text": f"{CAMERA_LABELS[cam]}:"})
        blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(Path(row["cameras"][cam]))},
            }
        )
    return blocks


def parse_decision_answers(resp_json: dict[str, Any]) -> dict[str, Any]:
    """Normalize answers from OpenRouter Decisions API (or Ollama /v1/systemone)."""
    answers = resp_json.get("answers") or resp_json.get("decisions") or resp_json.get("results")
    if not isinstance(answers, dict):
        raise ValueError(f"Unexpected Decisions API response shape: {json.dumps(resp_json)[:500]}")

    steer_ans = answers["steering"]
    pedal_ans = answers["pedal"]
    hazard_ans = answers["hazard"]
    risk_ans = answers["risk"]

    steer_probs = [float(steer_ans["probabilities"][c]) for c in STEERING_CLASSES]
    pedal_probs = [float(pedal_ans["probabilities"][c]) for c in PEDAL_CLASSES]

    # Handle noul scalar under "noul" or "probability" or {"true": p}
    if "noul" in hazard_ans:
        hazard_prob = float(hazard_ans["noul"])
    elif "probability" in hazard_ans:
        hazard_prob = float(hazard_ans["probability"])
    elif "probabilities" in hazard_ans:
        hazard_prob = float(hazard_ans["probabilities"].get("true", 0.5))
    else:
        raise ValueError(f"Cannot parse hazard answer: {hazard_ans}")

    risk_probs_map = risk_ans["probabilities"]
    risk_probs = [float(risk_probs_map[str(i)]) for i in range(len(RISK_LEVELS))]
    risk_score = float(
        risk_ans.get(
            "score", sum(i * p for i, p in enumerate(risk_probs))
        )
    )

    return {
        "teacher_steering_choice": steer_ans["choice"],
        "teacher_steering_probs": steer_probs,
        "teacher_pedal_choice": pedal_ans["choice"],
        "teacher_pedal_probs": pedal_probs,
        "teacher_hazard_prob": hazard_prob,
        "teacher_risk_score": risk_score,
        "teacher_risk_probs": risk_probs,
    }


def query_openrouter(
    client: httpx.Client,
    url: str,
    model: str,
    row: dict[str, Any],
    questions: dict[str, Any],
    max_retries: int = 6,
) -> tuple[dict[str, Any], float]:
    payload = {
        "model": model,
        "state": build_openrouter_state(row),
        "questions": questions,
    }
    backoff = 2.0
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        resp = client.post(url, json=payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code in (429, 502, 503, 504):
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else backoff
            if attempt == max_retries:
                resp.raise_for_status()
            time.sleep(min(wait_s, 30.0))
            backoff = min(backoff * 2.0, 30.0)
            continue
        if resp.status_code == 401:
            raise SystemExit(
                "OpenRouter returned 401 Unauthorized. Check OPENROUTER_API_KEY in your .env file."
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:500]}")
        return resp.json(), latency_ms
    raise RuntimeError("Exceeded max retries calling OpenRouter Decisions API")


def query_ollama_fallback(
    client: httpx.Client,
    host: str,
    model: str,
    row: dict[str, Any],
    questions: dict[str, Any],
) -> tuple[dict[str, Any], float]:
    images_b64 = [
        base64.b64encode(Path(row["cameras"][cam]).read_bytes()).decode("ascii")
        for cam in CAMERA_NAMES
    ]
    payload = {
        "model": model,
        "state": (
            f"Four vehicle cameras ordered Front, Front-Left, Front-Right, Rear. "
            f"Current speed: {row['speed_kmh']:.1f} km/h."
        ),
        "images": images_b64,
        "questions": questions,
        "keep_alive": "15m",
    }
    t0 = time.perf_counter()
    resp = client.post(f"{host.rstrip('/')}/v1/systemone", json=payload)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    return resp.json(), latency_ms


def summarize_teacher(records: list[dict[str, Any]]) -> dict[str, Any]:
    test_recs = [r for r in records if r["split"] == "test"]
    latencies = [r["teacher_latency_ms"] for r in records if r.get("teacher_latency_ms")]
    warm = latencies[1:] if len(latencies) > 1 else latencies

    steer_ok = sum(1 for r in test_recs if r["teacher_steering_choice"] == r["gt_steering"])
    pedal_ok = sum(1 for r in test_recs if r["teacher_pedal_choice"] == r["gt_pedal"])
    return {
        "total_labeled": len(records),
        "test_count": len(test_recs),
        "teacher_test_steering_acc": round(steer_ok / max(1, len(test_recs)), 4),
        "teacher_test_pedal_acc": round(pedal_ok / max(1, len(test_recs)), 4),
        "teacher_latency_median_ms": round(statistics.median(warm), 1) if warm else None,
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Label 4-camera CARLA frames via OpenRouter Decisions API"
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/autopilot/manifest.jsonl")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/autopilot/teacher_labels.jsonl")
    )
    parser.add_argument(
        "--backend", choices=["openrouter", "ollama"], default="openrouter"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("OPENROUTER_MODEL", "perplexity/pplx-decider-v1.3:free"),
    )
    parser.add_argument(
        "--url",
        type=str,
        default=os.getenv(
            "OPENROUTER_DECISIONS_URL", "https://openrouter.ai/api/alpha/decisions"
        ),
    )
    parser.add_argument(
        "--delay-sec",
        type=float,
        default=0.25,
        help="Polite delay between free-tier OpenRouter requests",
    )
    parser.add_argument("--limit", type=int, default=0, help="0 = label all rows")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        rows = rows[: args.limit]

    existing: dict[str, dict] = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["id"]] = rec
        print(f"Resuming: {len(existing)} already labeled in {args.output}")

    questions = build_driving_questions()
    todo = [r for r in rows if r["id"] not in existing]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.backend == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise SystemExit(
                "OPENROUTER_API_KEY is not set. Add OPENROUTER_API_KEY=... to your local .env file and re-run."
            )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/pri-te-sh/DecisionVisionLLM",
            "X-Title": "DecisionVisionLLM Autopilot Distillation",
        }
        print(f"Querying OpenRouter {args.model} ({args.url}) for {len(todo)} frames...")
    else:
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        ollama_model = (
            args.model
            if ":" in args.model and "perplexity/" not in args.model
            else os.getenv("OLLAMA_MODEL", "d1-omni:600m")
        )
        headers = {"Content-Type": "application/json"}
        print(f"Querying local Ollama {ollama_model} @ {ollama_host} for {len(todo)} frames...")

    with httpx.Client(headers=headers, timeout=120.0) as client:
        with args.output.open("a", encoding="utf-8") as out_f:
            for row in tqdm(todo, desc="Autopilot teacher"):
                if args.backend == "openrouter":
                    raw_resp, latency_ms = query_openrouter(
                        client, args.url, args.model, row, questions
                    )
                    teacher_name = args.model
                    if args.delay_sec > 0:
                        time.sleep(args.delay_sec)
                else:
                    raw_resp, latency_ms = query_ollama_fallback(
                        client, ollama_host, ollama_model, row, questions
                    )
                    teacher_name = ollama_model

                parsed = parse_decision_answers(raw_resp)
                rec = {
                    **row,
                    "teacher_model": teacher_name,
                    "teacher_latency_ms": round(latency_ms, 2),
                    **parsed,
                }
                out_f.write(json.dumps(rec) + "\n")
                out_f.flush()
                existing[rec["id"]] = rec

    all_records = [existing[r["id"]] for r in rows if r["id"] in existing]
    summary = summarize_teacher(all_records)
    summary_path = args.output.with_name("teacher_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nAutopilot teacher summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
