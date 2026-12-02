"""Live HTTP bridge connecting the Godot 4.7 NYC Tesla Model Y simulator to DecisionVisionLLM.

Local Dual-Model AI NPC Architecture (Ollama @ http://localhost:11434, no API key needed locally):
  - System 1 (Fast Reflexes):   d1-omni:600m via POST /v1/systemone (~50-120 ms)
      Scores live NYC cab aggression, pedestrian crossing/jaywalking mode,
      traffic flow density, and sudden street hazards (double-parked cab, jaywalker, animal dart).
  - System 2 (City Director):   gemma4:e2b via POST /api/chat with strict JSON Schema
      Runs asynchronously in a background thread to plan creative, context-aware
      NYC Manhattan traffic scenarios & NPC behavioral directives without blocking Godot.

Endpoints:
  - GET  /health       -> Bridge status + active Autopilot, d1-omni, and gemma4 models
  - POST /decide       -> 9-camera (+ 4-cam alias) + 6-DOF IMU Autopilot decision
  - POST /npc_director -> Fused local d1-omni:600m + gemma4:e2b NYC NPC behavior directive
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import onnxruntime as ort
from dotenv import load_dotenv
from PIL import Image

from autopilot.fsd_v2_model import (
    FSD_8_CAMERAS,
    FSD_IMG_H,
    FSD_IMG_W,
    FSD_V2_CAMERAS,
    GRU_HIDDEN_DIM,
    encode_ego_state,
)
from autopilot.model import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from autopilot.schema import (
    CAMERA_NAMES,
    PEDAL_CLASSES,
    STEERING_CLASSES,
    build_driving_questions,
    discretize_pedal,
    discretize_steering,
    expected_steer_from_probs,
    format_autopilot_decision,
)
from autopilot.step1_unify_datasets import TESLA_8_CAMERAS
from autopilot.step2_teacher_label import CAMERA_LABELS, parse_decision_answers

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FSD_V2_DIR = PROJECT_ROOT / "artifacts" / "fsd_v2"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "autopilot"
TESLA8_DIR = PROJECT_ROOT / "artifacts" / "tesla8"

GEMMA_DIRECTOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scenario_title": {"type": "string"},
        "npc_directive": {"type": "string"},
        "cab_style": {
            "type": "string",
            "enum": ["polite", "normal", "assertive", "cut_in"],
        },
        "pedestrian_style": {
            "type": "string",
            "enum": ["wait_curb", "steady_crosswalk", "jaywalk_sprint", "crowd_surge"],
        },
        "animal_behavior": {
            "type": "string",
            "enum": ["park_calm", "sidewalk_trot", "road_crossing_alert"],
        },
        "double_park_rate": {"type": "number"},
        "bus_stop_rate": {"type": "number"},
        "speed_mult": {"type": "number"},
    },
    "required": [
        "scenario_title",
        "npc_directive",
        "cab_style",
        "pedestrian_style",
        "animal_behavior",
        "double_park_rate",
        "bus_stop_rate",
        "speed_mult",
    ],
}


def ollama_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    api_key = os.getenv("OLLAMA_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def preprocess_cams(
    cam_images: dict[str, Image.Image],
    cam_order: list[str],
    height: int = IMAGE_SIZE,
    width: int = IMAGE_SIZE,
) -> np.ndarray:
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    arrs = []
    for cam in cam_order:
        img = cam_images[cam].convert("RGB").resize(
            (width, height), Image.Resampling.BILINEAR
        )
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std
        arrs.append(np.transpose(arr, (2, 0, 1)))
    return np.expand_dims(np.stack(arrs, axis=0), axis=0)


def softmax(x: np.ndarray) -> list[float]:
    x = x - np.max(x)
    e = np.exp(x)
    return (e / np.sum(e)).tolist()


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


class LocalDualAINPCDirector:
    """Combines local Ollama d1-omni:600m (System 1 fast reflexes) + gemma4:e2b (System 2 planner)."""

    def __init__(self) -> None:
        self.host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self.d1_model = os.getenv("OLLAMA_D1_MODEL", "d1-omni:600m")
        self.gemma_model = os.getenv("OLLAMA_GEMMA_MODEL", "gemma4:e2b")
        self._lock = threading.Lock()
        self._gemma_busy = False
        self._last_gemma_ts = 0.0
        self._gemma_plan: dict[str, Any] = {
            "scenario_title": "Midtown Manhattan Flow",
            "npc_directive": "Yellow cabs weaving around MTA buses while commuters cross Midtown avenues.",
            "cab_style": "assertive",
            "pedestrian_style": "steady_crosswalk",
            "animal_behavior": "sidewalk_trot",
            "double_park_rate": 0.18,
            "bus_stop_rate": 0.25,
            "speed_mult": 1.0,
            "gemma_latency_ms": 0.0,
        }

    def _run_gemma_async(self, sim_state: dict[str, Any]) -> None:
        try:
            t0 = time.perf_counter()
            zone = str(sim_state.get("zone", "Midtown Manhattan"))
            speed = float(sim_state.get("speed_kmh", 0.0))
            nearby = int(sim_state.get("nearby_vehicles", 0))
            nearby_peds = int(sim_state.get("nearby_pedestrians", 0))
            lighting = str(sim_state.get("lighting", "NYC Golden Hour"))
            g_lat = float(sim_state.get("g_lat", 0.0))
            jerk = float(sim_state.get("jerk", 0.0))

            prompt = (
                "You are the live AI City Director for a realistic New York City autonomous-driving simulator.\n"
                f"Current Ego Tesla Model Y State: district={zone}, speed={speed:.1f} km/h, "
                f"nearby_vehicles={nearby}, nearby_pedestrians={nearby_peds}, lighting={lighting}, "
                f"lateral_G={g_lat:+.2f}, jerk={jerk:.1f} m/s^3.\n"
                "Create a lively, realistic NYC Manhattan traffic & pedestrian behavior directive that "
                "makes NPC drivers, taxis, buses, pedestrians, and park animals behave naturally and "
                "challenges an autonomous vehicle (e.g., double-parking delivery trucks, impatient yellow cabs, "
                "busy crosswalks, jaywalkers, Central Park dogs/horses).\n"
                "Return strict JSON matching the schema with: "
                "scenario_title (3-5 words), npc_directive (1 concise sentence <= 12 words), "
                "cab_style (polite|normal|assertive|cut_in), "
                "pedestrian_style (wait_curb|steady_crosswalk|jaywalk_sprint|crowd_surge), "
                "animal_behavior (park_calm|sidewalk_trot|road_crossing_alert), "
                "double_park_rate (0.05..0.45), bus_stop_rate (0.10..0.50), speed_mult (0.70..1.30)."
            )

            payload = {
                "model": self.gemma_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "think": False,
                "format": GEMMA_DIRECTOR_SCHEMA,
                "options": {"temperature": 0.5, "num_predict": 180},
                "keep_alive": "15m",
            }
            with httpx.Client(headers=ollama_headers(), timeout=25.0) as client:
                resp = client.post(f"{self.host}/api/chat", json=payload)
                resp.raise_for_status()
                content = resp.json()["message"]["content"]
                plan = json.loads(content)
                plan["gemma_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                with self._lock:
                    self._gemma_plan = plan
        except Exception as exc:
            print(f"[gemma4 director warning] {exc}")
        finally:
            with self._lock:
                self._gemma_busy = False
                self._last_gemma_ts = time.time()

    def _query_d1_reflex(self, sim_state: dict[str, Any]) -> dict[str, Any]:
        zone = str(sim_state.get("zone", "Midtown Manhattan"))
        speed = float(sim_state.get("speed_kmh", 0.0))
        nearby = int(sim_state.get("nearby_vehicles", 0))
        nearby_peds = int(sim_state.get("nearby_pedestrians", 0))
        lighting = str(sim_state.get("lighting", "NYC Golden Hour"))
        jerk = float(sim_state.get("jerk", 0.0))

        state_text = (
            f"NYC Manhattan live traffic tick. District: {zone}. Lighting: {lighting}. "
            f"Ego Tesla Model Y speed: {speed:.1f} km/h, jerk: {jerk:.1f} m/s^3. "
            f"Nearby NPC vehicles: {nearby}, nearby pedestrians: {nearby_peds}."
        )
        questions = {
            "cab_aggression": {
                "type": "choice",
                "instructions": "How aggressively should nearby NYC taxis and traffic vehicles drive right now?",
                "criteria": {
                    "polite": "Patient spacing, smooth cruising, minimal lane changes",
                    "normal": "Typical NYC flow with occasional lane changes",
                    "assertive": "Brisk yellow cab pace, tighter gaps, active overtaking around buses",
                    "cut_in": "Heavy rush-hour impatience with frequent lane changes and double-parking",
                },
            },
            "pedestrian_behavior": {
                "type": "choice",
                "instructions": "How should nearby NYC pedestrians behave at sidewalks and crosswalks?",
                "criteria": {
                    "wait_curb": "Pedestrians mostly wait cleanly on curbs before crossing",
                    "steady_crosswalk": "Active steady streams crossing zebra crosswalks",
                    "jaywalk_sprint": "Impatient New Yorkers jaywalking briskly across avenues mid-block",
                    "crowd_surge": "Dense Midtown tourist & commuter crowd surging across intersections",
                },
            },
            "sudden_hazard": {
                "type": "noul",
                "instructions": "Should an immediate NYC street hazard occur right now (double-parked delivery vehicle, jaywalker darting, or dog near crosswalk)?",
                "criteria": {
                    "false": "Keep traffic predictable for now",
                    "true": "Trigger a realistic NYC street hazard to test situational awareness",
                },
            },
            "congestion_level": {
                "type": "score",
                "instructions": "Rate the ideal NYC avenue congestion intensity right now.",
                "criteria": [
                    "Free-flowing avenues with crisp green waves",
                    "Busy Midtown flow with active lane changes and bus stops",
                    "Dense stop-and-go Manhattan rush hour requiring smooth braking",
                ],
            },
        }
        t0 = time.perf_counter()
        payload = {
            "model": self.d1_model,
            "state": state_text,
            "questions": questions,
            "keep_alive": "15m",
        }
        with httpx.Client(headers=ollama_headers(), timeout=10.0) as client:
            resp = client.post(f"{self.host}/v1/systemone", json=payload)
            resp.raise_for_status()
            ans = resp.json().get("answers", {})
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "cab_aggression": ans.get("cab_aggression", {}).get("choice", "normal"),
            "pedestrian_behavior": ans.get("pedestrian_behavior", {}).get("choice", "steady_crosswalk"),
            "sudden_hazard_prob": float(ans.get("sudden_hazard", {}).get("noul", 0.2)),
            "congestion_score": float(ans.get("congestion_level", {}).get("score", 1.0)),
            "d1_latency_ms": ms,
        }

    def step(self, sim_state: dict[str, Any]) -> dict[str, Any]:
        # 1. Kick off Gemma 4 System 2 strategic update asynchronously every ~16s (never blocks!)
        now = time.time()
        with self._lock:
            should_launch_gemma = (not self._gemma_busy) and (now - self._last_gemma_ts >= 16.0)
            if should_launch_gemma:
                self._gemma_busy = True
            plan = dict(self._gemma_plan)

        if should_launch_gemma:
            threading.Thread(target=self._run_gemma_async, args=(sim_state,), daemon=True).start()

        # 2. Run fast local d1-omni:600m System 1 reflex decision (~50-100ms!)
        d1_ok = True
        try:
            d1 = self._query_d1_reflex(sim_state)
        except Exception as exc:
            d1_ok = False
            print(f"[d1-omni warning] {exc}")
            d1 = {
                "cab_aggression": plan.get("cab_style", "normal"),
                "pedestrian_behavior": plan.get("pedestrian_style", "steady_crosswalk"),
                "sudden_hazard_prob": 0.25,
                "congestion_score": 1.0,
                "d1_latency_ms": 0.0,
            }

        # 3. Fuse System 1 (d1-omni) + System 2 (gemma4) into concrete NPC simulation parameters
        aggr_map = {"polite": -0.15, "normal": 0.08, "assertive": 0.28, "cut_in": 0.45}
        jay_map = {"wait_curb": 0.06, "steady_crosswalk": 0.18, "jaywalk_sprint": 0.44, "crowd_surge": 0.34}
        ped_spd_map = {"wait_curb": 0.90, "steady_crosswalk": 1.05, "jaywalk_sprint": 1.38, "crowd_surge": 1.15}

        cab_mode = d1["cab_aggression"]
        ped_mode = d1["pedestrian_behavior"]
        haz_prob = d1["sudden_hazard_prob"]
        cong = d1["congestion_score"]

        # Blend Gemma 4 strategic speed & d1-omni congestion score
        d1_speed_mult = max(0.72, min(1.28, 1.24 - 0.22 * cong))
        gemma_speed_mult = max(0.70, min(1.30, float(plan.get("speed_mult", 1.0))))
        fused_speed_mult = round(0.55 * d1_speed_mult + 0.45 * gemma_speed_mult, 2)

        double_park_rate = max(
            0.05,
            min(0.55, float(plan.get("double_park_rate", 0.20)) + (0.14 if haz_prob > 0.5 else 0.0)),
        )
        bus_stop_rate = max(0.10, min(0.55, float(plan.get("bus_stop_rate", 0.28))))

        return {
            "d1_model": self.d1_model if d1_ok else "fallback",
            "gemma_model": self.gemma_model,
            "d1_latency_ms": d1["d1_latency_ms"],
            "gemma_latency_ms": plan.get("gemma_latency_ms", 0.0),
            "cab_mode": cab_mode,
            "ped_mode": ped_mode,
            "animal_behavior": plan.get("animal_behavior", "sidewalk_trot"),
            "sudden_hazard_prob": round(haz_prob, 3),
            "congestion_score": round(cong, 2),
            "speed_mult": fused_speed_mult,
            "aggression_boost": round(
                0.6 * aggr_map.get(cab_mode, 0.1) + 0.4 * aggr_map.get(plan.get("cab_style", "normal"), 0.1),
                2,
            ),
            "jaywalk_prob": round(
                0.6 * jay_map.get(ped_mode, 0.18) + 0.4 * jay_map.get(plan.get("pedestrian_style", "steady_crosswalk"), 0.18),
                2,
            ),
            "ped_speed_mult": ped_spd_map.get(ped_mode, 1.05),
            "double_park_rate": round(double_park_rate, 2),
            "bus_stop_rate": round(bus_stop_rate, 2),
            "scenario_title": str(plan.get("scenario_title", "Midtown Manhattan")),
            "npc_directive": str(plan.get("npc_directive", "Active NYC avenues & crosswalks")),
        }


class AutopilotEngine:
    WHEELBASE_M: float = 2.89
    MAX_STEER_RAD: float = 0.48

    def __init__(self, backend: str, model_path: Path | None, teacher_model: str) -> None:
        self.backend = backend
        self.teacher_model = teacher_model
        self.session: ort.InferenceSession | None = None
        self.num_cameras = 4
        self.is_fsd_v2 = False
        self._gru_lock = threading.Lock()
        self._gru_hidden = np.zeros((1, GRU_HIDDEN_DIM), dtype=np.float32)
        self._fsd_call_count = 0
        self.model_name = "demo-cruise"
        self.questions = build_driving_questions()

        if backend == "auto":
            if model_path and model_path.exists():
                self.backend = "onnx"
            else:
                self.backend = "ollama"

        if self.backend == "onnx":
            if not model_path or not model_path.exists():
                raise SystemExit(
                    f"ONNX model not found at {model_path}. Use --backend ollama/openrouter/demo."
                )
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            input_names = [inp.name for inp in self.session.get_inputs()]
            self.is_fsd_v2 = ("ego_state" in input_names and "hidden_in" in input_names)
            in_shape = self.session.get_inputs()[0].shape
            if len(in_shape) >= 2 and isinstance(in_shape[1], int):
                self.num_cameras = int(in_shape[1])
            self.model_name = model_path.name
        elif self.backend in ("ollama", "openrouter"):
            self.model_name = teacher_model
        else:
            self.model_name = "demo-lane-cruise"

    @classmethod
    def _pure_pursuit_and_pid(
        cls,
        speed_kmh: float,
        waypoints: np.ndarray,
        target_speed_mps: float,
        hazard_prob: float,
        aux_ctrl: tuple[float, float, float],
        red_light: bool = False,
    ) -> tuple[float, float, float]:
        """Convert predicted 8-waypoint ego trajectory + target speed into smooth Tesla controls."""
        speed_mps = max(0.0, speed_kmh / 3.6)

        # 1. Curvature-aware Pure Pursuit steering on predicted 8-waypoint path
        # Shorten lookahead during 90° turns so the car hugs the intersection arc instead of cutting curbs!
        curve_mag = max(abs(float(waypoints[2][0])), abs(float(waypoints[3][0])) * 0.75)
        is_turning = curve_mag > 1.4
        if is_turning:
            lookahead_m = max(4.5, min(7.2, 4.5 + 0.25 * speed_mps))
        else:
            lookahead_m = max(5.5, min(13.0, 5.5 + 0.40 * speed_mps))

        target_wp = waypoints[1]
        for wp in waypoints:
            if math.hypot(float(wp[0]), float(wp[1])) >= lookahead_m:
                target_wp = wp
                break
        lat_right = float(target_wp[0])
        fwd_z = max(1.0, float(target_wp[1]))
        ld2 = max(lat_right * lat_right + fwd_z * fwd_z, 1.0)
        kappa = (2.0 * lat_right) / ld2
        wheel_rad = math.atan(cls.WHEELBASE_M * kappa)
        pp_steer = max(-1.0, min(1.0, wheel_rad / cls.MAX_STEER_RAD))

        # Trust Pure Pursuit waypoint geometry (85%) with light auxiliary steer damping (15%)
        steer = max(-1.0, min(1.0, 0.85 * pp_steer + 0.15 * aux_ctrl[0]))

        # 2. Longitudinal Speed PID (TLSC red-light hold + curvature speed cap + hazard safety)
        eff_target = float(max(0.0, min(14.0, target_speed_mps)))
        if red_light:
            eff_target = 0.0
        elif is_turning:
            eff_target = min(eff_target, 5.6)  # ~20 km/h crisp Manhattan cornering
        if hazard_prob >= 0.90 and aux_ctrl[2] >= 0.52:
            eff_target = min(eff_target, 0.0)
        elif hazard_prob >= 0.80 and aux_ctrl[2] >= 0.35:
            eff_target = min(eff_target, 3.0)

        err_v = eff_target - speed_mps
        # Crisp stop hold on red light or when planner asks to stop
        if red_light:
            if speed_mps < 1.2:
                return (steer, 0.0, 0.60)
            return (steer, 0.0, max(0.28, min(0.85, 0.22 + speed_mps * 0.07)))
        if eff_target <= 0.45 and speed_mps < 1.0 and aux_ctrl[1] < 0.22:
            return (steer, 0.0, 0.58)
        if err_v < -0.60 or (aux_ctrl[2] >= 0.50 and aux_ctrl[2] > aux_ctrl[1] + 0.25):
            brk = max(0.16, min(0.95, max((-err_v) * 0.25, aux_ctrl[2] * 0.85)))
            return (steer, 0.0, brk)
        # Smooth launch & cruise
        if err_v > 0.12 and eff_target > 0.55:
            thr = max(0.22, min(0.85, 0.22 + err_v * 0.14))
            return (steer, thr, 0.0)
        if speed_mps < 0.5 and aux_ctrl[1] > aux_ctrl[2] + 0.10 and hazard_prob < 0.82:
            return (steer, max(0.26, min(0.65, aux_ctrl[1])), 0.0)
        return (steer, 0.0, 0.0)

    @staticmethod
    def _decode_drivable_controls(
        speed_kmh: float,
        steering_probs: list[float],
        pedal_probs: list[float],
        hazard_prob: float,
        raw_controls: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        """Convert multi-head ONNX predictions into clean, mutually-exclusive Tesla drive controls.

        Prevents sigmoid brake leakage (~0.10-0.30) from canceling throttle when the model
        wants to cruise or accelerate, while enforcing crisp braking on hazards/red lights
        and capping city cruise smoothly around 48 km/h.
        """
        raw_steer, raw_thr, raw_brk = raw_controls
        exp_steer = expected_steer_from_probs(steering_probs)
        steer = max(-0.85, min(0.85, 0.55 * raw_steer + 0.45 * exp_steer))

        p_brk = pedal_probs[PEDAL_CLASSES.index("brake")]
        p_coast = pedal_probs[PEDAL_CLASSES.index("coast")]
        p_acc = pedal_probs[PEDAL_CLASSES.index("accelerate")]
        pedal_choice = PEDAL_CLASSES[max(range(3), key=lambda i: pedal_probs[i])]

        # Only brake when model genuinely predicts brake or high hazard
        want_brake = (
            hazard_prob >= 0.72
            or (pedal_choice == "brake" and p_brk >= 0.45)
            or (raw_brk >= 0.48 and raw_brk > raw_thr + 0.10)
        )
        if want_brake:
            brake_cmd = max(0.28, min(1.0, max(raw_brk, p_brk, hazard_prob * 0.85)))
            return (steer, 0.0, brake_cmd)

        # Target NYC city cruise speed (~45 km/h) so Autopilot moves decisively & safely
        target_kmh = 46.0 if (pedal_choice == "accelerate" or p_acc >= p_coast) else 32.0
        if speed_kmh >= target_kmh + 6.0:
            return (steer, 0.0, 0.18)
        if speed_kmh >= target_kmh:
            return (steer, 0.0, 0.0)

        # Apply clean positive throttle (with zero brake!) to accelerate up to target speed
        base_thr = max(raw_thr, p_acc, 0.36 if speed_kmh < 18.0 else 0.28)
        speed_taper = max(0.25, min(1.0, (target_kmh - speed_kmh) / 22.0 + 0.25))
        thr_cmd = max(0.24, min(0.82, base_thr * speed_taper))
        return (steer, thr_cmd, 0.0)

    def decide(
        self,
        speed_kmh: float,
        cams_b64: dict[str, str],
        imu: dict[str, Any] | None = None,
        nav_cmd: int = 0,
        prev_steer: float = 0.0,
        yaw_rate_dps: float = 0.0,
        reset_hidden: bool = False,
        red_light: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        # Map Godot's exterior Juniper cameras onto FSD v2 / TESLA_8_CAMERAS / 4-cam slots
        front_c = cams_b64.get("front_center") or cams_b64.get("front") or cams_b64.get("front_main", "")
        front_w = cams_b64.get("front_wide") or front_c
        front_m = cams_b64.get("front_main") or front_c
        left_p = cams_b64.get("left_pillar") or cams_b64.get("front_left") or front_w
        right_p = cams_b64.get("right_pillar") or cams_b64.get("front_right") or front_w
        left_r = cams_b64.get("left_repeater") or cams_b64.get("rear_left") or left_p
        right_r = cams_b64.get("right_repeater") or cams_b64.get("rear_right") or right_p
        rear_c = cams_b64.get("rear_center") or cams_b64.get("rear", "")

        cam_map_fsd_v2 = {
            "front_wide": front_w,
            "front_main": front_m,
            "left_pillar": left_p,
            "right_pillar": right_p,
        }
        cam_map_8 = {
            "front_center": front_c,
            "front_left": left_p,
            "front_right": right_p,
            "side_left": cams_b64.get("side_left") or left_p,
            "side_right": cams_b64.get("side_right") or right_p,
            "rear_left": left_r,
            "rear_right": right_r,
            "rear_center": rear_c,
        }
        cam_map_4 = {
            "front": front_c,
            "front_left": left_p,
            "front_right": right_p,
            "rear": rear_c,
        }

        if self.backend == "onnx" and self.session is not None and self.is_fsd_v2:
            fsd_cams = FSD_8_CAMERAS if self.num_cameras == 8 else FSD_V2_CAMERAS
            cam_map_fsd_8 = {
                "front_wide": front_w,
                "front_main": front_m,
                "front_bumper": cams_b64.get("front_bumper") or front_w,
                "left_pillar": left_p,
                "right_pillar": right_p,
                "left_repeater": left_r,
                "right_repeater": right_r,
                "rear": rear_c,
            }
            src_fsd = cam_map_fsd_8 if self.num_cameras == 8 else cam_map_fsd_v2
            cam_imgs = {
                c: Image.open(io.BytesIO(base64.b64decode(src_fsd[c]))).convert("RGB")
                for c in fsd_cams
            }
            x = preprocess_cams(cam_imgs, fsd_cams, height=FSD_IMG_H, width=FSD_IMG_W)
            # When stopped at a GREEN light (red_light=False), use a counterfactual 16 km/h ego-speed
            # probe with zeroed GRU inertia so the cameras decide purely from visual road clearance
            # whether to launch (launches cleanly when clear; stays stopped if a car/ped blocks!).
            probe_launch = (not red_light) and (speed_kmh < 2.5)
            ego_vec = np.asarray(
                [
                    encode_ego_state(
                        16.0 if probe_launch else speed_kmh, nav_cmd, prev_steer, yaw_rate_dps
                    )
                ],
                dtype=np.float32,
            )
            with self._gru_lock:
                if reset_hidden or probe_launch:
                    self._gru_hidden = np.zeros((1, GRU_HIDDEN_DIM), dtype=np.float32)
                h_in = self._gru_hidden
                wps, tgt_spd, haz_l, aux_ctrl, h_out = self.session.run(
                    None, {"images": x, "ego_state": ego_vec, "hidden_in": h_in}
                )
                # Gently decay GRU memory while stationary so green-light launches never lock at 0 km/h
                self._gru_hidden = h_out * (0.86 if speed_kmh < 1.5 else 1.0)

            wps_arr = wps[0]  # [8, 2]
            tgt_mps = float(tgt_spd[0, 0])
            h_prob = sigmoid(float(haz_l[0, 0]))
            aux = (float(aux_ctrl[0, 0]), float(aux_ctrl[0, 1]), float(aux_ctrl[0, 2]))
            steer, thr, brk = self._pure_pursuit_and_pid(
                speed_kmh, wps_arr, tgt_mps, h_prob, aux, red_light=red_light
            )
            self._fsd_call_count += 1
            if self._fsd_call_count % 25 == 1:
                print(
                    f"[FSD #{self._fsd_call_count:04d}] spd={speed_kmh:4.1f}km/h nav={nav_cmd:+d} "
                    f"tgt={tgt_mps*3.6:4.1f}km/h haz={h_prob:.2f} "
                    f"aux=({aux[0]:+.2f},{aux[1]:.2f},{aux[2]:.2f}) "
                    f"cmd=({steer:+.2f},{thr:.2f},{brk:.2f}) wp1=({wps_arr[1,0]:+.2f},{wps_arr[1,1]:.1f})"
                )

            s_choice = discretize_steering(steer)
            p_choice = discretize_pedal(thr, brk)
            s_probs = [0.75 if c == s_choice else 0.0625 for c in STEERING_CLASSES]
            p_probs = [0.80 if c == p_choice else 0.10 for c in PEDAL_CLASSES]
            r_probs = (
                [0.10, 0.25, 0.65]
                if h_prob >= 0.6
                else ([0.35, 0.50, 0.15] if h_prob >= 0.25 else [0.85, 0.12, 0.03])
            )
            res = format_autopilot_decision(
                model_name=self.model_name,
                steering_probs=s_probs,
                pedal_probs=p_probs,
                hazard_prob=h_prob,
                risk_probs=r_probs,
                controls=(steer, thr, brk),
            )
            res["waypoints"] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in wps_arr]
            res["target_speed_kmh"] = round(tgt_mps * 3.6, 1)
            res["num_cameras"] = len(fsd_cams)
        elif self.backend == "onnx" and self.session is not None:
            if self.num_cameras == 8:
                order = TESLA_8_CAMERAS
                src_map = cam_map_8
            else:
                order = CAMERA_NAMES
                src_map = cam_map_4
            cam_imgs = {
                c: Image.open(io.BytesIO(base64.b64decode(src_map[c]))).convert("RGB")
                for c in order
            }
            x = preprocess_cams(cam_imgs, order)
            s_l, p_l, h_l, r_l, ctrl = self.session.run(None, {"images": x})
            s_probs = softmax(s_l[0])
            p_probs = softmax(p_l[0])
            h_prob = sigmoid(float(h_l[0, 0]))
            r_probs = softmax(r_l[0])
            raw_ctrl = (float(ctrl[0, 0]), float(ctrl[0, 1]), float(ctrl[0, 2]))
            drive_ctrl = self._decode_drivable_controls(
                speed_kmh, s_probs, p_probs, h_prob, raw_ctrl
            )
            res = format_autopilot_decision(
                model_name=self.model_name,
                steering_probs=s_probs,
                pedal_probs=p_probs,
                hazard_prob=h_prob,
                risk_probs=r_probs,
                controls=drive_ctrl,
            )
            res["raw_controls"] = {
                "steer": round(raw_ctrl[0], 4),
                "throttle": round(raw_ctrl[1], 4),
                "brake": round(raw_ctrl[2], 4),
            }
            res["num_cameras"] = self.num_cameras
        elif self.backend == "ollama":
            res = self._decide_ollama(speed_kmh, cam_map_4, imu)
        elif self.backend == "openrouter":
            res = self._decide_openrouter(speed_kmh, cam_map_4, imu)
        else:
            throttle = 0.45 if speed_kmh < 35.0 else 0.0
            brake = 0.25 if speed_kmh > 42.0 else 0.0
            res = format_autopilot_decision(
                model_name=self.model_name,
                steering_probs=[0.02, 0.08, 0.80, 0.08, 0.02],
                pedal_probs=[0.1, 0.25, 0.65] if throttle > 0 else [0.1, 0.75, 0.15],
                hazard_prob=0.05,
                risk_probs=[0.85, 0.12, 0.03],
                controls=(0.0, throttle, brake),
            )

        res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return res

    def _decide_ollama(
        self, speed_kmh: float, cam_map: dict[str, str], imu: dict[str, Any] | None
    ) -> dict[str, Any]:
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_D1_MODEL", "d1-omni:600m")
        imu_str = ""
        if imu:
            imu_str = (
                f" LongG={imu.get('g_long', 0):+.2f}, LatG={imu.get('g_lat', 0):+.2f}, "
                f"Jerk={imu.get('jerk_total_mps3', 0):.1f}."
            )
        payload = {
            "model": model,
            "state": f"Tesla Model Y NYC cameras (Front, Front-Left, Front-Right, Rear). Speed: {speed_kmh:.1f} km/h.{imu_str}",
            "images": [cam_map[c] for c in CAMERA_NAMES],
            "questions": self.questions,
            "keep_alive": "15m",
        }
        with httpx.Client(headers=ollama_headers(), timeout=30.0) as client:
            resp = client.post(f"{host}/v1/systemone", json=payload)
            resp.raise_for_status()
            parsed = parse_decision_answers(resp.json())
        return format_autopilot_decision(
            model_name=model,
            steering_probs=parsed["teacher_steering_probs"],
            pedal_probs=parsed["teacher_pedal_probs"],
            hazard_prob=parsed["teacher_hazard_prob"],
            risk_probs=parsed["teacher_risk_probs"],
        )

    def _decide_openrouter(
        self, speed_kmh: float, cam_map: dict[str, str], imu: dict[str, Any] | None
    ) -> dict[str, Any]:
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        url = os.getenv("OPENROUTER_DECISIONS_URL", "https://openrouter.ai/api/alpha/decisions")
        blocks: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": f"Tesla Model Y NYC cameras. Speed: {speed_kmh:.1f} km/h. Ordered: Front, Front-Left, Front-Right, Rear.",
            }
        ]
        for cam in CAMERA_NAMES:
            blocks.append({"type": "text", "text": f"{CAMERA_LABELS[cam]}:"})
            blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{cam_map[cam]}"},
                }
            )
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {"model": self.teacher_model, "state": blocks, "questions": self.questions}
        with httpx.Client(headers=headers, timeout=30.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            parsed = parse_decision_answers(resp.json())
        return format_autopilot_decision(
            model_name=self.teacher_model,
            steering_probs=parsed["teacher_steering_probs"],
            pedal_probs=parsed["teacher_pedal_probs"],
            hazard_prob=parsed["teacher_hazard_prob"],
            risk_probs=parsed["teacher_risk_probs"],
        )


def make_handler(engine: AutopilotEngine, director: LocalDualAINPCDirector):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "autopilot_backend": engine.backend,
                        "autopilot_model": engine.model_name,
                        "npc_d1_model": director.d1_model,
                        "npc_gemma_model": director.gemma_model,
                        "ollama_host": director.host,
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/decide":
                    res = engine.decide(
                        speed_kmh=float(payload.get("speed_kmh", 0.0)),
                        cams_b64=payload["cameras_b64"],
                        imu=payload.get("imu"),
                        nav_cmd=int(payload.get("nav_cmd", 0)),
                        prev_steer=float(payload.get("prev_steer", 0.0)),
                        yaw_rate_dps=float(payload.get("yaw_rate_dps", 0.0)),
                        reset_hidden=bool(payload.get("reset_hidden", False)),
                        red_light=bool(payload.get("red_light", False)),
                    )
                    self._send_json(200, res)
                elif self.path == "/npc_director":
                    res = director.step(payload)
                    self._send_json(200, res)
                else:
                    self._send_json(404, {"error": "not found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    return Handler


def find_default_onnx() -> Path | None:
    # Prefer Full 8-Cam 360° FSD v2.2 first, then v2.1, then v2.0, then Phase 1 8-cam models!
    for candidate in (
        FSD_V2_DIR / "tesla_fsd_v2_2_8cam_fp16.onnx",
        FSD_V2_DIR / "tesla_fsd_v2_1_cotrain_fp16.onnx",
        FSD_V2_DIR / "tesla_fsd_v2_fp16.onnx",
        FSD_V2_DIR / "tesla_fsd_v2_fp32.onnx",
        TESLA8_DIR / "tesla8_hybrid_fp16.onnx",
        TESLA8_DIR / "tesla8_distill_fp16.onnx",
        TESLA8_DIR / "tesla8_distill_fp32.onnx",
        ARTIFACTS_DIR / "autopilot_4cam_hybrid_fp16.onnx",
        ARTIFACTS_DIR / "autopilot_4cam_fp16.onnx",
    ):
        if candidate.exists():
            return candidate
    if ARTIFACTS_DIR.exists():
        files = sorted(ARTIFACTS_DIR.glob("*.onnx"))
        if files:
            return files[0]
    return None


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Live HTTP bridge + Local Ollama d1-omni & Gemma4 NYC AI Director")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8785)
    parser.add_argument("--backend", choices=["auto", "onnx", "ollama", "openrouter", "demo"], default="auto")
    parser.add_argument("--onnx-model", type=Path, default=find_default_onnx())
    parser.add_argument("--model", type=str, default=os.getenv("OLLAMA_D1_MODEL", "d1-omni:600m"))
    args = parser.parse_args()

    engine = AutopilotEngine(args.backend, args.onnx_model, args.model)
    director = LocalDualAINPCDirector()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, director))
    print(f"Tesla NYC Local AI Bridge listening on http://{args.host}:{args.port}")
    print(f"  Autopilot Backend: {engine.backend} | Model: {engine.model_name}")
    print(f"  NPC System 1 (Fast): {director.d1_model} @ {director.host}/v1/systemone")
    print(f"  NPC System 2 (Plan): {director.gemma_model} @ {director.host}/api/chat")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down bridge.")
        server.server_close()


if __name__ == "__main__":
    main()
