"""Shared 4-camera driving decision schema for OpenRouter Decisions API and ONNX student."""

from __future__ import annotations

import math
from typing import Any

CAMERA_NAMES: list[str] = ["front", "front_left", "front_right", "rear"]

STEERING_CLASSES: list[str] = [
    "hard_left",
    "slight_left",
    "straight",
    "slight_right",
    "hard_right",
]

# Representative continuous steering anchors [-1..+1] for each discrete class
STEERING_ANCHORS: list[float] = [-0.40, -0.11, 0.0, 0.11, 0.40]

STEERING_DESCRIPTIONS: dict[str, str] = {
    "hard_left": "Sharp left turn or strong leftward steering required (e.g., turning left at an intersection or tight left curve)",
    "slight_left": "Gentle leftward steering or minor lane centering adjustment to the left",
    "straight": "Keep steering wheel straight along the current lane",
    "slight_right": "Gentle rightward steering or minor lane centering adjustment to the right",
    "hard_right": "Sharp right turn or strong rightward steering required (e.g., turning right at an intersection or tight right curve)",
}

PEDAL_CLASSES: list[str] = ["brake", "coast", "accelerate"]

PEDAL_DESCRIPTIONS: dict[str, str] = {
    "brake": "Apply brakes to slow down or stop (obstacle, close vehicle, red light, pedestrian, or sharp turn ahead)",
    "coast": "Release throttle and coast smoothly to maintain speed without braking hard",
    "accelerate": "Apply throttle to accelerate or cruise forward on an open lane",
}

RISK_LEVELS: list[str] = [
    "Low risk: clear open lane with plenty of stopping distance",
    "Moderate risk: nearby traffic, curve, or approaching intersection requiring attention",
    "High risk: close vehicle, pedestrian, obstacle, or imminent braking required",
]


def discretize_steering(steer: float) -> str:
    """Convert continuous CARLA steer (-1..+1) to a discrete steering class."""
    if steer <= -0.18:
        return "hard_left"
    if steer <= -0.04:
        return "slight_left"
    if steer < 0.04:
        return "straight"
    if steer < 0.18:
        return "slight_right"
    return "hard_right"


def discretize_pedal(throttle: float, brake: float) -> str:
    """Convert continuous CARLA throttle/brake (0..1) to a discrete pedal class."""
    if brake >= 0.1:
        return "brake"
    if throttle >= 0.2:
        return "accelerate"
    return "coast"


def build_driving_questions() -> dict[str, Any]:
    """Decision questions schema compatible with OpenRouter /api/alpha/decisions."""
    return {
        "steering": {
            "type": "choice",
            "instructions": (
                "Based on the four synchronized vehicle cameras (front, front-left, front-right, rear) "
                "and current speed, what steering action should the car take right now?"
            ),
            "criteria": STEERING_DESCRIPTIONS,
        },
        "pedal": {
            "type": "choice",
            "instructions": (
                "Based on the forward road, traffic distance, and current speed, "
                "should the car brake, coast, or accelerate right now?"
            ),
            "criteria": PEDAL_DESCRIPTIONS,
        },
        "hazard": {
            "type": "noul",
            "instructions": (
                "Is there an immediate hazard (close vehicle ahead, pedestrian, cyclist, "
                "red traffic light, or blocked lane) that requires caution or braking?"
            ),
            "criteria": {
                "false": "No immediate hazard; road ahead is clear",
                "true": "Yes, there is an immediate hazard requiring caution or braking",
            },
        },
        "risk": {
            "type": "score",
            "instructions": "Rate the overall immediate driving risk level shown across the surround cameras.",
            "criteria": RISK_LEVELS,
        },
    }


def distribution_confidence(probs: list[float]) -> float:
    n = len(probs)
    if n <= 1:
        return 1.0
    eps = 1e-12
    entropy = -sum(p * math.log(max(p, eps)) for p in probs if p > 0.0)
    return max(0.0, min(1.0, 1.0 - entropy / math.log(n)))


def expected_steer_from_probs(steering_probs: list[float]) -> float:
    return float(sum(p * a for p, a in zip(steering_probs, STEERING_ANCHORS)))


def format_autopilot_decision(
    model_name: str,
    steering_probs: list[float],
    pedal_probs: list[float],
    hazard_prob: float,
    risk_probs: list[float],
    controls: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Format multi-camera student outputs into a unified Decisions API response."""
    steer_idx = max(range(len(steering_probs)), key=lambda i: steering_probs[i])
    pedal_idx = max(range(len(pedal_probs)), key=lambda i: pedal_probs[i])
    risk_score = sum(i * float(p) for i, p in enumerate(risk_probs))

    if controls is not None:
        pred_steer, pred_throttle, pred_brake = controls
    else:
        pred_steer = expected_steer_from_probs(steering_probs)
        pred_throttle = float(pedal_probs[PEDAL_CLASSES.index("accelerate")])
        pred_brake = float(pedal_probs[PEDAL_CLASSES.index("brake")])

    return {
        "model": model_name,
        "answers": {
            "steering": {
                "type": "choice",
                "choice": STEERING_CLASSES[steer_idx],
                "probabilities": {
                    c: round(float(p), 4)
                    for c, p in zip(STEERING_CLASSES, steering_probs)
                },
                "confidence": round(distribution_confidence(steering_probs), 4),
            },
            "pedal": {
                "type": "choice",
                "choice": PEDAL_CLASSES[pedal_idx],
                "probabilities": {
                    c: round(float(p), 4) for c, p in zip(PEDAL_CLASSES, pedal_probs)
                },
                "confidence": round(distribution_confidence(pedal_probs), 4),
            },
            "hazard": {
                "type": "noul",
                "noul": round(float(hazard_prob), 4),
            },
            "risk": {
                "type": "score",
                "score": round(risk_score, 4),
                "legend": {str(i): desc for i, desc in enumerate(RISK_LEVELS)},
                "probabilities": {
                    str(i): round(float(p), 4) for i, p in enumerate(risk_probs)
                },
                "confidence": round(distribution_confidence(risk_probs), 4),
            },
        },
        "controls": {
            "steer": round(float(pred_steer), 4),
            "throttle": round(float(pred_throttle), 4),
            "brake": round(float(pred_brake), 4),
        },
    }
