"""Tesla-Style 8-Camera Surround Vision Decision Simulator (Streamlit + ONNX Runtime)."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import onnxruntime as ort
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from autopilot.schema import (
    PEDAL_CLASSES,
    STEERING_CLASSES,
    build_driving_questions,
    format_autopilot_decision,
)
from autopilot.step1_unify_datasets import TESLA_8_CAMERAS
from autopilot.step2_label_8cam import query_openrouter_8cam
from autopilot.step2_teacher_label import parse_decision_answers
from autopilot.tesla8_model import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNIFIED_MANIFEST = PROJECT_ROOT / "data" / "unified_8cam" / "manifest.jsonl"
UNIFIED_LABELS = PROJECT_ROOT / "data" / "unified_8cam" / "teacher_labels.jsonl"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "tesla8"

DATASET_DISPLAY = {
    "argoverse2": "Argoverse 2 (US Urban)",
    "yaak_l2d": "Yaak L2D (European EV CAN)",
    "openscene_nuplan": "OpenScene / nuPlan (8-Cam)",
    "carla": "CARLA Autopilot (Sim)",
}


def preprocess_pil_8cam(cam_images: dict[str, Image.Image]) -> np.ndarray:
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    arrs = []
    for cam in TESLA_8_CAMERAS:
        img = cam_images[cam].convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
        )
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std
        arrs.append(np.transpose(arr, (2, 0, 1)))
    return np.expand_dims(np.stack(arrs, axis=0), axis=0)  # [1, 8, 3, 224, 224]


def softmax(x: np.ndarray) -> list[float]:
    x = x - np.max(x)
    e = np.exp(x)
    return (e / np.sum(e)).tolist()


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@st.cache_resource
def load_session(model_path: str, provider: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=opts, providers=[provider])


@st.cache_data
def load_frames() -> list[dict[str, Any]]:
    path = UNIFIED_LABELS if UNIFIED_LABELS.exists() else UNIFIED_MANIFEST
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@st.cache_data
def load_report(prefix: str) -> dict[str, Any]:
    p = ARTIFACTS_DIR / f"{prefix}_benchmark_report.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def render_steering_wheel_svg(pred_steer: float, gt_steer: float | None = None) -> str:
    """Render a flat single-line Tesla-style steering wheel SVG (steer -1..+1 -> -135..+135 deg)."""
    pred_deg = max(-135.0, min(135.0, pred_steer * 135.0))
    gt_arc = ""
    gt_text = ""
    if gt_steer is not None:
        gt_deg = max(-135.0, min(135.0, gt_steer * 135.0))
        gt_arc = (
            f'<g transform="rotate({gt_deg:.1f} 80 80)" opacity="0.65">'
            f'<line x1="80" y1="12" x2="80" y2="34" stroke="#22c55e" stroke-width="5" stroke-linecap="round"/>'
            f"</g>"
        )
        gt_text = f' | Actual: <b style="color:#22c55e">{gt_steer:+.2f}</b> ({gt_deg:+.0f}°)'

    return (
        '<div style="display:flex;flex-direction:column;align-items:center;margin:4px 0;">'
        '<svg width="144" height="144" viewBox="0 0 160 160">'
        '<circle cx="80" cy="80" r="64" fill="#111827" stroke="#374151" stroke-width="10"/>'
        f"{gt_arc}"
        f'<g transform="rotate({pred_deg:.1f} 80 80)">'
        '<circle cx="80" cy="80" r="64" fill="none" stroke="#3b82f6" stroke-width="4" stroke-dasharray="14 388" stroke-dashoffset="107"/>'
        '<line x1="80" y1="12" x2="80" y2="34" stroke="#3b82f6" stroke-width="6" stroke-linecap="round"/>'
        '<line x1="22" y1="80" x2="62" y2="80" stroke="#9ca3af" stroke-width="8" stroke-linecap="round"/>'
        '<line x1="98" y1="80" x2="138" y2="80" stroke="#9ca3af" stroke-width="8" stroke-linecap="round"/>'
        '<line x1="80" y1="98" x2="80" y2="138" stroke="#9ca3af" stroke-width="8" stroke-linecap="round"/>'
        '<circle cx="80" cy="80" r="18" fill="#1f2937" stroke="#60a5fa" stroke-width="3"/>'
        "</g>"
        "</svg>"
        f'<div style="font-size:13px;color:#9ca3af;margin-top:4px;">'
        f'Predicted: <b style="color:#60a5fa">{pred_steer:+.2f}</b> ({pred_deg:+.0f}°){gt_text}'
        "</div>"
        "</div>"
    )


def run_onnx_8cam(
    sess: ort.InferenceSession, model_name: str, cam_images: dict[str, Image.Image]
) -> tuple[dict[str, Any], float]:
    x = preprocess_pil_8cam(cam_images)
    t0 = time.perf_counter()
    s_l, p_l, h_l, r_l, ctrl = sess.run(None, {"images": x})
    ms = (time.perf_counter() - t0) * 1000.0
    res = format_autopilot_decision(
        model_name=model_name,
        steering_probs=softmax(s_l[0]),
        pedal_probs=softmax(p_l[0]),
        hazard_prob=sigmoid(float(h_l[0, 0])),
        risk_probs=softmax(r_l[0]),
        controls=(float(ctrl[0, 0]), float(ctrl[0, 1]), float(ctrl[0, 2])),
    )
    return res, ms


def main() -> None:
    st.set_page_config(
        page_title="Tesla-Style 8-Camera Autopilot Simulator",
        page_icon="🚗",
        layout="wide",
    )
    st.title("🚗 Tesla-Style 8-Camera Vision Decision Simulator")
    st.caption(
        "Unified 8-camera MobileNetV3-Small (~2.1M params, ~4.2 MB ONNX) trained across "
        "Argoverse 2, Yaak L2D, OpenScene/nuPlan, and CARLA with OpenRouter `pplx-decider-v1.3:free` distillation."
    )

    onnx_files = sorted(ARTIFACTS_DIR.glob("*.onnx")) if ARTIFACTS_DIR.exists() else []
    frames = load_frames()

    with st.sidebar:
        st.header("8-Camera Runtime")
        sess = None
        selected_model = None
        if onnx_files:
            default_idx = next(
                (i for i, p in enumerate(onnx_files) if "hybrid_fp16" in p.name),
                next((i for i, p in enumerate(onnx_files) if "fp16" in p.name), 0),
            )
            selected_model = st.selectbox(
                "8-Camera ONNX Model",
                onnx_files,
                index=default_idx,
                format_func=lambda p: f"{p.name} ({p.stat().st_size/1e6:.2f} MB)",
            )
            avail = ort.get_available_providers()
            cpu_idx = avail.index("CPUExecutionProvider") if "CPUExecutionProvider" in avail else 0
            provider = st.selectbox("Execution Provider", avail, index=cpu_idx)
            sess = load_session(str(selected_model), provider)
        else:
            st.info("8-camera ONNX models are training—showing ground-truth telemetry until export completes.")

        has_or_key = bool(os.getenv("OPENROUTER_API_KEY", "").strip())
        live_or = st.toggle(
            "Compare with live OpenRouter Decider",
            value=False,
            disabled=not has_or_key,
        )

        # Show benchmark scorecard if exported
        rep = load_report("tesla8_hybrid") or load_report("tesla8_distill")
        if rep:
            st.divider()
            st.subheader("Unified 8-Cam Scorecard")
            m = rep.get("onnx_fp16_cpu", {})
            st.markdown(
                f"- **Params:** `{rep.get('student_params', 0)/1e6:.2f}M`\n"
                f"- **Size:** `{m.get('size_mb', 0):.2f} MB` (FP16-wt ONNX)\n"
                f"- **8-Cam CPU:** `{m.get('cpu_median_ms_8cam', 0)} ms` (`{m.get('cpu_fps_8cam', 0)} FPS`)\n"
                f"- **GT Steering Acc:** `{m.get('gt_steer_acc', 0)*100:.1f}%`\n"
                f"- **GT Pedal Acc:** `{m.get('gt_pedal_acc', 0)*100:.1f}%`\n"
                f"- **Hazard Agreement:** `{m.get('teacher_hazard_agreement', 0)*100:.1f}%`"
            )

    tab_sim, tab_upload = st.tabs(["🌐 8-Camera 360° Surround Replay", "📤 Upload Road Photo"])

    with tab_sim:
        if not frames:
            st.warning("No unified 8-camera frames found in `data/unified_8cam/manifest.jsonl`.")
        else:
            c_split, c_ds, c_rand = st.columns([1.4, 2.2, 1.0])
            split_choice = c_split.radio(
                "Split", ["test", "train", "all"], horizontal=True, index=0
            )
            ds_options = ["All Datasets"] + sorted({f["dataset"] for f in frames})
            ds_choice = c_ds.selectbox(
                "Driving Domain",
                ds_options,
                format_func=lambda d: DATASET_DISPLAY.get(d, d),
            )

            subset = [
                f
                for f in frames
                if (split_choice == "all" or f["split"] == split_choice)
                and (ds_choice == "All Datasets" or f["dataset"] == ds_choice)
            ]
            if not subset:
                subset = frames

            if "t8_idx" not in st.session_state:
                st.session_state.t8_idx = 0
            if st.session_state.t8_idx >= len(subset):
                st.session_state.t8_idx = 0

            with c_rand:
                st.write("")
                st.write("")
                if st.button("🎲 Random Scene", use_container_width=True):
                    st.session_state.t8_idx = random.randrange(len(subset))

            idx = st.slider(
                f"Synchronized 8-Camera Frame ({len(subset)} scenes)",
                0,
                max(0, len(subset) - 1),
                st.session_state.t8_idx,
            )
            st.session_state.t8_idx = idx
            rec = subset[idx]

            cam_imgs = {
                cam: Image.open(PROJECT_ROOT / rec["cameras"][cam]).convert("RGB")
                for cam in TESLA_8_CAMERAS
            }

            res = None
            ms = 0.0
            if sess is not None and selected_model is not None:
                res, ms = run_onnx_8cam(sess, selected_model.name, cam_imgs)

            st.caption(
                f"**Scene:** `{rec['id']}` | **Domain:** {DATASET_DISPLAY.get(rec['dataset'], rec['dataset'])} | "
                f"**Speed:** `{rec['speed_kmh']:.1f} km/h`"
            )

            # Row 1: Forward Arc (Front-Left | Front-Center | Front-Right)
            r1c1, r1c2, r1c3 = st.columns([1, 1.35, 1])
            r1c1.image(cam_imgs["front_left"], caption="Front-Left Pillar", use_container_width=True)
            r1c2.image(cam_imgs["front_center"], caption="FRONT CENTER (Main)", use_container_width=True)
            r1c3.image(cam_imgs["front_right"], caption="Front-Right Pillar", use_container_width=True)

            # Row 2: Side-Left | Tesla Autopilot Steering + Pedal HUD | Side-Right
            r2c1, r2c2, r2c3 = st.columns([1, 1.35, 1])
            r2c1.image(cam_imgs["side_left"], caption="Left Side Repeater", use_container_width=True)
            r2c3.image(cam_imgs["side_right"], caption="Right Side Repeater", use_container_width=True)

            with r2c2:
                if res is not None:
                    ans = res["answers"]
                    ctrl = res["controls"]
                    st.markdown(
                        f"**8-Cam ONNX Student** (`{ms:.2f} ms` CPU · `{1000.0/max(ms,0.01):.0f} FPS`)"
                    )
                    st.markdown(
                        render_steering_wheel_svg(ctrl["steer"], rec["gt_steer"]),
                        unsafe_allow_html=True,
                    )
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Steering", ans["steering"]["choice"], delta=f"GT: {rec['gt_steering']}")
                    m2.metric("Pedal", ans["pedal"]["choice"], delta=f"GT: {rec['gt_pedal']}")
                    m3.metric(
                        "Hazard",
                        f"{ans['hazard']['noul']*100:.0f}%",
                        delta=f"Risk {ans['risk']['score']:.2f}/2",
                        delta_color="off",
                    )
                    p1, p2 = st.columns(2)
                    p1.caption(f"Throttle: {ctrl['throttle']*100:.0f}% (GT {rec['gt_throttle']*100:.0f}%)")
                    p1.progress(min(1.0, max(0.0, ctrl["throttle"])))
                    p2.caption(f"Brake: {ctrl['brake']*100:.0f}% (GT {rec['gt_brake']*100:.0f}%)")
                    p2.progress(min(1.0, max(0.0, ctrl["brake"])))
                else:
                    st.markdown(
                        render_steering_wheel_svg(rec["gt_steer"]),
                        unsafe_allow_html=True,
                    )
                    st.info(
                        f"GT Steering: `{rec['gt_steering']}` (`{rec['gt_steer']:+.2f}`) | "
                        f"GT Pedal: `{rec['gt_pedal']}`"
                    )

            # Row 3: Rear Arc (Rear-Left | Rear-Center | Rear-Right)
            r3c1, r3c2, r3c3 = st.columns([1, 1.35, 1])
            r3c1.image(cam_imgs["rear_left"], caption="Rear-Left", use_container_width=True)
            r3c2.image(cam_imgs["rear_center"], caption="REAR CENTER", use_container_width=True)
            r3c3.image(cam_imgs["rear_right"], caption="Rear-Right", use_container_width=True)

            # Teacher comparison & raw JSON below the 360° ring
            if "teacher_steering_choice" in rec:
                st.info(
                    f"**Cached Teacher (`{rec.get('teacher_model', 'openrouter')}`):** "
                    f"Steering=`{rec['teacher_steering_choice']}` | "
                    f"Pedal=`{rec['teacher_pedal_choice']}` | "
                    f"Hazard=`{rec['teacher_hazard_prob']*100:.0f}%` | "
                    f"Risk=`{rec['teacher_risk_score']:.2f}/2`"
                )

            if live_or:
                with st.spinner("Calling OpenRouter Decisions API on all 8 cameras..."):
                    headers = {
                        "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY', '').strip()}",
                        "Content-Type": "application/json",
                    }
                    url = os.getenv("OPENROUTER_DECISIONS_URL", "https://openrouter.ai/api/alpha/decisions")
                    model_id = os.getenv("OPENROUTER_MODEL", "perplexity/pplx-decider-v1.3:free")
                    with httpx.Client(headers=headers, timeout=60.0) as client:
                        raw, t_ms = query_openrouter_8cam(
                            client, url, model_id, rec, build_driving_questions()
                        )
                    parsed = parse_decision_answers(raw)
                    st.success(
                        f"**Live OpenRouter (`{model_id}`, {t_ms:.0f} ms):** "
                        f"Steering=`{parsed['teacher_steering_choice']}` | "
                        f"Pedal=`{parsed['teacher_pedal_choice']}` | "
                        f"Hazard=`{parsed['teacher_hazard_prob']*100:.0f}%` | "
                        f"Risk=`{parsed['teacher_risk_score']:.2f}/2`"
                    )

            if res is not None:
                with st.expander("Detailed Steering/Pedal Probabilities & Raw JSON"):
                    st.json(res)

    with tab_upload:
        up = st.file_uploader(
            "Upload a front road / dashcam photo (JPG, PNG, WebP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if up is not None:
            img = Image.open(up).convert("RGB")
            st.image(img, caption=up.name, width=520)
            if sess is not None and selected_model is not None:
                res, ms = run_onnx_8cam(
                    sess, selected_model.name, {c: img for c in TESLA_8_CAMERAS}
                )
                st.markdown(
                    render_steering_wheel_svg(res["controls"]["steer"]),
                    unsafe_allow_html=True,
                )
                st.json({**res, "cpu_latency_ms": round(ms, 2)})
            else:
                st.info("Wait for 8-camera ONNX training to finish to classify uploaded photos.")


if __name__ == "__main__":
    main()
