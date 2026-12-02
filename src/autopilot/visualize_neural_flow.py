"""Generate a real-activation Neural Network Layer-Flow GIF & interactive HTML visualizer.

Runs real sequential forward passes of the trained TeslaFSDv2Model on a dynamic
48-frame NYC Manhattan driving sequence, extracts genuine intermediate CNN feature
maps (Stem, Mid, Deep), the 256-dim GRU temporal memory state, and predicted
8-waypoint + Pure Pursuit outputs, and exports:
  1. docs/assets/neural_flow_fsd_v2.gif  (animated README visual)
  2. docs/neural_visualizer.html         (standalone interactive Canvas web app)
"""

from __future__ import annotations

import base64
import io
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from autopilot.fsd_v2_model import (
    FSD_IMG_H,
    FSD_IMG_W,
    FSD_V2_CAMERAS,
    GRU_HIDDEN_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TeslaFSDv2Model,
    encode_ego_state,
)
from autopilot.sim_server import AutopilotEngine

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/HelveticaNeue.ttc",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def turbo_colormap(x: np.ndarray) -> np.ndarray:
    """Fast perceptually rich cyan->blue->amber->crimson activation colormap (0..1 -> uint8 RGB)."""
    v = np.clip(x, 0.0, 1.0)
    # Dark obsidian -> deep electric blue -> cyan -> bright gold -> warm coral
    r = np.clip(1.6 * np.maximum(0.0, v - 0.42) + 0.15 * v, 0.0, 1.0)
    g = np.clip(np.sin(v * math.pi * 0.92) * 0.95 + 0.06, 0.0, 1.0)
    b = np.clip(0.92 * np.exp(-((v - 0.38) ** 2) / 0.12) + 0.14 * (1.0 - v), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def feat_map_to_rgb(fmap: np.ndarray, out_w: int, out_h: int) -> Image.Image:
    """Convert [C, H, W] activation tensor to crisp colormapped PIL Image."""
    energy = np.mean(np.abs(fmap), axis=0)
    lo, hi = np.percentile(energy, 8), np.percentile(energy, 98)
    norm = (energy - lo) / max(hi - lo, 1e-5)
    rgb = turbo_colormap(norm)
    return Image.fromarray(rgb).resize((out_w, out_h), Image.Resampling.BILINEAR)


def blend_cam_heatmap(cam_img: Image.Image, fmap: np.ndarray, out_w: int, out_h: int, alpha: float = 0.58) -> Image.Image:
    base = cam_img.resize((out_w, out_h), Image.Resampling.BILINEAR).convert("RGB")
    heat = feat_map_to_rgb(fmap, out_w, out_h)
    return Image.blend(base, heat, alpha)


def img_to_b64(img: Image.Image, quality: int = 80) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_sequence_traces(
    manifest_path: Path,
    ckpt_path: Path,
    start_idx: int = 1404,
    num_frames: int = 44,
) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clip = rows[start_idx : start_idx + num_frames]

    model = TeslaFSDv2Model(pretrained=False)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    taps: dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def _hook(_mod, _inp, out):
            taps[name] = out.detach().cpu()

        return _hook

    h_stem = model.features[0].register_forward_hook(make_hook("stem"))
    h_mid = model.features[4].register_forward_hook(make_hook("mid"))
    h_deep = model.features[12].register_forward_hook(make_hook("deep"))
    h_cam = model.vis_proj.register_forward_hook(make_hook("cam_proj"))
    h_ego = model.ego_proj.register_forward_hook(make_hook("ego_emb"))

    tf = transforms.Compose(
        [
            transforms.Resize((FSD_IMG_H, FSD_IMG_W)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    h = torch.zeros(1, GRU_HIDDEN_DIM, dtype=torch.float32)
    traces: list[dict[str, Any]] = []

    with torch.no_grad():
        for i, rec in enumerate(clip):
            raw_cams: dict[str, Image.Image] = {}
            tensors = []
            for cname in FSD_V2_CAMERAS:
                img = Image.open(PROJECT_ROOT / rec["cameras"][cname]).convert("RGB")
                raw_cams[cname] = img
                tensors.append(tf(img))
            x = torch.stack(tensors, dim=0).unsqueeze(0)  # [1, 4, 3, H, W]
            ego_list = encode_ego_state(
                rec["speed_kmh"], rec["nav_cmd"], rec["prev_steer"], rec["yaw_rate_dps"]
            )
            ego = torch.tensor([ego_list], dtype=torch.float32)

            wps, tgt_spd, haz_l, aux_ctrl, h_next = model(x, ego, h)
            h = h_next

            wps_np = wps[0].numpy()
            tgt_mps = float(tgt_spd[0, 0].item())
            haz_prob = float(torch.sigmoid(haz_l[0, 0]).item())
            aux = (
                float(aux_ctrl[0, 0].item()),
                float(aux_ctrl[0, 1].item()),
                float(aux_ctrl[0, 2].item()),
            )
            steer, thr, brk = AutopilotEngine._pure_pursuit_and_pid(
                float(rec["speed_kmh"]),
                wps_np,
                tgt_mps,
                haz_prob,
                aux,
                red_light=bool(rec.get("red_light", False)),
            )

            # Taps have shape [4, C, H, W] for the 4 batched cameras; index 0 = front_wide
            stem_fw = taps["stem"][0].numpy()
            mid_fw = taps["mid"][0].numpy()
            deep_fw = taps["deep"][0].numpy()
            cam_vec = taps["cam_proj"][0].numpy()  # [256]
            ego_vec = taps["ego_emb"][0].numpy()  # [64]
            gru_vec = h[0].numpy()  # [256]

            traces.append(
                {
                    "idx": i,
                    "frame": rec["frame"],
                    "speed_kmh": float(rec["speed_kmh"]),
                    "nav_cmd": int(rec["nav_cmd"]),
                    "prev_steer": float(rec["prev_steer"]),
                    "yaw_rate_dps": float(rec["yaw_rate_dps"]),
                    "red_light": bool(rec.get("red_light", False)),
                    "gt_waypoints": rec["waypoints"],
                    "pred_waypoints": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in wps_np],
                    "target_speed_kmh": round(tgt_mps * 3.6, 1),
                    "hazard_prob": round(haz_prob, 3),
                    "aux_ctrl": [round(v, 3) for v in aux],
                    "controls": {"steer": round(steer, 3), "throttle": round(thr, 3), "brake": round(brk, 3)},
                    "raw_cams": raw_cams,
                    "stem_fw": stem_fw,
                    "mid_fw": mid_fw,
                    "deep_fw": deep_fw,
                    "cam_vec": cam_vec,
                    "ego_vec": ego_vec,
                    "gru_vec": gru_vec,
                    "ego_raw": ego_list,
                }
            )

    h_stem.remove()
    h_mid.remove()
    h_deep.remove()
    h_cam.remove()
    h_ego.remove()
    return traces


def draw_rounded_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    radius: int = 12,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def draw_flow_arrow(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    phase: float,
    color: tuple[int, int, int] = (56, 189, 248),
) -> None:
    # Subtle guide wire
    draw.line([(x0, y0), (x1, y1)], fill=(38, 56, 82), width=2)
    # Animated glowing signal packet traveling along the wire
    t = phase % 1.0
    px = int(x0 + (x1 - x0) * t)
    py = int(y0 + (y1 - y0) * t)
    tx = int(x0 + (x1 - x0) * max(0.0, t - 0.22))
    ty = int(y0 + (y1 - y0) * max(0.0, t - 0.22))
    draw.line([(tx, ty), (px, py)], fill=color, width=3)
    draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(224, 242, 254), outline=color)
    # Arrow head
    draw.polygon([(x1, y1), (x1 - 7, y1 - 4), (x1 - 7, y1 + 4)], fill=color)


def render_neural_frame(tr: dict[str, Any], total_frames: int) -> Image.Image:
    W, H = 1200, 640
    img = Image.new("RGB", (W, H), (9, 13, 22))
    draw = ImageDraw.Draw(img)

    f_title = load_font(20, bold=True)
    f_sub = load_font(11, bold=False)
    f_hdr = load_font(13, bold=True)
    f_tiny = load_font(10, bold=False)
    f_big = load_font(22, bold=True)

    # Subtle grid background
    for gx in range(0, W, 40):
        draw.line([(gx, 0), (gx, H)], fill=(15, 22, 36), width=1)
    for gy in range(0, H, 40):
        draw.line([(0, gy), (W, gy)], fill=(15, 22, 36), width=1)

    # Header bar
    draw.rectangle([(0, 0), (W, 54)], fill=(13, 20, 34))
    draw.line([(0, 54), (W, 54)], fill=(34, 54, 84), width=1)
    draw.text((20, 10), "TESLA FSD v2 — LIVE NEURAL LAYER ACTIVATION FLOW", fill=(241, 245, 249), font=f_title)
    draw.text(
        (20, 35),
        "Real Forward-Pass Activations · MobileNetV3-Small (4-Cam) + Ego MLP + 256-d GRUCell -> 8-WP Pure Pursuit (4.07 MB · 3.53 ms CPU)",
        fill=(148, 163, 184),
        font=f_sub,
    )
    nav_txt = {-1: "LEFT TURN", 0: "STRAIGHT", 1: "RIGHT TURN"}.get(tr["nav_cmd"], "STRAIGHT")
    badge_col = (239, 68, 68) if tr["hazard_prob"] > 0.6 else (16, 185, 129)
    draw_rounded_panel(draw, (W - 228, 11, W - 16, 43), (18, 28, 46), badge_col, radius=8, width=2)
    draw.text(
        (W - 216, 20),
        f"FRAME {tr['idx']+1:02d}/{total_frames} · {nav_txt}",
        fill=(226, 232, 240),
        font=f_hdr,
    )

    phase = (tr["idx"] * 0.22) % 1.0

    # =========================================================================
    # COLUMN 1: INPUT LAYER (4 Synced Cameras + 6-d Ego State)
    # =========================================================================
    draw_rounded_panel(draw, (18, 70, 294, 622), (14, 21, 35), (38, 58, 90), radius=12)
    draw.text((30, 80), "1. INPUT TENSORS", fill=(56, 189, 248), font=f_hdr)
    draw.text((30, 97), "4x 224x168 Synced Cams + Ego [6]", fill=(148, 163, 184), font=f_tiny)

    cam_labels = [
        ("front_wide", "FRONT WIDE"),
        ("front_main", "FRONT MAIN"),
        ("left_pillar", "LEFT PILLAR"),
        ("right_pillar", "RIGHT PILLAR"),
    ]
    cw, ch = 122, 92
    positions = [(30, 118), (160, 118), (30, 226), (160, 226)]
    for (cname, lbl), (cx, cy) in zip(cam_labels, positions):
        thumb = tr["raw_cams"][cname].resize((cw, ch), Image.Resampling.BILINEAR)
        img.paste(thumb, (cx, cy))
        draw.rectangle([(cx, cy), (cx + cw, cy + ch)], outline=(56, 189, 248), width=1)
        draw.rectangle([(cx, cy + ch - 16), (cx + cw, cy + ch)], fill=(9, 13, 22))
        draw.text((cx + 5, cy + ch - 14), lbl, fill=(186, 230, 253), font=f_tiny)

    # 6-dim Ego/Nav Vector Box
    draw_rounded_panel(draw, (30, 336, 282, 606), (11, 17, 29), (45, 70, 105), radius=8)
    draw.text((40, 345), "EGO & ROUTE VECTOR  [1, 6]", fill=(125, 211, 252), font=f_hdr)
    ego_names = [
        ("Speed", f"{tr['speed_kmh']:.1f} km/h", min(1.0, tr["speed_kmh"] / 55.0), (56, 189, 248)),
        ("Nav Left", f"{int(tr['nav_cmd'] == -1)}", 1.0 if tr["nav_cmd"] == -1 else 0.0, (167, 139, 250)),
        ("Nav Str.", f"{int(tr['nav_cmd'] == 0)}", 1.0 if tr["nav_cmd"] == 0 else 0.0, (52, 211, 153)),
        ("Nav Right", f"{int(tr['nav_cmd'] == 1)}", 1.0 if tr["nav_cmd"] == 1 else 0.0, (251, 191, 36)),
        ("Prev Steer", f"{tr['prev_steer']:+.2f}", abs(tr["prev_steer"]), (244, 114, 182)),
        ("Yaw Rate", f"{tr['yaw_rate_dps']:+.1f}°/s", min(1.0, abs(tr["yaw_rate_dps"]) / 35.0), (96, 165, 250)),
    ]
    for idx_e, (en, val_s, frac, col) in enumerate(ego_names):
        ey = 374 + idx_e * 37
        draw.text((40, ey), en, fill=(203, 213, 225), font=f_tiny)
        draw.text((202, ey), val_s, fill=(241, 245, 249), font=f_tiny)
        bx0, bx1 = 40, 268
        draw.rounded_rectangle((bx0, ey + 15, bx1, ey + 24), radius=4, fill=(24, 34, 52))
        fw = int((bx1 - bx0) * max(0.03, min(1.0, frac)))
        draw.rounded_rectangle((bx0, ey + 15, bx0 + fw, ey + 24), radius=4, fill=col)

    # Arrows Col 1 -> Col 2 (route Ego wire cleanly through the gap y=469 between CNN & Projection!)
    draw_flow_arrow(draw, 294, 220, 330, 220, phase, (56, 189, 248))
    draw_flow_arrow(draw, 294, 469, 626, 469, (phase + 0.35) % 1.0, (167, 139, 250))

    # =========================================================================
    # COLUMN 2: SHARED CNN VISUAL CORTEX (Real MobileNetV3-Small Feature Maps)
    # =========================================================================
    draw_rounded_panel(draw, (330, 70, 590, 442), (14, 21, 35), (38, 58, 90), radius=12)
    draw.text((342, 80), "2. SHARED CNN BACKBONE", fill=(52, 211, 153), font=f_hdr)
    draw.text((342, 97), "MobileNetV3-Small (Weight-Shared)", fill=(148, 163, 184), font=f_tiny)

    stages = [
        ("Stage 0 · Stem (16ch · 84x112)", "Edges, Lane Lines & Curbs", tr["stem_fw"], 115),
        ("Stage 4 · Mid (40ch · 21x28)", "Crosswalks, Cars & Signals", tr["mid_fw"], 224),
        ("Stage 12 · Deep (576ch · 6x7)", "Drivable Space & Semantics", tr["deep_fw"], 333),
    ]
    for title_s, desc_s, fmap, sy in stages:
        ov = blend_cam_heatmap(tr["raw_cams"]["front_wide"], fmap, 114, 72, alpha=0.62)
        hm = feat_map_to_rgb(fmap, 114, 72)
        img.paste(ov, (342, sy + 16))
        img.paste(hm, (464, sy + 16))
        draw.rectangle([(342, sy + 16), (456, sy + 88)], outline=(52, 211, 153), width=1)
        draw.rectangle([(464, sy + 16), (578, sy + 88)], outline=(56, 189, 248), width=1)
        draw.text((342, sy), title_s, fill=(226, 232, 240), font=f_tiny)
        draw.text((342, sy + 92), desc_s, fill=(148, 163, 184), font=f_tiny)

    # Bottom summary pill under CNN
    draw_rounded_panel(draw, (330, 496, 590, 622), (14, 21, 35), (45, 65, 95), radius=12)
    draw.text((342, 506), "CROSS-VIEW PROJECTION", fill=(125, 211, 252), font=f_hdr)
    draw.text((342, 524), "4x 576-d -> [2304] -> Linear [256]", fill=(148, 163, 184), font=f_tiny)
    # Visualize live 256-d camera embedding as a crisp 32x8 heatmap strip!
    cvec = tr["cam_vec"].reshape(8, 32)
    c_norm = (cvec - np.percentile(cvec, 5)) / max(np.percentile(cvec, 95) - np.percentile(cvec, 5), 1e-5)
    c_img = Image.fromarray(turbo_colormap(c_norm)).resize((236, 56), Image.Resampling.NEAREST)
    img.paste(c_img, (342, 548))
    draw.rectangle([(342, 548), (578, 604)], outline=(56, 189, 248), width=1)

    # Arrow CNN -> Projection -> GRU
    draw_flow_arrow(draw, 460, 442, 460, 496, (phase + 0.15) % 1.0, (52, 211, 153))
    draw_flow_arrow(draw, 590, 558, 626, 360, (phase + 0.5) % 1.0, (56, 189, 248))

    # =========================================================================
    # COLUMN 3: TEMPORAL MEMORY (256-dim GRUCell + Fusion Nodes)
    # =========================================================================
    draw_rounded_panel(draw, (626, 70, 864, 622), (14, 21, 35), (56, 82, 132), radius=12)
    draw.text((638, 80), "3. TEMPORAL GRU MEMORY", fill=(167, 139, 250), font=f_hdr)
    draw.text((638, 97), "Fusion [256+64=320] -> GRUCell [256]", fill=(148, 163, 184), font=f_tiny)

    # 16x16 Glowing Neuron Activation Grid of actual GRU hidden state h_t!
    g_mat = tr["gru_vec"].reshape(16, 16)
    g_abs = np.abs(g_mat)
    g_hi = max(float(np.percentile(g_abs, 96)), 1e-4)
    gx0, gy0 = 642, 124
    cell = 13
    for r in range(16):
        for c in range(16):
            val = float(g_mat[r, c]) / g_hi
            mag = min(1.0, abs(val))
            if val >= 0:
                col = (
                    int(20 + 45 * mag),
                    int(34 + 190 * mag),
                    int(60 + 195 * mag),
                )
            else:
                col = (
                    int(34 + 210 * mag),
                    int(24 + 95 * mag),
                    int(50 + 140 * mag),
                )
            x_c = gx0 + c * cell
            y_c = gy0 + r * cell
            draw.rounded_rectangle((x_c + 1, y_c + 1, x_c + cell - 2, y_c + cell - 2), radius=2, fill=col)
    draw.rectangle([(gx0 - 2, gy0 - 2), (gx0 + 16 * cell + 2, gy0 + 16 * cell + 2)], outline=(167, 139, 250), width=1)
    draw.text((642, 340), "Live 256-d Hidden State h_t (16x16)", fill=(196, 181, 253), font=f_tiny)
    draw.text((642, 355), "+active (Cyan) · -active (Magenta)", fill=(148, 163, 184), font=f_tiny)

    # Recurrent Loop Diagram (h_{t-1} -> GRU -> h_t)
    draw_rounded_panel(draw, (640, 382, 850, 444), (18, 25, 44), (139, 92, 246), radius=8)
    draw.text((649, 391), "RECURRENT LOOP  h(t-1) -> h(t)", fill=(196, 181, 253), font=f_tiny)
    draw.text(
        (649, 409),
        f"||h_t||={float(np.linalg.norm(tr['gru_vec'])):.2f} | Active {int(np.sum(np.abs(tr['gru_vec']) > 0.25))}/256",
        fill=(226, 232, 240),
        font=f_tiny,
    )
    draw.text((649, 426), "Tracks velocity, yaw & turns", fill=(148, 163, 184), font=f_tiny)

    # Ego MLP activation strip (64-d)
    draw_rounded_panel(draw, (640, 460, 850, 540), (11, 17, 29), (45, 70, 105), radius=8)
    draw.text((650, 468), "EGO MLP EMBEDDING [64]", fill=(125, 211, 252), font=f_tiny)
    evec = tr["ego_vec"].reshape(4, 16)
    enorm = (evec - evec.min()) / max(evec.max() - evec.min(), 1e-5)
    e_img = Image.fromarray(turbo_colormap(enorm)).resize((190, 42), Image.Resampling.NEAREST)
    img.paste(e_img, (650, 488))
    draw.rectangle([(650, 488), (840, 530)], outline=(125, 211, 252), width=1)

    # Multi-head decoder fan-out box
    draw_rounded_panel(draw, (640, 554, 850, 610), (11, 17, 29), (56, 189, 248), radius=8)
    draw.text((649, 562), "4 PARALLEL OUTPUT HEADS", fill=(56, 189, 248), font=f_tiny)
    draw.text((649, 578), "• Waypoints [8x2] · Speed [1]", fill=(203, 213, 225), font=f_tiny)
    draw.text((649, 593), "• Hazard [1] · Aux Ctrl [3]", fill=(203, 213, 225), font=f_tiny)

    # Arrows Col 3 -> Col 4
    draw_flow_arrow(draw, 864, 220, 900, 220, (phase + 0.65) % 1.0, (56, 189, 248))
    draw_flow_arrow(draw, 864, 480, 900, 480, (phase + 0.80) % 1.0, (251, 191, 36))

    # =========================================================================
    # COLUMN 4: OUTPUTS & PURE PURSUIT CONTROL (BEV Waypoints + Actuators)
    # =========================================================================
    draw_rounded_panel(draw, (900, 70, 1182, 622), (14, 21, 35), (38, 58, 90), radius=12)
    draw.text((912, 80), "4. OUTPUT HEADS & CONTROL", fill=(251, 191, 36), font=f_hdr)
    draw.text((912, 97), "8-Waypoint BEV -> Pure Pursuit PID", fill=(148, 163, 184), font=f_tiny)

    # Bird's-Eye-View (BEV) 8-Waypoint Plot
    bx0, by0, bx1, by1 = 914, 118, 1168, 364
    draw_rounded_panel(draw, (bx0, by0, bx1, by1), (9, 14, 24), (45, 70, 105), radius=10)
    cx_bev = (bx0 + bx1) // 2
    cy_ego = by1 - 24

    # Road lane guide lines (+/- 1.65 m lane width)
    px_per_m_x = 12.0
    px_per_m_z = 6.8
    for lane_m in (-1.65, 1.65):
        lx = int(cx_bev + lane_m * px_per_m_x)
        for dy in range(by0 + 12, by1 - 12, 16):
            draw.line([(lx, dy), (lx, min(dy + 8, by1 - 12))], fill=(35, 52, 78), width=1)
    draw.line([(cx_bev, by0 + 10), (cx_bev, by1 - 10)], fill=(25, 38, 58), width=1)
    for dist_m in (10, 20, 30):
        gy = int(cy_ego - dist_m * px_per_m_z)
        draw.line([(bx0 + 8, gy), (bx1 - 8, gy)], fill=(22, 33, 52), width=1)
        draw.text((bx0 + 10, gy - 12), f"{dist_m}m", fill=(100, 116, 139), font=f_tiny)

    # Ground-truth waypoints (subtle green dashed)
    gt_pts = [(cx_bev, cy_ego)]
    for wp in tr["gt_waypoints"]:
        wx = int(max(bx0 + 6, min(bx1 - 6, cx_bev + wp[0] * px_per_m_x)))
        wy = int(max(by0 + 6, min(by1 - 6, cy_ego - wp[1] * px_per_m_z)))
        gt_pts.append((wx, wy))
    for k in range(len(gt_pts) - 1):
        draw.line([gt_pts[k], gt_pts[k + 1]], fill=(52, 211, 153), width=2)

    # Predicted 8 waypoints (glowing Tesla blue/amber!)
    pred_col = (245, 158, 11) if tr["hazard_prob"] > 0.55 else (56, 189, 248)
    pr_pts = [(cx_bev, cy_ego)]
    for wp in tr["pred_waypoints"]:
        wx = int(max(bx0 + 6, min(bx1 - 6, cx_bev + wp[0] * px_per_m_x)))
        wy = int(max(by0 + 6, min(by1 - 6, cy_ego - wp[1] * px_per_m_z)))
        pr_pts.append((wx, wy))
    for k in range(len(pr_pts) - 1):
        draw.line([pr_pts[k], pr_pts[k + 1]], fill=pred_col, width=4)
    for wx, wy in pr_pts[1:]:
        draw.ellipse((wx - 4, wy - 4, wx + 4, wy + 4), fill=(240, 249, 255), outline=pred_col, width=2)

    # Ego Tesla Model Y marker
    draw.rounded_rectangle((cx_bev - 9, cy_ego - 12, cx_bev + 9, cy_ego + 12), radius=4, fill=(226, 232, 240), outline=(56, 189, 248), width=2)
    draw.text((bx0 + 8, by0 + 6), "BEV 8-WP (Cyan=Pred · Green=GT)", fill=(186, 230, 253), font=f_tiny)

    # Target Speed & Hazard Cards
    draw_rounded_panel(draw, (914, 376, 1036, 444), (11, 17, 29), (45, 70, 105), radius=8)
    draw.text((924, 383), "TARGET SPEED", fill=(148, 163, 184), font=f_tiny)
    draw.text((924, 404), f"{tr['target_speed_kmh']:.1f}", fill=(56, 189, 248), font=f_big)
    draw.text((986, 413), "km/h", fill=(148, 163, 184), font=f_tiny)

    haz_c = (239, 68, 68) if tr["hazard_prob"] > 0.55 else (16, 185, 129)
    draw_rounded_panel(draw, (1046, 376, 1168, 444), (11, 17, 29), haz_c, radius=8, width=2 if tr["hazard_prob"] > 0.55 else 1)
    draw.text((1056, 383), "HAZARD PROB", fill=(148, 163, 184), font=f_tiny)
    draw.text((1056, 404), f"{tr['hazard_prob']*100:.0f}%", fill=haz_c, font=f_big)

    # Pure Pursuit Actuator Output Panel
    draw_rounded_panel(draw, (914, 456, 1168, 610), (11, 17, 29), (56, 189, 248), radius=8)
    draw.text((926, 464), "FINAL VEHICLE ACTUATION", fill=(251, 191, 36), font=f_hdr)

    steer = tr["controls"]["steer"]
    thr = tr["controls"]["throttle"]
    brk = tr["controls"]["brake"]

    # Mini Steering Wheel dial
    wcx, wcy, wr = 958, 542, 34
    draw.ellipse((wcx - wr, wcy - wr, wcx + wr, wcy + wr), outline=(148, 163, 184), width=4)
    ang = steer * math.radians(110.0)
    sx = wcx + int(math.sin(ang) * (wr - 4))
    sy = wcy - int(math.cos(ang) * (wr - 4))
    draw.line([(wcx, wcy), (sx, sy)], fill=(56, 189, 248), width=4)
    draw.ellipse((wcx - 5, wcy - 5, wcx + 5, wcy + 5), fill=(241, 245, 249))
    draw.text((wcx - 26, wcy + 40), f"STR {steer:+.2f}", fill=(226, 232, 240), font=f_tiny)

    # Throttle & Brake bars
    bars = [
        ("THROTTLE", thr, (34, 197, 94), 498),
        ("BRAKE", brk, (239, 68, 68), 544),
    ]
    for blbl, bval, bcol, by in bars:
        draw.text((1012, by), f"{blbl}  {bval*100:.0f}%", fill=(203, 213, 225), font=f_tiny)
        draw.rounded_rectangle((1012, by + 16, 1156, by + 30), radius=5, fill=(24, 34, 52))
        bw = int(144 * max(0.0, min(1.0, bval)))
        if bw > 2:
            draw.rounded_rectangle((1012, by + 16, 1012 + bw, by + 30), radius=5, fill=bcol)

    status_s = "RED LIGHT STOP" if tr["red_light"] else ("CURVE TRACKING" if abs(steer) > 0.14 else "LANE CRUISE")
    draw.text((1012, 586), f"MODE: {status_s}", fill=(125, 211, 252), font=f_tiny)

    return img


def build_interactive_html(traces: list[dict[str, Any]], out_html: Path) -> None:
    """Export standalone zero-dependency interactive neural-layer flow visualizer."""
    compact_frames: list[dict[str, Any]] = []
    for tr in traces:
        compact_frames.append(
            {
                "idx": tr["idx"],
                "frame": tr["frame"],
                "speed_kmh": tr["speed_kmh"],
                "nav_cmd": tr["nav_cmd"],
                "prev_steer": tr["prev_steer"],
                "yaw_rate_dps": tr["yaw_rate_dps"],
                "red_light": tr["red_light"],
                "target_speed_kmh": tr["target_speed_kmh"],
                "hazard_prob": tr["hazard_prob"],
                "controls": tr["controls"],
                "pred_waypoints": tr["pred_waypoints"],
                "gt_waypoints": tr["gt_waypoints"],
                "cams": {
                    c: img_to_b64(tr["raw_cams"][c].resize((140, 105), Image.Resampling.BILINEAR), quality=74)
                    for c in FSD_V2_CAMERAS
                },
                "stem_img": img_to_b64(blend_cam_heatmap(tr["raw_cams"]["front_wide"], tr["stem_fw"], 140, 105, 0.60), quality=76),
                "mid_img": img_to_b64(blend_cam_heatmap(tr["raw_cams"]["front_wide"], tr["mid_fw"], 140, 105, 0.62), quality=76),
                "deep_img": img_to_b64(feat_map_to_rgb(tr["deep_fw"], 140, 105), quality=78),
                # Quantize 256-d GRU & 64-d Ego vectors to 2 decimals for compact inline JSON
                "gru": [round(float(v), 2) for v in tr["gru_vec"]],
                "cam_emb": [round(float(v), 2) for v in tr["cam_vec"][:64]],
                "ego_emb": [round(float(v), 2) for v in tr["ego_vec"]],
            }
        )

    data_json = json.dumps(compact_frames, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Tesla FSD v2 — Interactive Neural Layer Flow Visualizer</title>
<style>
  :root {{
    --bg: #080d18; --panel: #0f1728; --border: #223556;
    --cyan: #38bdf8; --emerald: #34d399; --violet: #a78bfa; --amber: #fbbf24; --red: #ef4444;
    --text: #e2e8f0; --muted: #94a3b8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif; }}
  body {{ background: var(--bg); color: var(--text); padding: 18px 22px; min-height: 100vh; }}
  header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }}
  h1 {{ font-size: 20px; letter-spacing: 0.4px; color: #f8fafc; }}
  .sub {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
  .controls {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  button {{ background: #16223b; color: var(--text); border: 1px solid #334e7d; border-radius: 8px; padding: 7px 14px; font-size: 12px; font-weight: 600; cursor: pointer; transition: 0.15s; }}
  button:hover {{ border-color: var(--cyan); color: #fff; background: #1d2e50; }}
  button.primary {{ background: #0284c7; border-color: var(--cyan); color: #fff; }}
  input[type=range] {{ width: 220px; accent-color: var(--cyan); }}
  .stage-grid {{ display: grid; grid-template-columns: 1.05fr 1.0fr 0.95fr 1.1fr; gap: 14px; position: relative; }}
  @media (max-width: 1180px) {{ .stage-grid {{ grid-template-columns: 1fr 1fr; }} }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 14px; position: relative; transition: border-color 0.2s; }}
  .card:hover {{ border-color: var(--cyan); }}
  .card h2 {{ font-size: 13px; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 4px; display: flex; justify-content: space-between; }}
  .tag {{ font-size: 10px; padding: 2px 7px; border-radius: 99px; background: #17253f; color: var(--muted); font-weight: 600; }}
  .cam-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }}
  .cam-box {{ position: relative; border-radius: 8px; overflow: hidden; border: 1px solid #294169; }}
  .cam-box img {{ width: 100%; display: block; }}
  .cam-lbl {{ position: absolute; bottom: 0; left: 0; right: 0; background: rgba(8,13,24,0.78); font-size: 10px; padding: 2px 6px; color: #bae6fd; }}
  .bar-row {{ margin-top: 8px; }}
  .bar-lbl {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-bottom: 3px; }}
  .bar-track {{ height: 8px; background: #18233a; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; transition: width 0.12s linear; }}
  .feat-item {{ margin-top: 10px; background: #0b1120; border: 1px solid #1e3150; border-radius: 10px; padding: 8px; cursor: pointer; }}
  .feat-item:hover {{ border-color: var(--emerald); }}
  .feat-row {{ display: flex; align-items: center; gap: 10px; margin-top: 5px; }}
  .feat-row img {{ width: 112px; height: 84px; border-radius: 6px; border: 1px solid #274066; }}
  .feat-meta {{ font-size: 11px; color: var(--muted); line-height: 1.45; }}
  .feat-meta strong {{ color: #e2e8f0; display: block; margin-bottom: 2px; }}
  canvas {{ width: 100%; display: block; border-radius: 10px; background: #090e1a; border: 1px solid #1e3150; }}
  .metrics-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }}
  .metric-box {{ background: #0b1120; border: 1px solid #1e3150; border-radius: 10px; padding: 9px; }}
  .metric-box .k {{ font-size: 10px; color: var(--muted); text-transform: uppercase; }}
  .metric-box .v {{ font-size: 22px; font-weight: 700; margin-top: 2px; }}
  .inspector {{ margin-top: 14px; background: #0c1424; border: 1px solid var(--border); border-radius: 12px; padding: 12px 16px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; font-size: 12px; }}
  .flow-banner {{ margin-bottom: 12px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Tesla FSD v2 — Interactive Neural Layer Flow Visualizer</h1>
    <div class="sub">Real PyTorch/ONNX forward-pass activations · 4-Cam MobileNetV3-Small + 6-d Ego MLP + 256-d GRUCell &rarr; 8-Waypoint Pure Pursuit (2.015M params · 4.07 MB · 3.53 ms CPU)</div>
  </div>
  <div class="controls">
    <button id="playBtn" class="primary">Pause</button>
    <input id="scrubber" type="range" min="0" max="{len(compact_frames)-1}" value="0" />
    <span id="frameLbl" style="font-size:12px;font-variant-numeric:tabular-nums;min-width:85px;">Frame 01/{len(compact_frames)}</span>
    <button onclick="jumpScenario('cruise')">Cruise</button>
    <button onclick="jumpScenario('turn')">Turn</button>
    <button onclick="jumpScenario('hazard')">Hazard/Stop</button>
  </div>
</header>

<div class="flow-banner">
  <canvas id="flowCanvas" width="1280" height="72"></canvas>
</div>

<div class="stage-grid">
  <!-- Stage 1: Inputs -->
  <div class="card" onclick="inspect('input')">
    <h2 style="color:var(--cyan)">1. Sensor &amp; Ego Inputs <span class="tag">[1,4,3,168,224] + [1,6]</span></h2>
    <div class="cam-grid">
      <div class="cam-box"><img id="cam_front_wide" /><div class="cam-lbl">FRONT WIDE</div></div>
      <div class="cam-box"><img id="cam_front_main" /><div class="cam-lbl">FRONT MAIN</div></div>
      <div class="cam-box"><img id="cam_left_pillar" /><div class="cam-lbl">LEFT PILLAR</div></div>
      <div class="cam-box"><img id="cam_right_pillar" /><div class="cam-lbl">RIGHT PILLAR</div></div>
    </div>
    <div style="margin-top:12px;font-size:11px;color:#7dd3fc;font-weight:700;">EGO &amp; ROUTE STATE VECTOR</div>
    <div id="egoBars"></div>
  </div>

  <!-- Stage 2: CNN Backbone -->
  <div class="card" onclick="inspect('cnn')">
    <h2 style="color:var(--emerald)">2. Visual Cortex CNN <span class="tag">MobileNetV3-Small</span></h2>
    <div class="feat-item" onclick="event.stopPropagation();inspect('stem')">
      <div style="font-size:11px;color:#6ee7b7;font-weight:600;">Stage 0 · Stem Conv (3&rarr;16ch, 84&times;112)</div>
      <div class="feat-row"><img id="img_stem" /><div class="feat-meta"><strong>Low-Level Geometry</strong>Detects yellow double lines, white lane dashes, curbs &amp; high-contrast edges.</div></div>
    </div>
    <div class="feat-item" onclick="event.stopPropagation();inspect('mid')">
      <div style="font-size:11px;color:#38bdf8;font-weight:600;">Stage 4 · Inverted Residual (40ch, 21&times;28)</div>
      <div class="feat-row"><img id="img_mid" /><div class="feat-meta"><strong>Mid-Level Semantics</strong>Highlights crosswalk stripes, vehicles, MTA buses &amp; intersection geometry.</div></div>
    </div>
    <div class="feat-item" onclick="event.stopPropagation();inspect('deep')">
      <div style="font-size:11px;color:#a78bfa;font-weight:600;">Stage 12 · Deep Conv (576ch, 6&times;7)</div>
      <div class="feat-row"><img id="img_deep" /><div class="feat-meta"><strong>Global Scene Context</strong>Pooled across all 4 cameras &rarr; <code>[2304]</code> &rarr; projected to <code>[256]</code>.</div></div>
    </div>
  </div>

  <!-- Stage 3: Temporal GRU -->
  <div class="card" onclick="inspect('gru')">
    <h2 style="color:var(--violet)">3. Temporal GRUCell <span class="tag">320 &rarr; 256-d</span></h2>
    <div style="font-size:11px;color:var(--muted);margin:4px 0 8px;">Live 16&times;16 hidden-state neuron grid <code>h_t</code> (Cyan = +active, Magenta = &minus;active):</div>
    <canvas id="gruCanvas" width="260" height="260"></canvas>
    <div class="metrics-row">
      <div class="metric-box"><div class="k">Hidden L2 Norm</div><div class="v" id="gruNorm" style="color:var(--violet);font-size:18px;">0.00</div></div>
      <div class="metric-box"><div class="k">Active Neurons</div><div class="v" id="gruActive" style="color:var(--cyan);font-size:18px;">0/256</div></div>
    </div>
    <div style="margin-top:10px;font-size:11px;color:var(--muted);">Recurrent memory <code>h(t-1) &rarr; h(t)</code> preserves ego velocity, yaw trajectory &amp; oncoming motion across frames.</div>
  </div>

  <!-- Stage 4: Outputs & Pure Pursuit -->
  <div class="card" onclick="inspect('output')">
    <h2 style="color:var(--amber)">4. Waypoints &amp; Actuators <span class="tag">Pure Pursuit + PID</span></h2>
    <canvas id="bevCanvas" width="320" height="245" style="margin-top:8px;"></canvas>
    <div class="metrics-row">
      <div class="metric-box"><div class="k">Target Speed</div><div class="v" id="outSpd" style="color:var(--cyan);">0.0 <span style="font-size:12px;color:var(--muted);">km/h</span></div></div>
      <div class="metric-box"><div class="k">Hazard Prob</div><div class="v" id="outHaz" style="color:var(--emerald);">0%</div></div>
    </div>
    <div id="actBars" style="margin-top:10px;"></div>
  </div>
</div>

<div class="inspector">
  <div id="inspectText"><strong>Layer Inspector:</strong> Click any stage card or CNN feature map above to inspect exact tensor shapes, math, and parameter breakdown.</div>
  <div style="color:var(--muted);">Dataset: Godot 4.7 NYC Manhattan · Model: <code>tesla_fsd_v2_fp16.onnx</code></div>
</div>

<script>
const FRAMES = {data_json};
let cur = 0, playing = true, tick = 0;

const LAYER_NOTES = {{
  input: "<strong>1. Input Stage:</strong> 4 synchronized 224&times;168 RGB frames (ImageNet normalized) packed as <code>[1,4,3,168,224]</code> + 6-dim ego vector <code>[speed/60, nav_L, nav_S, nav_R, prev_steer, yaw/45]</code>.",
  cnn: "<strong>2. Shared Visual Cortex:</strong> All 4 camera tensors are batched to <code>[4,3,168,224]</code> and passed through one weight-shared <code>MobileNetV3-Small</code> (~0.93M params), yielding 4&times;576 = 2,304 features projected via Linear+LayerNorm+Hardswish to 256-d.",
  stem: "<strong>Stage 0 (Stem Conv):</strong> 3&times;3 stride-2 conv + Hardswish outputting 16 feature maps (84&times;112). Strongly activates on yellow centerlines, white lane dashes, and curb edges.",
  mid: "<strong>Stage 4 (Mid Inverted Residual):</strong> Squeeze-and-Excite depthwise conv (40 channels, 21&times;28). Fires on zebra crosswalks, traffic cars, buses, and intersection geometry.",
  deep: "<strong>Stage 12 (Deep Semantic Conv):</strong> 576-channel high-level semantic grid (6&times;7) globally average-pooled into a compact visual descriptor of drivable free space &amp; hazards.",
  gru: "<strong>3. Temporal GRUCell (444K params):</strong> Concatenates 256-d multi-camera embedding + 64-d ego MLP embedding = 320-d input with previous hidden state <code>h(t-1)</code> to compute updated 256-d temporal memory <code>h(t)</code>.",
  output: "<strong>4. Output Heads &amp; Pure Pursuit:</strong> 4 parallel MLP heads decode <code>h(t)</code> into 8 ego-frame waypoints (2.5m&ndash;30m), target speed, hazard logit, and aux controls. Curvature-aware Pure Pursuit (wheelbase 2.89m) converts waypoints into smooth steering."
}};

function inspect(key) {{ document.getElementById('inspectText').innerHTML = LAYER_NOTES[key] || LAYER_NOTES.input; }}

function jumpScenario(kind) {{
  let best = 0;
  if (kind === 'cruise') best = FRAMES.findIndex(f => f.speed_kmh > 38 && Math.abs(f.controls.steer) < 0.08);
  else if (kind === 'turn') best = FRAMES.reduce((bi, f, i) => Math.abs(f.controls.steer) > Math.abs(FRAMES[bi].controls.steer) ? i : bi, 0);
  else if (kind === 'hazard') best = FRAMES.reduce((bi, f, i) => f.hazard_prob > FRAMES[bi].hazard_prob ? i : bi, 0);
  cur = Math.max(0, best);
  renderFrame(FRAMES[cur]);
}}

function renderFlowBanner(phase) {{
  const c = document.getElementById('flowCanvas'), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const nodes = [
    {{x: 110, label: "4x CAMS + EGO", sub: "[4,3,168,224]+[6]", col: "#38bdf8"}},
    {{x: 375, label: "MobileNetV3-Small", sub: "Shared CNN -> [2304]", col: "#34d399"}},
    {{x: 640, label: "Cross-View Fusion", sub: "[256] + [64] = [320]", col: "#60a5fa"}},
    {{x: 905, label: "GRUCell Memory", sub: "h(t-1) -> h(t) [256]", col: "#a78bfa"}},
    {{x: 1165, label: "8-WP Pure Pursuit", sub: "Steer · Thr · Brk", col: "#fbbf24"}},
  ];
  for (let i = 0; i < nodes.length - 1; i++) {{
    const a = nodes[i], b = nodes[i+1];
    ctx.strokeStyle = "#223556"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(a.x + 82, 36); ctx.lineTo(b.x - 82, 36); ctx.stroke();
    const t = (phase + i * 0.22) % 1.0;
    const px = a.x + 82 + (b.x - a.x - 164) * t;
    ctx.fillStyle = a.col;
    ctx.beginPath(); ctx.arc(px, 36, 5, 0, Math.PI * 2); ctx.fill();
  }}
  for (const n of nodes) {{
    ctx.fillStyle = "#111a2e"; ctx.strokeStyle = n.col; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.roundRect(n.x - 82, 12, 164, 48, 10); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#f1f5f9"; ctx.font = "bold 12px -apple-system, sans-serif"; ctx.textAlign = "center";
    ctx.fillText(n.label, n.x, 32);
    ctx.fillStyle = "#94a3b8"; ctx.font = "11px monospace";
    ctx.fillText(n.sub, n.x, 49);
  }}
}}

function renderFrame(f) {{
  document.getElementById('scrubber').value = f.idx;
  document.getElementById('frameLbl').textContent = `Frame ${{String(f.idx+1).padStart(2,'0')}}/${{FRAMES.length}}`;
  for (const k of ['front_wide','front_main','left_pillar','right_pillar']) {{
    document.getElementById('cam_' + k).src = 'data:image/jpeg;base64,' + f.cams[k];
  }}
  document.getElementById('img_stem').src = 'data:image/jpeg;base64,' + f.stem_img;
  document.getElementById('img_mid').src = 'data:image/jpeg;base64,' + f.mid_img;
  document.getElementById('img_deep').src = 'data:image/jpeg;base64,' + f.deep_img;

  const navName = f.nav_cmd === -1 ? 'LEFT' : (f.nav_cmd === 1 ? 'RIGHT' : 'STRAIGHT');
  const egoRows = [
    ['Speed', `${{f.speed_kmh.toFixed(1)}} km/h`, Math.min(100, f.speed_kmh / 55 * 100), '#38bdf8'],
    ['Nav Intent', navName, 100, f.nav_cmd === 0 ? '#34d399' : '#fbbf24'],
    ['Prev Steer', `${{f.prev_steer >= 0 ? '+' : ''}}${{f.prev_steer.toFixed(2)}}`, Math.abs(f.prev_steer) * 100, '#f472b6'],
    ['Yaw Rate', `${{f.yaw_rate_dps >= 0 ? '+' : ''}}${{f.yaw_rate_dps.toFixed(1)}}°/s`, Math.min(100, Math.abs(f.yaw_rate_dps) / 35 * 100), '#a78bfa'],
  ];
  document.getElementById('egoBars').innerHTML = egoRows.map(([k,v,p,c]) =>
    `<div class="bar-row"><div class="bar-lbl"><span>${{k}}</span><strong style="color:#f1f5f9">${{v}}</strong></div><div class="bar-track"><div class="bar-fill" style="width:${{Math.max(4,p)}}%;background:${{c}}"></div></div></div>`
  ).join('');

  // GRU 16x16 matrix
  const gc = document.getElementById('gruCanvas'), gctx = gc.getContext('2d');
  gctx.clearRect(0, 0, gc.width, gc.height);
  const absMax = Math.max(...f.gru.map(Math.abs), 0.1);
  let norm2 = 0, active = 0;
  const cell = gc.width / 16;
  for (let i = 0; i < 256; i++) {{
    const v = f.gru[i];
    norm2 += v * v;
    if (Math.abs(v) > 0.25) active++;
    const mag = Math.min(1, Math.abs(v) / absMax);
    gctx.fillStyle = v >= 0
      ? `rgb(${{20+45*mag|0}},${{35+190*mag|0}},${{60+195*mag|0}})`
      : `rgb(${{35+210*mag|0}},${{24+95*mag|0}},${{50+140*mag|0}})`;
    const r = (i / 16) | 0, c = i % 16;
    gctx.fillRect(c * cell + 1, r * cell + 1, cell - 2, cell - 2);
  }}
  document.getElementById('gruNorm').textContent = Math.sqrt(norm2).toFixed(2);
  document.getElementById('gruActive').textContent = `${{active}}/256`;

  // BEV 8-waypoint canvas
  const bc = document.getElementById('bevCanvas'), bctx = bc.getContext('2d');
  bctx.clearRect(0, 0, bc.width, bc.height);
  const cx = bc.width / 2, cy = bc.height - 22, sx = 14, sz = 6.6;
  bctx.strokeStyle = "#1c2d4a"; bctx.lineWidth = 1;
  for (const d of [10, 20, 30]) {{
    const y = cy - d * sz;
    bctx.beginPath(); bctx.moveTo(8, y); bctx.lineTo(bc.width - 8, y); bctx.stroke();
    bctx.fillStyle = "#64748b"; bctx.font = "10px monospace"; bctx.fillText(d + "m", 10, y - 3);
  }}
  bctx.setLineDash([5, 5]); bctx.strokeStyle = "#2b4269";
  for (const lm of [-1.65, 1.65]) {{
    bctx.beginPath(); bctx.moveTo(cx + lm * sx, 10); bctx.lineTo(cx + lm * sx, cy); bctx.stroke();
  }}
  bctx.setLineDash([]);

  // GT path
  bctx.strokeStyle = "#34d399"; bctx.lineWidth = 2; bctx.beginPath(); bctx.moveTo(cx, cy);
  for (const wp of f.gt_waypoints) bctx.lineTo(cx + wp[0] * sx, cy - wp[1] * sz);
  bctx.stroke();

  // Pred path
  const pCol = f.hazard_prob > 0.55 ? "#f59e0b" : "#38bdf8";
  bctx.strokeStyle = pCol; bctx.lineWidth = 4; bctx.beginPath(); bctx.moveTo(cx, cy);
  for (const wp of f.pred_waypoints) bctx.lineTo(cx + wp[0] * sx, cy - wp[1] * sz);
  bctx.stroke();
  for (const wp of f.pred_waypoints) {{
    bctx.fillStyle = "#f0f9ff"; bctx.beginPath(); bctx.arc(cx + wp[0] * sx, cy - wp[1] * sz, 4, 0, Math.PI * 2); bctx.fill();
  }}
  bctx.fillStyle = "#e2e8f0"; bctx.strokeStyle = "#38bdf8"; bctx.lineWidth = 2;
  bctx.beginPath(); bctx.roundRect(cx - 9, cy - 12, 18, 24, 4); bctx.fill(); bctx.stroke();
  bctx.fillStyle = "#bae6fd"; bctx.font = "11px sans-serif"; bctx.fillText("Cyan = Pred 8-WP  |  Green = Expert GT", 10, 16);

  document.getElementById('outSpd').innerHTML = `${{f.target_speed_kmh.toFixed(1)}} <span style="font-size:12px;color:var(--muted);">km/h</span>`;
  const hazEl = document.getElementById('outHaz');
  hazEl.textContent = `${{Math.round(f.hazard_prob * 100)}}%`;
  hazEl.style.color = f.hazard_prob > 0.55 ? '#ef4444' : '#34d399';

  const actRows = [
    ['Steering (Pure Pursuit)', `${{f.controls.steer >= 0 ? '+' : ''}}${{f.controls.steer.toFixed(2)}}`, Math.abs(f.controls.steer) * 100, '#38bdf8'],
    ['Throttle', `${{Math.round(f.controls.throttle * 100)}}%`, f.controls.throttle * 100, '#22c55e'],
    ['Brake', `${{Math.round(f.controls.brake * 100)}}%`, f.controls.brake * 100, '#ef4444'],
  ];
  document.getElementById('actBars').innerHTML = actRows.map(([k,v,p,c]) =>
    `<div class="bar-row"><div class="bar-lbl"><span>${{k}}</span><strong style="color:#f1f5f9">${{v}}</strong></div><div class="bar-track"><div class="bar-fill" style="width:${{Math.max(2,p)}}%;background:${{c}}"></div></div></div>`
  ).join('');
}}

document.getElementById('playBtn').onclick = () => {{
  playing = !playing;
  document.getElementById('playBtn').textContent = playing ? 'Pause' : 'Play';
}};
document.getElementById('scrubber').oninput = (e) => {{
  playing = false;
  document.getElementById('playBtn').textContent = 'Play';
  cur = parseInt(e.target.value, 10);
  renderFrame(FRAMES[cur]);
}};

renderFrame(FRAMES[0]);
setInterval(() => {{
  tick += 0.04;
  renderFlowBanner(tick);
}}, 45);
setInterval(() => {{
  if (playing) {{
    cur = (cur + 1) % FRAMES.length;
    renderFrame(FRAMES[cur]);
  }}
}}, 180);
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    manifest_path = PROJECT_ROOT / "data" / "godot_fsd_v2" / "manifest.jsonl"
    ckpt_path = PROJECT_ROOT / "artifacts" / "fsd_v2" / "tesla_fsd_v2_best.pt"
    out_gif = PROJECT_ROOT / "docs" / "assets" / "neural_flow_fsd_v2.gif"
    out_png = PROJECT_ROOT / "docs" / "assets" / "neural_flow_fsd_v2_preview.png"
    out_html = PROJECT_ROOT / "docs" / "neural_visualizer.html"

    print("Extracting real forward-pass activations across 44 Manhattan frames...")
    traces = extract_sequence_traces(manifest_path, ckpt_path, start_idx=1404, num_frames=44)

    frame_dir = PROJECT_ROOT / "artifacts" / "fsd_v2" / "_neural_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    for idx, tr in enumerate(traces):
        frame_img = render_neural_frame(tr, len(traces))
        frame_img.save(frame_dir / f"nf_{idx:03d}.png")
        if idx == 18:
            frame_img.save(out_png)

    # Encode silky-smooth, crisp palette-optimized GIF with ffmpeg
    palette = frame_dir / "palette.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "7", "-i", str(frame_dir / "nf_%03d.png"),
            "-vf", "scale=960:-1:flags=lanczos,palettegen=max_colors=192:stats_mode=diff",
            str(palette),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "7", "-i", str(frame_dir / "nf_%03d.png"),
            "-i", str(palette),
            "-lavfi", "scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
            str(out_gif),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Clean up temporary PNG frames
    for p in frame_dir.glob("*"):
        p.unlink()
    frame_dir.rmdir()

    build_interactive_html(traces, out_html)
    print(f"Created {out_gif} ({out_gif.stat().st_size / 1e6:.2f} MB)")
    print(f"Created {out_png} ({out_png.stat().st_size / 1e3:.1f} KB)")
    print(f"Created {out_html} ({out_html.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
