"""Generate real-activation FSD v3.0 Pure End-to-End Neural Layer-Flow GIF & interactive HTML visualizer.

Runs real sequential forward passes of the trained `TeslaFSDv3Model` (`artifacts/fsd_v3/tesla_fsd_v3_8cam.pt`)
across 48 Midtown Manhattan frames covering 4 core scenarios & all 3 lighting presets:
  1. Two-Way Double-Yellow Cruise (NYC Golden Hour)
  2. 90-Degree Manhattan Turn (Midtown Noon)
  3. Vision-Only Red-Light Stop (Midtown Noon)
  4. Grab3D Pedestrian Yield (Manhattan Night)

Extracts genuine intermediate neural activations from EVERY v3.0 stage:
  - All 8 synced HW4 cameras + 14-dim coarse map/IMU vector (ZERO oracle flags)
  - Stage 0 Stem (84x112) & Stride-8 High-Res Front Skip (21x28) on front_wide + front_main
  - CoordConv + 2x4 Learned Spatial Strips (replacing AvgPool(1,1)!)
  - Exact 4-Head 360-Degree Cross-Camera Self-Attention [8x8] matrix
  - 384-dim GRUCell Temporal Memory Grid (16x24)
  - All 5 Pure End-to-End Neural Output Heads (Direct Steer/Throttle/Brake, Vision Traffic Light G/Y/R,
    Physical Hazard, Target Speed, and 8-Waypoint BEV Ribbon — ZERO rule-based overrides!)

Exports:
  1. docs/assets/neural_flow_fsd_v3.gif
  2. docs/neural_visualizer.html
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

from autopilot.fsd_v2_model import IMAGENET_MEAN, IMAGENET_STD
from autopilot.fsd_v3_model import (
    FSD_V3_CAMERAS,
    FSD_V3_IMG_SIZE,
    GRU_HIDDEN_DIM_V3,
    TeslaFSDv3Model,
    encode_ego_state_v3,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FSD_IMG_H, FSD_IMG_W = FSD_V3_IMG_SIZE

CAM_SHORT: tuple[str, ...] = ("FW", "FM", "FB", "LP", "RP", "LR", "RR", "BK")
CAM_LABELS: tuple[tuple[str, str], ...] = (
    ("front_wide", "F-WIDE"),
    ("front_main", "F-MAIN"),
    ("front_bumper", "BUMPER"),
    ("left_pillar", "L-PIL"),
    ("right_pillar", "R-PIL"),
    ("left_repeater", "L-REP"),
    ("right_repeater", "R-REP"),
    ("rear", "REAR"),
)

# 4 x 12-frame contiguous Midtown windows across Golden Hour, Noon & Night
SCENARIO_WINDOWS: list[tuple[str, str, int, int]] = [
    ("cruise", "TWO-WAY CRUISE", 192, 12),
    ("turn", "90° TURN", 356, 12),
    ("red_light", "VISION RED STOP", 3424, 12),
    ("pedestrian", "PEDESTRIAN YIELD", 2780, 12),
]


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
    v = np.clip(x, 0.0, 1.0)
    r = np.clip(1.6 * np.maximum(0.0, v - 0.42) + 0.15 * v, 0.0, 1.0)
    g = np.clip(np.sin(v * math.pi * 0.92) * 0.95 + 0.06, 0.0, 1.0)
    b = np.clip(0.92 * np.exp(-((v - 0.38) ** 2) / 0.12) + 0.14 * (1.0 - v), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def feat_map_to_rgb(fmap: np.ndarray, out_w: int, out_h: int) -> Image.Image:
    energy = np.mean(np.abs(fmap), axis=0)
    lo, hi = np.percentile(energy, 8), np.percentile(energy, 98)
    norm = (energy - lo) / max(hi - lo, 1e-5)
    rgb = turbo_colormap(norm)
    return Image.fromarray(rgb).resize((out_w, out_h), Image.Resampling.BILINEAR)


def blend_cam_heatmap(cam_img: Image.Image, fmap: np.ndarray, out_w: int, out_h: int, alpha: float = 0.58) -> Image.Image:
    base = cam_img.resize((out_w, out_h), Image.Resampling.BILINEAR).convert("RGB")
    heat = feat_map_to_rgb(fmap, out_w, out_h)
    return Image.blend(base, heat, alpha)


def img_to_b64(img: Image.Image, quality: int = 76) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_v3_traces(
    manifest_path: Path,
    ckpt_path: Path,
) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    model = TeslaFSDv3Model(pretrained=False, num_cameras=8, with_aux_steer_cls=True)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()

    taps: dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def _hook(_mod, _inp, out):
            taps[name] = out.detach().cpu()

        return _hook

    def _attn_hook(mod, inp, _out):
        # Compute exact 4-head cross-camera attention matrix [8, 8] from real qkv weights
        x_in = inp[0].detach()
        b, n, d = x_in.shape
        h_in = mod.norm1(x_in)
        qkv = mod.qkv(h_in).reshape(b, n, 3, mod.num_heads, mod.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * mod.scale, dim=-1)
        taps["attn_8x8"] = attn[0].mean(dim=0).cpu()  # [8, 8]

    hooks = [
        model.features[0].register_forward_hook(make_hook("stem")),
        model.features[3].register_forward_hook(make_hook("stride8")),
        model.spatial_conv.register_forward_hook(make_hook("spatial_2x4")),
        model.front_hires_proj.register_forward_hook(make_hook("front_hires")),
        model.cross_cam_attn.register_forward_hook(_attn_hook),
        model.ego_proj.register_forward_hook(make_hook("ego_emb")),
    ]

    tf = transforms.Compose(
        [
            transforms.Resize((FSD_IMG_H, FSD_IMG_W)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    traces: list[dict[str, Any]] = []
    global_idx = 0

    with torch.no_grad():
        for sc_key, sc_label, start_i, count in SCENARIO_WINDOWS:
            h = torch.zeros(1, GRU_HIDDEN_DIM_V3, dtype=torch.float32)
            for k in range(count):
                rec = rows[start_i + k]
                raw_cams: dict[str, Image.Image] = {}
                tensors = []
                for cname in FSD_V3_CAMERAS:
                    img = Image.open(PROJECT_ROOT / rec["cameras"][cname]).convert("RGB")
                    raw_cams[cname] = img
                    tensors.append(tf(img))
                x = torch.stack(tensors, dim=0).unsqueeze(0)  # [1, 8, 3, H, W]

                g10 = rec.get("gps_10m", rec["waypoints"][3])
                g25 = rec.get("gps_25m", rec["waypoints"][6])
                ego_list = encode_ego_state_v3(
                    speed_kmh=float(rec["speed_kmh"]),
                    prev_steer=float(rec["prev_steer"]),
                    yaw_rate_dps=float(rec["yaw_rate_dps"]),
                    nav_cmd=int(rec["nav_cmd"]),
                    dist_to_turn_m=float(rec.get("dist_to_turn_m", 60.0)),
                    lane_change_dir=int(rec.get("lane_change_dir", 0)),
                    is_two_way=bool(rec.get("is_two_way", False)),
                    gps_dx_10m=float(g10[0]),
                    gps_dz_10m=float(g10[1]),
                    gps_dx_25m=float(g25[0]),
                    gps_dz_25m=float(g25[1]),
                )
                ego = torch.tensor([ego_list], dtype=torch.float32)

                wps, tgt_spd, haz_l, tl_l, ctrl, h_next = model(x, ego, h)
                h = h_next

                wps_np = wps[0].numpy()
                tgt_mps = float(tgt_spd[0, 0].item())
                haz_prob = float(torch.sigmoid(haz_l[0, 0]).item())
                tl_probs = torch.softmax(tl_l[0], dim=-1).numpy()
                tl_cls = int(np.argmax(tl_probs))

                # 100% Pure End-to-End Neural Controls (identical to rust/fsd_runtime/src/core.rs!)
                raw_st = float(np.clip(ctrl[0, 0].item(), -1.0, 1.0))
                raw_th = float(np.clip(ctrl[0, 1].item(), 0.0, 1.0))
                raw_br = float(np.clip(ctrl[0, 2].item(), 0.0, 1.0))
                thr = 0.0 if raw_th < 0.03 else raw_th
                brk = 0.0 if raw_br < 0.03 else raw_br
                if brk >= thr and brk >= 0.08:
                    thr = 0.0
                elif thr > brk and thr >= 0.05:
                    brk = 0.0

                # Index 1 = front_main (sharpest forward view), index 0 = front_wide
                stem_fm = taps["stem"][1].numpy()
                stride8_fm = taps["stride8"][1].numpy()
                spatial_2x4_fm = taps["spatial_2x4"][1].numpy()  # [48, 2, 4]
                attn_8x8 = taps["attn_8x8"].numpy()              # [8, 8]
                ego_vec = taps["ego_emb"][0].numpy()             # [96]
                gru_vec = h[0].numpy()                           # [384]

                traces.append(
                    {
                        "idx": global_idx,
                        "scenario": sc_key,
                        "scenario_label": sc_label,
                        "lighting": str(rec.get("lighting", "Day")),
                        "frame": int(rec["frame"]),
                        "speed_kmh": float(rec["speed_kmh"]),
                        "nav_cmd": int(rec["nav_cmd"]),
                        "dist_to_turn_m": float(rec.get("dist_to_turn_m", 60.0)),
                        "lane_change_dir": int(rec.get("lane_change_dir", 0)),
                        "is_two_way": bool(rec.get("is_two_way", False)),
                        "prev_steer": float(rec["prev_steer"]),
                        "yaw_rate_dps": float(rec["yaw_rate_dps"]),
                        "gt_tl_state": int(rec.get("traffic_light_state", 0)),
                        "ped_ahead": bool(rec.get("pedestrian_ahead", False)),
                        "gt_waypoints": rec["waypoints"],
                        "pred_waypoints": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in wps_np],
                        "target_speed_kmh": round(tgt_mps * 3.6, 1),
                        "hazard_prob": round(haz_prob, 3),
                        "tl_probs": [round(float(p), 3) for p in tl_probs],
                        "tl_class": tl_cls,
                        "controls": {"steer": round(raw_st, 3), "throttle": round(thr, 3), "brake": round(brk, 3)},
                        "raw_cams": raw_cams,
                        "stem_fm": stem_fm,
                        "stride8_fm": stride8_fm,
                        "spatial_2x4_fm": spatial_2x4_fm,
                        "attn_8x8": attn_8x8,
                        "ego_vec": ego_vec,
                        "gru_vec": gru_vec,
                    }
                )
                global_idx += 1

    for hk in hooks:
        hk.remove()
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
    draw.line([(x0, y0), (x1, y1)], fill=(38, 56, 82), width=2)
    t = phase % 1.0
    px = int(x0 + (x1 - x0) * t)
    py = int(y0 + (y1 - y0) * t)
    tx = int(x0 + (x1 - x0) * max(0.0, t - 0.24))
    ty = int(y0 + (y1 - y0) * max(0.0, t - 0.24))
    draw.line([(tx, ty), (px, py)], fill=color, width=3)
    draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(224, 242, 254), outline=color)
    draw.polygon([(x1, y1), (x1 - 7, y1 - 4), (x1 - 7, y1 + 4)], fill=color)


def render_v3_frame(tr: dict[str, Any], total_frames: int) -> Image.Image:
    W, H = 1280, 680
    img = Image.new("RGB", (W, H), (8, 12, 22))
    draw = ImageDraw.Draw(img)

    f_title = load_font(19, bold=True)
    f_sub = load_font(11, bold=False)
    f_hdr = load_font(12, bold=True)
    f_tiny = load_font(10, bold=False)
    f_micro = load_font(9, bold=False)
    f_big = load_font(20, bold=True)

    for gx in range(0, W, 40):
        draw.line([(gx, 0), (gx, H)], fill=(14, 20, 34), width=1)
    for gy in range(0, H, 40):
        draw.line([(0, gy), (W, gy)], fill=(14, 20, 34), width=1)

    # Header bar
    draw.rectangle([(0, 0), (W, 56)], fill=(12, 19, 34))
    draw.line([(0, 56), (W, 56)], fill=(34, 54, 84), width=1)
    draw.text((18, 9), "TESLA FSD v3.0 — PURE END-TO-END NEURAL LAYER ACTIVATION FLOW", fill=(241, 245, 249), font=f_title)
    draw.text(
        (18, 34),
        "Real Activations · 8-Cam CoordConv + Stride-8 Skip + 360° Cross-Cam Attn + 384-d GRU -> Direct Controls & Vision TL (6.95 MB · 5.95 ms)",
        fill=(148, 163, 184),
        font=f_sub,
    )
    badge_col = (239, 68, 68) if (tr["hazard_prob"] > 0.55 or tr["tl_class"] == 2) else (16, 185, 129)
    draw_rounded_panel(draw, (W - 270, 11, W - 14, 45), (18, 28, 46), badge_col, radius=8, width=2)
    draw.text(
        (W - 258, 21),
        f"{tr['idx']+1:02d}/{total_frames} · {tr['scenario_label']}",
        fill=(226, 232, 240),
        font=f_hdr,
    )

    phase = (tr["idx"] * 0.24) % 1.0

    # =========================================================================
    # COL 1: 8-CAMERA SURROUND INPUT + 14-DIM MAP/IMU VECTOR (ZERO ORACLES!)
    # =========================================================================
    draw_rounded_panel(draw, (14, 68, 314, 666), (13, 20, 35), (38, 58, 90), radius=12)
    draw.text((26, 78), "1. 8-CAM + 14-D MAP INPUTS", fill=(56, 189, 248), font=f_hdr)
    draw.text((26, 95), f"[1,8,3,168,224] + [1,14] · {tr['lighting']}", fill=(148, 163, 184), font=f_tiny)

    cw, ch = 132, 74
    for ci, (cname, lbl) in enumerate(CAM_LABELS):
        col_i = ci % 2
        row_i = ci // 2
        cx = 26 + col_i * 142
        cy = 116 + row_i * 84
        thumb = tr["raw_cams"][cname].resize((cw, ch), Image.Resampling.BILINEAR)
        img.paste(thumb, (cx, cy))
        outline_c = (251, 191, 36) if ci < 2 else (56, 189, 248)
        draw.rectangle([(cx, cy), (cx + cw, cy + ch)], outline=outline_c, width=1)
        draw.rectangle([(cx, cy + ch - 14), (cx + cw, cy + ch)], fill=(8, 12, 22))
        draw.text((cx + 4, cy + ch - 13), f"{lbl} ({CAM_SHORT[ci]})", fill=(186, 230, 253), font=f_micro)

    # 14-dim Tesla-style Coarse Map/IMU Vector (ZERO oracle red_light or obstacle flags!)
    draw_rounded_panel(draw, (26, 456, 302, 654), (10, 16, 28), (45, 70, 105), radius=8)
    draw.text((36, 464), "14-D MAP & IMU (ZERO ORACLES)", fill=(125, 211, 252), font=f_hdr)
    nav_s = {-1: "LEFT", 0: "STRAIGHT", 1: "RIGHT"}.get(tr["nav_cmd"], "STRAIGHT")
    road_s = "2-WAY YELLOW" if tr["is_two_way"] else "1-WAY AVE"
    ego_rows = [
        ("Speed", f"{tr['speed_kmh']:.1f} km/h", min(1.0, tr["speed_kmh"] / 50.0), (56, 189, 248)),
        ("Route Nav", f"{nav_s} ({tr['dist_to_turn_m']:.0f}m)", max(0.1, 1.0 - tr["dist_to_turn_m"] / 60.0), (167, 139, 250)),
        ("Road Type", road_s, 1.0 if tr["is_two_way"] else 0.45, (251, 191, 36)),
        ("Prev Steer", f"{tr['prev_steer']:+.2f}", abs(tr["prev_steer"]), (244, 114, 182)),
        ("Yaw Rate", f"{tr['yaw_rate_dps']:+.1f}°/s", min(1.0, abs(tr["yaw_rate_dps"]) / 35.0), (96, 165, 250)),
        ("GPS Look", "10m & 25m (±1.5m noise)", 0.72, (52, 211, 153)),
    ]
    for ei, (en, ev, ef, ec) in enumerate(ego_rows):
        ey = 486 + ei * 27
        draw.text((36, ey), en, fill=(203, 213, 225), font=f_micro)
        draw.text((135, ey), ev, fill=(241, 245, 249), font=f_micro)
        draw.rounded_rectangle((36, ey + 13, 290, ey + 20), radius=3, fill=(22, 32, 50))
        fw = int(254 * max(0.04, min(1.0, ef)))
        draw.rounded_rectangle((36, ey + 13, 36 + fw, ey + 20), radius=3, fill=ec)

    draw_flow_arrow(draw, 314, 240, 344, 240, phase, (56, 189, 248))
    draw_flow_arrow(draw, 314, 560, 646, 560, (phase + 0.30) % 1.0, (167, 139, 250))

    # =========================================================================
    # COL 2: SPATIAL VISION CORTEX (Stem + Stride-8 High-Res Skip + CoordConv 2x4)
    # =========================================================================
    draw_rounded_panel(draw, (344, 68, 618, 536), (13, 20, 35), (38, 58, 90), radius=12)
    draw.text((356, 78), "2. SPATIAL VISION CORTEX", fill=(52, 211, 153), font=f_hdr)
    draw.text((356, 95), "NO AvgPool(1,1)! Preserves Left/Right & Depth", fill=(148, 163, 184), font=f_tiny)

    fm_img = tr["raw_cams"]["front_main"]
    stages = [
        ("Stage 0 · Stem (16ch · 84×112)", "Edges, Double-Yellow & White Curbs", tr["stem_fm"], 114),
        ("Stride-8 High-Res Front Skip (21×28)", "4× Sharper Red Lights & Crosswalk Peds!", tr["stride8_fm"], 234),
        ("CoordConv + 2×4 Spatial Strips (48ch)", "Near/Far × 4 Horizontal Bins per Cam", tr["spatial_2x4_fm"], 354),
    ]
    for title_s, desc_s, fmap, sy in stages:
        ov = blend_cam_heatmap(fm_img, fmap, 120, 74, alpha=0.60)
        hm = feat_map_to_rgb(fmap, 120, 74)
        img.paste(ov, (356, sy + 16))
        img.paste(hm, (484, sy + 16))
        draw.rectangle([(356, sy + 16), (476, sy + 90)], outline=(52, 211, 153), width=1)
        draw.rectangle([(484, sy + 16), (604, sy + 90)], outline=(56, 189, 248), width=1)
        draw.text((356, sy), title_s, fill=(226, 232, 240), font=f_tiny)
        draw.text((356, sy + 94), desc_s, fill=(148, 163, 184), font=f_micro)

    # Stride-8 High-Res direct highway callout
    draw_rounded_panel(draw, (356, 474, 606, 524), (16, 28, 42), (251, 191, 36), radius=8)
    draw.text((366, 482), "HI-RES SKIP HIGHWAY [128-d]", fill=(251, 191, 36), font=f_tiny)
    draw.text((366, 498), "Front Wide+Main 21×28 -> GRU + TL + Ctrl", fill=(203, 213, 225), font=f_micro)

    # Bottom summary pill under Col 2
    draw_rounded_panel(draw, (344, 586, 618, 666), (13, 20, 35), (45, 70, 105), radius=12)
    draw.text((356, 595), "EGO MAP MLP EMBEDDING [96-d]", fill=(125, 211, 252), font=f_hdr)
    evec = tr["ego_vec"].reshape(4, 24)
    enorm = (evec - evec.min()) / max(evec.max() - evec.min(), 1e-5)
    e_img = Image.fromarray(turbo_colormap(enorm)).resize((250, 38), Image.Resampling.NEAREST)
    img.paste(e_img, (356, 618))
    draw.rectangle([(356, 618), (606, 656)], outline=(125, 211, 252), width=1)

    draw_flow_arrow(draw, 618, 220, 648, 220, (phase + 0.35) % 1.0, (52, 211, 153))
    draw_flow_arrow(draw, 618, 498, 648, 498, (phase + 0.50) % 1.0, (251, 191, 36))

    # =========================================================================
    # COL 3: 360° CROSS-CAMERA SELF-ATTENTION [8×8] + 384-D GRU MEMORY [16×24]
    # =========================================================================
    draw_rounded_panel(draw, (648, 68, 924, 666), (13, 20, 35), (56, 82, 132), radius=12)
    draw.text((660, 78), "3. 360° ATTENTION & 384-GRU", fill=(167, 139, 250), font=f_hdr)
    draw.text((660, 95), "4-Head Cross-Cam Attn [8×8] -> GRU [384]", fill=(148, 163, 184), font=f_tiny)

    # Real 8x8 Cross-Camera Self-Attention Heatmap!
    ax0, ay0, acell = 690, 126, 24
    attn = tr["attn_8x8"]
    a_hi = max(float(np.percentile(attn, 98)), 0.25)
    for ci, sh in enumerate(CAM_SHORT):
        draw.text((ax0 + ci * acell + 4, ay0 - 13), sh, fill=(148, 163, 184), font=f_micro)
        draw.text((ax0 - 24, ay0 + ci * acell + 7), sh, fill=(148, 163, 184), font=f_micro)
    for r in range(8):
        for c in range(8):
            v = min(1.0, float(attn[r, c]) / a_hi)
            rgb = turbo_colormap(np.array([v]))[0]
            x_c, y_c = ax0 + c * acell, ay0 + r * acell
            draw.rounded_rectangle((x_c + 1, y_c + 1, x_c + acell - 2, y_c + acell - 2), radius=3, fill=tuple(int(z) for z in rgb))
    draw.rectangle([(ax0 - 1, ay0 - 1), (ax0 + 8 * acell + 1, ay0 + 8 * acell + 1)], outline=(56, 189, 248), width=1)
    draw.text((662, 325), "Live 4-Head 360° Camera-to-Camera Attention", fill=(186, 230, 253), font=f_micro)

    # Real 384-dim GRU hidden state grid (16 rows x 24 cols)!
    g_mat = tr["gru_vec"].reshape(16, 24)
    g_hi = max(float(np.percentile(np.abs(g_mat), 96)), 1e-4)
    gx0, gy0, gcell = 664, 352, 10
    for r in range(16):
        for c in range(24):
            val = float(g_mat[r, c]) / g_hi
            mag = min(1.0, abs(val))
            if val >= 0:
                col = (int(18 + 42 * mag), int(32 + 195 * mag), int(58 + 195 * mag))
            else:
                col = (int(34 + 210 * mag), int(22 + 90 * mag), int(48 + 140 * mag))
            x_c, y_c = gx0 + c * gcell, gy0 + r * gcell
            draw.rounded_rectangle((x_c + 1, y_c + 1, x_c + gcell - 1, y_c + gcell - 1), radius=2, fill=col)
    draw.rectangle([(gx0 - 2, gy0 - 2), (gx0 + 24 * gcell + 2, gy0 + 16 * gcell + 2)], outline=(167, 139, 250), width=1)
    draw.text((664, 518), "Live 384-d GRU Hidden State h_t (16×24)", fill=(196, 181, 253), font=f_micro)

    draw_rounded_panel(draw, (662, 540, 910, 654), (16, 23, 42), (139, 92, 246), radius=8)
    draw.text((672, 549), "RECURRENT FUSION [608 -> 384]", fill=(196, 181, 253), font=f_tiny)
    draw.text(
        (672, 567),
        f"||h_t||={float(np.linalg.norm(tr['gru_vec'])):.2f} · Active {int(np.sum(np.abs(tr['gru_vec']) > 0.25))}/384",
        fill=(226, 232, 240),
        font=f_tiny,
    )
    draw.text((672, 586), "5 PARALLEL PURE NEURAL HEADS:", fill=(56, 189, 248), font=f_micro)
    draw.text((672, 602), "• Direct Controls [steer, thr, brk]", fill=(203, 213, 225), font=f_micro)
    draw.text((672, 617), "• Vision Traffic Light [GRN/YEL/RED]", fill=(203, 213, 225), font=f_micro)
    draw.text((672, 632), "• Physical Hazard · Speed · 8-WP BEV", fill=(203, 213, 225), font=f_micro)

    draw_flow_arrow(draw, 924, 240, 954, 240, (phase + 0.68) % 1.0, (56, 189, 248))
    draw_flow_arrow(draw, 924, 510, 954, 510, (phase + 0.84) % 1.0, (251, 191, 36))

    # =========================================================================
    # COL 4: PURE END-TO-END NEURAL OUTPUTS (ZERO RULE-BASED OVERRIDES!)
    # =========================================================================
    draw_rounded_panel(draw, (954, 68, 1266, 666), (13, 20, 35), (38, 58, 90), radius=12)
    draw.text((966, 78), "4. PURE E2E NEURAL OUTPUTS", fill=(251, 191, 36), font=f_hdr)
    draw.text((966, 95), "Direct Neural Actuation · ZERO Rules/Oracles", fill=(148, 163, 184), font=f_tiny)

    # Bird's-Eye-View 8-Waypoint Trajectory Ribbon (Visualization)
    bx0, by0, bx1, by1 = 968, 114, 1252, 330
    draw_rounded_panel(draw, (bx0, by0, bx1, by1), (9, 14, 24), (45, 70, 105), radius=10)
    cx_bev = (bx0 + bx1) // 2
    cy_ego = by1 - 20
    px_per_m_x, px_per_m_z = 11.5, 5.2
    for lane_m in (-1.65, 1.65):
        lx = int(cx_bev + lane_m * px_per_m_x)
        col_l = (234, 179, 8) if (tr["is_two_way"] and lane_m < 0) else (35, 52, 78)
        if tr["is_two_way"] and lane_m < 0:
            draw.line([(lx - 2, by0 + 12), (lx - 2, by1 - 12)], fill=col_l, width=2)
            draw.line([(lx + 2, by0 + 12), (lx + 2, by1 - 12)], fill=col_l, width=2)
        else:
            for dy in range(by0 + 12, by1 - 12, 14):
                draw.line([(lx, dy), (lx, min(dy + 7, by1 - 12))], fill=col_l, width=1)
    for dist_m in (10, 20, 30):
        gy = int(cy_ego - dist_m * px_per_m_z)
        draw.line([(bx0 + 8, gy), (bx1 - 8, gy)], fill=(22, 33, 52), width=1)
        draw.text((bx0 + 10, gy - 11), f"{dist_m}m", fill=(100, 116, 139), font=f_micro)

    gt_pts = [(cx_bev, cy_ego)]
    for wp in tr["gt_waypoints"]:
        wx = int(max(bx0 + 6, min(bx1 - 6, cx_bev + wp[0] * px_per_m_x)))
        wy = int(max(by0 + 6, min(by1 - 6, cy_ego - wp[1] * px_per_m_z)))
        gt_pts.append((wx, wy))
    for k in range(len(gt_pts) - 1):
        draw.line([gt_pts[k], gt_pts[k + 1]], fill=(52, 211, 153), width=2)

    pred_col = (245, 158, 11) if (tr["hazard_prob"] > 0.55 or tr["tl_class"] == 2) else (56, 189, 248)
    pr_pts = [(cx_bev, cy_ego)]
    for wp in tr["pred_waypoints"]:
        wx = int(max(bx0 + 6, min(bx1 - 6, cx_bev + wp[0] * px_per_m_x)))
        wy = int(max(by0 + 6, min(by1 - 6, cy_ego - wp[1] * px_per_m_z)))
        pr_pts.append((wx, wy))
    for k in range(len(pr_pts) - 1):
        draw.line([pr_pts[k], pr_pts[k + 1]], fill=pred_col, width=4)
    for wx, wy in pr_pts[1:]:
        draw.ellipse((wx - 3, wy - 3, wx + 3, wy + 3), fill=(240, 249, 255), outline=pred_col, width=2)
    draw.rounded_rectangle((cx_bev - 8, cy_ego - 11, cx_bev + 8, cy_ego + 11), radius=3, fill=(226, 232, 240), outline=(56, 189, 248), width=2)
    draw.text((bx0 + 8, by0 + 5), "8-WP BEV Ribbon (Cyan=Pred · Green=GT)", fill=(186, 230, 253), font=f_micro)

    # Vision-Only Traffic Light Head Panel (GRN / YEL / RED!)
    tl_cls = tr["tl_class"]
    tl_probs = tr["tl_probs"]
    tl_cols = [(34, 197, 94), (250, 204, 21), (239, 68, 68)]
    tl_names = ["GREEN / CLEAR", "YELLOW", "RED SIGNAL"]
    draw_rounded_panel(draw, (968, 340, 1252, 412), (10, 16, 28), tl_cols[tl_cls], radius=8, width=2 if tl_cls > 0 else 1)
    draw.text((978, 347), "VISION TRAFFIC LIGHT HEAD (CAMERA-ONLY)", fill=(148, 163, 184), font=f_micro)
    # 3 glowing traffic signal bulbs
    for bi, (bc, bname) in enumerate(zip(tl_cols, ["G", "Y", "R"])):
        bx = 992 + bi * 28
        by = 384
        lit = (bi == tl_cls)
        fill_c = bc if lit else (26, 34, 48)
        draw.ellipse((bx - 10, by - 10, bx + 10, by + 10), fill=fill_c, outline=bc, width=2 if lit else 1)
    draw.text((1076, 366), f"{tl_names[tl_cls]}  {tl_probs[tl_cls]*100:.0f}%", fill=tl_cols[tl_cls], font=f_hdr)
    draw.text((1076, 386), f"G:{tl_probs[0]*100:.0f}% · Y:{tl_probs[1]*100:.0f}% · R:{tl_probs[2]*100:.0f}%", fill=(148, 163, 184), font=f_micro)

    # Target Speed & Physical Hazard Cards
    draw_rounded_panel(draw, (968, 422, 1104, 486), (10, 16, 28), (45, 70, 105), radius=8)
    draw.text((978, 429), "PRED TARGET SPEED", fill=(148, 163, 184), font=f_micro)
    draw.text((978, 448), f"{tr['target_speed_kmh']:.1f}", fill=(56, 189, 248), font=f_big)
    draw.text((1048, 456), "km/h", fill=(148, 163, 184), font=f_tiny)

    haz_c = (239, 68, 68) if tr["hazard_prob"] > 0.50 else (16, 185, 129)
    draw_rounded_panel(draw, (1114, 422, 1252, 486), (10, 16, 28), haz_c, radius=8, width=2 if tr["hazard_prob"] > 0.50 else 1)
    draw.text((1124, 429), "PHYSICAL HAZARD", fill=(148, 163, 184), font=f_micro)
    draw.text((1124, 448), f"{tr['hazard_prob']*100:.0f}%", fill=haz_c, font=f_big)

    # Direct End-to-End Neural Controls Panel
    draw_rounded_panel(draw, (968, 496, 1252, 654), (10, 16, 28), (56, 189, 248), radius=8, width=2)
    draw.text((980, 505), "DIRECT NEURAL CONTROLS (NO RULES)", fill=(251, 191, 36), font=f_hdr)

    steer = tr["controls"]["steer"]
    thr = tr["controls"]["throttle"]
    brk = tr["controls"]["brake"]

    wcx, wcy, wr = 1018, 580, 34
    draw.ellipse((wcx - wr, wcy - wr, wcx + wr, wcy + wr), outline=(148, 163, 184), width=4)
    ang = steer * math.radians(110.0)
    sx = wcx + int(math.sin(ang) * (wr - 4))
    sy = wcy - int(math.cos(ang) * (wr - 4))
    draw.line([(wcx, wcy), (sx, sy)], fill=(56, 189, 248), width=4)
    draw.ellipse((wcx - 5, wcy - 5, wcx + 5, wcy + 5), fill=(241, 245, 249))
    draw.text((wcx - 28, wcy + 40), f"STR {steer:+.2f}", fill=(226, 232, 240), font=f_tiny)

    for blbl, bval, bcol, by in (("THROTTLE", thr, (34, 197, 94), 536), ("BRAKE", brk, (239, 68, 68), 584)):
        draw.text((1074, by), f"{blbl}  {bval*100:.0f}%", fill=(203, 213, 225), font=f_tiny)
        draw.rounded_rectangle((1074, by + 16, 1238, by + 30), radius=5, fill=(24, 34, 52))
        bw = int(164 * max(0.0, min(1.0, bval)))
        if bw > 2:
            draw.rounded_rectangle((1074, by + 16, 1074 + bw, by + 30), radius=5, fill=bcol)

    draw.text((1074, 628), f"SCENARIO: {tr['scenario_label']}", fill=(125, 211, 252), font=f_micro)
    return img


def build_interactive_v3_html(traces: list[dict[str, Any]], out_html: Path) -> None:
    compact_frames: list[dict[str, Any]] = []
    for tr in traces:
        compact_frames.append(
            {
                "idx": tr["idx"],
                "scenario": tr["scenario"],
                "scenario_label": tr["scenario_label"],
                "lighting": tr["lighting"],
                "frame": tr["frame"],
                "speed_kmh": tr["speed_kmh"],
                "nav_cmd": tr["nav_cmd"],
                "dist_to_turn_m": tr["dist_to_turn_m"],
                "is_two_way": tr["is_two_way"],
                "prev_steer": tr["prev_steer"],
                "yaw_rate_dps": tr["yaw_rate_dps"],
                "target_speed_kmh": tr["target_speed_kmh"],
                "hazard_prob": tr["hazard_prob"],
                "tl_probs": tr["tl_probs"],
                "tl_class": tr["tl_class"],
                "controls": tr["controls"],
                "pred_waypoints": tr["pred_waypoints"],
                "gt_waypoints": tr["gt_waypoints"],
                "cams": {
                    c: img_to_b64(tr["raw_cams"][c].resize((120, 84), Image.Resampling.BILINEAR), quality=72)
                    for c in FSD_V3_CAMERAS
                },
                "stem_img": img_to_b64(blend_cam_heatmap(tr["raw_cams"]["front_main"], tr["stem_fm"], 136, 92, 0.58), quality=75),
                "stride8_img": img_to_b64(blend_cam_heatmap(tr["raw_cams"]["front_main"], tr["stride8_fm"], 136, 92, 0.60), quality=75),
                "spatial_img": img_to_b64(feat_map_to_rgb(tr["spatial_2x4_fm"], 136, 92), quality=78),
                "attn": [[round(float(v), 3) for v in row] for row in tr["attn_8x8"]],
                "gru": [round(float(v), 2) for v in tr["gru_vec"]],
            }
        )

    data_json = json.dumps(compact_frames, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Tesla FSD v3.0 — Pure End-to-End Neural Layer Flow Visualizer</title>
<style>
  :root {{
    --bg: #080d18; --panel: #0f1728; --border: #223556;
    --cyan: #38bdf8; --emerald: #34d399; --violet: #a78bfa; --amber: #fbbf24; --red: #ef4444;
    --text: #e2e8f0; --muted: #94a3b8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif; }}
  body {{ background: var(--bg); color: var(--text); padding: 16px 20px; min-height: 100vh; }}
  header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }}
  h1 {{ font-size: 19px; letter-spacing: 0.4px; color: #f8fafc; }}
  .sub {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
  .controls {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  button {{ background: #16223b; color: var(--text); border: 1px solid #334e7d; border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; transition: 0.15s; }}
  button:hover {{ border-color: var(--cyan); color: #fff; background: #1d2e50; }}
  button.primary {{ background: #0284c7; border-color: var(--cyan); color: #fff; }}
  input[type=range] {{ width: 200px; accent-color: var(--cyan); }}
  .stage-grid {{ display: grid; grid-template-columns: 1.05fr 1.0fr 1.0fr 1.12fr; gap: 12px; }}
  @media (max-width: 1220px) {{ .stage-grid {{ grid-template-columns: 1fr 1fr; }} }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 12px; transition: border-color 0.2s; }}
  .card:hover {{ border-color: var(--cyan); }}
  .card h2 {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 4px; display: flex; justify-content: space-between; align-items: center; }}
  .tag {{ font-size: 10px; padding: 2px 7px; border-radius: 99px; background: #17253f; color: var(--muted); font-weight: 600; }}
  .cam-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px; }}
  .cam-box {{ position: relative; border-radius: 6px; overflow: hidden; border: 1px solid #294169; }}
  .cam-box.front {{ border-color: #eab308; }}
  .cam-box img {{ width: 100%; display: block; }}
  .cam-lbl {{ position: absolute; bottom: 0; left: 0; right: 0; background: rgba(8,13,24,0.82); font-size: 9px; padding: 1px 5px; color: #bae6fd; }}
  .bar-row {{ margin-top: 6px; }}
  .bar-lbl {{ display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); margin-bottom: 2px; }}
  .bar-track {{ height: 7px; background: #18233a; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; transition: width 0.12s linear; }}
  .feat-item {{ margin-top: 8px; background: #0b1120; border: 1px solid #1e3150; border-radius: 10px; padding: 8px; cursor: pointer; }}
  .feat-item:hover {{ border-color: var(--emerald); }}
  .feat-row {{ display: flex; align-items: center; gap: 8px; margin-top: 5px; }}
  .feat-row img {{ width: 112px; height: 76px; border-radius: 6px; border: 1px solid #274066; }}
  .feat-meta {{ font-size: 11px; color: var(--muted); line-height: 1.38; }}
  .feat-meta strong {{ color: #e2e8f0; display: block; margin-bottom: 2px; }}
  canvas {{ width: 100%; display: block; border-radius: 10px; background: #090e1a; border: 1px solid #1e3150; }}
  .metrics-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }}
  .metric-box {{ background: #0b1120; border: 1px solid #1e3150; border-radius: 10px; padding: 8px; }}
  .metric-box .k {{ font-size: 9px; color: var(--muted); text-transform: uppercase; }}
  .metric-box .v {{ font-size: 20px; font-weight: 700; margin-top: 2px; }}
  .tl-box {{ margin-top: 8px; background: #0b1120; border: 1px solid #1e3150; border-radius: 10px; padding: 8px 10px; display: flex; align-items: center; gap: 10px; }}
  .bulbs {{ display: flex; gap: 6px; }}
  .bulb {{ width: 18px; height: 18px; border-radius: 50%; border: 1px solid #334155; background: #1e293b; }}
  .inspector {{ margin-top: 12px; background: #0c1424; border: 1px solid var(--border); border-radius: 12px; padding: 10px 14px; font-size: 12px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Tesla FSD v3.0 — Pure End-to-End Neural Layer Flow Visualizer</h1>
    <div class="sub">100% Real Forward-Pass Activations · 8-Cam CoordConv + Stride-8 Skip + 4-Head 360° Cross-Cam Attention + 384-d GRU &rarr; Direct Controls &amp; Vision TL (3.62M params · 6.95 MB · 5.95 ms CPU · ZERO Rules)</div>
  </div>
  <div class="controls">
    <button id="playBtn" class="primary">Pause</button>
    <input id="scrubber" type="range" min="0" max="{len(compact_frames)-1}" value="0" />
    <span id="frameLbl" style="font-size:12px;font-variant-numeric:tabular-nums;min-width:140px;">01/{len(compact_frames)} · CRUISE</span>
    <button onclick="jumpScenario('cruise')">2-Way Cruise</button>
    <button onclick="jumpScenario('turn')">90° Turn</button>
    <button onclick="jumpScenario('red_light')">Red Light</button>
    <button onclick="jumpScenario('pedestrian')">Ped Yield</button>
  </div>
</header>

<div style="margin-bottom:10px;">
  <canvas id="flowCanvas" width="1280" height="62"></canvas>
</div>

<div class="stage-grid">
  <div class="card" onclick="inspect('input')">
    <h2 style="color:var(--cyan)">1. 8-Cam &amp; 14-d Map <span class="tag">ZERO ORACLES</span></h2>
    <div class="cam-grid">
      <div class="cam-box front"><img id="cam_front_wide" /><div class="cam-lbl">F-WIDE (FW)</div></div>
      <div class="cam-box front"><img id="cam_front_main" /><div class="cam-lbl">F-MAIN (FM)</div></div>
      <div class="cam-box"><img id="cam_front_bumper" /><div class="cam-lbl">BUMPER (FB)</div></div>
      <div class="cam-box"><img id="cam_left_pillar" /><div class="cam-lbl">L-PILLAR (LP)</div></div>
      <div class="cam-box"><img id="cam_right_pillar" /><div class="cam-lbl">R-PILLAR (RP)</div></div>
      <div class="cam-box"><img id="cam_left_repeater" /><div class="cam-lbl">L-REPEAT (LR)</div></div>
      <div class="cam-box"><img id="cam_right_repeater" /><div class="cam-lbl">R-REPEAT (RR)</div></div>
      <div class="cam-box"><img id="cam_rear" /><div class="cam-lbl">REAR (BK)</div></div>
    </div>
    <div style="margin-top:10px;font-size:10px;color:#7dd3fc;font-weight:700;">14-DIM COARSE MAP &amp; IMU VECTOR</div>
    <div id="egoBars"></div>
  </div>

  <div class="card" onclick="inspect('vision')">
    <h2 style="color:var(--emerald)">2. Spatial Vision Cortex <span class="tag">NO AvgPool(1,1)</span></h2>
    <div class="feat-item" onclick="event.stopPropagation();inspect('stem')">
      <div style="font-size:11px;color:#6ee7b7;font-weight:600;">Stage 0 · Stem Conv (16ch · 84&times;112)</div>
      <div class="feat-row"><img id="img_stem" /><div class="feat-meta"><strong>Lane &amp; Curb Geometry</strong>Sharp double-yellow centerlines, white sidewalk edges &amp; crosswalk paint.</div></div>
    </div>
    <div class="feat-item" onclick="event.stopPropagation();inspect('stride8')">
      <div style="font-size:11px;color:#fbbf24;font-weight:600;">Stride-8 High-Res Front Skip (24ch · 21&times;28)</div>
      <div class="feat-row"><img id="img_stride8" /><div class="feat-meta"><strong>4&times; Sharper Signals &amp; Peds</strong>Direct highway from front_wide + front_main into GRU, Traffic Light &amp; Control heads!</div></div>
    </div>
    <div class="feat-item" onclick="event.stopPropagation();inspect('spatial')">
      <div style="font-size:11px;color:#38bdf8;font-weight:600;">CoordConv + Learned 2&times;4 Spatial Strips</div>
      <div class="feat-row"><img id="img_spatial" /><div class="feat-meta"><strong>Explicit Left/Right &amp; Depth</strong>Replaces 1&times;1 pooling with 2&times;4 spatial bins &rarr; <code>[8, 192]</code> camera tokens.</div></div>
    </div>
  </div>

  <div class="card" onclick="inspect('attn')">
    <h2 style="color:var(--violet)">3. 360° Attention &amp; GRU <span class="tag">4-Head + 384-d</span></h2>
    <div style="font-size:10px;color:var(--muted);margin:4px 0 6px;">Live 4-Head Cross-Camera Self-Attention <code>[8&times;8]</code> (FW,FM,FB,LP,RP,LR,RR,BK):</div>
    <canvas id="attnCanvas" width="260" height="210"></canvas>
    <div style="font-size:10px;color:var(--muted);margin:8px 0 5px;">Live 384-d <code>GRUCell</code> Hidden State <code>h_t</code> (16&times;24 · Cyan=+ · Magenta=&minus;):</div>
    <canvas id="gruCanvas" width="260" height="175"></canvas>
    <div class="metrics-row">
      <div class="metric-box"><div class="k">GRU L2 Norm</div><div class="v" id="gruNorm" style="color:var(--violet);font-size:17px;">0.00</div></div>
      <div class="metric-box"><div class="k">Active Neurons</div><div class="v" id="gruActive" style="color:var(--cyan);font-size:17px;">0/384</div></div>
    </div>
  </div>

  <div class="card" onclick="inspect('output')">
    <h2 style="color:var(--amber)">4. Pure E2E Neural Outputs <span class="tag">ZERO RULES</span></h2>
    <canvas id="bevCanvas" width="320" height="205" style="margin-top:6px;"></canvas>
    <div class="tl-box" id="tlBox">
      <div class="bulbs">
        <div class="bulb" id="bulbG"></div>
        <div class="bulb" id="bulbY"></div>
        <div class="bulb" id="bulbR"></div>
      </div>
      <div>
        <div style="font-size:11px;font-weight:700;" id="tlTitle">GREEN / CLEAR</div>
        <div style="font-size:10px;color:var(--muted);" id="tlSub">Vision-only from 8 cameras</div>
      </div>
    </div>
    <div class="metrics-row">
      <div class="metric-box"><div class="k">Pred Target Speed</div><div class="v" id="outSpd" style="color:var(--cyan);">0.0 <span style="font-size:11px;color:var(--muted);">km/h</span></div></div>
      <div class="metric-box"><div class="k">Physical Hazard</div><div class="v" id="outHaz" style="color:var(--emerald);">0%</div></div>
    </div>
    <div style="margin-top:8px;background:#0b1120;border:1px solid #38bdf8;border-radius:10px;padding:9px;">
      <div style="font-size:10px;color:var(--amber);font-weight:700;margin-bottom:6px;">DIRECT NEURAL ACTUATION (NO PURE PURSUIT)</div>
      <div style="display:flex;align-items:center;gap:12px;">
        <canvas id="wheelCanvas" width="76" height="76" style="width:76px;height:76px;flex-shrink:0;"></canvas>
        <div style="flex:1;">
          <div class="bar-row"><div class="bar-lbl"><span>Neural Steer</span><span id="outStr">+0.00</span></div><div class="bar-track"><div id="barStr" class="bar-fill" style="background:var(--cyan);width:50%;"></div></div></div>
          <div class="bar-row"><div class="bar-lbl"><span>Neural Throttle</span><span id="outThr">0%</span></div><div class="bar-track"><div id="barThr" class="bar-fill" style="background:var(--emerald);width:0%;"></div></div></div>
          <div class="bar-row"><div class="bar-lbl"><span>Neural Brake</span><span id="outBrk">0%</span></div><div class="bar-track"><div id="barBrk" class="bar-fill" style="background:var(--red);width:0%;"></div></div></div>
        </div>
      </div>
    </div>
  </div>
</div>

<div class="inspector">
  <div><strong style="color:var(--cyan);" id="inspTitle">Click any stage to inspect exact FSD v3.0 tensor flow</strong> — <span id="inspDesc" style="color:var(--muted);">All feature maps, 8&times;8 cross-camera attention weights, 384-d GRU states, vision traffic-light probabilities, and direct controls are real PyTorch activations from tesla_fsd_v3_8cam.pt.</span></div>
  <div style="color:var(--muted);font-variant-numeric:tabular-nums;" id="inspMeta">5.95 ms Rust CPU · 168 FPS · Zero Rules</div>
</div>

<script>
const FRAMES = {data_json};
const CAMS = {json.dumps(list(FSD_V3_CAMERAS))};
const CAM_SHORT = {json.dumps(list(CAM_SHORT))};
const INFO = {{
  input: ["Stage 1 · 8-Camera Ring + 14-Dim Map/IMU", "8 synchronized 224×168 HW4 cameras + 14-d coarse map/IMU vector (speed, prev steer, yaw, nav turn, dist-to-turn, lane-change cue, two-way flag, noisy 10m/25m GPS). ZERO oracle traffic-light or obstacle flags."],
  vision: ["Stage 2 · Spatial Vision Cortex", "Weight-shared MobileNetV3-Small with CoordConv + learned 2×4 spatial strips (zero 1×1 global pooling blindness) plus a stride-8 high-resolution front skip branch."],
  stem: ["Stage 0 · Stem Conv (16ch, 84×112)", "Detects crisp double-yellow centerlines, white sidewalk curbs, crosswalk paint, and vehicle edges."],
  stride8: ["Stride-8 High-Res Front Skip (21×28)", "Taps features[:4] on front_wide + front_main at 4× higher resolution than final feature maps so 4-px traffic-light bulbs and crosswalk pedestrians pass straight into GRU, Traffic Light, Hazard, and Control heads."],
  spatial: ["CoordConv + 2×4 Spatial Strips", "Appends normalized (x,y) coordinate channels to 6×7 feature maps and compresses via Conv2d into 2×4 spatial bins per camera (Near/Far × 4 horizontal strips) before 360° self-attention."],
  attn: ["Stage 3 · 4-Head 360° Cross-Camera Self-Attention + 384-d GRU", "8 camera tokens (192-d each + learned camera pose embeddings) attend across all 360 degrees, then fuse with 128-d hi-res front skip + 96-d map MLP into a recurrent 384-d GRUCell."],
  output: ["Stage 4 · Pure End-to-End Neural Actuation", "Zero Pure Pursuit rules, zero speed caps, zero oracle signals: direct neural controls [steer, throttle, brake], vision-only traffic light [G/Y/R], physical hazard, target speed, and 8-WP BEV ribbon."]
}};

let idx = 0, playing = true, tick = 0;
const scrubber = document.getElementById("scrubber");
const playBtn = document.getElementById("playBtn");

function inspect(key) {{
  const [t, d] = INFO[key] || INFO.input;
  document.getElementById("inspTitle").textContent = t;
  document.getElementById("inspDesc").textContent = d;
}}

function jumpScenario(sc) {{
  const found = FRAMES.findIndex(f => f.scenario === sc);
  if (found >= 0) {{ idx = found; scrubber.value = idx; renderFrame(FRAMES[idx]); }}
}}

playBtn.onclick = () => {{ playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; }};
scrubber.oninput = () => {{ idx = parseInt(scrubber.value, 10); renderFrame(FRAMES[idx]); }};

function turbo(v) {{
  v = Math.max(0, Math.min(1, v));
  const r = Math.min(255, Math.max(0, Math.round((1.6 * Math.max(0, v - 0.42) + 0.15 * v) * 255)));
  const g = Math.min(255, Math.max(0, Math.round((Math.sin(v * Math.PI * 0.92) * 0.95 + 0.06) * 255)));
  const b = Math.min(255, Math.max(0, Math.round((0.92 * Math.exp(-((v - 0.38) ** 2) / 0.12) + 0.14 * (1 - v)) * 255)));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function renderFrame(f) {{
  document.getElementById("frameLbl").textContent = `${{String(f.idx + 1).padStart(2, "0")}}/${{FRAMES.length}} · ${{f.scenario_label}}`;
  for (const c of CAMS) document.getElementById("cam_" + c).src = "data:image/jpeg;base64," + f.cams[c];
  document.getElementById("img_stem").src = "data:image/jpeg;base64," + f.stem_img;
  document.getElementById("img_stride8").src = "data:image/jpeg;base64," + f.stride8_img;
  document.getElementById("img_spatial").src = "data:image/jpeg;base64," + f.spatial_img;

  const navStr = f.nav_cmd < 0 ? "LEFT" : (f.nav_cmd > 0 ? "RIGHT" : "STRAIGHT");
  const egoRows = [
    ["Speed", f.speed_kmh.toFixed(1) + " km/h", Math.min(1, f.speed_kmh / 50), "#38bdf8"],
    ["Route Turn", `${{navStr}} (${{f.dist_to_turn_m.toFixed(0)}}m)`, Math.max(0.1, 1 - f.dist_to_turn_m / 60), "#a78bfa"],
    ["Road Meta", f.is_two_way ? "2-WAY DOUBLE-YELLOW" : "1-WAY AVENUE", f.is_two_way ? 1.0 : 0.45, "#fbbf24"],
    ["Prev Steer / Yaw", `${{f.prev_steer >= 0 ? "+" : ""}}${{f.prev_steer.toFixed(2)}} · ${{f.yaw_rate_dps.toFixed(1)}}°/s`, Math.min(1, Math.abs(f.prev_steer) + Math.abs(f.yaw_rate_dps) / 60), "#f472b6"]
  ];
  document.getElementById("egoBars").innerHTML = egoRows.map(([k, v, frac, col]) =>
    `<div class="bar-row"><div class="bar-lbl"><span>${{k}}</span><span>${{v}}</span></div><div class="bar-track"><div class="bar-fill" style="width:${{Math.max(4, frac*100).toFixed(0)}}%;background:${{col}};"></div></div></div>`
  ).join("");

  // 8x8 Cross-Camera Self-Attention Heatmap
  const ac = document.getElementById("attnCanvas").getContext("2d");
  ac.fillStyle = "#090e1a"; ac.fillRect(0, 0, 260, 210);
  const ax0 = 32, ay0 = 18, cellA = 22;
  let aMax = 0.25;
  for (const row of f.attn) for (const v of row) if (v > aMax) aMax = v;
  ac.font = "9px monospace"; ac.fillStyle = "#94a3b8";
  for (let i = 0; i < 8; i++) {{
    ac.fillText(CAM_SHORT[i], ax0 + i * cellA + 4, ay0 - 5);
    ac.fillText(CAM_SHORT[i], 6, ay0 + i * cellA + 14);
  }}
  for (let r = 0; r < 8; r++) {{
    for (let c = 0; c < 8; c++) {{
      ac.fillStyle = turbo(f.attn[r][c] / aMax);
      ac.fillRect(ax0 + c * cellA + 1, ay0 + r * cellA + 1, cellA - 2, cellA - 2);
    }}
  }}

  // 384-d GRU Hidden Grid (16x24)
  const gc = document.getElementById("gruCanvas").getContext("2d");
  gc.fillStyle = "#090e1a"; gc.fillRect(0, 0, 260, 175);
  let norm2 = 0, act = 0, hi = 0.25;
  for (const v of f.gru) {{ norm2 += v * v; if (Math.abs(v) > 0.25) act++; if (Math.abs(v) > hi) hi = Math.abs(v); }}
  const cw = 10, ch = 10, gx0 = 10, gy0 = 7;
  for (let r = 0; r < 16; r++) {{
    for (let c = 0; c < 24; c++) {{
      const val = f.gru[r * 24 + c] / hi, m = Math.min(1, Math.abs(val));
      gc.fillStyle = val >= 0
        ? `rgb(${{Math.round(18+42*m)}},${{Math.round(32+195*m)}},${{Math.round(58+195*m)}})`
        : `rgb(${{Math.round(34+210*m)}},${{Math.round(22+90*m)}},${{Math.round(48+140*m)}})`;
      gc.fillRect(gx0 + c * cw + 1, gy0 + r * ch + 1, cw - 2, ch - 2);
    }}
  }}
  document.getElementById("gruNorm").textContent = Math.sqrt(norm2).toFixed(2);
  document.getElementById("gruActive").textContent = `${{act}}/384`;

  // BEV 8-Waypoint Ribbon
  const bc = document.getElementById("bevCanvas").getContext("2d");
  const bw = 320, bh = 205, cx = bw / 2, cy = bh - 20;
  bc.fillStyle = "#090e1a"; bc.fillRect(0, 0, bw, bh);
  bc.strokeStyle = f.is_two_way ? "#eab308" : "#223654"; bc.lineWidth = f.is_two_way ? 2 : 1;
  bc.setLineDash(f.is_two_way ? [] : [6, 6]);
  bc.beginPath(); bc.moveTo(cx - 1.65 * 11.5, 10); bc.lineTo(cx - 1.65 * 11.5, bh - 10); bc.stroke();
  bc.strokeStyle = "#223654"; bc.lineWidth = 1; bc.setLineDash([6, 6]);
  bc.beginPath(); bc.moveTo(cx + 1.65 * 11.5, 10); bc.lineTo(cx + 1.65 * 11.5, bh - 10); bc.stroke();
  bc.setLineDash([]);
  bc.strokeStyle = "#34d399"; bc.lineWidth = 2; bc.beginPath(); bc.moveTo(cx, cy);
  for (const [x, z] of f.gt_waypoints) bc.lineTo(cx + x * 11.5, cy - z * 5.6);
  bc.stroke();
  const pCol = (f.hazard_prob > 0.5 || f.tl_class === 2) ? "#f59e0b" : "#38bdf8";
  bc.strokeStyle = pCol; bc.lineWidth = 4; bc.beginPath(); bc.moveTo(cx, cy);
  for (const [x, z] of f.pred_waypoints) bc.lineTo(cx + x * 11.5, cy - z * 5.6);
  bc.stroke();
  bc.fillStyle = "#e2e8f0"; bc.fillRect(cx - 8, cy - 11, 16, 22);

  // Vision-only Traffic Light Head
  const tlCols = ["#22c55e", "#facc15", "#ef4444"];
  const tlNames = ["GREEN / CLEAR", "YELLOW", "RED SIGNAL"];
  document.getElementById("bulbG").style.background = f.tl_class === 0 ? "#22c55e" : "#1e293b";
  document.getElementById("bulbY").style.background = f.tl_class === 1 ? "#facc15" : "#1e293b";
  document.getElementById("bulbR").style.background = f.tl_class === 2 ? "#ef4444" : "#1e293b";
  document.getElementById("tlBox").style.borderColor = tlCols[f.tl_class];
  document.getElementById("tlTitle").style.color = tlCols[f.tl_class];
  document.getElementById("tlTitle").textContent = `${{tlNames[f.tl_class]}} · ${{Math.round(f.tl_probs[f.tl_class]*100)}}%`;
  document.getElementById("tlSub").textContent = `Vision-Only: G ${{Math.round(f.tl_probs[0]*100)}}% · Y ${{Math.round(f.tl_probs[1]*100)}}% · R ${{Math.round(f.tl_probs[2]*100)}}%`;

  document.getElementById("outSpd").innerHTML = `${{f.target_speed_kmh.toFixed(1)}} <span style="font-size:11px;color:var(--muted);">km/h</span>`;
  const hazEl = document.getElementById("outHaz");
  hazEl.textContent = `${{Math.round(f.hazard_prob * 100)}}%`;
  hazEl.style.color = f.hazard_prob > 0.5 ? "#ef4444" : "#34d399";

  const st = f.controls.steer, th = f.controls.throttle, br = f.controls.brake;
  document.getElementById("outStr").textContent = `${{st >= 0 ? "+" : ""}}${{st.toFixed(2)}}`;
  document.getElementById("barStr").style.width = `${{Math.round((st + 1) * 50)}}%`;
  document.getElementById("outThr").textContent = `${{Math.round(th * 100)}}%`;
  document.getElementById("barThr").style.width = `${{Math.round(th * 100)}}%`;
  document.getElementById("outBrk").textContent = `${{Math.round(br * 100)}}%`;
  document.getElementById("barBrk").style.width = `${{Math.round(br * 100)}}%`;

  const wc = document.getElementById("wheelCanvas").getContext("2d");
  wc.fillStyle = "#090e1a"; wc.fillRect(0, 0, 76, 76);
  wc.strokeStyle = "#94a3b8"; wc.lineWidth = 4; wc.beginPath(); wc.arc(38, 38, 28, 0, Math.PI * 2); wc.stroke();
  const ang = st * 1.9;
  wc.strokeStyle = "#38bdf8"; wc.lineWidth = 4; wc.beginPath(); wc.moveTo(38, 38); wc.lineTo(38 + Math.sin(ang) * 24, 38 - Math.cos(ang) * 24); wc.stroke();
  wc.fillStyle = "#f8fafc"; wc.beginPath(); wc.arc(38, 38, 4, 0, Math.PI * 2); wc.fill();
}}

function drawBanner() {{
  const ctx = document.getElementById("flowCanvas").getContext("2d");
  ctx.fillStyle = "#090e1a"; ctx.fillRect(0, 0, 1280, 62);
  const nodes = [
    [95, "8 HW4 Cams + 14-d Map", "#38bdf8"],
    [325, "CoordConv + 2×4 Strips", "#34d399"],
    [555, "Stride-8 Front Skip", "#fbbf24"],
    [785, "4-Head 360° Attention", "#38bdf8"],
    [1005, "384-d GRUCell", "#a78bfa"],
    [1190, "Direct E2E Controls", "#fbbf24"]
  ];
  for (let i = 0; i < nodes.length - 1; i++) {{
    const x0 = nodes[i][0] + 74, x1 = nodes[i + 1][0] - 74;
    ctx.strokeStyle = "#1e3252"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x0, 31); ctx.lineTo(x1, 31); ctx.stroke();
    const p = ((tick * 0.03 + i * 0.18) % 1), px = x0 + (x1 - x0) * p;
    ctx.fillStyle = nodes[i + 1][2]; ctx.beginPath(); ctx.arc(px, 31, 4, 0, Math.PI * 2); ctx.fill();
  }}
  ctx.font = "bold 11px -apple-system, sans-serif"; ctx.textAlign = "center";
  for (const [x, lbl, col] of nodes) {{
    ctx.fillStyle = "#111b30"; ctx.strokeStyle = col; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.roundRect(x - 74, 14, 148, 34, 8); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#e2e8f0"; ctx.fillText(lbl, x, 35);
  }}
  tick++;
  requestAnimationFrame(drawBanner);
}}

renderFrame(FRAMES[0]);
drawBanner();
setInterval(() => {{
  if (!playing) return;
  idx = (idx + 1) % FRAMES.length;
  scrubber.value = idx;
  renderFrame(FRAMES[idx]);
}}, 220);
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    manifest_path = PROJECT_ROOT / "data/godot_fsd_v3_midtown/manifest.jsonl"
    ckpt_path = PROJECT_ROOT / "artifacts/fsd_v3/tesla_fsd_v3_8cam.pt"
    out_gif = PROJECT_ROOT / "docs/assets/neural_flow_fsd_v3.gif"
    out_html = PROJECT_ROOT / "docs/neural_visualizer.html"
    tmp_dir = Path("/tmp/fsd_v3_neural_frames")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("Extracting real FSD v3.0 activations across 4 Midtown scenarios (48 frames)...", flush=True)
    traces = extract_v3_traces(manifest_path, ckpt_path)
    for sc_key, sc_label, _, _ in SCENARIO_WINDOWS:
        sub = [t for t in traces if t["scenario"] == sc_key]
        tl_r = max(t["tl_probs"][2] for t in sub)
        hz = max(t["hazard_prob"] for t in sub)
        st = max(abs(t["controls"]["steer"]) for t in sub)
        print(f"  {sc_label:18s}: max|steer|={st:.2f} | max_haz={hz*100:.0f}% | max_TL_red={tl_r*100:.0f}%")

    print("Rendering 48 high-res FSD v3.0 activation flow frames...", flush=True)
    for i, tr in enumerate(traces):
        frame_img = render_v3_frame(tr, len(traces))
        frame_img.save(tmp_dir / f"frame_{i:03d}.png")

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    palette = tmp_dir / "palette.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "5", "-i", str(tmp_dir / "frame_%03d.png"),
            "-vf", "scale=1040:-1:flags=lanczos,palettegen=max_colors=192:stats_mode=diff",
            str(palette),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "5", "-i", str(tmp_dir / "frame_%03d.png"),
            "-i", str(palette),
            "-lavfi", "scale=1040:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
            str(out_gif),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Saved animated GIF -> {out_gif} ({out_gif.stat().st_size / (1024*1024):.2f} MB)")

    build_interactive_v3_html(traces, out_html)
    print(f"Saved interactive HTML visualizer -> {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
