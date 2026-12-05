"""Generate real-activation FSD v4.0 ("Neural World View") Layer-Flow GIF & interactive HTML visualizer.

Runs real sequential forward passes of the trained `TeslaFSDv4Model` (`artifacts/fsd_v4/tesla_fsd_v4_8cam.pt`)
across 48 Midtown Manhattan frames covering 4 core scenarios:
  1. Two-Way Double-Yellow Cruise (with surrounding vehicles & pedestrians)
  2. 90-Degree Manhattan Turn
  3. Vision-Only Red-Light Stop (Native 80x224 Upper-Horizon TL CNN)
  4. Grab3D Pedestrian Yield

Extracts genuine intermediate neural activations from EVERY v4.0 stage:
  - 8 synced HW4 cameras + 14-dim coarse map/IMU vector (ZERO oracle flags)
  - Stage 0 Stem (84x112), Stride-8 Front Skip (21x28), and Native Upper-Horizon 80x224 TL CNN
  - 2-Layer 4-Head 360-Degree Cross-Camera Self-Attention [8x8] matrix
  - 384-dim GRUCell Temporal Memory Grid (16x24)
  - LIVE 6-Channel Predicted BEV Neural World View (32x32, 40m x 40m) side-by-side with Ground-Truth BEV!
  - Direct End-to-End Neural Controls, Vision Traffic Light (G/Y/R), Physical Hazard & Target Speed

Exports:
  1. docs/assets/neural_flow_fsd_v4.gif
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
from PIL import Image, ImageDraw
from torchvision import transforms

from autopilot.bev_rasterizer import MidtownBEVRasterizer, render_bev_preview
from autopilot.fsd_v2_model import IMAGENET_MEAN, IMAGENET_STD
from autopilot.fsd_v3_model import (
    FSD_V3_CAMERAS,
    FSD_V3_IMG_SIZE,
    GRU_HIDDEN_DIM_V3,
    encode_ego_state_v3,
)
from autopilot.fsd_v4_model import TeslaFSDv4Model
from autopilot.visualize_neural_flow_v3 import (
    CAM_LABELS,
    CAM_SHORT,
    PROJECT_ROOT,
    blend_cam_heatmap,
    draw_flow_arrow,
    draw_rounded_panel,
    feat_map_to_rgb,
    img_to_b64,
    load_font,
    turbo_colormap,
)

FSD_IMG_H, FSD_IMG_W = FSD_V3_IMG_SIZE


def pick_v4_scenario_windows(rows: list[dict[str, Any]], win_len: int = 12) -> list[tuple[str, str, int, int]]:
    """Automatically find 4 clean, contiguous 12-frame Midtown windows for Cruise, Turn, Red Stop & Ped Yield."""
    valid_starts: list[int] = []
    for i in range(len(rows) - win_len):
        s0 = rows[i]["seq_id"]
        f0 = int(rows[i]["frame"])
        if all(rows[i + k]["seq_id"] == s0 and int(rows[i + k]["frame"]) == f0 + k for k in range(win_len)):
            valid_starts.append(i)

    def _best(score_fn, used: set[int]) -> int:
        best_i = valid_starts[0]
        best_s = -1e9
        for i in valid_starts:
            if any(abs(i - u) < win_len + 4 for u in used):
                continue
            sc = score_fn(rows[i : i + win_len])
            if sc > best_s:
                best_s = sc
                best_i = i
        used.add(best_i)
        return best_i

    used: set[int] = set()
    i_cruise = _best(
        lambda c: (
            sum(2.0 for r in c if r.get("is_two_way"))
            + sum(min(3, len(r.get("nearby_vehicles", []))) for r in c)
            + sum(min(2, len(r.get("nearby_peds", []))) for r in c)
            + (6.0 if c[0].get("lighting") == "NYC Golden Hour" else 0.0)
            + (4.0 if np.mean([r["speed_kmh"] for r in c]) > 20.0 else -10.0)
            - sum(3.0 for r in c if r.get("red_light"))
        ),
        used,
    )
    i_turn = _best(
        lambda c: (
            sum(3.5 for r in c if int(r.get("nav_cmd", 0)) != 0)
            + sum(min(1.0, abs(float(r.get("clean_steer", 0.0))) * 3.0) for r in c)
            + sum(min(2, len(r.get("nearby_vehicles", []))) for r in c)
            + (4.0 if np.mean([r["speed_kmh"] for r in c]) > 10.0 else -8.0)
        ),
        used,
    )
    i_red = _best(
        lambda c: (
            sum(4.0 for r in c if int(r.get("traffic_light_state", 0)) == 2)
            + sum(2.0 for r in c if int(r.get("traffic_light_state", 0)) == 1)
            + (6.0 if c[0].get("lighting") == "Midtown Noon" else 0.0)
            + sum(min(2, len(r.get("nearby_peds", []))) for r in c)
        ),
        used,
    )
    i_ped = _best(
        lambda c: (
            sum(5.0 for r in c if bool(r.get("pedestrian_ahead", False)))
            + sum(min(3, len(r.get("nearby_peds", []))) for r in c)
            + (5.0 if c[0].get("lighting") == "Manhattan Night" else 0.0)
        ),
        used,
    )
    return [
        ("cruise", "TWO-WAY BEV CRUISE", i_cruise, win_len),
        ("turn", "90° TURN + WORLD", i_turn, win_len),
        ("red_light", "VISION RED STOP", i_red, win_len),
        ("pedestrian", "PEDESTRIAN YIELD", i_ped, win_len),
    ]


def render_bev_with_ribbon(
    bev: np.ndarray,
    waypoints: list[list[float]] | None,
    size: int = 132,
    hazard_hi: bool = False,
) -> Image.Image:
    """Render Team-Blue BEV world image + ego car + optional glowing trajectory ribbon."""
    im = render_bev_preview(bev, size=size).convert("RGB")
    draw = ImageDraw.Draw(im)

    def _to_px(dx: float, dz: float) -> tuple[int, int]:
        u = max(0.0, min(1.0, (dx + 20.0) / 40.0))
        v = max(0.0, min(1.0, (32.0 - dz) / 40.0))
        return int(u * (size - 1)), int(v * (size - 1))

    if waypoints and len(waypoints) >= 2:
        pts = [_to_px(0.0, 2.0)] + [_to_px(wp[0], wp[1]) for wp in waypoints]
        col = (245, 158, 11) if hazard_hi else (56, 189, 248)
        for k in range(len(pts) - 1):
            draw.line([pts[k], pts[k + 1]], fill=col, width=3)

    ex, ey = _to_px(0.0, 0.0)
    draw.rounded_rectangle((ex - 4, ey - 8, ex + 4, ey + 8), radius=2, fill=(240, 248, 255), outline=(56, 189, 248), width=1)
    return im


def extract_v4_traces(
    manifest_path: Path,
    ckpt_path: Path,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, int, int]]]:
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    windows = pick_v4_scenario_windows(rows, win_len=12)
    rasterizer = MidtownBEVRasterizer()

    model = TeslaFSDv4Model(pretrained=False, num_cameras=8, with_aux_steer_cls=True)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()

    taps: dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def _hook(_mod, _inp, out):
            taps[name] = out.detach().cpu()

        return _hook

    def _attn_hook(mod, inp, _out):
        x_in = inp[0].detach()
        b, n, _ = x_in.shape
        h_in = mod.norm1(x_in)
        qkv = mod.qkv(h_in).reshape(b, n, 3, mod.num_heads, mod.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * mod.scale, dim=-1)
        taps["attn_8x8"] = attn[0].mean(dim=0).cpu()

    hooks = [
        model.features[0].register_forward_hook(make_hook("stem")),
        model.features[3].register_forward_hook(make_hook("stride8")),
        model.tl_crop_conv[3].register_forward_hook(make_hook("tl_upper")),
        model.cross_cam_attn2.register_forward_hook(_attn_hook),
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
        for sc_key, sc_label, start_i, count in windows:
            h = torch.zeros(1, GRU_HIDDEN_DIM_V3, dtype=torch.float32)
            for k in range(count):
                rec = rows[start_i + k]
                raw_cams: dict[str, Image.Image] = {}
                tensors = []
                for cname in FSD_V3_CAMERAS:
                    img = Image.open(PROJECT_ROOT / rec["cameras"][cname]).convert("RGB")
                    raw_cams[cname] = img
                    tensors.append(tf(img))
                x = torch.stack(tensors, dim=0).unsqueeze(0)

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

                wps, tgt_spd, haz_l, tl_l, ctrl, bev_occ, h_next = model(x, ego, h)
                h = h_next

                wps_np = wps[0].numpy()
                tgt_mps = float(tgt_spd[0, 0].item())
                haz_prob = float(torch.sigmoid(haz_l[0, 0]).item())
                tl_probs = torch.softmax(tl_l[0], dim=-1).numpy()
                tl_cls = int(np.argmax(tl_probs))
                bev_pred = bev_occ[0].numpy()  # [6, 32, 32] in [0, 1]

                ep = rec.get("ego_pos", [0.0, 0.0])
                bev_gt = rasterizer.rasterize(
                    float(ep[0]),
                    float(ep[1]),
                    float(rec.get("ego_yaw", 0.0)),
                    rec.get("nearby_vehicles", []),
                    rec.get("nearby_peds", []),
                )

                raw_st = float(np.clip(ctrl[0, 0].item(), -1.0, 1.0))
                raw_th = float(np.clip(ctrl[0, 1].item(), 0.0, 1.0))
                raw_br = float(np.clip(ctrl[0, 2].item(), 0.0, 1.0))
                thr = 0.0 if raw_th < 0.03 else raw_th
                brk = 0.0 if raw_br < 0.03 else raw_br
                if brk >= thr and brk >= 0.08:
                    thr = 0.0
                elif thr > brk and thr >= 0.05:
                    brk = 0.0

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
                        "is_two_way": bool(rec.get("is_two_way", False)),
                        "prev_steer": float(rec["prev_steer"]),
                        "yaw_rate_dps": float(rec["yaw_rate_dps"]),
                        "gt_tl_state": int(rec.get("traffic_light_state", 0)),
                        "gt_waypoints": rec["waypoints"],
                        "pred_waypoints": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in wps_np],
                        "target_speed_kmh": round(tgt_mps * 3.6, 1),
                        "hazard_prob": round(haz_prob, 3),
                        "tl_probs": [round(float(p), 3) for p in tl_probs],
                        "tl_class": tl_cls,
                        "controls": {"steer": round(raw_st, 3), "throttle": round(thr, 3), "brake": round(brk, 3)},
                        "raw_cams": raw_cams,
                        "stem_fm": taps["stem"][1].numpy(),
                        "stride8_fm": taps["stride8"][1].numpy(),
                        "tl_upper_fm": taps["tl_upper"][0].numpy(),
                        "attn_8x8": taps["attn_8x8"].numpy(),
                        "ego_vec": taps["ego_emb"][0].numpy(),
                        "gru_vec": h[0].numpy(),
                        "bev_pred": bev_pred,
                        "bev_gt": bev_gt,
                    }
                )
                global_idx += 1

    for hk in hooks:
        hk.remove()
    return traces, windows


def render_v4_frame(tr: dict[str, Any], total_frames: int) -> Image.Image:
    W, H = 1280, 680
    img = Image.new("RGB", (W, H), (7, 11, 20))
    draw = ImageDraw.Draw(img)

    f_title = load_font(18, bold=True)
    f_sub = load_font(11, bold=False)
    f_hdr = load_font(12, bold=True)
    f_tiny = load_font(10, bold=False)
    f_micro = load_font(9, bold=False)
    f_big = load_font(19, bold=True)

    for gx in range(0, W, 40):
        draw.line([(gx, 0), (gx, H)], fill=(13, 19, 33), width=1)
    for gy in range(0, H, 40):
        draw.line([(0, gy), (W, gy)], fill=(13, 19, 33), width=1)

    draw.rectangle([(0, 0), (W, 56)], fill=(11, 18, 33))
    draw.line([(0, 56), (W, 56)], fill=(32, 62, 102), width=1)
    draw.text((18, 9), "TESLA FSD v4.0 (NEURAL WORLD VIEW) — REAL-TIME ACTIVATION & BEV FLOW", fill=(241, 245, 249), font=f_title)
    draw.text(
        (18, 34),
        "Real Activations · 8-Cam + Native 80×224 TL CNN + 2L Cross-Cam Attn + 384-d GRU -> 6-Ch BEV World Reconstruction & Direct E2E Controls",
        fill=(148, 163, 184),
        font=f_sub,
    )
    badge_col = (239, 68, 68) if (tr["hazard_prob"] > 0.55 or tr["tl_class"] == 2) else (56, 189, 248)
    draw_rounded_panel(draw, (W - 278, 11, W - 14, 45), (16, 26, 44), badge_col, radius=8, width=2)
    draw.text((W - 266, 21), f"{tr['idx']+1:02d}/{total_frames} · {tr['scenario_label']}", fill=(226, 232, 240), font=f_hdr)

    phase = (tr["idx"] * 0.24) % 1.0

    # COL 1: 8 Cameras + 14-d Map
    draw_rounded_panel(draw, (14, 68, 314, 666), (12, 19, 34), (36, 62, 98), radius=12)
    draw.text((26, 78), "1. 8-CAM + 14-D MAP INPUTS", fill=(56, 189, 248), font=f_hdr)
    draw.text((26, 95), f"[1,8,3,168,224] + [1,14] · {tr['lighting']}", fill=(148, 163, 184), font=f_tiny)

    cw, ch = 132, 74
    for ci, (cname, lbl) in enumerate(CAM_LABELS):
        cx = 26 + (ci % 2) * 142
        cy = 116 + (ci // 2) * 84
        img.paste(tr["raw_cams"][cname].resize((cw, ch), Image.Resampling.BILINEAR), (cx, cy))
        outline_c = (56, 189, 248) if ci != 1 else (251, 191, 36)
        draw.rectangle([(cx, cy), (cx + cw, cy + ch)], outline=outline_c, width=1)
        draw.rectangle([(cx, cy + ch - 14), (cx + cw, cy + ch)], fill=(8, 12, 22))
        draw.text((cx + 4, cy + ch - 13), f"{lbl} ({CAM_SHORT[ci]})", fill=(186, 230, 253), font=f_micro)

    draw_rounded_panel(draw, (26, 456, 302, 654), (10, 16, 28), (42, 68, 104), radius=8)
    draw.text((36, 464), "14-D MAP & IMU (ZERO ORACLES)", fill=(125, 211, 252), font=f_hdr)
    nav_s = {-1: "LEFT", 0: "STRAIGHT", 1: "RIGHT"}.get(tr["nav_cmd"], "STRAIGHT")
    ego_rows = [
        ("Speed", f"{tr['speed_kmh']:.1f} km/h", min(1.0, tr["speed_kmh"] / 50.0), (56, 189, 248)),
        ("Route Nav", f"{nav_s} ({tr['dist_to_turn_m']:.0f}m)", max(0.1, 1.0 - tr["dist_to_turn_m"] / 60.0), (167, 139, 250)),
        ("Road Type", "2-WAY YELLOW" if tr["is_two_way"] else "1-WAY AVE", 1.0 if tr["is_two_way"] else 0.45, (251, 191, 36)),
        ("Prev Steer", f"{tr['prev_steer']:+.2f}", abs(tr["prev_steer"]), (244, 114, 182)),
        ("Yaw Rate", f"{tr['yaw_rate_dps']:+.1f}°/s", min(1.0, abs(tr["yaw_rate_dps"]) / 35.0), (96, 165, 250)),
        ("BEV Supervision", "6-Ch 32×32 (40m×40m)", 1.0, (56, 189, 248)),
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

    # COL 2: Spatial Vision Cortex + Native Upper-Horizon Traffic Light CNN!
    draw_rounded_panel(draw, (344, 68, 618, 536), (12, 19, 34), (36, 62, 98), radius=12)
    draw.text((356, 78), "2. SPATIAL VISION + TL CNN", fill=(52, 211, 153), font=f_hdr)
    draw.text((356, 95), "CoordConv + Stride-8 + Native 80×224 TL Band", fill=(148, 163, 184), font=f_tiny)

    fm_img = tr["raw_cams"]["front_main"]
    fm_upper = fm_img.crop((0, int(fm_img.height * 8 / 168), fm_img.width, int(fm_img.height * 88 / 168)))
    stages = [
        ("Stage 0 · Stem (16ch · 84×112)", "Double-Yellow, Curbs & Crosswalk Paint", tr["stem_fm"], fm_img, 114),
        ("Stride-8 High-Res Front Skip (21×28)", "Mid-Field Cars, Curbs & Crosswalk Peds", tr["stride8_fm"], fm_img, 234),
        ("Native Upper-Horizon TL CNN (80×224)", "Native-Pixel Overhead Traffic-Light Bulbs!", tr["tl_upper_fm"], fm_upper, 354),
    ]
    for title_s, desc_s, fmap, base_im, sy in stages:
        ov = blend_cam_heatmap(base_im, fmap, 120, 74, alpha=0.60)
        hm = feat_map_to_rgb(fmap, 120, 74)
        img.paste(ov, (356, sy + 16))
        img.paste(hm, (484, sy + 16))
        draw.rectangle([(356, sy + 16), (476, sy + 90)], outline=(52, 211, 153), width=1)
        draw.rectangle([(484, sy + 16), (604, sy + 90)], outline=(56, 189, 248), width=1)
        draw.text((356, sy), title_s, fill=(226, 232, 240), font=f_tiny)
        draw.text((356, sy + 94), desc_s, fill=(148, 163, 184), font=f_micro)

    draw_rounded_panel(draw, (356, 474, 606, 524), (14, 24, 42), (56, 189, 248), radius=8)
    draw.text((366, 482), "BEV WORLD LATENT FEEDBACK [128-d]", fill=(56, 189, 248), font=f_tiny)
    draw.text((366, 498), "32×32 BEV Latent -> Policy & Hazard", fill=(203, 213, 225), font=f_micro)

    draw_rounded_panel(draw, (344, 586, 618, 666), (12, 19, 34), (42, 68, 104), radius=12)
    draw.text((356, 595), "EGO MAP MLP EMBEDDING [96-d]", fill=(125, 211, 252), font=f_hdr)
    evec = tr["ego_vec"].reshape(4, 24)
    enorm = (evec - evec.min()) / max(evec.max() - evec.min(), 1e-5)
    img.paste(Image.fromarray(turbo_colormap(enorm)).resize((250, 38), Image.Resampling.NEAREST), (356, 618))
    draw.rectangle([(356, 618), (606, 656)], outline=(125, 211, 252), width=1)

    draw_flow_arrow(draw, 618, 220, 648, 220, (phase + 0.35) % 1.0, (52, 211, 153))
    draw_flow_arrow(draw, 618, 498, 648, 498, (phase + 0.50) % 1.0, (56, 189, 248))

    # COL 3: 2-Layer 360° Cross-Cam Attention + 384-d GRU
    draw_rounded_panel(draw, (648, 68, 924, 666), (12, 19, 34), (56, 82, 132), radius=12)
    draw.text((660, 78), "3. 2L 360° ATTN & 384-GRU", fill=(167, 139, 250), font=f_hdr)
    draw.text((660, 95), "2-Layer 4-Head Attn [8×8] -> GRU [384]", fill=(148, 163, 184), font=f_tiny)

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
    draw.text((662, 325), "Layer-2 4-Head 360° Cross-Camera Attention", fill=(186, 230, 253), font=f_micro)

    g_mat = tr["gru_vec"].reshape(16, 24)
    g_hi = max(float(np.percentile(np.abs(g_mat), 96)), 1e-4)
    gx0, gy0, gcell = 664, 352, 10
    for r in range(16):
        for c in range(24):
            val = float(g_mat[r, c]) / g_hi
            mag = min(1.0, abs(val))
            col = (
                (int(18 + 42 * mag), int(32 + 195 * mag), int(58 + 195 * mag))
                if val >= 0
                else (int(34 + 210 * mag), int(22 + 90 * mag), int(48 + 140 * mag))
            )
            draw.rounded_rectangle((gx0 + c * gcell + 1, gy0 + r * gcell + 1, gx0 + (c + 1) * gcell - 1, gy0 + (r + 1) * gcell - 1), radius=2, fill=col)
    draw.rectangle([(gx0 - 2, gy0 - 2), (gx0 + 24 * gcell + 2, gy0 + 16 * gcell + 2)], outline=(167, 139, 250), width=1)
    draw.text((664, 518), "Live 384-d GRU Hidden State h_t (T=8 BPTT)", fill=(196, 181, 253), font=f_micro)

    draw_rounded_panel(draw, (662, 540, 910, 654), (16, 23, 42), (56, 189, 248), radius=8)
    draw.text((672, 549), "WORLD-TO-POLICY FUSION [512-d]", fill=(56, 189, 248), font=f_tiny)
    draw.text((672, 567), f"||h_t||={float(np.linalg.norm(tr['gru_vec'])):.2f} · Active {int(np.sum(np.abs(tr['gru_vec']) > 0.25))}/384", fill=(226, 232, 240), font=f_tiny)
    draw.text((672, 586), "6 PARALLEL PURE NEURAL HEADS:", fill=(125, 211, 252), font=f_micro)
    draw.text((672, 602), "• 6-Ch BEV World Reconstruction (32×32)", fill=(203, 213, 225), font=f_micro)
    draw.text((672, 617), "• Direct Controls [steer, thr, brk]", fill=(203, 213, 225), font=f_micro)
    draw.text((672, 632), "• Vision TL · Physical Hazard · 8-WP", fill=(203, 213, 225), font=f_micro)

    draw_flow_arrow(draw, 924, 220, 954, 220, (phase + 0.68) % 1.0, (56, 189, 248))
    draw_flow_arrow(draw, 924, 510, 954, 510, (phase + 0.84) % 1.0, (251, 191, 36))

    # COL 4: LIVE NEURAL WORLD VIEW (PRED vs GT BEV) + PURE E2E OUTPUTS!
    draw_rounded_panel(draw, (954, 68, 1266, 666), (12, 19, 34), (36, 82, 138), radius=12)
    draw.text((966, 78), "4. NEURAL WORLD & CONTROLS", fill=(56, 189, 248), font=f_hdr)
    draw.text((966, 95), "Predicted BEV (0% Sim GT) vs Ground Truth", fill=(148, 163, 184), font=f_tiny)

    haz_hi = tr["hazard_prob"] > 0.55 or tr["tl_class"] == 2
    pred_bev_im = render_bev_with_ribbon(tr["bev_pred"], tr["pred_waypoints"], size=134, hazard_hi=haz_hi)
    gt_bev_im = render_bev_with_ribbon(tr["bev_gt"], tr["gt_waypoints"], size=134, hazard_hi=False)

    img.paste(pred_bev_im, (968, 128))
    img.paste(gt_bev_im, (1118, 128))
    draw.rectangle([(968, 128), (1102, 262)], outline=(56, 189, 248), width=2)
    draw.rectangle([(1118, 128), (1252, 262)], outline=(52, 211, 153), width=1)
    draw.text((968, 114), "NEURAL BEV PRED (LIVE)", fill=(56, 189, 248), font=f_micro)
    draw.text((1118, 114), "SIMULATOR GT (EVAL ONLY)", fill=(52, 211, 153), font=f_micro)
    draw.text((968, 268), "Blue=Veh · Orange=Ped · Yel=2-Way · White=Xwalk", fill=(148, 163, 184), font=f_micro)

    # Vision Traffic Light Head
    tl_cls = tr["tl_class"]
    tl_probs = tr["tl_probs"]
    tl_cols = [(34, 197, 94), (250, 204, 21), (239, 68, 68)]
    tl_names = ["GREEN / CLEAR", "YELLOW", "RED SIGNAL"]
    draw_rounded_panel(draw, (968, 290, 1252, 362), (10, 16, 28), tl_cols[tl_cls], radius=8, width=2 if tl_cls > 0 else 1)
    draw.text((978, 297), "NATIVE 80×224 VISION TRAFFIC LIGHT HEAD", fill=(148, 163, 184), font=f_micro)
    for bi, bc in enumerate(tl_cols):
        bx, by = 992 + bi * 28, 334
        lit = bi == tl_cls
        draw.ellipse((bx - 10, by - 10, bx + 10, by + 10), fill=bc if lit else (26, 34, 48), outline=bc, width=2 if lit else 1)
    draw.text((1076, 316), f"{tl_names[tl_cls]}  {tl_probs[tl_cls]*100:.0f}%", fill=tl_cols[tl_cls], font=f_hdr)
    draw.text((1076, 336), f"G:{tl_probs[0]*100:.0f}% · Y:{tl_probs[1]*100:.0f}% · R:{tl_probs[2]*100:.0f}%", fill=(148, 163, 184), font=f_micro)

    # Speed & Hazard
    draw_rounded_panel(draw, (968, 374, 1104, 444), (10, 16, 28), (42, 68, 104), radius=8)
    draw.text((978, 381), "PRED TARGET SPEED", fill=(148, 163, 184), font=f_micro)
    draw.text((978, 402), f"{tr['target_speed_kmh']:.1f}", fill=(56, 189, 248), font=f_big)
    draw.text((1048, 410), "km/h", fill=(148, 163, 184), font=f_tiny)

    haz_c = (239, 68, 68) if tr["hazard_prob"] > 0.50 else (16, 185, 129)
    draw_rounded_panel(draw, (1114, 374, 1252, 444), (10, 16, 28), haz_c, radius=8, width=2 if tr["hazard_prob"] > 0.50 else 1)
    draw.text((1124, 381), "PHYSICAL HAZARD", fill=(148, 163, 184), font=f_micro)
    draw.text((1124, 402), f"{tr['hazard_prob']*100:.0f}%", fill=haz_c, font=f_big)

    # Direct Neural Controls
    draw_rounded_panel(draw, (968, 458, 1252, 654), (10, 16, 28), (56, 189, 248), radius=8, width=2)
    draw.text((980, 468), "DIRECT E2E CONTROLS (NO RULES)", fill=(56, 189, 248), font=f_hdr)

    steer, thr, brk = tr["controls"]["steer"], tr["controls"]["throttle"], tr["controls"]["brake"]
    wcx, wcy, wr = 1018, 558, 34
    draw.ellipse((wcx - wr, wcy - wr, wcx + wr, wcy + wr), outline=(148, 163, 184), width=4)
    ang = steer * math.radians(110.0)
    draw.line([(wcx, wcy), (wcx + int(math.sin(ang) * (wr - 4)), wcy - int(math.cos(ang) * (wr - 4)))], fill=(56, 189, 248), width=4)
    draw.ellipse((wcx - 5, wcy - 5, wcx + 5, wcy + 5), fill=(241, 245, 249))
    draw.text((wcx - 28, wcy + 42), f"STR {steer:+.2f}", fill=(226, 232, 240), font=f_tiny)

    for blbl, bval, bcol, by in (("THROTTLE", thr, (34, 197, 94), 510), ("BRAKE", brk, (239, 68, 68), 564)):
        draw.text((1074, by), f"{blbl}  {bval*100:.0f}%", fill=(203, 213, 225), font=f_tiny)
        draw.rounded_rectangle((1074, by + 16, 1238, by + 30), radius=5, fill=(24, 34, 52))
        bw = int(164 * max(0.0, min(1.0, bval)))
        if bw > 2:
            draw.rounded_rectangle((1074, by + 16, 1074 + bw, by + 30), radius=5, fill=bcol)

    draw.text((1074, 622), f"SCENARIO: {tr['scenario_label']}", fill=(125, 211, 252), font=f_micro)
    return img


def build_interactive_v4_html(traces: list[dict[str, Any]], out_html: Path) -> None:
    compact_frames: list[dict[str, Any]] = []
    for tr in traces:
        fm_img = tr["raw_cams"]["front_main"]
        fm_upper = fm_img.crop((0, int(fm_img.height * 8 / 168), fm_img.width, int(fm_img.height * 88 / 168)))
        haz_hi = tr["hazard_prob"] > 0.55 or tr["tl_class"] == 2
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
                "cams": {
                    c: img_to_b64(tr["raw_cams"][c].resize((120, 84), Image.Resampling.BILINEAR), quality=72)
                    for c in FSD_V3_CAMERAS
                },
                "stem_img": img_to_b64(blend_cam_heatmap(fm_img, tr["stem_fm"], 136, 92, 0.58), quality=75),
                "stride8_img": img_to_b64(blend_cam_heatmap(fm_img, tr["stride8_fm"], 136, 92, 0.60), quality=75),
                "tl_upper_img": img_to_b64(blend_cam_heatmap(fm_upper, tr["tl_upper_fm"], 136, 68, 0.60), quality=75),
                "bev_pred_img": img_to_b64(render_bev_with_ribbon(tr["bev_pred"], tr["pred_waypoints"], 192, haz_hi), quality=86),
                "bev_gt_img": img_to_b64(render_bev_with_ribbon(tr["bev_gt"], tr["gt_waypoints"], 192, False), quality=86),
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
<title>Tesla FSD v4.0 (Neural World View) — Real-Time Activation &amp; BEV Visualizer</title>
<style>
  :root {{
    --bg: #070b14; --panel: #0e1626; --border: #1e3558;
    --cyan: #38bdf8; --emerald: #34d399; --violet: #a78bfa; --amber: #fbbf24; --red: #ef4444;
    --text: #e2e8f0; --muted: #94a3b8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif; }}
  body {{ background: var(--bg); color: var(--text); padding: 16px 20px; min-height: 100vh; }}
  header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }}
  h1 {{ font-size: 19px; letter-spacing: 0.3px; color: #f8fafc; }}
  .sub {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
  .controls {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  button {{ background: #132038; color: var(--text); border: 1px solid #2c4a78; border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; transition: 0.15s; }}
  button:hover {{ border-color: var(--cyan); color: #fff; background: #1a2d4f; }}
  button.primary {{ background: #0284c7; border-color: var(--cyan); color: #fff; }}
  input[type=range] {{ width: 190px; accent-color: var(--cyan); }}
  .stage-grid {{ display: grid; grid-template-columns: 1.02fr 0.98fr 0.98fr 1.18fr; gap: 12px; }}
  @media (max-width: 1220px) {{ .stage-grid {{ grid-template-columns: 1fr 1fr; }} }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 12px; }}
  .card h2 {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
  .tag {{ font-size: 10px; padding: 2px 7px; border-radius: 99px; background: #15243e; color: var(--muted); font-weight: 600; }}
  .cam-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 6px; }}
  .cam-box {{ position: relative; border-radius: 6px; overflow: hidden; border: 1px solid #243d63; }}
  .cam-box.front {{ border-color: #38bdf8; }}
  .cam-box img {{ width: 100%; display: block; }}
  .cam-lbl {{ position: absolute; bottom: 0; left: 0; right: 0; background: rgba(7,11,20,0.82); font-size: 9px; padding: 1px 5px; color: #bae6fd; }}
  .bar-row {{ margin-top: 6px; }}
  .bar-lbl {{ display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); margin-bottom: 2px; }}
  .bar-track {{ height: 7px; background: #162238; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; transition: width 0.12s linear; }}
  .feat-item {{ margin-top: 8px; background: #0a101e; border: 1px solid #1d3150; border-radius: 10px; padding: 8px; }}
  .feat-row {{ display: flex; align-items: center; gap: 8px; margin-top: 5px; }}
  .feat-row img {{ width: 112px; height: 70px; object-fit: cover; border-radius: 6px; border: 1px solid #274066; }}
  .feat-meta {{ font-size: 11px; color: var(--muted); line-height: 1.35; }}
  .feat-meta strong {{ color: #e2e8f0; display: block; margin-bottom: 2px; }}
  .bev-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 6px; }}
  .bev-box {{ background: #090e1a; border: 1px solid #1e3558; border-radius: 10px; padding: 6px; text-align: center; }}
  .bev-box.pred {{ border-color: #38bdf8; }}
  .bev-box img {{ width: 100%; border-radius: 6px; display: block; image-rendering: pixelated; }}
  .bev-box .cap {{ font-size: 10px; font-weight: 700; margin-bottom: 4px; }}
  canvas {{ width: 100%; display: block; border-radius: 10px; background: #090e1a; border: 1px solid #1e3150; }}
  .metrics-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }}
  .metric-box {{ background: #0a101e; border: 1px solid #1d3150; border-radius: 10px; padding: 8px; }}
  .metric-box .k {{ font-size: 9px; color: var(--muted); text-transform: uppercase; }}
  .metric-box .v {{ font-size: 19px; font-weight: 700; margin-top: 2px; }}
  .tl-box {{ margin-top: 8px; background: #0a101e; border: 1px solid #1d3150; border-radius: 10px; padding: 8px 10px; display: flex; align-items: center; gap: 10px; }}
  .bulbs {{ display: flex; gap: 6px; }}
  .bulb {{ width: 17px; height: 17px; border-radius: 50%; border: 1px solid #334155; background: #1e293b; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Tesla FSD v4.0 (Neural World View) — Live Layer Activation &amp; BEV Visualizer</h1>
    <div class="sub">100% Real Forward-Pass Activations · 8-Cam + Native 80&times;224 Upper-Horizon TL CNN + 2-Layer Cross-Cam Attention + 384-d GRU &rarr; Live 6-Ch BEV World Reconstruction &amp; Pure E2E Controls</div>
  </div>
  <div class="controls">
    <button id="playBtn" class="primary">Pause</button>
    <input id="scrubber" type="range" min="0" max="{len(compact_frames)-1}" value="0" />
    <span id="frameLbl" style="font-size:12px;font-variant-numeric:tabular-nums;min-width:155px;">01/{len(compact_frames)}</span>
    <button onclick="jumpScenario('cruise')">2-Way BEV</button>
    <button onclick="jumpScenario('turn')">90° Turn</button>
    <button onclick="jumpScenario('red_light')">Red Light</button>
    <button onclick="jumpScenario('pedestrian')">Ped Yield</button>
  </div>
</header>

<div class="stage-grid">
  <div class="card">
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
    <div style="margin-top:10px;font-size:10px;color:#7dd3fc;font-weight:700;">14-DIM COARSE MAP &amp; IMU</div>
    <div id="egoBars"></div>
  </div>

  <div class="card">
    <h2 style="color:var(--emerald)">2. Vision + TL Cortex <span class="tag">NATIVE 80&times;224</span></h2>
    <div class="feat-item">
      <div style="font-size:11px;color:#6ee7b7;font-weight:600;">Stage 0 · Stem Conv (16ch · 84&times;112)</div>
      <div class="feat-row"><img id="img_stem" /><div class="feat-meta"><strong>Lane &amp; Curb Edges</strong>Double-yellow lines, white sidewalk curbs &amp; crosswalk geometry.</div></div>
    </div>
    <div class="feat-item">
      <div style="font-size:11px;color:#38bdf8;font-weight:600;">Stride-8 Front Skip (24ch · 21&times;28)</div>
      <div class="feat-row"><img id="img_stride8" /><div class="feat-meta"><strong>Cars &amp; Pedestrians</strong>High-res forward skip feeding both the 384-d GRU and BEV World Decoder.</div></div>
    </div>
    <div class="feat-item">
      <div style="font-size:11px;color:#fbbf24;font-weight:600;">Native Upper-Horizon TL CNN (80&times;224)</div>
      <div class="feat-row"><img id="img_tl" /><div class="feat-meta"><strong>Pixel-Level Signal Bulbs</strong>Dedicated CNN on the upper horizon of <code>front_main</code> for overhead red/yellow/green lights.</div></div>
    </div>
  </div>

  <div class="card">
    <h2 style="color:var(--violet)">3. 2L 360° Attn &amp; GRU <span class="tag">T=8 BPTT</span></h2>
    <div style="font-size:10px;color:var(--muted);margin:4px 0 6px;">Layer-2 Cross-Camera Attention <code>[8&times;8]</code>:</div>
    <canvas id="attnCanvas" width="260" height="205"></canvas>
    <div style="font-size:10px;color:var(--muted);margin:8px 0 5px;">384-d <code>GRUCell</code> State <code>h_t</code> (16&times;24):</div>
    <canvas id="gruCanvas" width="260" height="170"></canvas>
    <div class="metrics-row">
      <div class="metric-box"><div class="k">GRU L2 Norm</div><div class="v" id="gruNorm" style="color:var(--violet);font-size:16px;">0.00</div></div>
      <div class="metric-box"><div class="k">Active Neurons</div><div class="v" id="gruActive" style="color:var(--cyan);font-size:16px;">0/384</div></div>
    </div>
  </div>

  <div class="card">
    <h2 style="color:var(--cyan)">4. Neural World View &amp; E2E <span class="tag">6-CH BEV</span></h2>
    <div class="bev-pair">
      <div class="bev-box pred">
        <div class="cap" style="color:#38bdf8;">NEURAL BEV PRED (0% GT)</div>
        <img id="img_bev_pred" />
      </div>
      <div class="bev-box">
        <div class="cap" style="color:#34d399;">SIMULATOR GT (EVAL)</div>
        <img id="img_bev_gt" />
      </div>
    </div>
    <div class="tl-box" id="tlBox">
      <div class="bulbs"><div class="bulb" id="bulbG"></div><div class="bulb" id="bulbY"></div><div class="bulb" id="bulbR"></div></div>
      <div>
        <div style="font-size:11px;font-weight:700;" id="tlTitle">GREEN / CLEAR</div>
        <div style="font-size:10px;color:var(--muted);" id="tlSub">Native 80&times;224 upper-horizon TL CNN</div>
      </div>
    </div>
    <div class="metrics-row">
      <div class="metric-box"><div class="k">Pred Target Speed</div><div class="v" id="outSpd" style="color:var(--cyan);">0.0</div></div>
      <div class="metric-box"><div class="k">Physical Hazard</div><div class="v" id="outHaz" style="color:var(--emerald);">0%</div></div>
    </div>
    <div style="margin-top:8px;background:#0a101e;border:1px solid #38bdf8;border-radius:10px;padding:9px;">
      <div style="font-size:10px;color:var(--cyan);font-weight:700;margin-bottom:5px;">DIRECT NEURAL ACTUATION (WORLD-CONDITIONED)</div>
      <div class="bar-row"><div class="bar-lbl"><span>Neural Steer</span><span id="outStr">+0.00</span></div><div class="bar-track"><div id="barStr" class="bar-fill" style="background:var(--cyan);width:50%;"></div></div></div>
      <div class="bar-row"><div class="bar-lbl"><span>Neural Throttle</span><span id="outThr">0%</span></div><div class="bar-track"><div id="barThr" class="bar-fill" style="background:var(--emerald);width:0%;"></div></div></div>
      <div class="bar-row"><div class="bar-lbl"><span>Neural Brake</span><span id="outBrk">0%</span></div><div class="bar-track"><div id="barBrk" class="bar-fill" style="background:var(--red);width:0%;"></div></div></div>
    </div>
  </div>
</div>

<script>
const FRAMES = {data_json};
const CAMS = {json.dumps(list(FSD_V3_CAMERAS))};
const CAM_SHORT = {json.dumps(list(CAM_SHORT))};
let idx = 0, playing = true;
const scrubber = document.getElementById("scrubber");
const playBtn = document.getElementById("playBtn");
playBtn.onclick = () => {{ playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; }};
scrubber.oninput = () => {{ idx = parseInt(scrubber.value, 10); renderFrame(FRAMES[idx]); }};
function jumpScenario(sc) {{
  const found = FRAMES.findIndex(f => f.scenario === sc);
  if (found >= 0) {{ idx = found; scrubber.value = idx; renderFrame(FRAMES[idx]); }}
}}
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
  document.getElementById("img_tl").src = "data:image/jpeg;base64," + f.tl_upper_img;
  document.getElementById("img_bev_pred").src = "data:image/jpeg;base64," + f.bev_pred_img;
  document.getElementById("img_bev_gt").src = "data:image/jpeg;base64," + f.bev_gt_img;

  const navStr = f.nav_cmd < 0 ? "LEFT" : (f.nav_cmd > 0 ? "RIGHT" : "STRAIGHT");
  const egoRows = [
    ["Speed", f.speed_kmh.toFixed(1) + " km/h", Math.min(1, f.speed_kmh / 50), "#38bdf8"],
    ["Route Turn", `${{navStr}} (${{f.dist_to_turn_m.toFixed(0)}}m)`, Math.max(0.1, 1 - f.dist_to_turn_m / 60), "#a78bfa"],
    ["Road Type", f.is_two_way ? "2-WAY YELLOW" : "1-WAY AVE", f.is_two_way ? 1.0 : 0.45, "#fbbf24"],
    ["Steer / Yaw", `${{f.prev_steer >= 0 ? "+" : ""}}${{f.prev_steer.toFixed(2)}} · ${{f.yaw_rate_dps.toFixed(1)}}°/s`, Math.min(1, Math.abs(f.prev_steer) + Math.abs(f.yaw_rate_dps) / 60), "#f472b6"]
  ];
  document.getElementById("egoBars").innerHTML = egoRows.map(([k, v, frac, col]) =>
    `<div class="bar-row"><div class="bar-lbl"><span>${{k}}</span><span>${{v}}</span></div><div class="bar-track"><div class="bar-fill" style="width:${{Math.max(4, frac*100).toFixed(0)}}%;background:${{col}};"></div></div></div>`
  ).join("");

  const ac = document.getElementById("attnCanvas").getContext("2d");
  ac.fillStyle = "#090e1a"; ac.fillRect(0, 0, 260, 205);
  const ax0 = 32, ay0 = 18, cellA = 22;
  let aMax = 0.25;
  for (const row of f.attn) for (const v of row) if (v > aMax) aMax = v;
  ac.font = "9px monospace"; ac.fillStyle = "#94a3b8";
  for (let i = 0; i < 8; i++) {{ ac.fillText(CAM_SHORT[i], ax0 + i * cellA + 4, ay0 - 5); ac.fillText(CAM_SHORT[i], 6, ay0 + i * cellA + 14); }}
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {{ ac.fillStyle = turbo(f.attn[r][c] / aMax); ac.fillRect(ax0 + c * cellA + 1, ay0 + r * cellA + 1, cellA - 2, cellA - 2); }}

  const gc = document.getElementById("gruCanvas").getContext("2d");
  gc.fillStyle = "#090e1a"; gc.fillRect(0, 0, 260, 170);
  let norm2 = 0, act = 0, hi = 0.25;
  for (const v of f.gru) {{ norm2 += v * v; if (Math.abs(v) > 0.25) act++; if (Math.abs(v) > hi) hi = Math.abs(v); }}
  for (let r = 0; r < 16; r++) for (let c = 0; c < 24; c++) {{
    const val = f.gru[r * 24 + c] / hi, m = Math.min(1, Math.abs(val));
    gc.fillStyle = val >= 0 ? `rgb(${{Math.round(18+42*m)}},${{Math.round(32+195*m)}},${{Math.round(58+195*m)}})` : `rgb(${{Math.round(34+210*m)}},${{Math.round(22+90*m)}},${{Math.round(48+140*m)}})`;
    gc.fillRect(10 + c * 10 + 1, 5 + r * 10 + 1, 8, 8);
  }}
  document.getElementById("gruNorm").textContent = Math.sqrt(norm2).toFixed(2);
  document.getElementById("gruActive").textContent = `${{act}}/384`;

  const tlCols = ["#22c55e", "#facc15", "#ef4444"];
  const tlNames = ["GREEN / CLEAR", "YELLOW", "RED SIGNAL"];
  document.getElementById("bulbG").style.background = f.tl_class === 0 ? "#22c55e" : "#1e293b";
  document.getElementById("bulbY").style.background = f.tl_class === 1 ? "#facc15" : "#1e293b";
  document.getElementById("bulbR").style.background = f.tl_class === 2 ? "#ef4444" : "#1e293b";
  document.getElementById("tlBox").style.borderColor = tlCols[f.tl_class];
  document.getElementById("tlTitle").style.color = tlCols[f.tl_class];
  document.getElementById("tlTitle").textContent = `${{tlNames[f.tl_class]}} · ${{Math.round(f.tl_probs[f.tl_class]*100)}}%`;
  document.getElementById("tlSub").textContent = `G ${{Math.round(f.tl_probs[0]*100)}}% · Y ${{Math.round(f.tl_probs[1]*100)}}% · R ${{Math.round(f.tl_probs[2]*100)}}%`;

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
}}
renderFrame(FRAMES[0]);
setInterval(() => {{
  if (!playing) return;
  idx = (idx + 1) % FRAMES.length;
  scrubber.value = idx;
  renderFrame(FRAMES[idx]);
}}, 240);
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    manifest_path = PROJECT_ROOT / "data/godot_fsd_v4_midtown/manifest.jsonl"
    ckpt_path = PROJECT_ROOT / "artifacts/fsd_v4/tesla_fsd_v4_8cam.pt"
    out_gif = PROJECT_ROOT / "docs/assets/neural_flow_fsd_v4.gif"
    out_html = PROJECT_ROOT / "docs/neural_visualizer.html"
    tmp_dir = Path("/tmp/fsd_v4_neural_frames")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("Extracting real FSD v4.0 activations + 6-Ch BEV reconstructions across 4 Midtown scenarios...", flush=True)
    traces, windows = extract_v4_traces(manifest_path, ckpt_path)
    for sc_key, sc_label, _, _ in windows:
        sub = [t for t in traces if t["scenario"] == sc_key]
        tl_r = max(t["tl_probs"][2] for t in sub)
        hz = max(t["hazard_prob"] for t in sub)
        st = max(abs(t["controls"]["steer"]) for t in sub)
        print(f"  {sc_label:20s}: max|steer|={st:.2f} | max_haz={hz*100:.0f}% | max_TL_red={tl_r*100:.0f}%")

    print("Rendering 48 high-res FSD v4.0 Neural World View flow frames...", flush=True)
    for i, tr in enumerate(traces):
        render_v4_frame(tr, len(traces)).save(tmp_dir / f"frame_{i:03d}.png")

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

    build_interactive_v4_html(traces, out_html)
    print(f"Saved interactive HTML visualizer -> {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
