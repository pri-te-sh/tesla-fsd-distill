"""Tesla FSD v5.0 ("Geometric BEV + Motion Forecasting + Traffic-Light Localization") Trainer.

Trains `TeslaFSDv5Model` end-to-end on calibrated 8-camera Midtown Manhattan sequences with:
  1. Calibrated 3D-to-BEV Geometric Camera Lifting (48x48, 0.833 m/cell, y=0.05m & y=1.05m)
  2. Ego-Motion-Warped Temporal BEV Memory (`bev_mem_in/out: [B, 24, 48, 48]`) unrolled across
     contiguous sequences (`seq_len = 6`, dt = 0.125s) so the 2D BEV UNet directly observes actor motion!
  3. Full 12-Channel World + Motion Supervision:
       - ch 0..7: road, curb, double_yellow, white_lane_lines, crosswalk, vehicle, pedestrian, animal
       - ch 8..9: future_vehicle_1.5s, future_ped_animal_1.5s
       - ch 10..11: actor velocity field (vel_x_right, vel_z_fwd) masked on occupied dynamic actors!
  4. Explicit Spatial Traffic-Light Localization Supervision:
       - 2D Gaussian heatmap BCE on `tl_hm_logits [B, 1, 10, 28]` + `tl_vis_logit` + `(u, v)` L1 + G/Y/R CE
  5. Pure End-to-End Driving Controls + Waypoints + Physical Hazard + BatchNorm-isolated Real Co-Training.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from autopilot.bev_v5_rasterizer import (
    BEV_V5_CHANNELS,
    BEV_V5_GRID_SIZE,
    MidtownBEVv5Rasterizer,
    TL_HM_H,
    TL_HM_W,
    build_tl_heatmap_gt,
)
from autopilot.fsd_v2_model import count_parameters
from autopilot.fsd_v3_model import (
    EGO_STATE_DIM_V3,
    FSD_V3_CAMERAS,
    GRU_HIDDEN_DIM_V3,
    encode_ego_state_v3,
)
from autopilot.fsd_v5_model import (
    BEV_MEM_CHANNELS,
    TeslaFSDv5Model,
    export_fsd_v5_onnx,
    warp_bev_memory,
)
from autopilot.schema import discretize_steering
from autopilot.train_fsd_v2_2_8cam import PROJECT_ROOT, STEER_CLS_TO_IDX, pick_device
from autopilot.train_fsd_v2_3_manhattan import load_scaled_real_records
from autopilot.train_fsd_v3 import (
    Real8CamV3Dataset,
    get_traffic_light_state,
    gpu_preprocess_v3_images,
    is_physical_hazard,
    preload_v3_frames_uint8,
)


def precompute_v5_targets(
    records: list[dict[str, Any]],
    rasterizer: MidtownBEVv5Rasterizer,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-rasterize [N, 12, 48, 48] BEV + motion targets (uint8 packed) & [N, 1, 10, 28] TL heatmaps."""
    n = len(records)
    # Channels 0..9 in [0, 1] -> uint8 [0..255]; Channels 10..11 in [-1, 1] -> uint8 [(v+1)*127.5]
    bev_buf = np.zeros((n, BEV_V5_CHANNELS, BEV_V5_GRID_SIZE, BEV_V5_GRID_SIZE), dtype=np.uint8)
    bev_buf[:, 10:12] = 128  # exact 0.0 velocity default
    has_bev = np.zeros((n,), dtype=np.float32)

    tl_hm_buf = np.zeros((n, 1, TL_HM_H, TL_HM_W), dtype=np.uint8)
    tl_vis_buf = np.zeros((n,), dtype=np.float32)
    tl_uv_buf = np.full((n, 2), [0.5, 0.25], dtype=np.float32)

    t0 = time.perf_counter()
    valid_bev = 0
    valid_tl = 0
    for i, r in enumerate(records):
        ep = r.get("ego_pos")
        if ep is not None and len(ep) >= 2:
            grid = rasterizer.rasterize(
                float(ep[0]),
                float(ep[1]),
                float(r.get("ego_yaw", 0.0)),
                r.get("nearby_vehicles", []),
                r.get("nearby_peds", []),
                r.get("nearby_animals", []),
            )
            bev_buf[i, :10] = np.clip(np.rint(grid[:10] * 255.0), 0.0, 255.0).astype(np.uint8)
            bev_buf[i, 10:12] = np.clip(np.rint((grid[10:12] + 1.0) * 127.5), 0.0, 255.0).astype(np.uint8)
            has_bev[i] = 1.0
            valid_bev += 1

        hm, vis, uv = build_tl_heatmap_gt(r.get("tl_loc"))
        tl_hm_buf[i] = np.clip(np.rint(hm * 255.0), 0.0, 255.0).astype(np.uint8)
        tl_vis_buf[i] = vis
        tl_uv_buf[i] = uv
        if vis > 0.5:
            valid_tl += 1

    dt = time.perf_counter() - t0
    mb = (bev_buf.nbytes + tl_hm_buf.nbytes) / (1024**2)
    print(
        f"Pre-rasterized {valid_bev}/{n} BEV v5 (12x48x48) + {valid_tl} localized TL heatmaps ({mb:.1f} MB) in {dt:.2f}s",
        flush=True,
    )
    return (
        torch.from_numpy(bev_buf),
        torch.from_numpy(has_bev),
        torch.from_numpy(tl_hm_buf),
        torch.from_numpy(tl_vis_buf),
        torch.from_numpy(tl_uv_buf),
    )


def bev_v5_world_and_motion_loss(
    bev_raw: torch.Tensor,
    bev_gt_occ: torch.Tensor,
    bev_gt_vel: torch.Tensor,
    has_bev: torch.Tensor,
    pos_weight: torch.Tensor,
    dice_ch_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """10-ch Occupancy BCE + Soft Dice + 2-ch Masked Velocity Field SmoothL1 loss."""
    mask = has_bev.view(-1, 1, 1, 1)
    valid_sum = mask.sum().clamp_min(1.0)

    occ_logits = bev_raw[:, :10]
    vel_pred = bev_raw[:, 10:12]

    # 1. Pos-weighted BCE across all 10 world + future channels
    bce = F.binary_cross_entropy_with_logits(occ_logits, bev_gt_occ, pos_weight=pos_weight, reduction="none")
    loss_bce = (bce * mask).sum() / (valid_sum * 10.0 * BEV_V5_GRID_SIZE * BEV_V5_GRID_SIZE)

    # 2. Per-channel Soft Dice (sharpens thin white lane lines, double-yellow, vehicles, peds, animals & +1.5s future!)
    probs = torch.sigmoid(occ_logits) * mask
    gt_m = bev_gt_occ * mask
    inter = (probs * gt_m).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + gt_m.sum(dim=(0, 2, 3)) + 1.0
    dice_per_ch = 1.0 - (2.0 * inter + 1.0) / denom
    loss_dice = (dice_per_ch * dice_ch_w).sum() / dice_ch_w.sum()

    loss_occ = loss_bce + 1.45 * loss_dice

    # 3. Actor Velocity Field loss (strictly supervised on occupied vehicle/ped/animal cells + mild zero-reg elsewhere)
    actor_mask = (bev_gt_occ[:, 5:8].amax(dim=1, keepdim=True) >= 0.25).float() * mask
    vel_err = F.smooth_l1_loss(vel_pred.contiguous(), bev_gt_vel.contiguous(), reduction="none", beta=0.10)
    actor_sum = actor_mask.sum().clamp_min(1.0)
    loss_vel_actor = (vel_err * actor_mask).sum() / (actor_sum * 2.0)
    # Keep background velocity gently near 0 so arrows never appear on empty asphalt
    bg_mask = (1.0 - actor_mask) * mask
    loss_vel_bg = (vel_pred.abs() * bg_mask).sum() / (bg_mask.sum().clamp_min(1.0) * 2.0)
    loss_vel = loss_vel_actor + 0.15 * loss_vel_bg

    return loss_occ, loss_vel


class MidtownV5SeqDataset(Dataset):
    """Contiguous T-frame 8-cam Midtown v5.0 sequences with 48x48 BEV, motion, animals & localized TL targets."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        frame_cache: torch.Tensor,
        bev_cache: torch.Tensor,
        has_bev: torch.Tensor,
        tl_hm_cache: torch.Tensor,
        tl_vis_cache: torch.Tensor,
        tl_uv_cache: torch.Tensor,
        seq_len: int = 6,
        stride: int = 1,
        augment: bool = False,
        speed_dropout: float = 0.35,
        gps_drop_prob: float = 0.0,
    ) -> None:
        self.records = records
        self.frame_cache = frame_cache
        self.bev_cache = bev_cache
        self.has_bev = has_bev
        self.tl_hm_cache = tl_hm_cache
        self.tl_vis_cache = tl_vis_cache
        self.tl_uv_cache = tl_uv_cache
        self.seq_len = seq_len
        self.augment = augment
        self.speed_dropout = speed_dropout if augment else 0.0
        self.gps_drop_prob = gps_drop_prob if augment else 0.0

        self.starts: list[int] = []
        raw_weights: list[float] = []
        groups: list[str] = []
        self.rg_launch_count = 0

        for i in range(0, len(records) - seq_len + 1, stride):
            seq0 = records[i].get("seq_id", 0)
            src0 = records[i].get("_src", 0)
            f0 = int(records[i].get("frame", i))
            if all(
                records[i + k].get("seq_id", 0) == seq0
                and records[i + k].get("_src", 0) == src0
                and int(records[i + k].get("frame", i + k)) == f0 + k
                for k in range(seq_len)
            ):
                self.starts.append(i)
                clip = records[i : i + seq_len]
                tls = [get_traffic_light_state(r) for r in clip]
                spds = [float(r.get("speed_kmh", 0.0)) for r in clip]

                has_rg_flip = any(tls[k] == 2 and tls[k + 1] == 0 for k in range(seq_len - 1))
                has_launch_accel = (min(spds[: max(2, seq_len // 2)]) < 2.5) and (max(spds[max(1, seq_len // 2) :]) > 10.0)
                has_rg_launch = has_rg_flip or has_launch_accel
                if has_rg_launch:
                    self.rg_launch_count += 1

                has_turn = any(
                    int(r.get("nav_cmd", 0)) != 0
                    or int(r.get("lane_change_dir", 0)) != 0
                    or abs(float(r.get("clean_steer", 0.0))) >= 0.20
                    for r in clip
                )
                has_ped_yield = any(bool(r.get("pedestrian_ahead", False)) for r in clip)
                has_veh_near = any(len(r.get("nearby_vehicles", [])) > 0 for r in clip)
                has_veh_haz = any(str(r.get("obstacle_type", "none")) == "vehicle" and bool(r.get("hazard", False)) for r in clip)
                has_animal = any(len(r.get("nearby_animals", [])) > 0 for r in clip)
                has_tl = any(t > 0 for t in tls)
                has_tl_vis = any(bool(r.get("tl_loc", {}).get("visible", False)) for r in clip)
                has_tw = any(bool(r.get("is_two_way", False)) for r in clip)
                has_rec = any(float(r.get("lane_error_m", 0.0)) >= 0.45 for r in clip)
                is_dagger = any(bool(r.get("_is_dagger", False)) for r in clip)

                w = 1.0
                if has_rg_launch:
                    w = max(w, 8.0)
                if has_veh_haz:
                    w = max(w, 7.2)
                if has_turn:
                    w = max(w, 6.2)
                if has_tl:
                    w = max(w, 5.8)
                if has_ped_yield:
                    w = max(w, 5.5)
                if has_rec:
                    w = max(w, 4.2)
                if has_veh_near:
                    w = max(w, 2.4)
                if has_animal:
                    w = max(w, 2.4)
                if has_tl_vis:
                    w = max(w, 1.8)
                if has_tw:
                    w *= 1.65

                groups.append("dagger" if is_dagger else "base")
                raw_weights.append(w)

        has_dag_g = any(g == "dagger" for g in groups)
        budget = {"base": 0.64, "dagger": 0.36} if has_dag_g else {"base": 1.0, "dagger": 0.0}
        group_sums = {"base": 0.0, "dagger": 0.0}
        for g, w in zip(groups, raw_weights):
            group_sums[g] += w

        self.sample_weights: list[float] = []
        for g, w in zip(groups, raw_weights):
            denom = group_sums[g] if group_sums[g] > 0.0 else 1.0
            self.sample_weights.append(budget[g] * (w / denom))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.starts[idx]
        drop_spd = self.speed_dropout > 0.0 and random.random() < self.speed_dropout
        fake_launch = self.augment and (not drop_spd) and (random.random() < 0.48)
        drop_gps = self.gps_drop_prob > 0.0 and random.random() < self.gps_drop_prob

        if self.augment and not drop_gps:
            # Mild realistic GPS/map jitter only (NEVER corrupt navigation turns!)
            g10_jx = random.gauss(0.0, 0.16)
            g10_jz = random.gauss(0.0, 0.22)
            g25_jx = random.gauss(0.0, 0.28)
            g25_jz = random.gauss(0.0, 0.35)
            dturn_j = random.gauss(0.0, 0.45)
        else:
            g10_jx = g10_jz = g25_jx = g25_jz = dturn_j = 0.0

        imgs_u8 = self.frame_cache[s : s + self.seq_len]
        bev_u8 = self.bev_cache[s : s + self.seq_len]
        has_bev = self.has_bev[s : s + self.seq_len]
        tl_hm_u8 = self.tl_hm_cache[s : s + self.seq_len]
        tl_vis = self.tl_vis_cache[s : s + self.seq_len]
        tl_uv = self.tl_uv_cache[s : s + self.seq_len]

        seq_ego, seq_wps, seq_spd, seq_haz, seq_tl, seq_ctrl, seq_scls = [], [], [], [], [], [], []
        seq_raw_spd_mps, seq_raw_yaw_rads = [], []
        seq_turn, seq_ped, seq_veh_haz, seq_tw, seq_launch, seq_rec, seq_shield_tl = [], [], [], [], [], [], []

        for k in range(self.seq_len):
            r = self.records[s + k]
            phys_haz = is_physical_hazard(r)
            tl_st = get_traffic_light_state(r)
            is_clear_go = (not phys_haz) and (tl_st == 0) and (float(r["target_speed_mps"]) > 3.0)

            raw_spd_kmh = float(r["speed_kmh"])
            yaw_r = float(r.get("yaw_rate_dps", 0.0))
            seq_raw_spd_mps.append(raw_spd_kmh / 3.6)
            seq_raw_yaw_rads.append(math.radians(yaw_r))

            if drop_spd:
                spd_in = 0.0
            elif fake_launch and is_clear_go:
                spd_in = random.uniform(0.0, 1.5)
            else:
                spd_in = raw_spd_kmh

            nav_c = int(r.get("nav_cmd", 0))
            prev_st = float(r.get("prev_steer", 0.0))
            dist_turn = max(0.0, min(60.0, float(r.get("dist_to_turn_m", 60.0)) + dturn_j))
            lc_dir = int(r.get("lane_change_dir", 0))
            is_tw = bool(r.get("is_two_way", False))

            if drop_gps:
                g10_x, g10_z = 0.0, 10.0
                g25_x, g25_z = 0.0, 25.0
            else:
                g10 = r.get("gps_10m", r["waypoints"][3] if len(r["waypoints"]) > 3 else [0.0, 10.0])
                g25 = r.get("gps_25m", r["waypoints"][6] if len(r["waypoints"]) > 6 else [0.0, 25.0])
                g10_x, g10_z = float(g10[0]) + g10_jx, float(g10[1]) + g10_jz
                g25_x, g25_z = float(g25[0]) + g25_jx, float(g25[1]) + g25_jz

            seq_ego.append(
                encode_ego_state_v3(
                    speed_kmh=spd_in,
                    prev_steer=prev_st,
                    yaw_rate_dps=yaw_r,
                    nav_cmd=nav_c,
                    dist_to_turn_m=dist_turn,
                    lane_change_dir=lc_dir,
                    is_two_way=is_tw,
                    gps_dx_10m=g10_x,
                    gps_dz_10m=g10_z,
                    gps_dx_25m=g25_x,
                    gps_dz_25m=g25_z,
                )
            )
            seq_wps.append(r["waypoints"])
            tgt_mps = float(r["target_speed_mps"])
            seq_spd.append([tgt_mps])
            seq_haz.append(1.0 if phys_haz else 0.0)
            seq_tl.append(tl_st)

            cln_st = float(r["clean_steer"])
            cln_thr = float(r["clean_throttle"])
            cln_brk = float(r["clean_brake"])
            is_cf_launch = (drop_spd or fake_launch) and is_clear_go
            if is_cf_launch:
                cln_thr = max(cln_thr, min(0.74, 0.44 + (tgt_mps / 12.0) * 0.28))
                cln_brk = 0.0

            lane_err_val = abs(float(r.get("lane_error_m", 0.0)))
            is_vh = (str(r.get("obstacle_type", "none")) == "vehicle") and phys_haz
            seq_ctrl.append([cln_st, cln_thr, cln_brk])
            seq_scls.append(STEER_CLS_TO_IDX[discretize_steering(cln_st)])
            seq_turn.append(1.0 if (nav_c != 0 or lc_dir != 0 or abs(cln_st) >= 0.20) else 0.0)
            seq_ped.append(1.0 if bool(r.get("pedestrian_ahead", False)) else 0.0)
            seq_veh_haz.append(1.0 if is_vh else 0.0)
            seq_tw.append(1.0 if is_tw else 0.0)
            seq_launch.append(1.0 if (is_cf_launch or (raw_spd_kmh < 4.0 and is_clear_go)) else 0.0)
            seq_rec.append(1.0 if lane_err_val >= 0.45 else 0.0)
            seq_shield_tl.append(1.0 if bool(r.get("_has_shielded_tl", False)) else 0.0)

        return {
            "images_u8": imgs_u8,
            "bev_u8": bev_u8,
            "has_bev": has_bev,
            "tl_hm_u8": tl_hm_u8,
            "tl_vis": tl_vis,
            "tl_uv": tl_uv,
            "ego_state": torch.tensor(seq_ego, dtype=torch.float32),
            "raw_spd_mps": torch.tensor(seq_raw_spd_mps, dtype=torch.float32),
            "raw_yaw_rads": torch.tensor(seq_raw_yaw_rads, dtype=torch.float32),
            "waypoints": torch.tensor(seq_wps, dtype=torch.float32),
            "target_speed": torch.tensor(seq_spd, dtype=torch.float32),
            "hazard": torch.tensor(seq_haz, dtype=torch.float32),
            "traffic_light": torch.tensor(seq_tl, dtype=torch.long),
            "controls": torch.tensor(seq_ctrl, dtype=torch.float32),
            "steer_cls": torch.tensor(seq_scls, dtype=torch.long),
            "is_turn": torch.tensor(seq_turn, dtype=torch.float32),
            "is_ped": torch.tensor(seq_ped, dtype=torch.float32),
            "is_veh_haz": torch.tensor(seq_veh_haz, dtype=torch.float32),
            "is_twoway": torch.tensor(seq_tw, dtype=torch.float32),
            "is_launch": torch.tensor(seq_launch, dtype=torch.float32),
            "is_rec": torch.tensor(seq_rec, dtype=torch.float32),
            "has_shielded_tl": torch.tensor(seq_shield_tl, dtype=torch.float32),
        }


def v5_sequence_loss(
    model: TeslaFSDv5Model,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    augment: bool,
    freeze_tl_cnn: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    imgs = gpu_preprocess_v3_images(batch["images_u8"].to(device, non_blocking=True), augment=augment)
    bev_u8 = batch["bev_u8"].to(device, non_blocking=True).float()
    bev_gt_occ = bev_u8[:, :, :10].mul(1.0 / 255.0)
    bev_gt_vel = bev_u8[:, :, 10:12].mul(1.0 / 127.5).sub(1.0)
    has_bev = batch["has_bev"].to(device)
    tl_hm_gt = batch["tl_hm_u8"].to(device, non_blocking=True).float().mul_(1.0 / 255.0)
    tl_vis_gt = batch["tl_vis"].to(device)
    tl_uv_gt = batch["tl_uv"].to(device)

    ego = batch["ego_state"].to(device)
    raw_spd = batch["raw_spd_mps"].to(device)
    raw_yaw = batch["raw_yaw_rads"].to(device)
    gt_wps = batch["waypoints"].to(device)
    gt_spd = batch["target_speed"].to(device)
    gt_haz = batch["hazard"].to(device)
    gt_tl = batch["traffic_light"].to(device)
    gt_ctrl = batch["controls"].to(device)
    gt_scls = batch["steer_cls"].to(device)
    is_turn = batch["is_turn"].to(device)
    is_ped = batch["is_ped"].to(device)
    is_veh_haz = batch["is_veh_haz"].to(device)
    is_tw = batch["is_twoway"].to(device)
    is_launch = batch["is_launch"].to(device)
    is_rec = batch["is_rec"].to(device)
    has_shield_tl = batch["has_shielded_tl"].to(device)

    bsz, seq_len = imgs.shape[:2]
    h = torch.zeros(bsz, GRU_HIDDEN_DIM_V3, device=device, dtype=torch.float32)
    bev_mem = torch.zeros(bsz, BEV_MEM_CHANNELS, BEV_V5_GRID_SIZE, BEV_V5_GRID_SIZE, device=device, dtype=torch.float32)

    wp_weights = torch.tensor([2.4, 2.2, 1.9, 1.6, 1.3, 1.0, 0.8, 0.6], device=device).view(1, 8, 1)
    tl_cls_weights = torch.tensor([1.0, 2.2, 2.5], device=device)
    # 10 occupancy channels: [road, curb, double_yellow, white_lane, crosswalk, vehicle, ped, animal, fut_veh, fut_ped_anim]
    # Moderate pos_weights paired with strong Soft Dice prevent pink background haze while sharpening sparse actors!
    bev_pos_w = torch.tensor([1.2, 2.0, 4.5, 4.5, 3.0, 6.0, 6.5, 7.0, 4.8, 5.5], device=device).view(1, 10, 1, 1)
    dice_ch_w = torch.tensor([0.7, 1.0, 1.8, 2.0, 1.2, 3.2, 2.8, 2.8, 2.6, 2.4], device=device)

    loss_wp = torch.tensor(0.0, device=device)
    loss_spd = torch.tensor(0.0, device=device)
    loss_haz = torch.tensor(0.0, device=device)
    loss_tl = torch.tensor(0.0, device=device)
    loss_tl_loc = torch.tensor(0.0, device=device)
    loss_ctrl = torch.tensor(0.0, device=device)
    loss_bev_occ = torch.tensor(0.0, device=device)
    loss_bev_vel = torch.tensor(0.0, device=device)
    loss_scls = torch.tensor(0.0, device=device)

    for t in range(seq_len):
        if t > 0:
            # Ego-motion warp previous BEV spatial memory into frame t so 2D convs directly see actor motion!
            bev_mem = warp_bev_memory(bev_mem, raw_spd[:, t], raw_yaw[:, t], dt_s=0.125)

        (
            wps_p, spd_p, haz_l, tl_l, ctrl_p,
            bev_raw, tl_hm_l, tl_vis_l, tl_loc_p,
            h, bev_mem, s_logits,
        ) = model.encode_step_with_aux(imgs[:, t], ego[:, t], h, bev_mem)

        turn_m = 1.0 + 2.2 * is_turn[:, t]
        ped_m = 1.0 + 2.6 * is_ped[:, t]
        veh_m = 1.0 + 2.4 * is_veh_haz[:, t]
        launch_m = 1.0 + 1.8 * is_launch[:, t]
        tw_m = is_tw[:, t]
        stop_m = 1.0 + 1.8 * ((gt_haz[:, t] > 0.5).float() + (gt_tl[:, t] > 0).float()).clamp(0.0, 1.0)

        # 1. Navigation-Consistent Waypoints + Strong Two-Way Double-Yellow Anti-Wrong-Way Penalty
        wp_err = F.smooth_l1_loss(wps_p, gt_wps[:, t], reduction="none", beta=0.40)
        left_drift = (wps_p[:, :, 0] < gt_wps[:, t, :, 0]).float() * tw_m.unsqueeze(1)
        wp_asym = torch.ones_like(wp_err)
        wp_asym[:, :, 0] = 1.0 + 2.5 * left_drift
        loss_wp = loss_wp + ((wp_err * wp_weights * wp_asym).mean(dim=(1, 2)) * turn_m).mean()

        # 2. Target speed
        per_spd = F.smooth_l1_loss(spd_p / 12.0, gt_spd[:, t] / 12.0, reduction="none").squeeze(-1)
        loss_spd = loss_spd + (per_spd * stop_m * veh_m * launch_m).mean()

        # 3. Physical hazard (vehicles, pedestrians, animals IN ego path — strong car-following recall + low phantom brakes!)
        per_haz = F.binary_cross_entropy_with_logits(
            haz_l.squeeze(-1), gt_haz[:, t], pos_weight=torch.tensor(2.0, device=device), reduction="none"
        )
        clear_neg_w = 1.0 + 1.1 * ((gt_haz[:, t] < 0.5) & (gt_tl[:, t] == 0)).float()
        loss_haz = loss_haz + (per_haz * ped_m * veh_m * launch_m * clear_neg_w).mean()

        # 4. Vision Traffic-Light State + Localization (strictly masked to shielded-signal frames when TL CNN is frozen!)
        sh_m = has_shield_tl[:, t]
        if sh_m.sum() > 0.5:
            per_tl = F.cross_entropy(tl_l, gt_tl[:, t], weight=tl_cls_weights, label_smoothing=0.02, reduction="none")
            loss_tl = loss_tl + (per_tl * sh_m).sum() / sh_m.sum().clamp_min(1.0)
        if not freeze_tl_cnn and sh_m.sum() > 0.5:
            hm_bce = F.binary_cross_entropy_with_logits(
                tl_hm_l, tl_hm_gt[:, t], pos_weight=torch.tensor(6.0, device=device), reduction="none"
            ).mean(dim=(1, 2, 3))
            hm_bce = (hm_bce * sh_m).sum() / sh_m.sum().clamp_min(1.0)
            vis_bce = (F.binary_cross_entropy_with_logits(tl_vis_l.squeeze(-1), tl_vis_gt[:, t], reduction="none") * sh_m).sum() / sh_m.sum().clamp_min(1.0)
            uv_err = F.smooth_l1_loss(tl_loc_p[:, :2].contiguous(), tl_uv_gt[:, t].contiguous(), reduction="none", beta=0.03).mean(dim=-1)
            uv_w = tl_vis_gt[:, t] * sh_m
            uv_loss = (uv_err * uv_w).sum() / uv_w.sum().clamp_min(1.0)
            loss_tl_loc = loss_tl_loc + (1.2 * hm_bce + 0.6 * vis_bce + 4.0 * uv_loss)

        # 5. Direct E2E Controls (nav turn obey + double-yellow anti-left-drift + moving-approach AEB brake + zero-stall launch!)
        rec_m = 1.0 + 1.8 * is_rec[:, t]
        moving_brk_m = 1.0 + 3.5 * ((raw_spd[:, t] > 1.7) & (gt_ctrl[:, t, 2] > 0.12)).float()
        clear_launch_brk_m = 1.0 + 3.8 * (is_launch[:, t] * (gt_ctrl[:, t, 2] < 0.05).float())
        st_err = F.smooth_l1_loss(ctrl_p[:, 0].contiguous(), gt_ctrl[:, t, 0].contiguous(), reduction="none", beta=0.045)
        st_left_pen = 1.0 + 2.4 * ((ctrl_p[:, 0] < gt_ctrl[:, t, 0]).float() * tw_m)
        thr_err = F.smooth_l1_loss(ctrl_p[:, 1].contiguous(), gt_ctrl[:, t, 1].contiguous(), reduction="none", beta=0.05)
        brk_err = F.smooth_l1_loss(ctrl_p[:, 2].contiguous(), gt_ctrl[:, t, 2].contiguous(), reduction="none", beta=0.05)
        brk_w = (stop_m * ped_m * veh_m * moving_brk_m * clear_launch_brk_m).clamp_max(16.0)
        per_ctrl = (
            6.8 * st_err * turn_m * rec_m * st_left_pen
            + 4.2 * thr_err * launch_m
            + 4.4 * brk_err * brk_w
        )
        loss_ctrl = loss_ctrl + per_ctrl.mean()

        # 6. 12-Channel Geometric BEV World + Future +1.5s Motion + Velocity Field!
        l_occ, l_vel = bev_v5_world_and_motion_loss(
            bev_raw, bev_gt_occ[:, t], bev_gt_vel[:, t], has_bev[:, t], bev_pos_w, dice_ch_w
        )
        loss_bev_occ = loss_bev_occ + l_occ
        loss_bev_vel = loss_bev_vel + l_vel

        if s_logits is not None:
            loss_scls = loss_scls + (F.cross_entropy(s_logits, gt_scls[:, t], reduction="none") * turn_m).mean()

    inv_t = 1.0 / seq_len
    total = inv_t * (
        1.70 * loss_wp
        + 0.70 * loss_spd
        + 2.10 * loss_haz
        + 3.40 * loss_tl
        + 2.40 * loss_tl_loc
        + 4.60 * loss_ctrl
        + 4.50 * loss_bev_occ
        + 2.60 * loss_bev_vel
        + 0.25 * loss_scls
    )
    return total, {
        "wp": float((loss_wp * inv_t).item()),
        "ctrl": float((loss_ctrl * inv_t).item()),
        "bev_occ": float((loss_bev_occ * inv_t).item()),
        "bev_vel": float((loss_bev_vel * inv_t).item()),
        "tl_loc": float((loss_tl_loc * inv_t).item()),
    }


def real_v5_batch_loss(
    model: TeslaFSDv5Model,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    imgs = batch["images"].to(device)
    ego = batch["ego_state"].to(device)
    gt_ctrl = batch["controls"].to(device)
    gt_scls = batch["steer_cls"].to(device)
    gt_haz = batch["hazard"].to(device)
    has_vlm = batch["has_vlm_hazard"].to(device)

    bsz = imgs.shape[0]
    h = torch.zeros(bsz, GRU_HIDDEN_DIM_V3, device=device, dtype=torch.float32)
    bev_mem = torch.zeros(bsz, BEV_MEM_CHANNELS, BEV_V5_GRID_SIZE, BEV_V5_GRID_SIZE, device=device, dtype=torch.float32)

    # Isolate sim-only BEV, Corridor & TL BatchNorm stats from unsupervised real-world dashcam domain!
    sim_only = (
        model.bev_lifter, model.bev_enc48, model.bev_down24, model.bev_down12,
        model.bev_up24, model.bev_fuse24, model.bev_up48, model.bev_fuse48,
        model.bev_mem_proj, model.bev_to_policy,
        model.corridor_d48_slim, model.corridor_conv,
        model.tl_crop_conv, model.tl_wide_conv,
    )
    was_train = [m.training for m in sim_only]
    for m in sim_only:
        m.eval()
    _, _, haz_l, _, ctrl_p, _, _, _, _, _, _, s_logits = model.encode_step_with_aux(imgs, ego, h, bev_mem)
    for m, wt in zip(sim_only, was_train):
        if wt:
            m.train()

    loss_scls = F.cross_entropy(s_logits, gt_scls) if s_logits is not None else torch.tensor(0.0, device=device)
    loss_ctrl = (
        2.5 * F.smooth_l1_loss(ctrl_p[:, 0].contiguous(), gt_ctrl[:, 0].contiguous(), beta=0.08)
        + 1.0 * F.smooth_l1_loss(ctrl_p[:, 1:].contiguous(), gt_ctrl[:, 1:].contiguous(), beta=0.10)
    )
    per_h = F.binary_cross_entropy_with_logits(haz_l.squeeze(-1), gt_haz, reduction="none")
    loss_haz = (per_h * (0.25 + 0.75 * has_vlm)).mean()
    return 1.2 * loss_scls + 1.0 * loss_ctrl + 0.35 * loss_haz


@torch.no_grad()
def eval_v5_sim(
    model: TeslaFSDv5Model,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    wp_errs, st_errs, thr_errs, brk_errs, tl_uv_errs, vel_errs = [], [], [], [], [], []
    haz_ok = haz_tot = 0
    tl_ok = tl_tot = 0
    red_tp = red_tot = 0
    clear_fp = clear_tot = 0
    bev_inter = np.zeros(10, dtype=np.float64)
    bev_union = np.zeros(10, dtype=np.float64)

    for batch in loader:
        imgs = gpu_preprocess_v3_images(batch["images_u8"].to(device), augment=False)
        bev_u8 = batch["bev_u8"].to(device).float()
        bev_gt_occ = bev_u8[:, :, :10].mul(1.0 / 255.0)
        bev_gt_vel = bev_u8[:, :, 10:12].mul(1.0 / 127.5).sub(1.0)
        has_bev = batch["has_bev"].to(device)
        tl_vis_gt = batch["tl_vis"].to(device)
        tl_uv_gt = batch["tl_uv"].to(device)
        ego = batch["ego_state"].to(device)
        raw_spd = batch["raw_spd_mps"].to(device)
        raw_yaw = batch["raw_yaw_rads"].to(device)
        gt_wps = batch["waypoints"].to(device)
        gt_haz = batch["hazard"].to(device)
        gt_tl = batch["traffic_light"].to(device)
        gt_ctrl = batch["controls"].to(device)
        has_sh = batch["has_shielded_tl"].to(device)

        bsz, seq_len = imgs.shape[:2]
        h = torch.zeros(bsz, GRU_HIDDEN_DIM_V3, device=device, dtype=torch.float32)
        bev_mem = torch.zeros(bsz, BEV_MEM_CHANNELS, BEV_V5_GRID_SIZE, BEV_V5_GRID_SIZE, device=device, dtype=torch.float32)

        for t in range(seq_len):
            if t > 0:
                bev_mem = warp_bev_memory(bev_mem, raw_spd[:, t], raw_yaw[:, t], dt_s=0.125)
            wps_p, _, haz_l, tl_l, ctrl_p, bev_raw, _, _, tl_loc_p, h, bev_mem, _ = model.encode_step_with_aux(
                imgs[:, t], ego[:, t], h, bev_mem
            )
            wp_errs.append(float((wps_p - gt_wps[:, t]).abs().mean().item()))
            st_errs.append(float((ctrl_p[:, 0] - gt_ctrl[:, t, 0]).abs().mean().item()))
            thr_errs.append(float((ctrl_p[:, 1] - gt_ctrl[:, t, 1]).abs().mean().item()))
            brk_errs.append(float((ctrl_p[:, 2] - gt_ctrl[:, t, 2]).abs().mean().item()))

            hp = (torch.sigmoid(haz_l.squeeze(-1)) >= 0.5).float()
            haz_ok += int((hp == gt_haz[:, t]).sum().item())
            haz_tot += bsz

            tl_p = tl_l.argmax(dim=-1)
            sh_mask = has_sh[:, t] > 0.5
            if sh_mask.any():
                tl_ok += int((tl_p[sh_mask] == gt_tl[sh_mask, t]).sum().item())
                tl_tot += int(sh_mask.sum().item())
                red_mask = (gt_tl[:, t] == 2) & sh_mask
                red_tot += int(red_mask.sum().item())
                red_tp += int((tl_p[red_mask] == 2).sum().item())

            clr_mask = (gt_haz[:, t] < 0.5) & (gt_tl[:, t] == 0)
            clear_tot += int(clr_mask.sum().item())
            clear_fp += int(((hp[clr_mask] > 0.5) | ((tl_p[clr_mask] == 2) & sh_mask[clr_mask])).sum().item())

            vm = (tl_vis_gt[:, t] > 0.5) & sh_mask
            if vm.any():
                # Pixel error in front_main (224x168)
                du = (tl_loc_p[vm, 0] - tl_uv_gt[vm, t, 0]) * 224.0
                dv = (tl_loc_p[vm, 1] - tl_uv_gt[vm, t, 1]) * 168.0
                tl_uv_errs.append(float(torch.sqrt(du * du + dv * dv).mean().item()))

            vb = has_bev[:, t] > 0.5
            if vb.any():
                bp = torch.sigmoid(bev_raw[vb, :10]) >= 0.45
                bg = bev_gt_occ[vb, t] >= 0.35
                bev_inter += (bp & bg).sum(dim=(0, 2, 3)).cpu().numpy()
                bev_union += (bp | bg).sum(dim=(0, 2, 3)).cpu().numpy()

                act_m = (bev_gt_occ[vb, t, 5:8].amax(dim=1, keepdim=True) >= 0.25)
                if act_m.any():
                    ve = (bev_raw[vb, 10:12] - bev_gt_vel[vb, t]).abs() * 15.0  # m/s
                    vel_errs.append(float(ve.masked_select(act_m.expand_as(ve)).mean().item()))

    ch_names = ("road", "curb", "double_yellow", "white_lane", "crosswalk", "vehicle", "pedestrian", "animal", "fut_veh", "fut_ped")
    ch_ious = {name: round(100.0 * float(bev_inter[i]) / max(1.0, float(bev_union[i])), 1) for i, name in enumerate(ch_names)}
    bev_miou = float(np.mean(list(ch_ious.values())))
    return {
        "wp_mae_m": round(float(np.mean(wp_errs)) if wp_errs else 0.0, 4),
        "steer_mae": round(float(np.mean(st_errs)) if st_errs else 0.0, 4),
        "thr_mae": round(float(np.mean(thr_errs)) if thr_errs else 0.0, 4),
        "brk_mae": round(float(np.mean(brk_errs)) if brk_errs else 0.0, 4),
        "haz_acc": round(100.0 * haz_ok / max(1, haz_tot), 1),
        "tl_acc": round(100.0 * tl_ok / max(1, tl_tot), 1),
        "tl_red_recall": round(100.0 * red_tp / max(1, red_tot), 1),
        "tl_loc_px_err": round(float(np.mean(tl_uv_errs)) if tl_uv_errs else 0.0, 1),
        "vel_mae_mps": round(float(np.mean(vel_errs)) if vel_errs else 0.0, 2),
        "clear_false_stop_pct": round(100.0 * clear_fp / max(1, clear_tot), 2),
        "bev_miou": round(bev_miou, 1),
        "bev_ch_iou": ch_ious,
    }


@torch.no_grad()
def eval_v5_real(model: TeslaFSDv5Model, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    exact = within1 = tot = 0
    for batch in loader:
        imgs = batch["images"].to(device)
        ego = batch["ego_state"].to(device)
        gt_scls = batch["steer_cls"].to(device)
        bsz = imgs.shape[0]
        h = torch.zeros(bsz, GRU_HIDDEN_DIM_V3, device=device, dtype=torch.float32)
        bev_mem = torch.zeros(bsz, BEV_MEM_CHANNELS, BEV_V5_GRID_SIZE, BEV_V5_GRID_SIZE, device=device, dtype=torch.float32)
        _, _, _, _, _, _, _, _, _, _, _, s_logits = model.encode_step_with_aux(imgs, ego, h, bev_mem)
        preds = s_logits.argmax(dim=-1)
        exact += int((preds == gt_scls).sum().item())
        within1 += int(((preds - gt_scls).abs() <= 1).sum().item())
        tot += int(gt_scls.numel())
    return {
        "exact_pct": round(100.0 * exact / max(1, tot), 1),
        "within1_pct": round(100.0 * within1 / max(1, tot), 1),
    }


def load_v5_sim_manifests(main_manifest: Path, extra_manifests: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_rows: list[dict[str, Any]] = []
    skipped = 0
    for src_idx, mp in enumerate([main_manifest, *extra_manifests]):
        if not mp.exists():
            continue
        is_dagger = ("dagger" in str(mp)) or ("bug_reports" in str(mp)) or ("live_feedback" in str(mp))
        is_live_fb = "live_feedback" in str(mp)
        is_bug_rep = "bug_reports" in str(mp)
        has_shielded_tl = any(k in str(mp) for k in ("tl_focus", "nav_rel", "dagger_r2"))
        lines = [l for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        src_kept: list[dict[str, Any]] = []
        for ln in lines:
            r = json.loads(ln)
            if (is_live_fb or is_bug_rep) and ("ego_pos" not in r or "nearby_vehicles" not in r):
                skipped += 1
                continue
            cams = r.get("cameras", {})
            if not all(c in cams and (PROJECT_ROOT / cams[c]).exists() for c in FSD_V3_CAMERAS):
                skipped += 1
                continue
            if len(r.get("waypoints", [])) != 8:
                skipped += 1
                continue
            # Hygiene: skip backwards-GPS wrong-way frames and far off-route frames!
            g10 = r.get("gps_10m", [0.0, 10.0])
            g25 = r.get("gps_25m", [0.0, 25.0])
            if float(g10[1]) <= 1.5 or float(g25[1]) <= 2.0:
                skipped += 1
                continue
            if is_dagger and abs(float(r.get("lane_error_m", 0.0))) > 2.2:
                skipped += 1
                continue
            r["_src"] = src_idx
            r["_is_dagger"] = is_dagger
            r["_has_shielded_tl"] = has_shielded_tl
            src_kept.append(r)
        if is_live_fb and len(src_kept) > 2500:
            src_kept = src_kept[-2500:]
        all_rows.extend(src_kept)
        print(f"Loaded {len(src_kept)} clean frames from {mp.resolve().relative_to(PROJECT_ROOT.resolve())} (src={src_idx})")

    if skipped > 0:
        print(f"Hygiene filter skipped {skipped} frames")

    train_rows, val_rows = [], []
    for src_idx in sorted({int(r["_src"]) for r in all_rows}):
        src_rows = [r for r in all_rows if int(r["_src"]) == src_idx]
        seq_ids = sorted({int(r.get("seq_id", 0)) for r in src_rows})
        n_val = max(2, int(round(len(seq_ids) * 0.12)))
        step = max(1, len(seq_ids) // n_val)
        val_set = set(seq_ids[step - 1 :: step][:n_val])
        train_rows.extend([r for r in src_rows if int(r.get("seq_id", 0)) not in val_set])
        val_rows.extend([r for r in src_rows if int(r.get("seq_id", 0)) in val_set])
    return train_rows, val_rows


def backup_prev_v5(out_dir: Path, prefix: str = "tesla_fsd_v5_8cam") -> None:
    pt_p = out_dir / f"{prefix}.pt"
    fp16_p = out_dir / f"{prefix}_fp16.onnx"
    if not (pt_p.exists() or fp16_p.exists()):
        return
    bak_dir = out_dir / "backups" / "prev_good"
    bak_dir.mkdir(parents=True, exist_ok=True)
    for fn in (f"{prefix}.pt", f"{prefix}_fp32.onnx", f"{prefix}_fp16.onnx", f"{prefix}_report.json"):
        src = out_dir / fn
        if src.exists():
            shutil.copy2(src, bak_dir / fn)
    print(f"Backed up previous FSD v5.0 artifacts -> {bak_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Tesla FSD v5.0 Geometric BEV + Motion Forecasting + TL Localization")
    ap.add_argument("--sim-manifest", type=Path, default=PROJECT_ROOT / "data/godot_fsd_v5_midtown/manifest.jsonl")
    ap.add_argument("--extra-manifests", type=Path, nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "artifacts/fsd_v5")
    ap.add_argument("--init-weights", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--samples-per-epoch", type=int, default=1080)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--freeze-stem", type=int, default=0)
    ap.add_argument("--freeze-tl-cnn", action="store_true", help="Lock Stage-A 4-Signal Dual-Camera TL CNN weights & BN stats")
    ap.add_argument("--real-weight", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"=== Tesla FSD v5.0 (Geometric BEV + Motion + TL Localization) on {device} ===", flush=True)

    train_sim_rows, val_sim_rows = load_v5_sim_manifests(args.sim_manifest, args.extra_manifests)
    print(f"Sim split: train={len(train_sim_rows)} frames, val={len(val_sim_rows)} frames")
    tl_cnt = Counter(get_traffic_light_state(r) for r in train_sim_rows)
    tw_cnt = sum(1 for r in train_sim_rows if bool(r.get("is_two_way", False)))
    veh_tot = sum(len(r.get("nearby_vehicles", [])) for r in train_sim_rows)
    ped_tot = sum(len(r.get("nearby_peds", [])) for r in train_sim_rows)
    an_tot = sum(len(r.get("nearby_animals", [])) for r in train_sim_rows)
    print(
        f"Train stats: two_way={100*tw_cnt/max(1,len(train_sim_rows)):.1f}%, "
        f"avg_veh={veh_tot/max(1,len(train_sim_rows)):.2f}, avg_ped={ped_tot/max(1,len(train_sim_rows)):.2f}, "
        f"avg_animal={an_tot/max(1,len(train_sim_rows)):.2f}, TL(G/Y/R)={dict(tl_cnt)}",
        flush=True,
    )

    rasterizer = MidtownBEVv5Rasterizer()
    tr_bev, tr_has, tr_hm, tr_vis, tr_uv = precompute_v5_targets(train_sim_rows, rasterizer)
    va_bev, va_has, va_hm, va_vis, va_uv = precompute_v5_targets(val_sim_rows, rasterizer)

    train_cache = preload_v3_frames_uint8(train_sim_rows)
    val_cache = preload_v3_frames_uint8(val_sim_rows)

    train_ds = MidtownV5SeqDataset(
        train_sim_rows, train_cache, tr_bev, tr_has, tr_hm, tr_vis, tr_uv, seq_len=args.seq_len, stride=1, augment=True
    )
    val_ds = MidtownV5SeqDataset(
        val_sim_rows, val_cache, va_bev, va_has, va_hm, va_vis, va_uv, seq_len=args.seq_len, stride=4, augment=False
    )
    print(
        f"Contiguous sequences (T={args.seq_len}): train={len(train_ds)} (R->G/Launch={train_ds.rg_launch_count}), val={len(val_ds)}",
        flush=True,
    )

    sampler = WeightedRandomSampler(
        weights=torch.tensor(train_ds.sample_weights, dtype=torch.double),
        num_samples=args.samples_per_epoch,
        replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    real_train_rows, real_val_rows, real_test_rows = load_scaled_real_records(seed=args.seed)
    real_train_loader = DataLoader(Real8CamV3Dataset(real_train_rows, augment=True), batch_size=8, shuffle=True, num_workers=2, drop_last=True)
    real_val_loader = DataLoader(Real8CamV3Dataset(real_val_rows, augment=False), batch_size=12, shuffle=False, num_workers=2)
    real_test_loader = DataLoader(Real8CamV3Dataset(real_test_rows, augment=False), batch_size=12, shuffle=False, num_workers=2)

    model = TeslaFSDv5Model(pretrained=True, dropout=0.12, num_cameras=8, with_aux_steer_cls=True).to(device)
    if args.init_weights is not None and args.init_weights.exists():
        raw_ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        sd = raw_ckpt["model_state"] if isinstance(raw_ckpt, dict) and "model_state" in raw_ckpt else raw_ckpt
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"Warm-started from {args.init_weights} (missing={len(missing)}, unexpected={len(unexpected)})")

    if args.freeze_stem > 0:
        for idx in range(min(args.freeze_stem, len(model.features))):
            for p in model.features[idx].parameters():
                p.requires_grad = False

    tl_cnn_mods = (
        model.tl_crop_conv,
        model.tl_hm_head,
        model.tl_vis_head,
        model.tl_wide_conv,
        model.tl_wide_hm_head,
        model.tl_wide_vis_head,
        model.tl_fuse_proj,
        model.tl_vision_head,
    )
    if args.freeze_tl_cnn:
        for tm in tl_cnn_mods:
            for p in tm.parameters():
                p.requires_grad = False
        print("Locked Stage-A 4-Signal Dual-Camera TL CNN (weights frozen + BN eval)!", flush=True)

    n_total = count_parameters(model)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TeslaFSDv5Model: {n_total:,} params ({n_train:,} trainable, freeze_stem={args.freeze_stem})", flush=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1.5e-4)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=args.lr * 0.05)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    backup_prev_v5(args.out_dir)
    pt_path = args.out_dir / "tesla_fsd_v5_8cam.pt"

    best_score = 1e9
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    real_iter = iter(real_train_loader)
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        if args.freeze_tl_cnn:
            for tm in tl_cnn_mods:
                tm.eval()
        ep_t0 = time.perf_counter()
        ep_losses: list[float] = []

        for step_i, sim_batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            loss_sim, _ = v5_sequence_loss(model, sim_batch, device, augment=True, freeze_tl_cnn=args.freeze_tl_cnn)
            if args.real_weight > 0.0 and (step_i % 2 == 0):
                try:
                    r_batch = next(real_iter)
                except StopIteration:
                    real_iter = iter(real_train_loader)
                    r_batch = next(real_iter)
                loss = loss_sim + args.real_weight * real_v5_batch_loss(model, r_batch, device)
            else:
                loss = loss_sim

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            ep_losses.append(float(loss.item()))

        sim_m = eval_v5_sim(model, val_loader, device)
        real_m = eval_v5_real(model, real_val_loader, device)
        ep_s = time.perf_counter() - ep_t0

        score = (
            1.2 * sim_m["wp_mae_m"]
            + 4.5 * sim_m["steer_mae"]
            + 2.0 * (sim_m["thr_mae"] + sim_m["brk_mae"])
            + 0.015 * (100.0 - sim_m["haz_acc"])
            + 0.015 * (100.0 - sim_m["tl_acc"])
            + 0.015 * (100.0 - sim_m["bev_miou"])
            + 0.04 * sim_m["vel_mae_mps"]
            + 0.005 * sim_m["tl_loc_px_err"]
            + 0.025 * sim_m["clear_false_stop_pct"]
        )
        is_best = score < best_score
        if is_best:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {"epoch": ep, "sim_val": sim_m, "real_val": real_m, "score": round(score, 4)}
            torch.save(best_state, pt_path)

        rec_ep = {
            "epoch": ep,
            "train_loss": round(float(np.mean(ep_losses)), 4),
            "sim_val": sim_m,
            "real_val": real_m,
            "score": round(score, 4),
            "time_s": round(ep_s, 1),
        }
        history.append(rec_ep)
        star = " ★" if is_best else ""
        ch = sim_m["bev_ch_iou"]
        print(
            f"Ep {ep:02d}/{args.epochs:02d} ({ep_s:.1f}s) | loss={rec_ep['train_loss']:.4f} | "
            f"wp={sim_m['wp_mae_m']:.3f}m st={sim_m['steer_mae']:.4f} | "
            f"haz={sim_m['haz_acc']:.1f}% TL={sim_m['tl_acc']:.1f}% (Red={sim_m['tl_red_recall']:.1f}%, Loc={sim_m['tl_loc_px_err']:.1f}px) | "
            f"BEV={sim_m['bev_miou']:.1f}% (Rd={ch['road']:.0f} DY={ch['double_yellow']:.0f} WL={ch['white_lane']:.0f} "
            f"Veh={ch['vehicle']:.0f} Ped={ch['pedestrian']:.0f} An={ch['animal']:.0f} fVeh={ch['fut_veh']:.0f} fPed={ch['fut_ped']:.0f}) "
            f"vel={sim_m['vel_mae_mps']:.2f}m/s | realW1={real_m['within1_pct']:.1f}%{star}",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    real_test_m = eval_v5_real(model, real_test_loader, device)
    print(f"Best epoch {best_metrics['epoch']} | Real held-out test: {real_test_m}", flush=True)

    torch.save(best_state, pt_path)
    onnx_info = export_fsd_v5_onnx(model, args.out_dir, prefix="tesla_fsd_v5_8cam")
    report = {
        "model": "TeslaFSDv5Model",
        "version": "5.2",
        "cameras": list(FSD_V3_CAMERAS),
        "ego_dim": EGO_STATE_DIM_V3,
        "gru_dim": GRU_HIDDEN_DIM_V3,
        "bev_channels": BEV_V5_CHANNELS,
        "bev_grid_size": BEV_V5_GRID_SIZE,
        "params_total": n_total,
        "params_trainable": n_train,
        "train_sim_frames": len(train_sim_rows),
        "val_sim_frames": len(val_sim_rows),
        "rg_launch_clips": train_ds.rg_launch_count,
        "best_epoch": best_metrics["epoch"],
        "best_sim_val": best_metrics["sim_val"],
        "best_real_val": best_metrics["real_val"],
        "real_heldout_test": real_test_m,
        "onnx": onnx_info,
        "total_train_time_s": round(time.perf_counter() - t_start, 1),
        "history": history,
    }
    (args.out_dir / "tesla_fsd_v5_8cam_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved FSD v5.0 checkpoint + ONNX -> {args.out_dir} | ONNX: {onnx_info}", flush=True)


if __name__ == "__main__":
    main()
