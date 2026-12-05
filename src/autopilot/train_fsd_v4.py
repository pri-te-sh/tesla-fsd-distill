"""Tesla FSD v4.0 ("Neural World View") End-to-End BEV + Spatial-Attention Trainer.

Trains `TeslaFSDv4Model` end-to-end on clean Midtown Manhattan GIS episodes with:
  1. 6-Channel Dense BEV World-Reconstruction Supervision (`[6, 32, 32]` covering 40m x 40m):
       ch 0: drivable_road      ch 1: curb_sidewalk     ch 2: double_yellow
       ch 3: crosswalk          ch 4: vehicle           ch 5: pedestrian
     Trained with pos-weighted BCE + soft Dice loss so every vehicle, pedestrian, curb,
     and double-yellow line is reconstructed cleanly — and the 128-d pooled BEV world latent
     feeds directly into the end-to-end control, hazard, speed, and waypoint heads!
  2. Native-Resolution Upper-Horizon Traffic-Light CNN (`front_main[:, :, 8:88, :]` = 80x224)
     + 2-Layer 4-Head 360° Cross-Camera Self-Attention + Stride-8 Front Skip (21x28).
  3. Longer Temporal BPTT Rollouts (`seq_len = 8`, 1.0s) across unbroken Red->Green
     launch transitions (`8.0x` sampling weight) + 45% speed dropout + 35% counterfactual
     launch augmentation to eliminate green-light launch hesitation.
  4. Co-trained with 1,905+ real multi-city frames for real-world generalization.
"""

from __future__ import annotations

import argparse
import json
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

from autopilot.bev_rasterizer import BEV_CHANNELS, BEV_GRID_SIZE, MidtownBEVRasterizer
from autopilot.fsd_v2_model import count_parameters
from autopilot.fsd_v3_model import (
    EGO_STATE_DIM_V3,
    FSD_V3_CAMERAS,
    GRU_HIDDEN_DIM_V3,
    encode_ego_state_v3,
)
from autopilot.fsd_v4_model import TeslaFSDv4Model, export_fsd_v4_onnx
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


def precompute_bev_targets_uint8(
    records: list[dict[str, Any]],
    rasterizer: MidtownBEVRasterizer,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rasterize exact [N, 6, 32, 32] uint8 (0..255) BEV occupancy ground truth into RAM (< 0.5s)."""
    n = len(records)
    bev_buf = np.zeros((n, BEV_CHANNELS, BEV_GRID_SIZE, BEV_GRID_SIZE), dtype=np.uint8)
    has_bev = np.zeros((n,), dtype=np.float32)

    t0 = time.perf_counter()
    valid = 0
    for i, r in enumerate(records):
        ep = r.get("ego_pos")
        if ep is None or len(ep) < 2:
            continue
        yaw = float(r.get("ego_yaw", 0.0))
        vehs = r.get("nearby_vehicles", [])
        peds = r.get("nearby_peds", [])
        grid = rasterizer.rasterize(float(ep[0]), float(ep[1]), yaw, vehs, peds)
        bev_buf[i] = np.clip(np.rint(grid * 255.0), 0.0, 255.0).astype(np.uint8)
        has_bev[i] = 1.0
        valid += 1
    dt = time.perf_counter() - t0
    mb = bev_buf.nbytes / (1024**2)
    print(f"Pre-rasterized {valid}/{n} BEV grids ({mb:.1f} MB) in {dt:.2f}s", flush=True)
    return torch.from_numpy(bev_buf), torch.from_numpy(has_bev)


def bev_occupancy_loss(
    bev_logits: torch.Tensor,
    bev_gt: torch.Tensor,
    has_bev: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    """Pos-weighted BCE + per-channel soft Dice loss on [B, 6, 32, 32] BEV occupancy."""
    mask = has_bev.view(-1, 1, 1, 1)
    valid_sum = mask.sum().clamp_min(1.0)

    # 1. Pos-weighted BCE per channel
    bce = F.binary_cross_entropy_with_logits(
        bev_logits,
        bev_gt,
        pos_weight=pos_weight,
        reduction="none",
    )
    loss_bce = (bce * mask).sum() / (valid_sum * BEV_CHANNELS * BEV_GRID_SIZE * BEV_GRID_SIZE)

    # 2. Per-channel soft Dice (sharpens thin double-yellow, crosswalks, vehicles, and pedestrians!)
    probs = torch.sigmoid(bev_logits) * mask
    gt_m = bev_gt * mask
    inter = (probs * gt_m).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + gt_m.sum(dim=(0, 2, 3)) + 1.0
    dice_per_ch = 1.0 - (2.0 * inter + 1.0) / denom
    # Emphasize dynamic actors + lane geometry in Dice
    ch_w = torch.tensor([0.6, 0.9, 1.5, 1.2, 2.5, 2.8], device=bev_logits.device)
    loss_dice = (dice_per_ch * ch_w).sum() / ch_w.sum()

    return loss_bce + 0.85 * loss_dice


class MidtownV4SeqDataset(Dataset):
    """Contiguous T-frame 8-cam Midtown v4.0 sequences with BEV world targets & Red->Green launch weighting."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        frame_cache: torch.Tensor,
        bev_cache: torch.Tensor,
        has_bev: torch.Tensor,
        seq_len: int = 8,
        stride: int = 1,
        augment: bool = False,
        speed_dropout: float = 0.45,
        gps_drop_prob: float = 0.25,
    ) -> None:
        self.records = records
        self.frame_cache = frame_cache
        self.bev_cache = bev_cache
        self.has_bev = has_bev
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

                # Detect genuine Red->Green or Stopped->Accelerating launch transitions!
                has_rg_flip = any(tls[k] == 2 and tls[k + 1] == 0 for k in range(seq_len - 1))
                has_launch_accel = (min(spds[: max(2, seq_len // 2)]) < 2.5) and (max(spds[max(1, seq_len // 2) :]) > 10.0)
                has_rg_launch = has_rg_flip or has_launch_accel
                if has_rg_launch:
                    self.rg_launch_count += 1

                has_turn = any(int(r.get("nav_cmd", 0)) != 0 or abs(float(r.get("clean_steer", 0.0))) >= 0.20 for r in clip)
                has_lc = any(int(r.get("lane_change_dir", 0)) != 0 for r in clip)
                has_ped = any(bool(r.get("pedestrian_ahead", False)) or len(r.get("nearby_peds", [])) > 0 for r in clip)
                has_ped_yield = any(bool(r.get("pedestrian_ahead", False)) for r in clip)
                has_veh = any(str(r.get("obstacle_type", "none")) == "vehicle" and bool(r.get("hazard", False)) for r in clip)
                has_tl = any(t > 0 for t in tls)
                has_tw = any(bool(r.get("is_two_way", False)) for r in clip)
                has_rec = any(float(r.get("lane_error_m", 0.0)) >= 0.45 or bool(r.get("is_perturbing", False)) for r in clip)
                has_bug = any(bool(r.get("is_bug_report", False)) for r in clip)
                has_fb = any(bool(r.get("is_live_feedback", False)) for r in clip)
                is_dagger = any(bool(r.get("_is_dagger", False)) for r in clip)

                w = 1.0
                if has_rg_launch:
                    w = max(w, 8.0)
                if has_tl:
                    w = max(w, 6.5)
                if has_ped_yield:
                    w = max(w, 5.5)
                elif has_ped:
                    w = max(w, 2.0)
                if has_turn:
                    w = max(w, 4.5)
                if has_rec:
                    w = max(w, 4.0)
                if has_veh:
                    w = max(w, 3.2)
                if has_lc:
                    w = max(w, 2.5)
                if has_tw:
                    w *= 1.60

                if has_bug:
                    groups.append("bug")
                    raw_weights.append(max(1.0, w))
                elif has_fb:
                    groups.append("fb")
                    raw_weights.append(max(1.0, w))
                elif is_dagger:
                    groups.append("dagger")
                    raw_weights.append(max(1.0, w))
                else:
                    groups.append("base")
                    raw_weights.append(w)

        has_bug_g = any(g == "bug" for g in groups)
        has_fb_g = any(g == "fb" for g in groups)
        has_dag_g = any(g == "dagger" for g in groups)
        budget = {"base": 1.0, "dagger": 0.0, "bug": 0.0, "fb": 0.0}
        if has_dag_g:
            if has_bug_g and has_fb_g:
                budget = {"base": 0.44, "dagger": 0.36, "bug": 0.12, "fb": 0.08}
            elif has_bug_g:
                budget = {"base": 0.48, "dagger": 0.37, "bug": 0.15, "fb": 0.0}
            else:
                budget = {"base": 0.68, "dagger": 0.32, "bug": 0.0, "fb": 0.0}
        elif has_bug_g and has_fb_g:
            budget = {"base": 0.65, "dagger": 0.0, "bug": 0.22, "fb": 0.13}
        elif has_bug_g:
            budget = {"base": 0.72, "dagger": 0.0, "bug": 0.28, "fb": 0.0}
        elif has_fb_g:
            budget = {"base": 0.80, "dagger": 0.0, "bug": 0.0, "fb": 0.20}

        group_sums = {"base": 0.0, "dagger": 0.0, "bug": 0.0, "fb": 0.0}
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
        fake_launch = self.augment and (not drop_spd) and (random.random() < 0.35)
        drop_gps = self.gps_drop_prob > 0.0 and random.random() < self.gps_drop_prob

        if self.augment and not drop_gps:
            g10_jx = random.gauss(0.0, 1.2)
            g10_jz = random.gauss(0.0, 1.0)
            g25_jx = random.gauss(0.0, 1.8)
            g25_jz = random.gauss(0.0, 1.5)
            dturn_j = random.gauss(0.0, 2.2)
        else:
            g10_jx = g10_jz = g25_jx = g25_jz = dturn_j = 0.0

        imgs_u8 = self.frame_cache[s : s + self.seq_len]
        bev_u8 = self.bev_cache[s : s + self.seq_len]
        has_bev = self.has_bev[s : s + self.seq_len]

        seq_ego, seq_wps, seq_spd, seq_haz, seq_tl, seq_ctrl, seq_scls = [], [], [], [], [], [], []
        seq_turn, seq_ped, seq_tw, seq_launch, seq_rec, seq_pen = [], [], [], [], [], []

        for k in range(self.seq_len):
            r = self.records[s + k]
            phys_haz = is_physical_hazard(r)
            tl_st = get_traffic_light_state(r)
            is_clear_go = (not phys_haz) and (tl_st == 0) and (float(r["target_speed_mps"]) > 3.0)

            raw_spd_kmh = float(r["speed_kmh"])
            if drop_spd:
                spd_in = 0.0
            elif fake_launch and is_clear_go:
                spd_in = random.uniform(0.0, 1.5)
            else:
                spd_in = raw_spd_kmh

            nav_c = int(r.get("nav_cmd", 0))
            prev_st = float(r.get("prev_steer", 0.0))
            yaw_r = float(r.get("yaw_rate_dps", 0.0))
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
            seq_ctrl.append([cln_st, cln_thr, cln_brk])
            seq_scls.append(STEER_CLS_TO_IDX[discretize_steering(cln_st)])
            seq_turn.append(1.0 if (nav_c != 0 or abs(cln_st) >= 0.22) else 0.0)
            seq_ped.append(1.0 if bool(r.get("pedestrian_ahead", False)) else 0.0)
            seq_tw.append(1.0 if is_tw else 0.0)
            seq_launch.append(1.0 if (is_cf_launch or (raw_spd_kmh < 4.0 and is_clear_go)) else 0.0)
            seq_rec.append(1.0 if lane_err_val >= 0.45 else 0.0)
            seq_pen.append(float(r.get("penalty_weight", 1.0)) if bool(r.get("is_bug_report", False)) else 1.0)

        return {
            "images_u8": imgs_u8,
            "bev_u8": bev_u8,
            "has_bev": has_bev,
            "ego_state": torch.tensor(seq_ego, dtype=torch.float32),
            "waypoints": torch.tensor(seq_wps, dtype=torch.float32),
            "target_speed": torch.tensor(seq_spd, dtype=torch.float32),
            "hazard": torch.tensor(seq_haz, dtype=torch.float32),
            "traffic_light": torch.tensor(seq_tl, dtype=torch.long),
            "controls": torch.tensor(seq_ctrl, dtype=torch.float32),
            "steer_cls": torch.tensor(seq_scls, dtype=torch.long),
            "is_turn": torch.tensor(seq_turn, dtype=torch.float32),
            "is_ped": torch.tensor(seq_ped, dtype=torch.float32),
            "is_twoway": torch.tensor(seq_tw, dtype=torch.float32),
            "is_launch": torch.tensor(seq_launch, dtype=torch.float32),
            "is_rec": torch.tensor(seq_rec, dtype=torch.float32),
            "pen_weight": torch.tensor(seq_pen, dtype=torch.float32),
        }


def v4_sequence_loss(
    model: TeslaFSDv4Model,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    augment: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    imgs = gpu_preprocess_v3_images(batch["images_u8"].to(device, non_blocking=True), augment=augment)
    bev_gt = batch["bev_u8"].to(device, non_blocking=True).float().mul_(1.0 / 255.0)
    has_bev = batch["has_bev"].to(device)
    ego = batch["ego_state"].to(device)
    gt_wps = batch["waypoints"].to(device)
    gt_spd = batch["target_speed"].to(device)
    gt_haz = batch["hazard"].to(device)
    gt_tl = batch["traffic_light"].to(device)
    gt_ctrl = batch["controls"].to(device)
    gt_scls = batch["steer_cls"].to(device)
    is_turn = batch["is_turn"].to(device)
    is_ped = batch["is_ped"].to(device)
    is_tw = batch["is_twoway"].to(device)
    is_launch = batch["is_launch"].to(device)
    is_rec = batch["is_rec"].to(device)
    pen_w = batch["pen_weight"].to(device)

    bsz, seq_len = imgs.shape[:2]
    h = torch.zeros(bsz, GRU_HIDDEN_DIM_V3, device=device, dtype=torch.float32)

    wp_weights = torch.tensor([2.4, 2.2, 1.9, 1.6, 1.3, 1.0, 0.8, 0.6], device=device).view(1, 8, 1)
    tl_cls_weights = torch.tensor([1.0, 6.5, 9.0], device=device)
    bev_pos_w = torch.tensor([1.4, 2.5, 8.0, 5.0, 10.0, 12.0], device=device).view(1, BEV_CHANNELS, 1, 1)

    loss_wp = torch.tensor(0.0, device=device)
    loss_spd = torch.tensor(0.0, device=device)
    loss_haz = torch.tensor(0.0, device=device)
    loss_tl = torch.tensor(0.0, device=device)
    loss_ctrl = torch.tensor(0.0, device=device)
    loss_bev = torch.tensor(0.0, device=device)
    loss_scls = torch.tensor(0.0, device=device)

    for t in range(seq_len):
        wps_p, spd_p, haz_l, tl_l, ctrl_p, bev_l, h, s_logits = model.encode_step_with_aux(
            imgs[:, t], ego[:, t], h
        )
        turn_m = 1.0 + 1.2 * is_turn[:, t]
        ped_m = 1.0 + 2.6 * is_ped[:, t]
        launch_m = 1.0 + 1.5 * is_launch[:, t]
        pw = pen_w[:, t]
        tw_m = is_tw[:, t]
        stop_m = 1.0 + 1.5 * ((gt_haz[:, t] > 0.5).float() + (gt_tl[:, t] > 0).float()).clamp(0.0, 1.0)

        # 1. Waypoints loss + 2.6x asymmetric double-yellow left-drift penalty
        wp_err = F.smooth_l1_loss(wps_p, gt_wps[:, t], reduction="none", beta=0.45)
        left_drift = (wps_p[:, :, 0] < gt_wps[:, t, :, 0]).float() * tw_m.unsqueeze(1)
        wp_asym = torch.ones_like(wp_err)
        wp_asym[:, :, 0] = 1.0 + 1.6 * left_drift
        per_wp = (wp_err * wp_weights * wp_asym).mean(dim=(1, 2))
        loss_wp = loss_wp + (per_wp * turn_m * pw).mean()

        # 2. Target speed
        per_spd = F.smooth_l1_loss(spd_p / 12.0, gt_spd[:, t] / 12.0, reduction="none").squeeze(-1)
        loss_spd = loss_spd + (per_spd * stop_m * launch_m * pw).mean()

        # 3. Physical-only hazard BCE (pedestrians / vehicles)
        per_haz = F.binary_cross_entropy_with_logits(
            haz_l.squeeze(-1),
            gt_haz[:, t],
            pos_weight=torch.tensor(2.3, device=device),
            reduction="none",
        )
        loss_haz = loss_haz + (per_haz * ped_m * launch_m * pw).mean()

        # 4. Native-resolution upper-horizon Vision Traffic Light classification
        per_tl = F.cross_entropy(tl_l, gt_tl[:, t], weight=tl_cls_weights, label_smoothing=0.03, reduction="none")
        loss_tl = loss_tl + (per_tl * pw).mean()

        # 5. Direct End-to-End Controls [steer, throttle, brake]
        rec_m = 1.0 + 1.5 * is_rec[:, t]
        st_err = F.smooth_l1_loss(ctrl_p[:, 0].contiguous(), gt_ctrl[:, t, 0].contiguous(), reduction="none", beta=0.05)
        st_left_pen = 1.0 + 1.3 * ((ctrl_p[:, 0] < gt_ctrl[:, t, 0]).float() * tw_m)
        thr_err = F.smooth_l1_loss(ctrl_p[:, 1].contiguous(), gt_ctrl[:, t, 1].contiguous(), reduction="none", beta=0.07)
        brk_err = F.smooth_l1_loss(ctrl_p[:, 2].contiguous(), gt_ctrl[:, t, 2].contiguous(), reduction="none", beta=0.07)
        per_ctrl = (
            4.8 * st_err * turn_m * rec_m * st_left_pen
            + 2.8 * thr_err * launch_m
            + 2.8 * brk_err * stop_m * ped_m
        )
        loss_ctrl = loss_ctrl + (per_ctrl * pw).mean()

        # 6. 6-Channel Dense BEV World-Reconstruction Occupancy Loss (BCE + Soft Dice!)
        loss_bev = loss_bev + bev_occupancy_loss(bev_l, bev_gt[:, t], has_bev[:, t], bev_pos_w)

        # 7. Aux steering class
        if s_logits is not None:
            per_scls = F.cross_entropy(s_logits, gt_scls[:, t], reduction="none")
            loss_scls = loss_scls + (per_scls * turn_m * pw).mean()

    inv_t = 1.0 / seq_len
    loss_wp *= inv_t
    loss_spd *= inv_t
    loss_haz *= inv_t
    loss_tl *= inv_t
    loss_ctrl *= inv_t
    loss_bev *= inv_t
    loss_scls *= inv_t

    total = (
        1.45 * loss_wp
        + 0.55 * loss_spd
        + 1.95 * loss_haz
        + 2.65 * loss_tl
        + 3.40 * loss_ctrl
        + 1.40 * loss_bev
        + 0.25 * loss_scls
    )
    return total, {
        "wp": float(loss_wp.item()),
        "spd": float(loss_spd.item()),
        "haz": float(loss_haz.item()),
        "tl": float(loss_tl.item()),
        "ctrl": float(loss_ctrl.item()),
        "bev": float(loss_bev.item()),
    }


def real_v4_batch_loss(
    model: TeslaFSDv4Model,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    imgs = batch["images"].to(device)
    ego = batch["ego_state"].to(device)
    gt_ctrl = batch["controls"].to(device)
    gt_scls = batch["steer_cls"].to(device)
    gt_haz = batch["hazard"].to(device)
    has_vlm = batch["has_vlm_hazard"].to(device)

    h = torch.zeros(imgs.shape[0], GRU_HIDDEN_DIM_V3, device=device, dtype=torch.float32)
    # Prevent unsupervised real-world frames from corrupting BatchNorm stats in sim-supervised TL CNN & BEV Decoder!
    sim_only_mods = (model.tl_crop_conv, model.bev_up1, model.bev_up2, model.bev_up3, model.bev_to_policy)
    for m in sim_only_mods:
        m.eval()
    _, _, haz_l, _, ctrl_p, _, _, s_logits = model.encode_step_with_aux(imgs, ego, h)
    for m in sim_only_mods:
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
def eval_v4_sim(
    model: TeslaFSDv4Model,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    wp_errs, st_errs, thr_errs, brk_errs, spd_errs = [], [], [], [], []
    haz_ok = haz_tot = 0
    tl_ok = tl_tot = 0
    red_tp = red_tot = 0
    yel_tp = yel_tot = 0
    clear_fp = clear_tot = 0
    bev_inter = np.zeros(BEV_CHANNELS, dtype=np.float64)
    bev_union = np.zeros(BEV_CHANNELS, dtype=np.float64)

    for batch in loader:
        imgs = gpu_preprocess_v3_images(batch["images_u8"].to(device), augment=False)
        bev_gt = batch["bev_u8"].to(device).float().mul_(1.0 / 255.0)
        has_bev = batch["has_bev"].to(device)
        ego = batch["ego_state"].to(device)
        gt_wps = batch["waypoints"].to(device)
        gt_spd = batch["target_speed"].to(device)
        gt_haz = batch["hazard"].to(device)
        gt_tl = batch["traffic_light"].to(device)
        gt_ctrl = batch["controls"].to(device)

        bsz, seq_len = imgs.shape[:2]
        h = torch.zeros(bsz, GRU_HIDDEN_DIM_V3, device=device, dtype=torch.float32)
        for t in range(seq_len):
            wps_p, spd_p, haz_l, tl_l, ctrl_p, bev_l, h, _ = model.encode_step_with_aux(imgs[:, t], ego[:, t], h)
            wp_errs.append(float((wps_p - gt_wps[:, t]).abs().mean().item()))
            st_errs.append(float((ctrl_p[:, 0] - gt_ctrl[:, t, 0]).abs().mean().item()))
            thr_errs.append(float((ctrl_p[:, 1] - gt_ctrl[:, t, 1]).abs().mean().item()))
            brk_errs.append(float((ctrl_p[:, 2] - gt_ctrl[:, t, 2]).abs().mean().item()))
            spd_errs.append(float((spd_p - gt_spd[:, t]).abs().mean().item() * 3.6))

            hp = (torch.sigmoid(haz_l.squeeze(-1)) >= 0.5).float()
            haz_ok += int((hp == gt_haz[:, t]).sum().item())
            haz_tot += bsz

            tl_p = tl_l.argmax(dim=-1)
            tl_ok += int((tl_p == gt_tl[:, t]).sum().item())
            tl_tot += bsz

            red_mask = gt_tl[:, t] == 2
            red_tot += int(red_mask.sum().item())
            red_tp += int((tl_p[red_mask] == 2).sum().item())

            yel_mask = gt_tl[:, t] == 1
            yel_tot += int(yel_mask.sum().item())
            yel_tp += int((tl_p[yel_mask] >= 1).sum().item())

            clr_mask = (gt_haz[:, t] < 0.5) & (gt_tl[:, t] == 0)
            clear_tot += int(clr_mask.sum().item())
            clear_fp += int(((hp[clr_mask] > 0.5) | (tl_p[clr_mask] == 2)).sum().item())

            valid_b = has_bev[:, t] > 0.5
            if valid_b.any():
                bp = (torch.sigmoid(bev_l[valid_b]) >= 0.45)
                bg = (bev_gt[valid_b, t] >= 0.35)
                inter = (bp & bg).sum(dim=(0, 2, 3)).cpu().numpy()
                union = (bp | bg).sum(dim=(0, 2, 3)).cpu().numpy()
                bev_inter += inter
                bev_union += union

    ch_ious = [100.0 * float(bev_inter[c]) / max(1.0, float(bev_union[c])) for c in range(BEV_CHANNELS)]
    bev_miou = float(np.mean(ch_ious))
    return {
        "wp_mae_m": round(float(np.mean(wp_errs)) if wp_errs else 0.0, 4),
        "steer_mae": round(float(np.mean(st_errs)) if st_errs else 0.0, 4),
        "thr_mae": round(float(np.mean(thr_errs)) if thr_errs else 0.0, 4),
        "brk_mae": round(float(np.mean(brk_errs)) if brk_errs else 0.0, 4),
        "spd_mae_kmh": round(float(np.mean(spd_errs)) if spd_errs else 0.0, 2),
        "haz_acc": round(100.0 * haz_ok / max(1, haz_tot), 1),
        "tl_acc": round(100.0 * tl_ok / max(1, tl_tot), 1),
        "tl_red_recall": round(100.0 * red_tp / max(1, red_tot), 1),
        "tl_yel_stop_recall": round(100.0 * yel_tp / max(1, yel_tot), 1),
        "clear_false_stop_pct": round(100.0 * clear_fp / max(1, clear_tot), 2),
        "bev_miou": round(bev_miou, 1),
        "bev_ch_iou": {
            "road": round(ch_ious[0], 1),
            "curb": round(ch_ious[1], 1),
            "double_yellow": round(ch_ious[2], 1),
            "crosswalk": round(ch_ious[3], 1),
            "vehicle": round(ch_ious[4], 1),
            "pedestrian": round(ch_ious[5], 1),
        },
    }


@torch.no_grad()
def eval_v4_real(
    model: TeslaFSDv4Model,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    exact = within1 = tot = 0
    for batch in loader:
        imgs = batch["images"].to(device)
        ego = batch["ego_state"].to(device)
        gt_scls = batch["steer_cls"].to(device)
        h = torch.zeros(imgs.shape[0], GRU_HIDDEN_DIM_V3, device=device, dtype=torch.float32)
        _, _, _, _, _, _, _, s_logits = model.encode_step_with_aux(imgs, ego, h)
        preds = s_logits.argmax(dim=-1)
        exact += int((preds == gt_scls).sum().item())
        within1 += int(((preds - gt_scls).abs() <= 1).sum().item())
        tot += int(gt_scls.numel())
    return {
        "exact_pct": round(100.0 * exact / max(1, tot), 1),
        "within1_pct": round(100.0 * within1 / max(1, tot), 1),
    }


def load_v4_sim_manifests(
    main_manifest: Path,
    extra_manifests: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_rows: list[dict[str, Any]] = []
    skipped = 0

    for src_idx, mp in enumerate([main_manifest, *extra_manifests]):
        if not mp.exists():
            continue
        is_fb_or_bug = ("fsd_bug_reports" in str(mp)) or ("fsd_live_feedback" in str(mp))
        is_dagger_src = ("godot_fsd_v4_dagger" in str(mp)) or ("godot_fsd_v3_dagger" in str(mp))
        lines = [l for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        kept = 0
        for ln in lines:
            r = json.loads(ln)
            cams = r.get("cameras", {})
            if not all(c in cams and (PROJECT_ROOT / cams[c]).exists() for c in FSD_V3_CAMERAS):
                skipped += 1
                continue
            wps = r.get("waypoints", [])
            if not isinstance(wps, list) or len(wps) != 8:
                skipped += 1
                continue
            if is_fb_or_bug and abs(float(r.get("lane_error_m", 0.0))) > 2.2:
                skipped += 1
                continue
            if is_dagger_src and abs(float(r.get("lane_error_m", 0.0))) > 3.8:
                skipped += 1
                continue
            r["_src"] = src_idx
            r["_is_dagger"] = is_dagger_src
            all_rows.append(r)
            kept += 1
        print(f"Loaded {kept} clean frames from {mp.resolve().relative_to(PROJECT_ROOT)} (src={src_idx})")

    if skipped > 0:
        print(f"Hygiene filter skipped {skipped} malformed / off-route frames")

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for src_idx in sorted({int(r["_src"]) for r in all_rows}):
        src_rows = [r for r in all_rows if int(r["_src"]) == src_idx]
        if src_idx == 0 or any(bool(r.get("_is_dagger", False)) for r in src_rows):
            seq_ids = sorted({int(r.get("seq_id", 0)) for r in src_rows})
            n_val_seqs = max(2, int(round(len(seq_ids) * 0.12)))
            step = max(1, len(seq_ids) // n_val_seqs)
            val_seq_set = set(seq_ids[step - 1 :: step][:n_val_seqs])
            train_rows.extend([r for r in src_rows if int(r.get("seq_id", 0)) not in val_seq_set])
            val_rows.extend([r for r in src_rows if int(r.get("seq_id", 0)) in val_seq_set])
        else:
            train_rows.extend(src_rows)
    return train_rows, val_rows


def backup_prev_v4(out_dir: Path, prefix: str = "tesla_fsd_v4_8cam") -> None:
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
    try:
        rel = bak_dir.resolve().relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        rel = bak_dir
    print(f"Backed up previous FSD v4.0 artifacts -> {rel}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Tesla FSD v4.0 Neural World View (8-Cam + BEV Occupancy + Upper-Horizon TL)")
    ap.add_argument("--sim-manifest", type=Path, default=PROJECT_ROOT / "data/godot_fsd_v4_midtown/manifest.jsonl")
    ap.add_argument("--extra-manifests", type=Path, nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "artifacts/fsd_v4")
    ap.add_argument("--init-weights", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--samples-per-epoch", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--freeze-stem", type=int, default=3)
    ap.add_argument("--real-weight", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"=== Tesla FSD v4.0 (Neural World View) Training on {device} ===", flush=True)

    train_sim_rows, val_sim_rows = load_v4_sim_manifests(args.sim_manifest, args.extra_manifests)
    print(f"Sim split: train={len(train_sim_rows)} frames, val={len(val_sim_rows)} frames")
    tl_cnt = Counter(get_traffic_light_state(r) for r in train_sim_rows)
    tw_cnt = sum(1 for r in train_sim_rows if bool(r.get("is_two_way", False)))
    turn_cnt = sum(1 for r in train_sim_rows if int(r.get("nav_cmd", 0)) != 0)
    ped_cnt = sum(1 for r in train_sim_rows if bool(r.get("pedestrian_ahead", False)))
    bev_cnt = sum(1 for r in train_sim_rows if r.get("ego_pos") is not None)
    light_cnt = Counter(str(r.get("lighting", "unknown")) for r in train_sim_rows)
    print(
        f"Train stats: two_way={tw_cnt} ({100*tw_cnt/max(1,len(train_sim_rows)):.1f}%), "
        f"turns={turn_cnt}, peds={ped_cnt}, BEV_GT={bev_cnt}, TL(G/Y/R)={dict(tl_cnt)}, lighting={dict(light_cnt)}",
        flush=True,
    )

    rasterizer = MidtownBEVRasterizer()
    train_bev, train_has_bev = precompute_bev_targets_uint8(train_sim_rows, rasterizer)
    val_bev, val_has_bev = precompute_bev_targets_uint8(val_sim_rows, rasterizer)

    train_cache = preload_v3_frames_uint8(train_sim_rows)
    val_cache = preload_v3_frames_uint8(val_sim_rows)

    train_ds = MidtownV4SeqDataset(
        train_sim_rows, train_cache, train_bev, train_has_bev, seq_len=args.seq_len, stride=1, augment=True
    )
    val_ds = MidtownV4SeqDataset(
        val_sim_rows, val_cache, val_bev, val_has_bev, seq_len=args.seq_len, stride=4, augment=False
    )
    print(
        f"Contiguous sequences (T={args.seq_len}): train={len(train_ds)} "
        f"(Red->Green/Launch clips={train_ds.rg_launch_count}), val={len(val_ds)}",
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
    real_train_ds = Real8CamV3Dataset(real_train_rows, augment=True)
    real_val_ds = Real8CamV3Dataset(real_val_rows, augment=False)
    real_test_ds = Real8CamV3Dataset(real_test_rows, augment=False)
    real_train_loader = DataLoader(real_train_ds, batch_size=8, shuffle=True, num_workers=2, drop_last=True)
    real_val_loader = DataLoader(real_val_ds, batch_size=12, shuffle=False, num_workers=2)
    real_test_loader = DataLoader(real_test_ds, batch_size=12, shuffle=False, num_workers=2)

    model = TeslaFSDv4Model(pretrained=True, dropout=0.12, num_cameras=8, with_aux_steer_cls=True).to(device)
    if args.init_weights is not None and args.init_weights.exists():
        sd = torch.load(args.init_weights, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"Warm-started from {args.init_weights} (missing={len(missing)}, unexpected={len(unexpected)})")

    if args.freeze_stem > 0:
        for idx in range(min(args.freeze_stem, len(model.features))):
            for p in model.features[idx].parameters():
                p.requires_grad = False

    n_total = count_parameters(model)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TeslaFSDv4Model: {n_total:,} params ({n_train:,} trainable, freeze_stem={args.freeze_stem})", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1.5e-4,
    )
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=args.lr * 0.05)

    best_score = 1e9
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    real_iter = iter(real_train_loader)
    t_start = time.perf_counter()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    backup_prev_v4(args.out_dir)
    pt_path = args.out_dir / "tesla_fsd_v4_8cam.pt"

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        ep_losses: list[float] = []
        comp_sums = Counter()

        for step_i, sim_batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            loss_sim, comps = v4_sequence_loss(model, sim_batch, device, augment=True)
            for k, v in comps.items():
                comp_sums[k] += v

            if args.real_weight > 0.0 and (step_i % 2 == 0):
                try:
                    r_batch = next(real_iter)
                except StopIteration:
                    real_iter = iter(real_train_loader)
                    r_batch = next(real_iter)
                loss_real = real_v4_batch_loss(model, r_batch, device)
                loss = loss_sim + args.real_weight * loss_real
            else:
                loss = loss_sim

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            ep_losses.append(float(loss.item()))

        sim_m = eval_v4_sim(model, val_loader, device)
        real_m = eval_v4_real(model, real_val_loader, device)
        ep_s = time.perf_counter() - ep_t0

        score = (
            1.2 * sim_m["wp_mae_m"]
            + 4.5 * sim_m["steer_mae"]
            + 2.0 * (sim_m["thr_mae"] + sim_m["brk_mae"])
            + 0.015 * (100.0 - sim_m["haz_acc"])
            + 0.015 * (100.0 - sim_m["tl_acc"])
            + 0.008 * (100.0 - sim_m["tl_red_recall"])
            + 0.014 * (100.0 - sim_m["bev_miou"])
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
            f"wp={sim_m['wp_mae_m']:.3f}m st={sim_m['steer_mae']:.4f} thr={sim_m['thr_mae']:.3f} brk={sim_m['brk_mae']:.3f} | "
            f"haz={sim_m['haz_acc']:.1f}% TL={sim_m['tl_acc']:.1f}% (Red={sim_m['tl_red_recall']:.1f}%) clrFP={sim_m['clear_false_stop_pct']:.2f}% | "
            f"BEV={sim_m['bev_miou']:.1f}% (Rd={ch['road']:.0f} DY={ch['double_yellow']:.0f} Veh={ch['vehicle']:.0f} Ped={ch['pedestrian']:.0f}) | "
            f"realW1={real_m['within1_pct']:.1f}%{star}",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    real_test_m = eval_v4_real(model, real_test_loader, device)
    print(f"Best epoch {best_metrics['epoch']} | Real held-out test: {real_test_m}", flush=True)

    torch.save(best_state, pt_path)

    onnx_info = export_fsd_v4_onnx(model, args.out_dir, prefix="tesla_fsd_v4_8cam")

    # Stamp clean metadata onto exported FP16 ONNX model
    try:
        import onnx

        fp16_p = Path(onnx_info["fp16_file"])
        om = onnx.load(str(fp16_p))
        meta = {
            "model_name": "TeslaFSDv4Model (Neural World View)",
            "version": "4.0",
            "architecture": "MobileNetV3-Small + CoordConv + 2L Cross-Cam Attn + Native 80x224 TL CNN + 384d GRU + 6x32x32 BEV World Decoder",
            "cameras": ",".join(FSD_V3_CAMERAS),
            "bev_channels": "drivable_road,curb_sidewalk,double_yellow,crosswalk,vehicle,pedestrian",
            "bev_grid": "32x32 (40m x 40m, x=[-20,20], z=[-8,32])",
            "license": "MIT",
            "repo": "https://github.com/pri-te-sh/tesla-fsd-distill",
        }
        existing = {p.key for p in om.metadata_props}
        for mk, mv in meta.items():
            if mk not in existing:
                p = om.metadata_props.add()
                p.key = mk
                p.value = mv
        onnx.save(om, str(fp16_p))
    except Exception as exc:
        print(f"[warn] Could not stamp ONNX metadata: {exc}")

    report = {
        "model": "TeslaFSDv4Model",
        "version": "4.0",
        "cameras": list(FSD_V3_CAMERAS),
        "ego_dim": EGO_STATE_DIM_V3,
        "gru_dim": GRU_HIDDEN_DIM_V3,
        "bev_channels": BEV_CHANNELS,
        "bev_grid_size": BEV_GRID_SIZE,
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
    rep_path = args.out_dir / "tesla_fsd_v4_8cam_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved FSD v4.0 checkpoint + ONNX -> {args.out_dir} | ONNX: {onnx_info}", flush=True)


if __name__ == "__main__":
    main()
