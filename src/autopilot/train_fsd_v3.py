"""Tesla FSD v3.0 End-to-End Spatial-Attention Trainer (8-Camera + 14-Dim Map + Vision Traffic Light).

Trains `TeslaFSDv3Model` end-to-end on clean Midtown Manhattan GIS episodes (zero daytime glare,
Grab3D pedestrians & street props, two-way double-yellow corridors, one-way avenues, 90-deg turns,
real signal pole colliders) co-trained with 1,905+ real multi-city frames.

Key v3.0 training breakthroughs:
  1. Spatial-preserving backbone (`CoordConv` + learned `2x4` spatial strips + 4-head cross-cam attn)
     with unfrozen mid/high layers (`--freeze-stem 3`) so the network learns exact curb/pole/double-yellow/ped/signal pixels.
  2. GPS Noise Injection (`sigma = 1.2m / 1.8m`) + 25% GPS-zero dropout during training so coarse
     map vectors ONLY provide route/turn intent and the 8 spatial cameras own exact lane/obstacle geometry.
  3. 100% Decoupled Vision Perception:
       - `hazard_logit` = physical obstacles ONLY (pedestrians / vehicles)
       - `traffic_light_logits` = 3-class vision-only signal state (0=Green/Clear, 1=Yellow, 2=Red)
       - 45% speed dropout + 35% counterfactual stopped-launch aug kills dead-stop causal confusion.
  4. Direct End-to-End Controls Supervision (`steer`, `throttle`, `brake`) weighted for crisp pure-neural
     actuation without ANY rule-based overrides in Rust or Godot!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from autopilot.fsd_v2_model import IMAGENET_MEAN, IMAGENET_STD, count_parameters
from autopilot.fsd_v3_model import (
    EGO_STATE_DIM_V3,
    FSD_V3_CAMERAS,
    FSD_V3_IMG_SIZE,
    GRU_HIDDEN_DIM_V3,
    TeslaFSDv3Model,
    encode_ego_state_v3,
    export_fsd_v3_onnx,
)
from autopilot.schema import STEERING_CLASSES, discretize_steering
from autopilot.train_fsd_v2_2_8cam import (
    PROJECT_ROOT,
    STEER_CLS_TO_IDX,
    make_visual_transform,
    pick_device,
)
from autopilot.train_fsd_v2_3_manhattan import load_scaled_real_records

FSD_IMG_H, FSD_IMG_W = FSD_V3_IMG_SIZE


def preload_v3_frames_uint8(records: list[dict[str, Any]]) -> torch.Tensor:
    """Decode & resize all 8-camera Midtown frames once in parallel into uint8 RAM."""
    n = len(records)
    buf = np.empty((n, len(FSD_V3_CAMERAS), 3, FSD_IMG_H, FSD_IMG_W), dtype=np.uint8)

    def _load_one(idx: int) -> None:
        cams = records[idx]["cameras"]
        for ci, cname in enumerate(FSD_V3_CAMERAS):
            with Image.open(PROJECT_ROOT / cams[cname]) as im:
                rgb = im.convert("RGB")
                if rgb.size != (FSD_IMG_W, FSD_IMG_H):
                    rgb = rgb.resize((FSD_IMG_W, FSD_IMG_H), Image.Resampling.BILINEAR)
                buf[idx, ci] = np.transpose(np.asarray(rgb, dtype=np.uint8), (2, 0, 1))

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_load_one, range(n)))
    gb = buf.nbytes / (1024**3)
    print(f"Preloaded {n}x8 v3 frames into RAM ({gb:.2f} GB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return torch.from_numpy(buf)


def gpu_preprocess_v3_images(imgs_u8: torch.Tensor, augment: bool) -> torch.Tensor:
    """Fast GPU/MPS uint8->float + color/exposure/noise domain randomization for [B, T, 8, 3, H, W].
    Note: preserves traffic-light red/yellow/green hue fidelity (no hue scramble, mild saturation jitter)."""
    x = imgs_u8.float().mul_(1.0 / 255.0)
    b = x.shape[0]
    dev = x.device
    if augment:
        br = torch.empty((b, 1, 1, 1, 1, 1), device=dev).uniform_(0.78, 1.22)
        ct = torch.empty((b, 1, 1, 1, 1, 1), device=dev).uniform_(0.80, 1.22)
        mean_l = x.mean(dim=(-2, -1), keepdim=True)
        x = (x - mean_l) * ct + mean_l
        x = x * br
        sat = torch.empty((b, 1, 1, 1, 1, 1), device=dev).uniform_(0.82, 1.20)
        gray = (
            0.299 * x[:, :, :, 0:1]
            + 0.587 * x[:, :, :, 1:2]
            + 0.114 * x[:, :, :, 2:3]
        )
        x = gray + (x - gray) * sat
        noise_mask = (torch.rand((b, 1, 1, 1, 1, 1), device=dev) < 0.25).float()
        x = x + noise_mask * torch.randn_like(x) * 0.018
        x = x.clamp_(0.0, 1.0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=dev).view(1, 1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=dev).view(1, 1, 1, 3, 1, 1)
    return (x - mean) / std


def is_physical_hazard(r: dict[str, Any]) -> bool:
    """Physical obstacle hazard ONLY (pedestrians or vehicles), strictly decoupled from traffic lights."""
    if bool(r.get("pedestrian_ahead", False)):
        return True
    obs_t = str(r.get("obstacle_type", "none"))
    if obs_t in ("vehicle", "pedestrian", "cone"):
        return bool(r.get("hazard", False))
    return bool(r.get("hazard", False)) and not bool(r.get("red_light", False))


def get_traffic_light_state(r: dict[str, Any]) -> int:
    """Return 0=Green/Clear, 1=Yellow, 2=Red."""
    if "traffic_light_state" in r:
        return max(0, min(2, int(r["traffic_light_state"])))
    return 2 if bool(r.get("red_light", False)) else 0


class MidtownV3SeqDataset(Dataset):
    """Contiguous T-frame 8-cam Midtown v3.0 sequences with GPS noise injection & counterfactual launch aug."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        frame_cache: torch.Tensor,
        seq_len: int = 4,
        stride: int = 1,
        augment: bool = False,
        speed_dropout: float = 0.45,
        gps_drop_prob: float = 0.25,
    ) -> None:
        self.records = records
        self.frame_cache = frame_cache
        self.seq_len = seq_len
        self.augment = augment
        self.speed_dropout = speed_dropout if augment else 0.0
        self.gps_drop_prob = gps_drop_prob if augment else 0.0

        self.starts: list[int] = []
        raw_weights: list[float] = []
        groups: list[str] = []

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
                has_turn = any(int(r.get("nav_cmd", 0)) != 0 or abs(float(r.get("clean_steer", 0.0))) >= 0.20 for r in clip)
                has_lc = any(int(r.get("lane_change_dir", 0)) != 0 for r in clip)
                has_ped = any(bool(r.get("pedestrian_ahead", False)) for r in clip)
                has_veh = any(str(r.get("obstacle_type", "none")) == "vehicle" and bool(r.get("hazard", False)) for r in clip)
                has_tl = any(get_traffic_light_state(r) > 0 for r in clip)
                has_tw = any(bool(r.get("is_two_way", False)) for r in clip)
                has_rec = any(float(r.get("lane_error_m", 0.0)) >= 0.45 or bool(r.get("is_perturbing", False)) for r in clip)
                has_bug = any(bool(r.get("is_bug_report", False)) for r in clip)
                has_fb = any(bool(r.get("is_live_feedback", False)) for r in clip)
                is_dagger = any(bool(r.get("_is_dagger", False)) for r in clip)

                w = 1.0
                if has_turn:
                    w = max(w, 4.5)
                if has_ped:
                    w = max(w, 5.2)
                if has_tl:
                    w = max(w, 6.5)
                if has_veh:
                    w = max(w, 3.0)
                if has_lc:
                    w = max(w, 2.5)
                if has_rec:
                    w = max(w, 3.8)
                if has_tw:
                    w *= 1.45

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
                budget = {"base": 0.45, "dagger": 0.35, "bug": 0.12, "fb": 0.08}
            elif has_bug_g:
                budget = {"base": 0.48, "dagger": 0.37, "bug": 0.15, "fb": 0.0}
            else:
                budget = {"base": 0.52, "dagger": 0.48, "bug": 0.0, "fb": 0.0}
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

        # Clip-consistent GPS jitter (mimics real +/-1.5m urban GPS canyon drift so cameras own exact lane!)
        if self.augment and not drop_gps:
            g10_jx = random.gauss(0.0, 1.2)
            g10_jz = random.gauss(0.0, 1.0)
            g25_jx = random.gauss(0.0, 1.8)
            g25_jz = random.gauss(0.0, 1.5)
            dturn_j = random.gauss(0.0, 2.2)
        else:
            g10_jx = g10_jz = g25_jx = g25_jz = dturn_j = 0.0

        imgs_u8 = self.frame_cache[s : s + self.seq_len]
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
            # Whenever speed_in < 2 km/h on a clear green road (whether drop_spd OR fake_launch!),
            # teach the direct neural control head to press firm launch throttle (>=0.48) and ZERO brake!
            is_cf_launch = (drop_spd or fake_launch) and is_clear_go
            if is_cf_launch:
                cln_thr = max(cln_thr, min(0.72, 0.42 + (tgt_mps / 12.0) * 0.28))
                cln_brk = 0.0

            lane_err_val = abs(float(r.get("lane_error_m", 0.0)))
            seq_ctrl.append([cln_st, cln_thr, cln_brk])
            seq_scls.append(STEER_CLS_TO_IDX[discretize_steering(cln_st)])
            seq_turn.append(1.0 if (nav_c != 0 or abs(cln_st) >= 0.22) else 0.0)
            seq_ped.append(1.0 if bool(r.get("pedestrian_ahead", False)) else 0.0)
            seq_tw.append(1.0 if is_tw else 0.0)
            seq_launch.append(1.0 if is_cf_launch else 0.0)
            seq_rec.append(1.0 if lane_err_val >= 0.45 else 0.0)
            seq_pen.append(float(r.get("penalty_weight", 1.0)) if bool(r.get("is_bug_report", False)) else 1.0)

        return {
            "images_u8": imgs_u8,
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


class Real8CamV3Dataset(Dataset):
    """Real multi-city 8-cam surround dataset adapted to 14-dim v3.0 ego conditioning."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        augment: bool = False,
        mirror_prob: float = 0.5,
        speed_dropout: float = 0.25,
    ) -> None:
        self.records = records
        self.mirror_prob = mirror_prob if augment else 0.0
        self.speed_dropout = speed_dropout if augment else 0.0
        self.transform = make_visual_transform(domain_randomize=augment)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        do_mirror = self.mirror_prob > 0.0 and random.random() < self.mirror_prob
        drop_spd = self.speed_dropout > 0.0 and random.random() < self.speed_dropout

        cp = r["cam_paths"]
        # Canonical v3 order: front_wide, front_main, front_bumper, left_pillar, right_pillar, left_repeater, right_repeater, rear
        cam_files = [
            cp["front_center"],
            cp["front_center"],
            cp["front_center"],
            cp["front_right" if do_mirror else "front_left"],
            cp["front_left" if do_mirror else "front_right"],
            cp["rear_right" if do_mirror else "rear_left"],
            cp["rear_left" if do_mirror else "rear_right"],
            cp["rear_center"],
        ]
        imgs: list[torch.Tensor] = []
        for p in cam_files:
            with Image.open(PROJECT_ROOT / p) as im:
                rgb = im.convert("RGB")
                if do_mirror:
                    rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                imgs.append(self.transform(rgb))

        gt_st = -float(r["gt_steer"]) if do_mirror else float(r["gt_steer"])
        spd_in = 0.0 if drop_spd else float(r["speed_kmh"])
        ego = encode_ego_state_v3(speed_kmh=spd_in, prev_steer=0.0, yaw_rate_dps=0.0, nav_cmd=0)
        return {
            "images": torch.stack(imgs, dim=0),
            "ego_state": torch.tensor(ego, dtype=torch.float32),
            "controls": torch.tensor([gt_st, float(r["gt_throttle"]), float(r["gt_brake"])], dtype=torch.float32),
            "steer_cls": torch.tensor(STEER_CLS_TO_IDX[discretize_steering(gt_st)], dtype=torch.long),
            "hazard": torch.tensor(float(r["teacher_hazard_prob"]), dtype=torch.float32),
            "has_vlm_hazard": torch.tensor(1.0 if r.get("has_vlm_hazard", False) else 0.0, dtype=torch.float32),
        }


def v3_sequence_loss(
    model: TeslaFSDv3Model,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    augment: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    imgs = gpu_preprocess_v3_images(batch["images_u8"].to(device, non_blocking=True), augment=augment)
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
    tl_cls_weights = torch.tensor([1.0, 5.5, 6.0], device=device)

    loss_wp = torch.tensor(0.0, device=device)
    loss_spd = torch.tensor(0.0, device=device)
    loss_haz = torch.tensor(0.0, device=device)
    loss_tl = torch.tensor(0.0, device=device)
    loss_ctrl = torch.tensor(0.0, device=device)
    loss_scls = torch.tensor(0.0, device=device)

    for t in range(seq_len):
        wps_p, spd_p, haz_l, tl_l, ctrl_p, h, s_logits = model.encode_step_with_aux(
            imgs[:, t], ego[:, t], h
        )
        turn_m = 1.0 + 1.2 * is_turn[:, t]            # [B]
        ped_m = 1.0 + 2.5 * is_ped[:, t]              # [B]
        launch_m = 1.0 + 1.2 * is_launch[:, t]        # [B]
        pw = pen_w[:, t]                              # [B]
        tw_m = is_tw[:, t]                            # [B]
        stop_m = 1.0 + 1.5 * ((gt_haz[:, t] > 0.5).float() + (gt_tl[:, t] > 0).float()).clamp(0.0, 1.0)

        # 1. Waypoints loss with near-field weighting + asymmetric 2.5x double-yellow left-drift penalty
        wp_err = F.smooth_l1_loss(wps_p, gt_wps[:, t], reduction="none", beta=0.45)
        left_drift = ((wps_p[:, :, 0] < gt_wps[:, t, :, 0]).float() * tw_m.unsqueeze(1))
        wp_asym = torch.ones_like(wp_err)
        wp_asym[:, :, 0] = 1.0 + 1.5 * left_drift
        per_wp = (wp_err * wp_weights * wp_asym).mean(dim=(1, 2))
        loss_wp = loss_wp + (per_wp * turn_m * pw).mean()

        # 2. Target speed loss
        per_spd = F.smooth_l1_loss(spd_p / 12.0, gt_spd[:, t] / 12.0, reduction="none").squeeze(-1)
        loss_spd = loss_spd + (per_spd * stop_m * launch_m * pw).mean()

        # 3. Physical-only hazard BCE loss (decoupled from traffic lights!)
        per_haz = F.binary_cross_entropy_with_logits(
            haz_l.squeeze(-1),
            gt_haz[:, t],
            pos_weight=torch.tensor(2.2, device=device),
            reduction="none",
        )
        loss_haz = loss_haz + (per_haz * ped_m * launch_m * pw).mean()

        # 4. Vision-only 3-class Traffic Light loss (Green/Clear=0, Yellow=1, Red=2)
        per_tl = F.cross_entropy(tl_l, gt_tl[:, t], weight=tl_cls_weights, label_smoothing=0.03, reduction="none")
        loss_tl = loss_tl + (per_tl * pw).mean()

        # 5. Direct End-to-End Controls loss [steer, throttle, brake]
        rec_m = 1.0 + 1.6 * is_rec[:, t]
        st_err = F.smooth_l1_loss(ctrl_p[:, 0].contiguous(), gt_ctrl[:, t, 0].contiguous(), reduction="none", beta=0.05)
        st_left_pen = 1.0 + 1.0 * ((ctrl_p[:, 0] < gt_ctrl[:, t, 0]).float() * tw_m)
        thr_err = F.smooth_l1_loss(ctrl_p[:, 1].contiguous(), gt_ctrl[:, t, 1].contiguous(), reduction="none", beta=0.07)
        brk_err = F.smooth_l1_loss(ctrl_p[:, 2].contiguous(), gt_ctrl[:, t, 2].contiguous(), reduction="none", beta=0.07)
        per_ctrl = (
            4.2 * st_err * turn_m * rec_m * st_left_pen
            + 2.0 * thr_err * launch_m
            + 2.4 * brk_err * stop_m * ped_m
        )
        loss_ctrl = loss_ctrl + (per_ctrl * pw).mean()

        # 6. Aux discrete steering class loss
        if s_logits is not None:
            per_scls = F.cross_entropy(s_logits, gt_scls[:, t], reduction="none")
            loss_scls = loss_scls + (per_scls * turn_m * pw).mean()

    inv_t = 1.0 / seq_len
    loss_wp *= inv_t
    loss_spd *= inv_t
    loss_haz *= inv_t
    loss_tl *= inv_t
    loss_ctrl *= inv_t
    loss_scls *= inv_t

    total = (
        1.15 * loss_wp
        + 0.45 * loss_spd
        + 1.35 * loss_haz
        + 2.10 * loss_tl
        + 2.40 * loss_ctrl
        + 0.30 * loss_scls
    )
    return total, {
        "wp": float(loss_wp.item()),
        "spd": float(loss_spd.item()),
        "haz": float(loss_haz.item()),
        "tl": float(loss_tl.item()),
        "ctrl": float(loss_ctrl.item()),
    }


def real_v3_batch_loss(
    model: TeslaFSDv3Model,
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
    _, _, haz_l, _, ctrl_p, _, s_logits = model.encode_step_with_aux(imgs, ego, h)

    loss_scls = F.cross_entropy(s_logits, gt_scls) if s_logits is not None else torch.tensor(0.0, device=device)
    loss_ctrl = (
        2.5 * F.smooth_l1_loss(ctrl_p[:, 0].contiguous(), gt_ctrl[:, 0].contiguous(), beta=0.08)
        + 1.0 * F.smooth_l1_loss(ctrl_p[:, 1:].contiguous(), gt_ctrl[:, 1:].contiguous(), beta=0.10)
    )
    per_h = F.binary_cross_entropy_with_logits(haz_l.squeeze(-1), gt_haz, reduction="none")
    loss_haz = (per_h * (0.25 + 0.75 * has_vlm)).mean()
    return 1.2 * loss_scls + 1.0 * loss_ctrl + 0.35 * loss_haz


@torch.no_grad()
def eval_v3_sim(
    model: TeslaFSDv3Model,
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

    for batch in loader:
        imgs = gpu_preprocess_v3_images(batch["images_u8"].to(device), augment=False)
        ego = batch["ego_state"].to(device)
        gt_wps = batch["waypoints"].to(device)
        gt_spd = batch["target_speed"].to(device)
        gt_haz = batch["hazard"].to(device)
        gt_tl = batch["traffic_light"].to(device)
        gt_ctrl = batch["controls"].to(device)

        bsz, seq_len = imgs.shape[:2]
        h = torch.zeros(bsz, GRU_HIDDEN_DIM_V3, device=device, dtype=torch.float32)
        for t in range(seq_len):
            wps_p, spd_p, haz_l, tl_l, ctrl_p, h, _ = model.encode_step_with_aux(imgs[:, t], ego[:, t], h)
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
    }


@torch.no_grad()
def eval_v3_real(
    model: TeslaFSDv3Model,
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
        _, _, _, _, _, _, s_logits = model.encode_step_with_aux(imgs, ego, h)
        preds = s_logits.argmax(dim=-1)
        exact += int((preds == gt_scls).sum().item())
        within1 += int(((preds - gt_scls).abs() <= 1).sum().item())
        tot += int(gt_scls.numel())
    return {
        "exact_pct": round(100.0 * exact / max(1, tot), 1),
        "within1_pct": round(100.0 * within1 / max(1, tot), 1),
    }


def load_v3_sim_manifests(
    main_manifest: Path,
    extra_manifests: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load v3.0 Midtown manifest + optional feedback/bug manifests with strict hygiene filter."""
    all_rows: list[dict[str, Any]] = []
    skipped_hygiene = 0

    for src_idx, mp in enumerate([main_manifest, *extra_manifests]):
        if not mp.exists():
            continue
        is_fb_or_bug = ("fsd_bug_reports" in str(mp)) or ("fsd_live_feedback" in str(mp))
        is_dagger_src = "godot_fsd_v3_dagger" in str(mp)
        lines = [l for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        kept = 0
        for ln in lines:
            r = json.loads(ln)
            cams = r.get("cameras", {})
            if not all(c in cams and (PROJECT_ROOT / cams[c]).exists() for c in FSD_V3_CAMERAS):
                skipped_hygiene += 1
                continue
            wps = r.get("waypoints", [])
            if not isinstance(wps, list) or len(wps) != 8:
                skipped_hygiene += 1
                continue
            if is_fb_or_bug and abs(float(r.get("lane_error_m", 0.0))) > 2.2:
                skipped_hygiene += 1
                continue
            if is_dagger_src and abs(float(r.get("lane_error_m", 0.0))) > 3.8:
                skipped_hygiene += 1
                continue
            r["_src"] = src_idx
            r["_is_dagger"] = is_dagger_src
            all_rows.append(r)
            kept += 1
        print(f"Loaded {kept} clean frames from {mp.resolve().relative_to(PROJECT_ROOT)} (src={src_idx})")

    if skipped_hygiene > 0:
        print(f"Hygiene filter skipped {skipped_hygiene} malformed / off-route (>2.2m) frames")

    # Split main + dagger manifests 88% train / 12% balanced val across all 3 lighting presets so val grades BOTH lane-keeping AND curb recovery!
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


def backup_prev_v3(out_dir: Path, prefix: str = "tesla_fsd_v3_8cam") -> None:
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
    print(f"Backed up previous FSD v3.0 artifacts -> {bak_dir.relative_to(PROJECT_ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Tesla FSD v3.0 End-to-End Spatial-Attention 8-Cam Model")
    ap.add_argument("--sim-manifest", type=Path, default=PROJECT_ROOT / "data/godot_fsd_v3_midtown/manifest.jsonl")
    ap.add_argument("--extra-manifests", type=Path, nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "artifacts/fsd_v3")
    ap.add_argument("--init-weights", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seq-len", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--samples-per-epoch", type=int, default=1280)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--freeze-stem", type=int, default=3, help="Freeze only earliest N MobileNetV3 blocks (default 3)")
    ap.add_argument("--real-weight", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"=== Tesla FSD v3.0 End-to-End Training on {device} ===", flush=True)

    train_sim_rows, val_sim_rows = load_v3_sim_manifests(args.sim_manifest, args.extra_manifests)
    print(f"Sim split: train={len(train_sim_rows)} frames, val={len(val_sim_rows)} frames")
    tl_cnt = Counter(get_traffic_light_state(r) for r in train_sim_rows)
    tw_cnt = sum(1 for r in train_sim_rows if bool(r.get("is_two_way", False)))
    turn_cnt = sum(1 for r in train_sim_rows if int(r.get("nav_cmd", 0)) != 0)
    ped_cnt = sum(1 for r in train_sim_rows if bool(r.get("pedestrian_ahead", False)))
    light_cnt = Counter(str(r.get("lighting", "unknown")) for r in train_sim_rows)
    print(
        f"Train stats: two_way={tw_cnt} ({100*tw_cnt/max(1,len(train_sim_rows)):.1f}%), "
        f"turns={turn_cnt}, peds={ped_cnt}, TL(G/Y/R)={dict(tl_cnt)}, lighting={dict(light_cnt)}",
        flush=True,
    )

    train_cache = preload_v3_frames_uint8(train_sim_rows)
    val_cache = preload_v3_frames_uint8(val_sim_rows)

    train_ds = MidtownV3SeqDataset(train_sim_rows, train_cache, seq_len=args.seq_len, stride=1, augment=True)
    val_ds = MidtownV3SeqDataset(val_sim_rows, val_cache, seq_len=args.seq_len, stride=2, augment=False)
    print(f"Contiguous sequences (T={args.seq_len}): train={len(train_ds)}, val={len(val_ds)}", flush=True)

    sampler = WeightedRandomSampler(
        weights=torch.tensor(train_ds.sample_weights, dtype=torch.double),
        num_samples=args.samples_per_epoch,
        replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Co-train with 1,905+ real multi-city frames
    real_train_rows, real_val_rows, real_test_rows = load_scaled_real_records(seed=args.seed)
    real_train_ds = Real8CamV3Dataset(real_train_rows, augment=True)
    real_val_ds = Real8CamV3Dataset(real_val_rows, augment=False)
    real_test_ds = Real8CamV3Dataset(real_test_rows, augment=False)
    real_train_loader = DataLoader(real_train_ds, batch_size=8, shuffle=True, num_workers=2, drop_last=True)
    real_val_loader = DataLoader(real_val_ds, batch_size=12, shuffle=False, num_workers=2)
    real_test_loader = DataLoader(real_test_ds, batch_size=12, shuffle=False, num_workers=2)

    model = TeslaFSDv3Model(pretrained=True, dropout=0.12, num_cameras=8, with_aux_steer_cls=True).to(device)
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
    print(f"TeslaFSDv3Model: {n_total:,} params ({n_train:,} trainable, freeze_stem={args.freeze_stem})", flush=True)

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

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        ep_losses: list[float] = []
        comp_sums = Counter()

        for step_i, sim_batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            loss_sim, comps = v3_sequence_loss(model, sim_batch, device, augment=True)
            for k, v in comps.items():
                comp_sums[k] += v

            # Interleave real multi-city co-training every 2 steps for generalization without slowing MPS!
            if args.real_weight > 0.0 and (step_i % 2 == 0):
                try:
                    r_batch = next(real_iter)
                except StopIteration:
                    real_iter = iter(real_train_loader)
                    r_batch = next(real_iter)
                loss_real = real_v3_batch_loss(model, r_batch, device)
                loss = loss_sim + args.real_weight * loss_real
            else:
                loss = loss_sim

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            ep_losses.append(float(loss.item()))

        sim_m = eval_v3_sim(model, val_loader, device)
        real_m = eval_v3_real(model, real_val_loader, device)
        ep_s = time.perf_counter() - ep_t0

        # Composite checkpoint selection score (lower is better): balanced across trajectory, direct E2E controls,
        # hazard accuracy, signal perception, and low false-stop rate (never lets noisy single-metric spikes pick Epoch 1!)
        score = (
            1.2 * sim_m["wp_mae_m"]
            + 4.5 * sim_m["steer_mae"]
            + 2.0 * (sim_m["thr_mae"] + sim_m["brk_mae"])
            + 0.015 * (100.0 - sim_m["haz_acc"])
            + 0.015 * (100.0 - sim_m["tl_acc"])
            + 0.025 * sim_m["clear_false_stop_pct"]
        )
        is_best = score < best_score
        if is_best:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {"epoch": ep, "sim_val": sim_m, "real_val": real_m, "score": round(score, 4)}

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
        print(
            f"Ep {ep:02d}/{args.epochs:02d} ({ep_s:.1f}s) | loss={rec_ep['train_loss']:.4f} | "
            f"wp={sim_m['wp_mae_m']:.3f}m st={sim_m['steer_mae']:.4f} thr={sim_m['thr_mae']:.3f} brk={sim_m['brk_mae']:.3f} | "
            f"haz={sim_m['haz_acc']:.1f}% TL={sim_m['tl_acc']:.1f}% (RedRec={sim_m['tl_red_recall']:.1f}%) clrFP={sim_m['clear_false_stop_pct']:.2f}% | "
            f"realW1={real_m['within1_pct']:.1f}%{star}",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    real_test_m = eval_v3_real(model, real_test_loader, device)
    print(f"Best epoch {best_metrics['epoch']} | Real held-out test: {real_test_m}", flush=True)

    backup_prev_v3(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = args.out_dir / "tesla_fsd_v3_8cam.pt"
    torch.save(best_state, pt_path)

    onnx_info = export_fsd_v3_onnx(model, args.out_dir, prefix="tesla_fsd_v3_8cam")
    report = {
        "model": "TeslaFSDv3Model",
        "version": "3.0",
        "cameras": list(FSD_V3_CAMERAS),
        "ego_dim": EGO_STATE_DIM_V3,
        "gru_dim": GRU_HIDDEN_DIM_V3,
        "params_total": n_total,
        "params_trainable": n_train,
        "train_sim_frames": len(train_sim_rows),
        "val_sim_frames": len(val_sim_rows),
        "best_epoch": best_metrics["epoch"],
        "best_sim_val": best_metrics["sim_val"],
        "best_real_val": best_metrics["real_val"],
        "real_heldout_test": real_test_m,
        "onnx": onnx_info,
        "total_train_time_s": round(time.perf_counter() - t_start, 1),
        "history": history,
    }
    rep_path = args.out_dir / "tesla_fsd_v3_8cam_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved FSD v3.0 checkpoint + ONNX -> {args.out_dir} | ONNX: {onnx_info}", flush=True)


if __name__ == "__main__":
    main()
