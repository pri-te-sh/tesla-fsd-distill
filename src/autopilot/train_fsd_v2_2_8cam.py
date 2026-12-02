"""Phase 4.2: Full 8-Camera 360° Unified Sim + Real Co-Training (Tesla FSD v2.2).

Key upgrades over 4-camera FSD v2.1:
  1. Full 8-Camera 360° Tesla HW4 Surround Ring:
       [front_wide, front_main, front_bumper, left_pillar, right_pillar,
        left_repeater, right_repeater, rear]
  2. ~4.5x Larger Real Multi-City Training Set (~3,200 train frames across Argoverse 2,
     Yaak L2D, OpenScene/nuPlan Mini & CARLA; original 200 held-out test frames strictly untouched!)
  3. Symmetric 8-Camera Left-Right Mirror Augmentation (p=0.50):
       H-flips all 8 views, swaps (left_pillar <-> right_pillar) & (left_repeater <-> right_repeater),
       negates steer/prev_steer/yaw_rate/nav_cmd/waypoints.x -> doubles turn data & balances hard_right!
  4. Inverse-Frequency Class-Balanced Real Sampling (`WeightedRandomSampler`) so all 5 steering
     buckets (hard_left .. hard_right) are trained equally (20% each) instead of straight-dominated!
  5. Auxiliary 5-Way Steering Cross-Entropy Head blended into `controls_aux[:, 0]` -> stops SmoothL1
     mean-collapse while keeping exact 5-output ONNX signature for our zero-copy Rust GDExtension!
  6. Dual-Domain Checkpoint Selection prioritizing real-world steering + sim closed-loop accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from autopilot.fsd_v2_model import (
    EGO_STATE_DIM,
    FSD_8_CAMERAS,
    FSD_IMG_H,
    FSD_IMG_W,
    GRU_HIDDEN_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TeslaFSDv2Model,
    count_parameters,
    encode_ego_state,
)
from autopilot.schema import STEERING_CLASSES, discretize_pedal, discretize_steering

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WAYPOINT_DISTS: list[float] = [2.5, 5.0, 8.0, 11.5, 15.5, 20.0, 25.0, 30.0]
WHEELBASE_M: float = 2.89
MAX_STEER_RAD: float = 0.48
STEER_CLS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(STEERING_CLASSES)}
MIRROR_CLS_IDX: list[int] = [4, 3, 2, 1, 0]  # hard_left <-> hard_right, slight_left <-> slight_right


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def bicycle_waypoints_from_steer(steer_norm: float) -> list[list[float]]:
    s = max(-0.85, min(0.85, float(steer_norm)))
    delta = s * MAX_STEER_RAD
    kappa = math.tan(delta) / WHEELBASE_M
    wps: list[list[float]] = []
    for d in WAYPOINT_DISTS:
        if abs(kappa) < 1e-4:
            wps.append([0.0, d])
        else:
            r = 1.0 / kappa
            theta = max(-1.15, min(1.15, d * kappa))
            lat_right = r * (1.0 - math.cos(theta))
            fwd_z = max(0.5, r * math.sin(theta))
            wps.append([lat_right, fwd_z])
    return wps


def crop_telephoto(img: Image.Image, frac: float = 0.65) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    x0 = (w - cw) // 2
    y0 = (h - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch))


def crop_low_bumper(img: Image.Image) -> Image.Image:
    """Lower-half road crop from front_center emulating Juniper's low wide front bumper camera."""
    w, h = img.size
    return img.crop((int(w * 0.08), int(h * 0.36), int(w * 0.92), h))


def mirror_8cam_list(imgs: list[Image.Image]) -> list[Image.Image]:
    """Geometrically exact horizontal mirror of all 8 Tesla HW4 exterior cameras!"""
    flipped = [ImageOps.mirror(im) for im in imgs]
    # Swap left_pillar (3) <-> right_pillar (4) and left_repeater (5) <-> right_repeater (6)
    flipped[3], flipped[4] = flipped[4], flipped[3]
    flipped[5], flipped[6] = flipped[6], flipped[5]
    return flipped


def make_visual_transform(domain_randomize: bool = False) -> transforms.Compose:
    steps: list[Any] = [transforms.Resize((FSD_IMG_H, FSD_IMG_W))]
    if domain_randomize:
        steps.extend(
            [
                transforms.ColorJitter(brightness=0.28, contrast=0.28, saturation=0.22, hue=0.04),
                transforms.RandomGrayscale(p=0.08),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.1))], p=0.18),
            ]
        )
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(steps)


def normalize_real_record_to_8cam(r: dict[str, Any], source_tag: str) -> dict[str, Any] | None:
    """Project Argoverse 2 (9-cam), Yaak (6-cam), OpenScene (8-cam), CARLA (4-cam) or unified_8cam onto 8 canonical keys."""
    cams = r.get("cameras", {})
    if not cams:
        return None

    def pick(*keys: str) -> str | None:
        for k in keys:
            p = cams.get(k)
            if p and (PROJECT_ROOT / p).exists():
                return p
        return None

    fc = pick("front_center", "ring_front_center", "front", "front_left", "CAM_F0")
    fl = pick("front_left", "ring_front_left", "left_forward", "CAM_L0", "front_center")
    fr = pick("front_right", "ring_front_right", "right_forward", "CAM_R0", "front_center")
    sl = pick("rear_left", "side_left", "ring_rear_left", "ring_side_left", "left_backward", "CAM_L2", "CAM_L1", "front_left")
    sr = pick("rear_right", "side_right", "ring_rear_right", "ring_side_right", "right_backward", "CAM_R2", "CAM_R1", "front_right")
    rc = pick("rear_center", "rear", "CAM_B0", "ring_rear_left", "front_center")
    if not all([fc, fl, fr, sl, sr, rc]):
        return None

    gt_steer = float(r.get("gt_steer", 0.0))
    gt_thr = float(r.get("gt_throttle", 0.0))
    gt_brk = float(r.get("gt_brake", 0.0))
    gt_s_cls = str(r.get("gt_steering", discretize_steering(gt_steer)))
    gt_p_cls = str(r.get("gt_pedal", discretize_pedal(gt_thr, gt_brk)))
    haz_prob = r.get("teacher_hazard_prob")
    if haz_prob is None:
        # Derive conservative soft hazard target from braking / nearby traffic when no VLM label exists
        haz_prob = 0.85 if gt_brk >= 0.30 else (0.55 if gt_brk >= 0.10 else 0.12)

    return {
        "id": str(r.get("id", "")),
        "dataset": str(r.get("dataset", source_tag)),
        "split": str(r.get("split", "train")),
        "speed_kmh": float(r.get("speed_kmh", 0.0)),
        "gt_steer": gt_steer,
        "gt_throttle": gt_thr,
        "gt_brake": gt_brk,
        "gt_steering": gt_s_cls,
        "gt_pedal": gt_p_cls,
        "teacher_hazard_prob": float(haz_prob),
        "has_vlm_hazard": r.get("teacher_hazard_prob") is not None,
        "cam_paths": {
            "front_center": fc,
            "front_left": fl,
            "front_right": fr,
            "rear_left": sl,
            "rear_right": sr,
            "rear_center": rc,
        },
    }


class Sim8CamSeqDataset(Dataset):
    """Contiguous T-frame 8-camera Godot Manhattan DAgger clips with symmetric left-right mirroring."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        seq_len: int = 6,
        stride: int = 2,
        augment: bool = False,
        mirror_prob: float = 0.5,
        speed_dropout: float = 0.30,
    ) -> None:
        self.records = records
        self.seq_len = seq_len
        self.mirror_prob = mirror_prob if augment else 0.0
        self.speed_dropout = speed_dropout if augment else 0.0
        self.transform = make_visual_transform(domain_randomize=augment)

        self.starts: list[int] = []
        for i in range(0, len(records) - seq_len + 1, stride):
            seq0 = records[i].get("seq_id", 0)
            f0 = int(records[i].get("frame", i))
            if all(
                records[i + k].get("seq_id", 0) == seq0
                and int(records[i + k].get("frame", i + k)) == f0 + k
                for k in range(seq_len)
            ):
                self.starts.append(i)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.starts[idx]
        do_mirror = self.mirror_prob > 0.0 and random.random() < self.mirror_prob
        drop_spd = self.speed_dropout > 0.0 and random.random() < self.speed_dropout

        seq_imgs, seq_ego, seq_wps, seq_spd, seq_haz, seq_ctrl, seq_scls = [], [], [], [], [], [], []
        for k in range(self.seq_len):
            r = self.records[s + k]
            raw_imgs: list[Image.Image] = []
            for cname in FSD_8_CAMERAS:
                with Image.open(PROJECT_ROOT / r["cameras"][cname]) as im:
                    raw_imgs.append(im.convert("RGB"))
            if do_mirror:
                raw_imgs = mirror_8cam_list(raw_imgs)
            seq_imgs.append(torch.stack([self.transform(im) for im in raw_imgs], dim=0))

            spd_in = 0.0 if drop_spd else float(r["speed_kmh"])
            nav_c = -int(r["nav_cmd"]) if do_mirror else int(r["nav_cmd"])
            prev_st = -float(r["prev_steer"]) if do_mirror else float(r["prev_steer"])
            yaw_r = -float(r["yaw_rate_dps"]) if do_mirror else float(r["yaw_rate_dps"])
            seq_ego.append(encode_ego_state(spd_in, nav_c, prev_st, yaw_r))

            wps = [[-wp[0], wp[1]] for wp in r["waypoints"]] if do_mirror else r["waypoints"]
            seq_wps.append(wps)
            seq_spd.append([float(r["target_speed_mps"])])
            seq_haz.append(1.0 if r["hazard"] else 0.0)

            cln_st = -float(r["clean_steer"]) if do_mirror else float(r["clean_steer"])
            seq_ctrl.append([cln_st, float(r["clean_throttle"]), float(r["clean_brake"])])
            seq_scls.append(STEER_CLS_TO_IDX[discretize_steering(cln_st)])

        return {
            "images": torch.stack(seq_imgs, dim=0),
            "ego_state": torch.tensor(seq_ego, dtype=torch.float32),
            "waypoints": torch.tensor(seq_wps, dtype=torch.float32),
            "target_speed": torch.tensor(seq_spd, dtype=torch.float32),
            "hazard": torch.tensor(seq_haz, dtype=torch.float32),
            "controls": torch.tensor(seq_ctrl, dtype=torch.float32),
            "steer_cls": torch.tensor(seq_scls, dtype=torch.long),
        }


class Real8CamDataset(Dataset):
    """Scaled real multi-city 8-camera surround dataset with symmetric mirroring & class balance."""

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
        cp = r["cam_paths"]
        with Image.open(PROJECT_ROOT / cp["front_center"]) as im_fc:
            fc = im_fc.convert("RGB")
            im_fw = fc
            im_fm = crop_telephoto(fc, frac=0.65)
            im_fb = crop_low_bumper(fc)
        with Image.open(PROJECT_ROOT / cp["front_left"]) as im:
            im_lp = im.convert("RGB")
        with Image.open(PROJECT_ROOT / cp["front_right"]) as im:
            im_rp = im.convert("RGB")
        with Image.open(PROJECT_ROOT / cp["rear_left"]) as im:
            im_lr = im.convert("RGB")
        with Image.open(PROJECT_ROOT / cp["rear_right"]) as im:
            im_rr = im.convert("RGB")
        with Image.open(PROJECT_ROOT / cp["rear_center"]) as im:
            im_rc = im.convert("RGB")

        raw_8 = [im_fw, im_fm, im_fb, im_lp, im_rp, im_lr, im_rr, im_rc]
        do_mirror = self.mirror_prob > 0.0 and random.random() < self.mirror_prob
        if do_mirror:
            raw_8 = mirror_8cam_list(raw_8)

        imgs = torch.stack([self.transform(im) for im in raw_8], dim=0)  # [8, 3, H, W]

        spd_kmh = float(r["speed_kmh"])
        spd_in = 0.0 if (self.speed_dropout > 0.0 and random.random() < self.speed_dropout) else spd_kmh
        ego = encode_ego_state(spd_in, nav_cmd=0, prev_steer=0.0, yaw_rate_dps=0.0)

        gt_steer = -float(r["gt_steer"]) if do_mirror else float(r["gt_steer"])
        gt_thr = float(r["gt_throttle"])
        gt_brk = float(r["gt_brake"])
        s_cls_idx = STEER_CLS_TO_IDX[r["gt_steering"]]
        if do_mirror:
            s_cls_idx = MIRROR_CLS_IDX[s_cls_idx]

        v_mps = max(0.0, spd_kmh / 3.6)
        if gt_brk >= 0.15:
            tgt_mps = max(0.0, v_mps * (1.0 - 0.85 * min(1.0, gt_brk)))
        elif gt_thr >= 0.20:
            tgt_mps = min(15.0, max(v_mps + 1.4, 7.5 * min(1.0, gt_thr)))
        else:
            tgt_mps = min(14.0, v_mps)

        wps = bicycle_waypoints_from_steer(gt_steer)
        haz_soft = float(r["teacher_hazard_prob"])

        return {
            "images": imgs,
            "ego_state": torch.tensor(ego, dtype=torch.float32),
            "waypoints": torch.tensor(wps, dtype=torch.float32),
            "target_speed": torch.tensor([tgt_mps], dtype=torch.float32),
            "hazard": torch.tensor(haz_soft, dtype=torch.float32),
            "controls": torch.tensor([gt_steer, gt_thr, gt_brk], dtype=torch.float32),
            "steer_cls": torch.tensor(s_cls_idx, dtype=torch.long),
            "dataset": r["dataset"],
            "gt_steering": STEERING_CLASSES[s_cls_idx],
            "gt_pedal": r["gt_pedal"],
        }


def sim_sequence_loss(
    model: TeslaFSDv2Model,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    imgs = batch["images"].to(device)
    ego = batch["ego_state"].to(device)
    gt_wps = batch["waypoints"].to(device)
    gt_spd = batch["target_speed"].to(device)
    gt_haz = batch["hazard"].to(device)
    gt_ctrl = batch["controls"].to(device)
    gt_scls = batch["steer_cls"].to(device)

    b, t_steps = imgs.shape[:2]
    h = torch.zeros(b, GRU_HIDDEN_DIM, dtype=torch.float32, device=device)
    wp_weights = torch.tensor(
        [1.4, 1.6, 1.5, 1.3, 1.1, 0.9, 0.7, 0.6], dtype=torch.float32, device=device
    ).view(1, 8, 1)

    total_loss = torch.tensor(0.0, device=device)
    wp_lat_mae, spd_mae, steer_mae = 0.0, 0.0, 0.0
    haz_ok, haz_n = 0, 0

    for t in range(t_steps):
        pred_wps, pred_spd, pred_haz_l, pred_ctrl, h, steer_logits = model.encode_step_with_aux(
            imgs[:, t].contiguous(), ego[:, t].contiguous(), h
        )
        diff_wps = F.smooth_l1_loss(pred_wps, gt_wps[:, t].contiguous(), reduction="none")
        l_wp = 2.5 * (diff_wps[:, :, 0:1] * wp_weights).mean() + 0.6 * (diff_wps[:, :, 1:2] * wp_weights).mean()
        l_spd = F.smooth_l1_loss(pred_spd, gt_spd[:, t].contiguous())
        l_haz = F.binary_cross_entropy_with_logits(pred_haz_l.squeeze(-1), gt_haz[:, t].contiguous())
        l_ctrl = (
            2.2 * F.smooth_l1_loss(pred_ctrl[:, 0].contiguous(), gt_ctrl[:, t, 0].contiguous())
            + F.smooth_l1_loss(pred_ctrl[:, 1:].contiguous(), gt_ctrl[:, t, 1:].contiguous())
        )
        l_scls = (
            0.45 * F.cross_entropy(steer_logits, gt_scls[:, t].contiguous(), label_smoothing=0.05)
            if steer_logits is not None
            else 0.0
        )
        total_loss = total_loss + (l_wp + 0.5 * l_spd + 0.6 * l_haz + 1.5 * l_ctrl + l_scls)

        with torch.no_grad():
            wp_lat_mae += float((pred_wps[:, :, 0] - gt_wps[:, t, :, 0]).abs().mean().item())
            spd_mae += float((pred_spd - gt_spd[:, t]).abs().mean().item())
            steer_mae += float((pred_ctrl[:, 0] - gt_ctrl[:, t, 0]).abs().mean().item())
            pred_h_bin = (torch.sigmoid(pred_haz_l.squeeze(-1)) >= 0.5).float()
            haz_ok += int((pred_h_bin == gt_haz[:, t]).sum().item())
            haz_n += b

    total_loss = total_loss / float(t_steps)
    return total_loss, {
        "loss": float(total_loss.item()),
        "wp_lat_mae_m": wp_lat_mae / t_steps,
        "spd_mae_mps": spd_mae / t_steps,
        "steer_mae": steer_mae / t_steps,
        "haz_acc": haz_ok / max(1, haz_n),
    }


def real_batch_loss(
    model: TeslaFSDv2Model,
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    imgs = batch["images"].to(device)
    ego = batch["ego_state"].to(device)
    gt_wps = batch["waypoints"].to(device)
    gt_spd = batch["target_speed"].to(device)
    gt_haz = batch["hazard"].to(device)
    gt_ctrl = batch["controls"].to(device)
    gt_scls = batch["steer_cls"].to(device)

    b = imgs.shape[0]
    h = torch.zeros(b, GRU_HIDDEN_DIM, dtype=torch.float32, device=device)
    pred_wps, pred_spd, pred_haz_l, pred_ctrl, _, steer_logits = model.encode_step_with_aux(imgs, ego, h)

    wp_weights = torch.tensor(
        [1.4, 1.6, 1.5, 1.3, 1.1, 0.9, 0.7, 0.6], dtype=torch.float32, device=device
    ).view(1, 8, 1)
    diff_wps = F.smooth_l1_loss(pred_wps, gt_wps, reduction="none")
    l_wp = 1.4 * (diff_wps[:, :, 0:1] * wp_weights).mean() + 0.25 * (diff_wps[:, :, 1:2] * wp_weights).mean()
    l_spd = F.smooth_l1_loss(pred_spd, gt_spd)
    l_haz = F.binary_cross_entropy_with_logits(pred_haz_l.squeeze(-1), gt_haz)
    l_ctrl = (
        3.5 * F.smooth_l1_loss(pred_ctrl[:, 0].contiguous(), gt_ctrl[:, 0].contiguous())
        + 2.0 * F.smooth_l1_loss(pred_ctrl[:, 1:].contiguous(), gt_ctrl[:, 1:].contiguous())
    )
    # Strong 5-way Cross-Entropy loss eliminates SmoothL1 shrinkage on sharp left/right turns!
    l_scls = (
        1.15 * F.cross_entropy(steer_logits, gt_scls, label_smoothing=0.04)
        if steer_logits is not None
        else 0.0
    )
    loss = l_wp + 0.30 * l_spd + 0.95 * l_haz + 1.8 * l_ctrl + l_scls

    with torch.no_grad():
        steer_mae = float((pred_ctrl[:, 0] - gt_ctrl[:, 0]).abs().mean().item())
        haz_agree = float(((torch.sigmoid(pred_haz_l.squeeze(-1)) >= 0.5) == (gt_haz >= 0.5)).float().mean().item())
    return loss, {"loss": float(loss.item()), "steer_mae": steer_mae, "haz_agree": haz_agree}


@torch.no_grad()
def eval_sim(model: TeslaFSDv2Model, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    agg = {"loss": 0.0, "wp_lat_mae_m": 0.0, "spd_mae_mps": 0.0, "steer_mae": 0.0, "haz_acc": 0.0}
    n = 0
    for batch in loader:
        _, m = sim_sequence_loss(model, batch, device)
        for k in agg:
            agg[k] += m[k]
        n += 1
    return {k: round(v / max(1, n), 4) for k, v in agg.items()}


@torch.no_grad()
def eval_real(model: TeslaFSDv2Model, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    loss_sum, n_b = 0.0, 0
    steer_errs: list[float] = []
    steer_ok, within1_ok, pedal_ok, haz_ok, total = 0, 0, 0, 0, 0
    per_domain: dict[str, dict[str, Any]] = {}

    for batch in loader:
        loss, _ = real_batch_loss(model, batch, device)
        loss_sum += float(loss.item())
        n_b += 1

        imgs = batch["images"].to(device)
        ego = batch["ego_state"].to(device)
        b = imgs.shape[0]
        h = torch.zeros(b, GRU_HIDDEN_DIM, dtype=torch.float32, device=device)
        _, _, pred_haz_l, pred_ctrl, _, _ = model.encode_step_with_aux(imgs, ego, h)

        p_ctrl = pred_ctrl.cpu().numpy()
        p_haz = torch.sigmoid(pred_haz_l.squeeze(-1)).cpu().numpy()
        g_ctrl = batch["controls"].numpy()
        g_haz = batch["hazard"].numpy()

        for i in range(b):
            dom = batch["dataset"][i]
            d = per_domain.setdefault(
                dom, {"n": 0, "steer_ok": 0, "within1_ok": 0, "pedal_ok": 0, "haz_ok": 0, "steer_abs_err": 0.0}
            )
            ps, pt, pb = float(p_ctrl[i, 0]), float(p_ctrl[i, 1]), float(p_ctrl[i, 2])
            gs = float(g_ctrl[i, 0])
            s_err = abs(ps - gs)
            steer_errs.append(s_err)

            p_s_cls = discretize_steering(ps)
            p_p_cls = discretize_pedal(pt, pb)
            g_s_cls = batch["gt_steering"][i]
            g_p_cls = batch["gt_pedal"][i]

            s_match = int(p_s_cls == g_s_cls)
            w1_match = int(abs(STEER_CLS_TO_IDX[p_s_cls] - STEER_CLS_TO_IDX[g_s_cls]) <= 1)
            p_match = int(p_p_cls == g_p_cls)
            h_match = int((p_haz[i] >= 0.5) == (g_haz[i] >= 0.5))

            steer_ok += s_match
            within1_ok += w1_match
            pedal_ok += p_match
            haz_ok += h_match
            total += 1

            d["n"] += 1
            d["steer_ok"] += s_match
            d["within1_ok"] += w1_match
            d["pedal_ok"] += p_match
            d["haz_ok"] += h_match
            d["steer_abs_err"] += s_err

    dom_summary = {}
    for dom, d in sorted(per_domain.items()):
        cnt = max(1, d["n"])
        dom_summary[dom] = {
            "n": d["n"],
            "steer_5way_acc": round(d["steer_ok"] / cnt, 4),
            "steer_within1_acc": round(d["within1_ok"] / cnt, 4),
            "pedal_3way_acc": round(d["pedal_ok"] / cnt, 4),
            "teacher_hazard_agree": round(d["haz_ok"] / cnt, 4),
            "steer_mae": round(d["steer_abs_err"] / cnt, 4),
        }

    return {
        "loss": round(loss_sum / max(1, n_b), 4),
        "n": total,
        "steer_mae": round(sum(steer_errs) / max(1, total), 4),
        "steer_5way_acc": round(steer_ok / max(1, total), 4),
        "steer_within1_acc": round(within1_ok / max(1, total), 4),
        "pedal_3way_acc": round(pedal_ok / max(1, total), 4),
        "teacher_hazard_agree": round(haz_ok / max(1, total), 4),
        "per_domain": dom_summary,
    }


def export_8cam_onnx(model: TeslaFSDv2Model, out_dir: Path, prefix: str) -> dict[str, Any]:
    model.eval().to("cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / f"{prefix}_fp32.onnx"
    fp16_path = out_dir / f"{prefix}_fp16.onnx"

    dummy_imgs = torch.randn(1, len(FSD_8_CAMERAS), 3, FSD_IMG_H, FSD_IMG_W)
    dummy_ego = torch.zeros(1, EGO_STATE_DIM)
    dummy_h = torch.zeros(1, GRU_HIDDEN_DIM)

    torch.onnx.export(
        model,
        (dummy_imgs, dummy_ego, dummy_h),
        str(fp32_path),
        input_names=["images", "ego_state", "hidden_in"],
        output_names=["waypoints", "target_speed_mps", "hazard_logit", "controls_aux", "hidden_out"],
        dynamic_axes={
            "images": {0: "batch"},
            "ego_state": {0: "batch"},
            "hidden_in": {0: "batch"},
            "waypoints": {0: "batch"},
            "target_speed_mps": {0: "batch"},
            "hazard_logit": {0: "batch"},
            "controls_aux": {0: "batch"},
            "hidden_out": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    with torch.no_grad():
        pt_outs = [t.numpy() for t in model(dummy_imgs, dummy_ego, dummy_h)]
    sess32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_outs = sess32.run(
        None,
        {"images": dummy_imgs.numpy(), "ego_state": dummy_ego.numpy(), "hidden_in": dummy_h.numpy()},
    )
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))

    om = onnx.load(str(fp32_path))
    new_inits, cast_nodes = [], []
    for init in om.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size > 128:
            fp16_name = f"{init.name}_fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            cast_nodes.append(helper.make_node("Cast", [fp16_name], [init.name], to=TensorProto.FLOAT))
        else:
            new_inits.append(init)
    del om.graph.initializer[:]
    om.graph.initializer.extend(new_inits)
    for idx, node in enumerate(cast_nodes):
        om.graph.node.insert(idx, node)

    om.producer_name = "Pritesh Bhavsar (pri-te-sh)"
    om.domain = "github.com/pri-te-sh/tesla-fsd-distill"
    om.doc_string = (
        f"{prefix}_fp16 — Full 8-Camera 360° Unified Sim+Real Co-Trained Temporal GRU + 8-Waypoint FSD v2.2 "
        "by Pritesh Bhavsar (https://github.com/pri-te-sh/tesla-fsd-distill). "
        "Trained for non-commercial research (weights: CC-BY-NC-SA-4.0; code: MIT)."
    )
    meta = {
        "model_name": f"{prefix}_fp16",
        "author": "Pritesh Bhavsar",
        "github_handle": "pri-te-sh",
        "repository": "https://github.com/pri-te-sh/tesla-fsd-distill",
        "license": "CC-BY-NC-SA-4.0 (weights); MIT (code)",
        "architecture": f"TeslaFSDv2Model-8Cam (MobileNetV3-Small 8-cam 360° + 6-d ego MLP + 256-d GRUCell + 5-way aux steer -> 8 waypoints, {count_parameters(model):,} params)",
        "cameras": ",".join(FSD_8_CAMERAS),
        "datasets": "Scaled Argoverse 2, Yaak L2D, OpenScene/nuPlan Mini, CARLA Autopilot + Godot 4.7 8-Cam NYC Manhattan DAgger",
    }
    for k, v in meta.items():
        p = om.metadata_props.add()
        p.key = k
        p.value = v
    onnx.checker.check_model(om)
    onnx.save(om, str(fp16_path))

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess16 = ort.InferenceSession(str(fp16_path), sess_options=opts, providers=["CPUExecutionProvider"])
    feed = {"images": dummy_imgs.numpy(), "ego_state": dummy_ego.numpy(), "hidden_in": dummy_h.numpy()}
    for _ in range(15):
        sess16.run(None, feed)
    times = []
    for _ in range(80):
        t0 = time.perf_counter()
        sess16.run(None, feed)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()

    return {
        "fp32_file": str(fp32_path),
        "fp16_file": str(fp16_path),
        "fp16_size_mb": round(fp16_path.stat().st_size / 1e6, 2),
        "pytorch_onnx_max_diff": float(f"{max_diff:.3e}"),
        "cpu_median_ms": round(statistics.median(times), 2),
        "cpu_p95_ms": round(times[int(len(times) * 0.95)], 2),
        "cpu_fps": round(1000.0 / statistics.median(times), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4.2: Full 8-Camera 360° Unified Sim+Real Co-Training (FSD v2.2)")
    parser.add_argument("--sim-manifest", type=Path, default=Path("data/godot_fsd_8cam/manifest.jsonl"))
    parser.add_argument("--real-base", type=Path, default=Path("data/unified_8cam/teacher_labels.jsonl"))
    parser.add_argument("--real-scaled-dir", type=Path, default=Path("data/real_scaled"))
    parser.add_argument("--warm-start", type=Path, default=Path("artifacts/tesla8/tesla8_hybrid.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/fsd_v2"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--sim-batch-size", type=int, default=8)
    parser.add_argument("--real-batch-size", type=int, default=16)
    parser.add_argument("--real-weight", type=float, default=1.40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()

    # 1. Load 8-Camera Godot DAgger dataset (stratified contiguous-chunk split across all 3 lighting presets)
    sim_rows = [
        json.loads(line)
        for line in args.sim_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sim_train, sim_val = [], []
    for idx, r in enumerate(sim_rows):
        if (idx // 60) % 6 == 5:
            sim_val.append(r)
        else:
            sim_train.append(r)

    # 2. Load original 800 real train + 200 strictly held-out test frames from unified_8cam/teacher_labels.jsonl
    base_real_raw = [
        json.loads(line)
        for line in args.real_base.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    real_test_rows: list[dict[str, Any]] = []
    real_train_pool: list[dict[str, Any]] = []
    seen_test_ids: set[str] = set()
    for r in base_real_raw:
        norm = normalize_real_record_to_8cam(r, str(r.get("dataset", "unified")))
        if norm is None:
            continue
        if norm["split"] == "test":
            real_test_rows.append(norm)
            seen_test_ids.add(norm["id"])
        else:
            real_train_pool.append(norm)

    # 3. Merge scaled real multi-city train manifests (Argoverse 2, Yaak L2D, CARLA), strictly excluding test!
    for sub_name in ("av2", "yaak", "carla", "openscene"):
        mp = args.real_scaled_dir / sub_name / "manifest.jsonl"
        if not mp.exists():
            continue
        tag = {"av2": "argoverse2", "yaak": "yaak_l2d", "carla": "carla", "openscene": "openscene_nuplan"}[sub_name]
        added = 0
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") != "train":
                continue
            norm = normalize_real_record_to_8cam(r, tag)
            if norm is None or norm["id"] in seen_test_ids:
                continue
            real_train_pool.append(norm)
            added += 1
        print(f"Merged +{added} scaled {tag} train frames from {mp}")

    rng = random.Random(args.seed)
    rng.shuffle(real_train_pool)
    n_rval = min(180, int(len(real_train_pool) * 0.10))
    real_val_rows = real_train_pool[:n_rval]
    real_train_rows = real_train_pool[n_rval:]

    # Inverse-frequency class-balanced weights on real_train_rows (balances all 5 steering classes!)
    cls_counts = Counter(r["gt_steering"] for r in real_train_rows)
    sample_weights = [1.0 / max(1, cls_counts[r["gt_steering"]]) for r in real_train_rows]
    real_sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(real_train_rows),
        replacement=True,
    )

    sim_train_ds = Sim8CamSeqDataset(
        sim_train, seq_len=args.seq_len, stride=2, augment=True, mirror_prob=0.5, speed_dropout=0.30
    )
    sim_val_ds = Sim8CamSeqDataset(
        sim_val, seq_len=args.seq_len, stride=3, augment=False, mirror_prob=0.0, speed_dropout=0.0
    )
    real_train_ds = Real8CamDataset(real_train_rows, augment=True, mirror_prob=0.5, speed_dropout=0.25)
    real_val_ds = Real8CamDataset(real_val_rows, augment=False, mirror_prob=0.0, speed_dropout=0.0)
    real_test_ds = Real8CamDataset(real_test_rows, augment=False, mirror_prob=0.0, speed_dropout=0.0)

    print(
        f"Device={device} | 8-Cam Sim: {len(sim_rows)} frames ({len(sim_train_ds)} tr clips, {len(sim_val_ds)} val clips) | "
        f"Real: {len(real_train_rows)} tr / {len(real_val_rows)} val / {len(real_test_rows)} held-out test"
    )
    print(f"Real train steering counts (pre-balance): {dict(cls_counts)}")

    sim_tr_loader = DataLoader(
        sim_train_ds,
        batch_size=args.sim_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        persistent_workers=True,
    )
    sim_val_loader = DataLoader(sim_val_ds, batch_size=args.sim_batch_size, shuffle=False, num_workers=2)
    real_tr_loader = DataLoader(
        real_train_ds,
        batch_size=args.real_batch_size,
        sampler=real_sampler,
        drop_last=True,
        num_workers=4,
        persistent_workers=True,
    )
    real_val_loader = DataLoader(real_val_ds, batch_size=args.real_batch_size, shuffle=False, num_workers=2)
    real_test_loader = DataLoader(real_test_ds, batch_size=args.real_batch_size, shuffle=False, num_workers=2)

    # 4. Initialize 8-Camera TeslaFSDv2Model & warm-start MobileNetV3-Small from tesla8_hybrid.pt!
    model = TeslaFSDv2Model(
        pretrained=True,
        dropout=0.18,
        num_cameras=len(FSD_8_CAMERAS),
        with_aux_steer_cls=True,
    ).to(device)
    loaded_feat = 0
    if args.warm_start.exists():
        w_ckpt = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        w_sd = w_ckpt.get("model_state_dict", w_ckpt)
        feat_sd = {k[len("features."):]: v for k, v in w_sd.items() if k.startswith("features.")}
        missing, _ = model.features.load_state_dict(feat_sd, strict=False)
        loaded_feat = len(feat_sd) - len(missing)
        print(f"Warm-started {loaded_feat} MobileNetV3-Small backbone tensors from {args.warm_start.name}")

    n_params = count_parameters(model)
    print(f"TeslaFSDv2Model 8-Cam 360° v2.2 ({n_params:,} params)")

    backbone_params = list(model.features.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 4.0e-4, "weight_decay": 1e-2},
            {"params": head_params, "lr": 1.0e-3, "weight_decay": 1e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=4e-5)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "tesla_fsd_v2_2_8cam_best.pt"
    best_score = -1e9
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        real_iter = iter(real_tr_loader)
        for sim_batch in sim_tr_loader:
            try:
                r_batch = next(real_iter)
            except StopIteration:
                real_iter = iter(real_tr_loader)
                r_batch = next(real_iter)

            optimizer.zero_grad(set_to_none=True)
            l_sim, _ = sim_sequence_loss(model, sim_batch, device)
            l_real, _ = real_batch_loss(model, r_batch, device)
            loss = l_sim + args.real_weight * l_real
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        scheduler.step()

        vs = eval_sim(model, sim_val_loader, device)
        vr = eval_real(model, real_val_loader, device)
        # Balanced dual-domain quality score (rewards high real 5-way steer + pedal + low sim waypoint error!)
        score = (
            2.2 * vr["steer_5way_acc"]
            + 0.8 * vr["pedal_3way_acc"]
            + 0.5 * vr["teacher_hazard_agree"]
            - 0.35 * vs["wp_lat_mae_m"]
            - 0.12 * vs["loss"]
        )
        mark = ""
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_sim": vs,
                    "val_real": vr,
                    "dual_score": round(score, 4),
                },
                ckpt_path,
            )
            mark = " *"

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"sim_val={vs['loss']:.3f} (wp={vs['wp_lat_mae_m']:.2f}m, st={vs['steer_mae']:.3f}, haz={vs['haz_acc']*100:.1f}%) | "
            f"real_val: st5={vr['steer_5way_acc']*100:.1f}% (w1={vr['steer_within1_acc']*100:.1f}%), "
            f"ped={vr['pedal_3way_acc']*100:.1f}%, haz={vr['teacher_hazard_agree']*100:.1f}%, mae={vr['steer_mae']:.3f}{mark}"
        )

    elapsed = time.perf_counter() - t0
    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device)

    v2_2_real_test = eval_real(model, real_test_loader, device)
    print(
        f"\n[FSD v2.2 8-Cam 360° on 200 Strictly Held-Out Real Test] "
        f"steer_5way={v2_2_real_test['steer_5way_acc']*100:.1f}% | "
        f"within1={v2_2_real_test['steer_within1_acc']*100:.1f}% | "
        f"pedal_3way={v2_2_real_test['pedal_3way_acc']*100:.1f}% | "
        f"haz_agree={v2_2_real_test['teacher_hazard_agree']*100:.1f}% | "
        f"steer_mae={v2_2_real_test['steer_mae']:.4f}"
    )

    onnx_info = export_8cam_onnx(model, args.out_dir, prefix="tesla_fsd_v2_2_8cam")

    summary = {
        "version": "FSD v2.2 (8-Camera 360° Unified Sim + Real Co-Trained)",
        "num_cameras": len(FSD_8_CAMERAS),
        "cameras": FSD_8_CAMERAS,
        "params": n_params,
        "warm_start_backbone_tensors": loaded_feat,
        "sim_frames_total": len(sim_rows),
        "real_train_frames": len(real_train_rows),
        "real_val_frames": len(real_val_rows),
        "real_test_frames": len(real_test_rows),
        "train_seconds": round(elapsed, 1),
        "best_epoch": best_ckpt["epoch"],
        "val_sim": best_ckpt["val_sim"],
        "val_real": best_ckpt["val_real"],
        "held_out_real_200": v2_2_real_test,
        "onnx": onnx_info,
    }
    report_path = args.out_dir / "fsd_v2_2_8cam_report.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {elapsed:.1f}s! Wrote {report_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
