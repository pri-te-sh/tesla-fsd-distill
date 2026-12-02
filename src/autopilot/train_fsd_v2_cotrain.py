"""Phase 4: Unified Sim + Real Co-Training for Tesla FSD v2.1 (Drop-In ONNX for Rust GDExtension).

Combines:
  1. Visual backbone warm-start from `artifacts/tesla8/tesla8_hybrid.pt` (240 MobileNetV3-Small tensors
     pre-trained on real-world Argoverse 2, Yaak L2D, OpenScene/nuPlan Mini & CARLA + VLM distillation).
  2. Real-world multi-city training split (`data/unified_8cam/teacher_labels.jsonl`, 800 train frames;
     200 held-out test frames strictly untouched for zero-leakage dual-domain evaluation):
       - Maps 4 forward/pillar views (`front_center` wide, center-crop `front_main`, `front_left`, `front_right`)
       - Synthesizes kinematically consistent 8 ego-frame waypoints via bicycle model (L=2.89m)
       - Distills OpenRouter VLM `teacher_hazard_prob` via soft BCE + real CAN/ego steer & pedals
       - Zero prev_steer/nav leakage (prev_steer=0, nav_cmd=0) so real-world control is 100% vision-driven!
  3. Godot 4.7 NYC Manhattan DAgger Rounds 1 + 2 (`data/godot_fsd_v2/` + `data/godot_fsd_v2_r2/`):
       - Unrolled 6-step temporal GRU BPTT with 8-waypoint recovery trajectories, 90° turns & red-light stops
       - Strong visual domain randomization (ColorJitter, RandomGrayscale, GaussianBlur) + 35% speed dropout
  4. Exports drop-in FP16-weight ONNX (`tesla_fsd_v2_1_cotrain_fp16.onnx`) with identical I/O signature
     for our zero-copy native Rust GDExtension (`libfsd_runtime.dylib`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from autopilot.fsd_v2_model import (
    EGO_STATE_DIM,
    FSD_IMG_H,
    FSD_IMG_W,
    FSD_V2_CAMERAS,
    GRU_HIDDEN_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TeslaFSDv2Model,
    count_parameters,
    encode_ego_state,
)
from autopilot.schema import discretize_pedal, discretize_steering

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WAYPOINT_DISTS: list[float] = [2.5, 5.0, 8.0, 11.5, 15.5, 20.0, 25.0, 30.0]
WHEELBASE_M: float = 2.89
MAX_STEER_RAD: float = 0.48


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def bicycle_waypoints_from_steer(steer_norm: float) -> list[list[float]]:
    """Synthesize 8 ego-frame waypoints [(lat_right, fwd_z)] using Model Y bicycle kinematics."""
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


def center_crop_telephoto(img: Image.Image, frac: float = 0.68) -> Image.Image:
    """Crop central region of front_center to emulate Model Y's narrow-FOV front_main camera."""
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    x0 = (w - cw) // 2
    y0 = (h - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch))


def make_visual_transform(domain_randomize: bool = False) -> transforms.Compose:
    steps: list[Any] = [transforms.Resize((FSD_IMG_H, FSD_IMG_W))]
    if domain_randomize:
        steps.extend(
            [
                transforms.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.25, hue=0.05),
                transforms.RandomGrayscale(p=0.10),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.20),
            ]
        )
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(steps)


class SimTemporalSeqDataset(Dataset):
    """Contiguous T-frame Godot Manhattan DAgger clips (Rounds 1 + 2) for unrolled GRU BPTT."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        seq_len: int = 6,
        stride: int = 2,
        augment: bool = False,
        speed_dropout: float = 0.0,
    ) -> None:
        self.records = records
        self.seq_len = seq_len
        self.speed_dropout = speed_dropout
        self.transform = make_visual_transform(domain_randomize=augment)

        self.starts: list[int] = []
        for i in range(0, len(records) - seq_len + 1, stride):
            src0 = records[i].get("_src", "r1")
            seq0 = records[i].get("seq_id", 0)
            f0 = int(records[i].get("frame", i))
            if all(
                records[i + k].get("_src", "r1") == src0
                and records[i + k].get("seq_id", 0) == seq0
                and int(records[i + k].get("frame", i + k)) == f0 + k
                for k in range(seq_len)
            ):
                self.starts.append(i)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.starts[idx]
        seq_imgs, seq_ego, seq_wps, seq_spd, seq_haz, seq_ctrl = [], [], [], [], [], []
        drop_spd = self.speed_dropout > 0.0 and random.random() < self.speed_dropout
        for k in range(self.seq_len):
            r = self.records[s + k]
            cams = []
            for cname in FSD_V2_CAMERAS:
                with Image.open(PROJECT_ROOT / r["cameras"][cname]) as img:
                    cams.append(self.transform(img.convert("RGB")))
            seq_imgs.append(torch.stack(cams, dim=0))
            spd_in = 0.0 if drop_spd else float(r["speed_kmh"])
            seq_ego.append(
                encode_ego_state(spd_in, r["nav_cmd"], r["prev_steer"], r["yaw_rate_dps"])
            )
            seq_wps.append(r["waypoints"])
            seq_spd.append([float(r["target_speed_mps"])])
            seq_haz.append(1.0 if r["hazard"] else 0.0)
            seq_ctrl.append(
                [float(r["clean_steer"]), float(r["clean_throttle"]), float(r["clean_brake"])]
            )

        return {
            "images": torch.stack(seq_imgs, dim=0),
            "ego_state": torch.tensor(seq_ego, dtype=torch.float32),
            "waypoints": torch.tensor(seq_wps, dtype=torch.float32),
            "target_speed": torch.tensor(seq_spd, dtype=torch.float32),
            "hazard": torch.tensor(seq_haz, dtype=torch.float32),
            "controls": torch.tensor(seq_ctrl, dtype=torch.float32),
        }


class RealMultiCityDataset(Dataset):
    """Real-world + CARLA 4-domain dataset (Argoverse 2, Yaak L2D, OpenScene/nuPlan, CARLA)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        augment: bool = False,
        speed_dropout: float = 0.0,
    ) -> None:
        self.records = records
        self.speed_dropout = speed_dropout
        self.transform = make_visual_transform(domain_randomize=augment)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        cams_dict = r["cameras"]
        with Image.open(PROJECT_ROOT / cams_dict["front_center"]) as fc_raw:
            fc = fc_raw.convert("RGB")
            t_fw = self.transform(fc)
            t_fm = self.transform(center_crop_telephoto(fc, frac=0.68))
        with Image.open(PROJECT_ROOT / cams_dict["front_left"]) as fl_raw:
            t_lp = self.transform(fl_raw.convert("RGB"))
        with Image.open(PROJECT_ROOT / cams_dict["front_right"]) as fr_raw:
            t_rp = self.transform(fr_raw.convert("RGB"))

        imgs = torch.stack([t_fw, t_fm, t_lp, t_rp], dim=0)  # [4, 3, H, W]

        spd_kmh = float(r.get("speed_kmh", 0.0))
        spd_in = 0.0 if (self.speed_dropout > 0.0 and random.random() < self.speed_dropout) else spd_kmh
        # Zero prev_steer & nav_cmd=0 -> 100% vision-driven real-world inference with zero target leakage!
        ego = encode_ego_state(spd_in, nav_cmd=0, prev_steer=0.0, yaw_rate_dps=0.0)

        gt_steer = float(r.get("gt_steer", 0.0))
        gt_thr = float(r.get("gt_throttle", 0.0))
        gt_brk = float(r.get("gt_brake", 0.0))

        v_mps = max(0.0, spd_kmh / 3.6)
        if gt_brk >= 0.15:
            tgt_mps = max(0.0, v_mps * (1.0 - 0.85 * min(1.0, gt_brk)))
        elif gt_thr >= 0.20:
            tgt_mps = min(15.0, max(v_mps + 1.4, 7.5 * min(1.0, gt_thr)))
        else:
            tgt_mps = min(14.0, v_mps)

        wps = bicycle_waypoints_from_steer(gt_steer)
        haz_soft = float(r.get("teacher_hazard_prob", 1.0 if gt_brk >= 0.35 else 0.1))

        return {
            "images": imgs,
            "ego_state": torch.tensor(ego, dtype=torch.float32),
            "waypoints": torch.tensor(wps, dtype=torch.float32),
            "target_speed": torch.tensor([tgt_mps], dtype=torch.float32),
            "hazard": torch.tensor(haz_soft, dtype=torch.float32),
            "controls": torch.tensor([gt_steer, gt_thr, gt_brk], dtype=torch.float32),
            "dataset": str(r.get("dataset", "unknown")),
            "gt_steering": str(r.get("gt_steering", discretize_steering(gt_steer))),
            "gt_pedal": str(r.get("gt_pedal", discretize_pedal(gt_thr, gt_brk))),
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

    b, t_steps = imgs.shape[:2]
    h = torch.zeros(b, GRU_HIDDEN_DIM, dtype=torch.float32, device=device)
    wp_weights = torch.tensor(
        [1.4, 1.6, 1.5, 1.3, 1.1, 0.9, 0.7, 0.6], dtype=torch.float32, device=device
    ).view(1, 8, 1)

    total_loss = torch.tensor(0.0, device=device)
    wp_lat_mae = 0.0
    spd_mae = 0.0
    steer_mae = 0.0
    haz_ok = 0
    haz_n = 0

    for t in range(t_steps):
        pred_wps, pred_spd, pred_haz_l, pred_ctrl, h = model(
            imgs[:, t].contiguous(), ego[:, t].contiguous(), h
        )
        diff_wps = F.smooth_l1_loss(pred_wps, gt_wps[:, t].contiguous(), reduction="none")
        lat_loss = (diff_wps[:, :, 0:1] * wp_weights).mean()
        lon_loss = (diff_wps[:, :, 1:2] * wp_weights).mean()
        l_wp = 2.5 * lat_loss + 0.6 * lon_loss
        l_spd = F.smooth_l1_loss(pred_spd, gt_spd[:, t].contiguous())
        l_haz = F.binary_cross_entropy_with_logits(pred_haz_l.squeeze(-1), gt_haz[:, t].contiguous())
        l_ctrl = (
            2.0 * F.smooth_l1_loss(pred_ctrl[:, 0].contiguous(), gt_ctrl[:, t, 0].contiguous())
            + F.smooth_l1_loss(pred_ctrl[:, 1:].contiguous(), gt_ctrl[:, t, 1:].contiguous())
        )
        total_loss = total_loss + (l_wp + 0.5 * l_spd + 0.6 * l_haz + 1.5 * l_ctrl)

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

    b = imgs.shape[0]
    h = torch.zeros(b, GRU_HIDDEN_DIM, dtype=torch.float32, device=device)
    pred_wps, pred_spd, pred_haz_l, pred_ctrl, _ = model(imgs, ego, h)

    wp_weights = torch.tensor(
        [1.4, 1.6, 1.5, 1.3, 1.1, 0.9, 0.7, 0.6], dtype=torch.float32, device=device
    ).view(1, 8, 1)
    diff_wps = F.smooth_l1_loss(pred_wps, gt_wps, reduction="none")
    l_wp = 1.6 * (diff_wps[:, :, 0:1] * wp_weights).mean() + 0.3 * (diff_wps[:, :, 1:2] * wp_weights).mean()
    l_spd = F.smooth_l1_loss(pred_spd, gt_spd)
    # Soft BCE knowledge distillation directly from OpenRouter VLM `teacher_hazard_prob`!
    l_haz = F.binary_cross_entropy_with_logits(pred_haz_l.squeeze(-1), gt_haz)
    l_ctrl = (
        3.0 * F.smooth_l1_loss(pred_ctrl[:, 0].contiguous(), gt_ctrl[:, 0].contiguous())
        + 1.8 * F.smooth_l1_loss(pred_ctrl[:, 1:].contiguous(), gt_ctrl[:, 1:].contiguous())
    )
    loss = l_wp + 0.35 * l_spd + 1.0 * l_haz + 1.8 * l_ctrl

    with torch.no_grad():
        steer_mae = float((pred_ctrl[:, 0] - gt_ctrl[:, 0]).abs().mean().item())
        pred_h_bin = (torch.sigmoid(pred_haz_l.squeeze(-1)) >= 0.5).float()
        gt_h_bin = (gt_haz >= 0.5).float()
        haz_agree = float((pred_h_bin == gt_h_bin).float().mean().item())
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
    loss_sum = 0.0
    n_b = 0
    steer_errs: list[float] = []
    steer_ok = 0
    pedal_ok = 0
    haz_ok = 0
    total = 0
    per_domain: dict[str, dict[str, Any]] = {}

    for batch in loader:
        loss, _ = real_batch_loss(model, batch, device)
        loss_sum += float(loss.item())
        n_b += 1

        imgs = batch["images"].to(device)
        ego = batch["ego_state"].to(device)
        b = imgs.shape[0]
        h = torch.zeros(b, GRU_HIDDEN_DIM, dtype=torch.float32, device=device)
        _, _, pred_haz_l, pred_ctrl, _ = model(imgs, ego, h)

        p_ctrl = pred_ctrl.cpu().numpy()
        p_haz = torch.sigmoid(pred_haz_l.squeeze(-1)).cpu().numpy()
        g_ctrl = batch["controls"].numpy()
        g_haz = batch["hazard"].numpy()

        for i in range(b):
            dom = batch["dataset"][i]
            d = per_domain.setdefault(
                dom, {"n": 0, "steer_ok": 0, "pedal_ok": 0, "haz_ok": 0, "steer_abs_err": 0.0}
            )
            ps, pt, pb = float(p_ctrl[i, 0]), float(p_ctrl[i, 1]), float(p_ctrl[i, 2])
            gs = float(g_ctrl[i, 0])
            s_err = abs(ps - gs)
            steer_errs.append(s_err)

            p_s_cls = discretize_steering(ps)
            p_p_cls = discretize_pedal(pt, pb)
            g_s_cls = batch["gt_steering"][i]
            g_p_cls = batch["gt_pedal"][i]
            h_match = int((p_haz[i] >= 0.5) == (g_haz[i] >= 0.5))

            s_match = int(p_s_cls == g_s_cls)
            p_match = int(p_p_cls == g_p_cls)
            steer_ok += s_match
            pedal_ok += p_match
            haz_ok += h_match
            total += 1

            d["n"] += 1
            d["steer_ok"] += s_match
            d["pedal_ok"] += p_match
            d["haz_ok"] += h_match
            d["steer_abs_err"] += s_err

    dom_summary = {}
    for dom, d in sorted(per_domain.items()):
        cnt = max(1, d["n"])
        dom_summary[dom] = {
            "n": d["n"],
            "steer_5way_acc": round(d["steer_ok"] / cnt, 4),
            "pedal_3way_acc": round(d["pedal_ok"] / cnt, 4),
            "teacher_hazard_agree": round(d["haz_ok"] / cnt, 4),
            "steer_mae": round(d["steer_abs_err"] / cnt, 4),
        }

    return {
        "loss": round(loss_sum / max(1, n_b), 4),
        "n": total,
        "steer_mae": round(sum(steer_errs) / max(1, total), 4),
        "steer_5way_acc": round(steer_ok / max(1, total), 4),
        "pedal_3way_acc": round(pedal_ok / max(1, total), 4),
        "teacher_hazard_agree": round(haz_ok / max(1, total), 4),
        "per_domain": dom_summary,
    }


def export_cotrain_onnx(model: TeslaFSDv2Model, out_dir: Path, prefix: str) -> dict[str, Any]:
    model.eval().to("cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / f"{prefix}_fp32.onnx"
    fp16_path = out_dir / f"{prefix}_fp16.onnx"

    dummy_imgs = torch.randn(1, len(FSD_V2_CAMERAS), 3, FSD_IMG_H, FSD_IMG_W)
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
        f"{prefix}_fp16 — Unified Sim + Real Co-Trained Temporal 4-Camera GRU + 8-Waypoint FSD v2.1 "
        "by Pritesh Bhavsar (https://github.com/pri-te-sh/tesla-fsd-distill). "
        "Trained for non-commercial research (weights: CC-BY-NC-SA-4.0; code: MIT)."
    )
    meta = {
        "model_name": f"{prefix}_fp16",
        "author": "Pritesh Bhavsar",
        "github_handle": "pri-te-sh",
        "repository": "https://github.com/pri-te-sh/tesla-fsd-distill",
        "license": "CC-BY-NC-SA-4.0 (weights); MIT (code)",
        "architecture": "TeslaFSDv2Model (MobileNetV3-Small 4-cam + 6-d ego MLP + 256-d GRUCell -> 8 waypoints, 2,015,093 params)",
        "warm_start": "artifacts/tesla8/tesla8_hybrid.pt (multi-city VLM + CAN backbone)",
        "datasets": "Argoverse 2, Yaak L2D, OpenScene/nuPlan Mini, CARLA Autopilot, Godot 4.7 NYC Manhattan DAgger R1+R2",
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
    for _ in range(100):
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
        "cpu_p95_ms": round(times[95], 2),
        "cpu_fps": round(1000.0 / statistics.median(times), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: Unified Sim + Real Co-Training (FSD v2.1)")
    parser.add_argument("--sim-r1", type=Path, default=Path("data/godot_fsd_v2/manifest.jsonl"))
    parser.add_argument("--sim-r2", type=Path, default=Path("data/godot_fsd_v2_r2/manifest.jsonl"))
    parser.add_argument("--real-manifest", type=Path, default=Path("data/unified_8cam/teacher_labels.jsonl"))
    parser.add_argument("--warm-start", type=Path, default=Path("artifacts/tesla8/tesla8_hybrid.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/fsd_v2"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--sim-batch-size", type=int, default=10)
    parser.add_argument("--real-batch-size", type=int, default=16)
    parser.add_argument("--real-weight", type=float, default=1.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = pick_device()

    # 1. Load Sim DAgger R1 + R2 (stratified contiguous-chunk split across all lighting presets)
    sim_rows: list[dict[str, Any]] = []
    for tag, p in (("r1", args.sim_r1), ("r2", args.sim_r2)):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    rec["_src"] = tag
                    sim_rows.append(rec)
    sim_train, sim_val = [], []
    for idx, r in enumerate(sim_rows):
        if (idx // 60) % 6 == 5:
            sim_val.append(r)
        else:
            sim_train.append(r)

    # 2. Load Real Multi-City dataset (keep held-out test=200 strictly untouched during training!)
    all_real = [
        json.loads(line)
        for line in args.real_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    real_train_pool = [r for r in all_real if r["split"] == "train"]
    real_test_rows = [r for r in all_real if r["split"] == "test"]
    rng = random.Random(args.seed)
    rng.shuffle(real_train_pool)
    n_rval = int(len(real_train_pool) * 0.12)
    real_val_rows = real_train_pool[:n_rval]
    real_train_rows = real_train_pool[n_rval:]

    sim_train_ds = SimTemporalSeqDataset(
        sim_train, seq_len=args.seq_len, stride=2, augment=True, speed_dropout=0.35
    )
    sim_val_ds = SimTemporalSeqDataset(
        sim_val, seq_len=args.seq_len, stride=3, augment=False, speed_dropout=0.0
    )
    real_train_ds = RealMultiCityDataset(real_train_rows, augment=True, speed_dropout=0.30)
    real_val_ds = RealMultiCityDataset(real_val_rows, augment=False, speed_dropout=0.0)
    real_test_ds = RealMultiCityDataset(real_test_rows, augment=False, speed_dropout=0.0)

    print(
        f"Device={device} | Sim: {len(sim_rows)} frames ({len(sim_train_ds)} tr clips, {len(sim_val_ds)} val clips) | "
        f"Real: {len(real_train_rows)} tr / {len(real_val_rows)} val / {len(real_test_rows)} held-out test"
    )

    sim_tr_loader = DataLoader(sim_train_ds, batch_size=args.sim_batch_size, shuffle=True, drop_last=True)
    sim_val_loader = DataLoader(sim_val_ds, batch_size=args.sim_batch_size, shuffle=False)
    real_tr_loader = DataLoader(real_train_ds, batch_size=args.real_batch_size, shuffle=True, drop_last=True)
    real_val_loader = DataLoader(real_val_ds, batch_size=args.real_batch_size, shuffle=False)
    real_test_loader = DataLoader(real_test_ds, batch_size=args.real_batch_size, shuffle=False)

    # 3. Evaluate baseline Sim-Only v2.0 on Held-Out Real-World Test Split BEFORE co-training!
    v2_0_real_test: dict[str, Any] = {}
    v2_0_ckpt = args.out_dir / "tesla_fsd_v2_best.pt"
    if v2_0_ckpt.exists():
        base_model = TeslaFSDv2Model(pretrained=False).to(device)
        b_sd = torch.load(v2_0_ckpt, map_location="cpu", weights_only=True)
        base_model.load_state_dict(b_sd["model_state_dict"])
        v2_0_real_test = eval_real(base_model, real_test_loader, device)
        print(
            f"[Baseline v2.0 Sim-Only on 200 Real Test] "
            f"steer_5way={v2_0_real_test['steer_5way_acc']*100:.1f}% | "
            f"pedal_3way={v2_0_real_test['pedal_3way_acc']*100:.1f}% | "
            f"haz_agree={v2_0_real_test['teacher_hazard_agree']*100:.1f}% | "
            f"steer_mae={v2_0_real_test['steer_mae']:.4f}"
        )

    # 4. Initialize FSD v2.1 & warm-start CNN backbone from tesla8_hybrid.pt (multi-city real weights!)
    model = TeslaFSDv2Model(pretrained=True).to(device)
    loaded_feat = 0
    if args.warm_start.exists():
        w_ckpt = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        w_sd = w_ckpt.get("model_state_dict", w_ckpt)
        feat_sd = {k[len("features."):]: v for k, v in w_sd.items() if k.startswith("features.")}
        missing, unexpected = model.features.load_state_dict(feat_sd, strict=False)
        loaded_feat = len(feat_sd) - len(missing)
        print(f"Warm-started {loaded_feat} MobileNetV3-Small backbone tensors from {args.warm_start.name}")

    n_params = count_parameters(model)
    print(f"TeslaFSDv2Model v2.1 Co-Train ({n_params:,} params)")

    # Differential learning rate: preserve real-world backbone features while rapidly adapting heads/GRU
    backbone_params = list(model.features.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 3.5e-4, "weight_decay": 1e-2},
            {"params": head_params, "lr": 1.0e-3, "weight_decay": 1e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=4e-5)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "tesla_fsd_v2_1_cotrain_best.pt"
    best_combo = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        real_iter = iter(real_tr_loader)
        tr_sim_l, tr_real_l, n_steps = 0.0, 0.0, 0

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

            tr_sim_l += float(l_sim.item())
            tr_real_l += float(l_real.item())
            n_steps += 1

        scheduler.step()

        vs = eval_sim(model, sim_val_loader, device)
        vr = eval_real(model, real_val_loader, device)
        combo = vs["loss"] + args.real_weight * vr["loss"]
        mark = ""
        if combo < best_combo:
            best_combo = combo
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_sim": vs,
                    "val_real": vr,
                    "combo_loss": round(combo, 4),
                },
                ckpt_path,
            )
            mark = " *"

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"sim_val={vs['loss']:.3f} (wp={vs['wp_lat_mae_m']:.2f}m, st={vs['steer_mae']:.3f}, haz={vs['haz_acc']*100:.1f}%) | "
            f"real_val={vr['loss']:.3f} (st5={vr['steer_5way_acc']*100:.1f}%, ped={vr['pedal_3way_acc']*100:.1f}%, haz={vr['teacher_hazard_agree']*100:.1f}%){mark}"
        )

    elapsed = time.perf_counter() - t0
    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device)

    # 5. Final Held-Out Real-World Test Evaluation (200 unseen frames across 4 domains!)
    v2_1_real_test = eval_real(model, real_test_loader, device)
    print(
        f"\n[FSD v2.1 Sim+Real Co-Trained on 200 Real Test] "
        f"steer_5way={v2_1_real_test['steer_5way_acc']*100:.1f}% | "
        f"pedal_3way={v2_1_real_test['pedal_3way_acc']*100:.1f}% | "
        f"haz_agree={v2_1_real_test['teacher_hazard_agree']*100:.1f}% | "
        f"steer_mae={v2_1_real_test['steer_mae']:.4f}"
    )

    onnx_info = export_cotrain_onnx(model, args.out_dir, prefix="tesla_fsd_v2_1_cotrain")

    summary = {
        "version": "FSD v2.1 (Unified Sim + Real Co-Trained)",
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
        "held_out_real_200_comparison": {
            "v2_0_sim_only": v2_0_real_test,
            "v2_1_cotrained": v2_1_real_test,
        },
        "onnx": onnx_info,
    }
    report_path = args.out_dir / "cotrain_report.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {elapsed:.1f}s! Wrote {report_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
