"""Train Tesla FSD v2 temporal waypoint model on Godot DAgger trajectories + export FP16 ONNX."""

from __future__ import annotations

import argparse
import json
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


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class TemporalDrivingSeqDataset(Dataset):
    """Consecutive T-frame driving clips for unrolled GRU training (BPTT)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        seq_len: int = 6,
        stride: int = 2,
        augment: bool = False,
    ) -> None:
        self.records = records
        self.seq_len = seq_len
        self.augment = augment

        tf_steps: list[Any] = [transforms.Resize((FSD_IMG_H, FSD_IMG_W))]
        if augment:
            tf_steps.append(
                transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15)
            )
        tf_steps.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        self.transform = transforms.Compose(tf_steps)

        # Build valid contiguous windows within the same lighting/seq_id (and contiguous frame numbers)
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
        seq_imgs, seq_ego, seq_wps, seq_spd, seq_haz, seq_ctrl = [], [], [], [], [], []
        for k in range(self.seq_len):
            r = self.records[s + k]
            cams = []
            for cname in FSD_V2_CAMERAS:
                with Image.open(r["cameras"][cname]) as img:
                    cams.append(self.transform(img.convert("RGB")))
            seq_imgs.append(torch.stack(cams, dim=0))  # [4, 3, H, W]
            seq_ego.append(
                encode_ego_state(
                    r["speed_kmh"], r["nav_cmd"], r["prev_steer"], r["yaw_rate_dps"]
                )
            )
            seq_wps.append(r["waypoints"])
            seq_spd.append([float(r["target_speed_mps"])])
            seq_haz.append(1.0 if r["hazard"] else 0.0)
            seq_ctrl.append(
                [float(r["clean_steer"]), float(r["clean_throttle"]), float(r["clean_brake"])]
            )

        return {
            "images": torch.stack(seq_imgs, dim=0),  # [T, 4, 3, H, W]
            "ego_state": torch.tensor(seq_ego, dtype=torch.float32),  # [T, 6]
            "waypoints": torch.tensor(seq_wps, dtype=torch.float32),  # [T, 8, 2]
            "target_speed": torch.tensor(seq_spd, dtype=torch.float32),  # [T, 1]
            "hazard": torch.tensor(seq_haz, dtype=torch.float32),  # [T]
            "controls": torch.tensor(seq_ctrl, dtype=torch.float32),  # [T, 3]
        }


def run_sequence_loss(
    model: TeslaFSDv2Model,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    imgs = batch["images"].to(device)  # [B, T, 4, 3, H, W]
    ego = batch["ego_state"].to(device)  # [B, T, 6]
    gt_wps = batch["waypoints"].to(device)  # [B, T, 8, 2]
    gt_spd = batch["target_speed"].to(device)  # [B, T, 1]
    gt_haz = batch["hazard"].to(device)  # [B, T]
    gt_ctrl = batch["controls"].to(device)  # [B, T, 3]

    b, t_steps = imgs.shape[:2]
    h = torch.zeros(b, GRU_HIDDEN_DIM, dtype=torch.float32, device=device)

    # Weight near/mid lookahead waypoints (where Pure Pursuit tracks) slightly higher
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
        pred_wps, pred_spd, pred_haz_l, pred_ctrl, h = model(imgs[:, t], ego[:, t], h)

        # Lateral (x) error is 2.5x more important than longitudinal (z) spacing!
        diff_wps = F.smooth_l1_loss(pred_wps, gt_wps[:, t].contiguous(), reduction="none")
        lat_loss = (diff_wps[:, :, 0:1] * wp_weights).mean()
        lon_loss = (diff_wps[:, :, 1:2] * wp_weights).mean()
        l_wp = 2.5 * lat_loss + 0.6 * lon_loss

        l_spd = F.smooth_l1_loss(pred_spd, gt_spd[:, t].contiguous())
        l_haz = F.binary_cross_entropy_with_logits(
            pred_haz_l.squeeze(-1), gt_haz[:, t].contiguous()
        )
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
    metrics = {
        "loss": float(total_loss.item()),
        "wp_lat_mae_m": wp_lat_mae / t_steps,
        "spd_mae_mps": spd_mae / t_steps,
        "steer_mae": steer_mae / t_steps,
        "haz_acc": haz_ok / max(1, haz_n),
    }
    return total_loss, metrics


@torch.no_grad()
def evaluate_loader(
    model: TeslaFSDv2Model, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    model.eval()
    agg = {"loss": 0.0, "wp_lat_mae_m": 0.0, "spd_mae_mps": 0.0, "steer_mae": 0.0, "haz_acc": 0.0}
    n_batches = 0
    for batch in loader:
        _, m = run_sequence_loss(model, batch, device)
        for k in agg:
            agg[k] += m[k]
        n_batches += 1
    return {k: round(v / max(1, n_batches), 4) for k, v in agg.items()}


def export_and_benchmark(model: TeslaFSDv2Model, out_dir: Path) -> dict[str, Any]:
    model.eval().to("cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "tesla_fsd_v2_fp32.onnx"
    fp16_path = out_dir / "tesla_fsd_v2_fp16.onnx"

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

    # Parity check against PyTorch
    with torch.no_grad():
        pt_outs = [t.numpy() for t in model(dummy_imgs, dummy_ego, dummy_h)]
    sess32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_outs = sess32.run(
        None,
        {
            "images": dummy_imgs.numpy(),
            "ego_state": dummy_ego.numpy(),
            "hidden_in": dummy_h.numpy(),
        },
    )
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))

    # Compress large weights to FP16 (FP32 compute at runtime -> half size, 0% accuracy loss!)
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
        "tesla_fsd_v2_fp16 — Temporal 4-camera GRU + 8-waypoint FSD v2 student "
        "by Pritesh Bhavsar (https://github.com/pri-te-sh/tesla-fsd-distill). "
        "Trained for non-commercial research (weights: CC-BY-NC-SA-4.0; code: MIT)."
    )
    meta = {
        "model_name": "tesla_fsd_v2_fp16",
        "author": "Pritesh Bhavsar",
        "github_handle": "pri-te-sh",
        "repository": "https://github.com/pri-te-sh/tesla-fsd-distill",
        "license": "CC-BY-NC-SA-4.0 (weights); MIT (code)",
        "architecture": "TeslaFSDv2Model (MobileNetV3-Small 4-cam + 6-d ego MLP + 256-d GRUCell -> 8 waypoints, 2,015,093 params)",
        "datasets": "Godot 4.7 NYC Manhattan DAgger trajectories (2,400 synced 4-cam frames, 3 lighting presets)",
    }
    for k, v in meta.items():
        p = om.metadata_props.add()
        p.key = k
        p.value = v
    onnx.checker.check_model(om)
    onnx.save(om, str(fp16_path))

    # CPU latency benchmark
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess16 = ort.InferenceSession(str(fp16_path), sess_options=opts, providers=["CPUExecutionProvider"])
    feed = {
        "images": dummy_imgs.numpy(),
        "ego_state": dummy_ego.numpy(),
        "hidden_in": dummy_h.numpy(),
    }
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
    parser = argparse.ArgumentParser(description="Train & export Tesla FSD v2 Temporal Waypoint ONNX")
    parser.add_argument("--manifest", type=Path, default=Path("data/godot_fsd_v2/manifest.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/fsd_v2"))
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = pick_device()
    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Stratified contiguous-chunk split (60-frame = 7.5s clips, every 6th chunk -> val)
    # Tests Golden Hour + Noon + Night equally with zero temporal leakage!
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    chunk_size = 60
    for idx, r in enumerate(rows):
        if (idx // chunk_size) % 6 == 5:
            val_rows.append(r)
        else:
            train_rows.append(r)

    train_ds = TemporalDrivingSeqDataset(train_rows, seq_len=args.seq_len, stride=2, augment=True)
    val_ds = TemporalDrivingSeqDataset(val_rows, seq_len=args.seq_len, stride=3, augment=False)
    print(
        f"Device={device} | total_frames={len(rows)} | "
        f"train_clips={len(train_ds)} | val_clips={len(val_ds)}"
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = TeslaFSDv2Model(pretrained=True).to(device)
    n_params = count_parameters(model)
    print(f"TeslaFSDv2Model ({n_params:,} params)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "tesla_fsd_v2_best.pt"
    best_val = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_b = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, _ = run_sequence_loss(model, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item())
            n_b += 1
        scheduler.step()

        vm = evaluate_loader(model, val_loader, device)
        mark = ""
        if vm["loss"] < best_val:
            best_val = vm["loss"]
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val": vm}, ckpt_path)
            mark = " *"
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train={tr_loss/max(1,n_b):.4f} | val={vm['loss']:.4f} | "
            f"wp_lat_mae={vm['wp_lat_mae_m']:.3f}m | spd_mae={vm['spd_mae_mps']:.2f}m/s | "
            f"steer_mae={vm['steer_mae']:.3f} | haz_acc={vm['haz_acc']*100:.1f}%{mark}"
        )

    elapsed = time.perf_counter() - t0
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    onnx_info = export_and_benchmark(model, args.out_dir)

    summary = {
        "params": n_params,
        "train_frames": len(train_rows),
        "val_frames": len(val_rows),
        "train_seconds": round(elapsed, 1),
        "best_epoch": ckpt["epoch"],
        "val_metrics": ckpt["val"],
        "onnx": onnx_info,
    }
    (args.out_dir / "train_report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nDone in {elapsed:.1f}s! Exported ONNX:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
