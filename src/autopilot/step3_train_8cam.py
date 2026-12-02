"""Step 3 (8-Camera): Train unified 8-camera Tesla-ring MobileNetV3-Small student on Apple MPS."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from autopilot.schema import (
    PEDAL_CLASSES,
    STEERING_CLASSES,
    expected_steer_from_probs,
)
from autopilot.step1_unify_datasets import TESLA_8_CAMERAS
from autopilot.tesla8_model import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    Tesla8CamAutopilotModel,
    count_parameters,
)


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Tesla8CamDataset(Dataset):
    """Loads 8 synchronized surround camera JPEGs per frame on demand (low RAM footprint)."""

    def __init__(self, records: list[dict[str, Any]], transform: transforms.Compose) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        cams = []
        for cam in TESLA_8_CAMERAS:
            with Image.open(r["cameras"][cam]) as img:
                cams.append(self.transform(img.convert("RGB")))
        images = torch.stack(cams, dim=0)  # [8, 3, 224, 224]

        t_steer_probs = r["teacher_steering_probs"]
        t_pedal_probs = r["teacher_pedal_probs"]
        t_exp_steer = expected_steer_from_probs(t_steer_probs)
        t_exp_throttle = float(t_pedal_probs[PEDAL_CLASSES.index("accelerate")])
        t_exp_brake = float(t_pedal_probs[PEDAL_CLASSES.index("brake")])

        return {
            "images": images,
            "dataset": r["dataset"],
            "t_steer_probs": torch.tensor(t_steer_probs, dtype=torch.float32),
            "t_pedal_probs": torch.tensor(t_pedal_probs, dtype=torch.float32),
            "t_hazard_prob": torch.tensor(r["teacher_hazard_prob"], dtype=torch.float32),
            "t_risk_probs": torch.tensor(r["teacher_risk_probs"], dtype=torch.float32),
            "t_risk_score": torch.tensor(r["teacher_risk_score"], dtype=torch.float32),
            "t_controls": torch.tensor(
                [t_exp_steer, t_exp_throttle, t_exp_brake], dtype=torch.float32
            ),
            "gt_steer_idx": STEERING_CLASSES.index(r["gt_steering"]),
            "gt_pedal_idx": PEDAL_CLASSES.index(r["gt_pedal"]),
            "gt_controls": torch.tensor(
                [float(r["gt_steer"]), float(r["gt_throttle"]), float(r["gt_brake"])],
                dtype=torch.float32,
            ),
        }


def compute_loss(
    s_l: torch.Tensor,
    p_l: torch.Tensor,
    h_l: torch.Tensor,
    r_l: torch.Tensor,
    ctrl: torch.Tensor,
    batch: dict[str, Any],
    device: torch.device,
    gt_alpha: float = 0.0,
) -> torch.Tensor:
    eps = 1e-6
    t_steer = batch["t_steer_probs"].to(device).clamp(min=eps)
    t_steer = t_steer / t_steer.sum(dim=-1, keepdim=True)
    t_pedal = batch["t_pedal_probs"].to(device).clamp(min=eps)
    t_pedal = t_pedal / t_pedal.sum(dim=-1, keepdim=True)
    t_hazard = batch["t_hazard_prob"].to(device).clamp(min=eps, max=1.0 - eps)
    t_risk = batch["t_risk_probs"].to(device).clamp(min=eps)
    t_risk = t_risk / t_risk.sum(dim=-1, keepdim=True)
    t_ctrl = batch["t_controls"].to(device)

    l_steer_kd = F.kl_div(F.log_softmax(s_l, dim=-1), t_steer, reduction="batchmean")
    l_pedal_kd = F.kl_div(F.log_softmax(p_l, dim=-1), t_pedal, reduction="batchmean")
    l_hazard_kd = F.binary_cross_entropy_with_logits(h_l.squeeze(-1), t_hazard)
    l_risk_kd = F.kl_div(F.log_softmax(r_l, dim=-1), t_risk, reduction="batchmean")
    l_ctrl_kd = F.smooth_l1_loss(ctrl, t_ctrl)

    if gt_alpha > 0.0:
        gt_s = batch["gt_steer_idx"].to(device)
        gt_p = batch["gt_pedal_idx"].to(device)
        gt_c = batch["gt_controls"].to(device)
        l_steer = (1.0 - gt_alpha) * l_steer_kd + gt_alpha * F.cross_entropy(s_l, gt_s)
        l_pedal = (1.0 - gt_alpha) * l_pedal_kd + gt_alpha * F.cross_entropy(p_l, gt_p)
        l_ctrl = (1.0 - gt_alpha) * l_ctrl_kd + gt_alpha * F.smooth_l1_loss(ctrl, gt_c)
    else:
        l_steer, l_pedal, l_ctrl = l_steer_kd, l_pedal_kd, l_ctrl_kd

    return l_steer + l_pedal + 0.5 * l_hazard_kd + 0.5 * l_risk_kd + 1.0 * l_ctrl


@torch.no_grad()
def evaluate(
    model: Tesla8CamAutopilotModel,
    loader: DataLoader,
    device: torch.device,
    gt_alpha: float = 0.0,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    n = 0
    agree_s = agree_p = agree_h = gt_s_ok = gt_p_ok = 0
    risk_mae = steer_mae = 0.0
    per_ds = defaultdict(lambda: {"n": 0, "gt_s": 0, "gt_p": 0, "agree_h": 0})
    levels = torch.arange(3, dtype=torch.float32, device=device)

    for batch in loader:
        x = batch["images"].to(device)
        s_l, p_l, h_l, r_l, ctrl = model(x)
        loss = compute_loss(s_l, p_l, h_l, r_l, ctrl, batch, device, gt_alpha=gt_alpha)
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        n += bs

        pred_s = s_l.argmax(dim=-1)
        pred_p = p_l.argmax(dim=-1)
        pred_h = (torch.sigmoid(h_l.squeeze(-1)) >= 0.5).long()
        pred_r = (F.softmax(r_l, dim=-1) * levels).sum(dim=-1)

        t_s = batch["t_steer_probs"].to(device).argmax(dim=-1)
        t_p = batch["t_pedal_probs"].to(device).argmax(dim=-1)
        t_h = (batch["t_hazard_prob"].to(device) >= 0.5).long()
        t_r = batch["t_risk_score"].to(device)
        gt_s = batch["gt_steer_idx"].to(device)
        gt_p = batch["gt_pedal_idx"].to(device)
        gt_c = batch["gt_controls"].to(device)

        agree_s += int((pred_s == t_s).sum().item())
        agree_p += int((pred_p == t_p).sum().item())
        agree_h += int((pred_h == t_h).sum().item())
        gt_s_ok += int((pred_s == gt_s).sum().item())
        gt_p_ok += int((pred_p == gt_p).sum().item())
        risk_mae += float((pred_r - t_r).abs().sum().item())
        steer_mae += float((ctrl[:, 0] - gt_c[:, 0]).abs().sum().item())

        for i, ds_name in enumerate(batch["dataset"]):
            d = per_ds[ds_name]
            d["n"] += 1
            d["gt_s"] += int(pred_s[i].item() == gt_s[i].item())
            d["gt_p"] += int(pred_p[i].item() == gt_p[i].item())
            d["agree_h"] += int(pred_h[i].item() == t_h[i].item())

    per_ds_summary = {
        ds: {
            "n": d["n"],
            "gt_steer_acc": round(d["gt_s"] / max(1, d["n"]), 4),
            "gt_pedal_acc": round(d["gt_p"] / max(1, d["n"]), 4),
            "teacher_hazard_agreement": round(d["agree_h"] / max(1, d["n"]), 4),
        }
        for ds, d in sorted(per_ds.items())
    }

    return {
        "loss": round(total_loss / max(1, n), 4),
        "teacher_steer_agreement": round(agree_s / max(1, n), 4),
        "teacher_pedal_agreement": round(agree_p / max(1, n), 4),
        "teacher_hazard_agreement": round(agree_h / max(1, n), 4),
        "teacher_risk_mae": round(risk_mae / max(1, n), 4),
        "gt_steer_acc": round(gt_s_ok / max(1, n), 4),
        "gt_pedal_acc": round(gt_p_ok / max(1, n), 4),
        "gt_steer_angle_mae": round(steer_mae / max(1, n), 4),
        "per_dataset": per_ds_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train unified 8-cam Tesla autopilot student")
    parser.add_argument("--labels", type=Path, default=Path("data/unified_8cam/teacher_labels.jsonl"))
    parser.add_argument("--out-checkpoint", type=Path, default=Path("artifacts/tesla8/tesla8_distill.pt"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--gt-alpha", type=float, default=0.0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = pick_device(args.device)
    print(f"Training device: {device} | gt_alpha={args.gt_alpha}")

    records = [
        json.loads(line)
        for line in args.labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_all = [r for r in records if r["split"] == "train"]
    test_recs = [r for r in records if r["split"] == "test"]

    # Stratified 12% internal val split across datasets
    rng = random.Random(args.seed)
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for r in train_all:
        by_ds[r["dataset"]].append(r)
    train_recs, val_recs = [], []
    for ds_rows in by_ds.values():
        rng.shuffle(ds_rows)
        nv = max(1, int(round(len(ds_rows) * 0.12)))
        val_recs.extend(ds_rows[:nv])
        train_recs.extend(ds_rows[nv:])
    rng.shuffle(train_recs)
    print(f"Splits -> train: {len(train_recs)}, val: {len(val_recs)}, test: {len(test_recs)}")

    train_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    train_loader = DataLoader(Tesla8CamDataset(train_recs, train_tf), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Tesla8CamDataset(val_recs, eval_tf), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(Tesla8CamDataset(test_recs, eval_tf), batch_size=args.batch_size, shuffle=False)

    model = Tesla8CamAutopilotModel(pretrained=True).to(device)
    n_params = count_parameters(model)
    print(f"Student: Tesla8CamAutopilotModel ({n_params:,} params)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_val_loss = float("inf")
    args.out_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for batch in train_loader:
            x = batch["images"].to(device)
            optimizer.zero_grad(set_to_none=True)
            s_l, p_l, h_l, r_l, ctrl = model(x)
            loss = compute_loss(s_l, p_l, h_l, r_l, ctrl, batch, device, gt_alpha=args.gt_alpha)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * x.size(0)
            seen += x.size(0)
        scheduler.step()

        val_m = evaluate(model, val_loader, device, gt_alpha=args.gt_alpha)
        mark = ""
        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "params": n_params,
                    "epoch": epoch,
                    "gt_alpha": args.gt_alpha,
                    "val_metrics": val_m,
                },
                args.out_checkpoint,
            )
            mark = " *"
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train={running/max(1,seen):.4f} | val={val_m['loss']:.4f} | "
            f"gt_steer={val_m['gt_steer_acc']*100:5.1f}% | gt_pedal={val_m['gt_pedal_acc']*100:5.1f}% | "
            f"agree_haz={val_m['teacher_hazard_agreement']*100:5.1f}%{mark}"
        )

    elapsed = time.perf_counter() - t0
    ckpt = torch.load(args.out_checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m = evaluate(model, test_loader, device, gt_alpha=args.gt_alpha)

    summary = {
        "gt_alpha": args.gt_alpha,
        "student_params": n_params,
        "train_seconds": round(elapsed, 2),
        "best_epoch": ckpt["epoch"],
        "test_metrics_pytorch": test_m,
    }
    args.out_checkpoint.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nFinished in {elapsed:.1f}s (best epoch {ckpt['epoch']}). Held-out 200-frame multi-city test:")
    print(json.dumps(test_m, indent=2))


if __name__ == "__main__":
    main()
