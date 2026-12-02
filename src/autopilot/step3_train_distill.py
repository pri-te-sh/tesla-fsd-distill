"""Step 3: Distill OpenRouter Decider soft driving decisions into 4-camera MobileNetV3-Small."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from autopilot.model import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MultiCameraAutopilotModel,
    count_parameters,
)
from autopilot.schema import (
    CAMERA_NAMES,
    PEDAL_CLASSES,
    STEERING_CLASSES,
    expected_steer_from_probs,
)


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class MultiCamDistillDataset(Dataset):
    """In-memory 4-camera PIL image dataset with teacher soft targets + CARLA telemetry."""

    def __init__(self, records: list[dict], transform: transforms.Compose) -> None:
        self.records = records
        self.transform = transform
        self.frames: list[list[Image.Image]] = []
        for r in records:
            cams = []
            for cam in CAMERA_NAMES:
                with Image.open(r["cameras"][cam]) as img:
                    cams.append(img.convert("RGB").copy())
            self.frames.append(cams)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
        r = self.records[idx]
        # Note: never horizontally flip left/right cameras without swapping steering labels!
        cam_tensors = [self.transform(img) for img in self.frames[idx]]
        images = torch.stack(cam_tensors, dim=0)  # [4, 3, 224, 224]

        t_steer_probs = r["teacher_steering_probs"]
        t_pedal_probs = r["teacher_pedal_probs"]
        t_exp_steer = expected_steer_from_probs(t_steer_probs)
        t_exp_throttle = float(t_pedal_probs[PEDAL_CLASSES.index("accelerate")])
        t_exp_brake = float(t_pedal_probs[PEDAL_CLASSES.index("brake")])

        return {
            "images": images,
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


def autopilot_loss(
    steer_logits: torch.Tensor,
    pedal_logits: torch.Tensor,
    hazard_logit: torch.Tensor,
    risk_logits: torch.Tensor,
    pred_controls: torch.Tensor,
    batch: dict[str, torch.Tensor],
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

    l_steer_kd = F.kl_div(F.log_softmax(steer_logits, dim=-1), t_steer, reduction="batchmean")
    l_pedal_kd = F.kl_div(F.log_softmax(pedal_logits, dim=-1), t_pedal, reduction="batchmean")
    l_hazard_kd = F.binary_cross_entropy_with_logits(hazard_logit.squeeze(-1), t_hazard)
    l_risk_kd = F.kl_div(F.log_softmax(risk_logits, dim=-1), t_risk, reduction="batchmean")
    l_ctrl_kd = F.smooth_l1_loss(pred_controls, t_ctrl)

    if gt_alpha > 0.0:
        gt_steer_idx = batch["gt_steer_idx"].to(device)
        gt_pedal_idx = batch["gt_pedal_idx"].to(device)
        gt_ctrl = batch["gt_controls"].to(device)
        l_steer = (1.0 - gt_alpha) * l_steer_kd + gt_alpha * F.cross_entropy(steer_logits, gt_steer_idx)
        l_pedal = (1.0 - gt_alpha) * l_pedal_kd + gt_alpha * F.cross_entropy(pedal_logits, gt_pedal_idx)
        l_ctrl = (1.0 - gt_alpha) * l_ctrl_kd + gt_alpha * F.smooth_l1_loss(pred_controls, gt_ctrl)
    else:
        l_steer = l_steer_kd
        l_pedal = l_pedal_kd
        l_ctrl = l_ctrl_kd

    return l_steer + l_pedal + 0.5 * l_hazard_kd + 0.5 * l_risk_kd + 1.0 * l_ctrl


@torch.no_grad()
def evaluate(
    model: MultiCameraAutopilotModel,
    loader: DataLoader,
    device: torch.device,
    gt_alpha: float = 0.0,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    n = 0
    agree_steer = 0
    agree_pedal = 0
    agree_hazard = 0
    gt_steer_ok = 0
    gt_pedal_ok = 0
    risk_mae = 0.0
    steer_mae = 0.0
    levels = torch.arange(3, dtype=torch.float32, device=device)

    for batch in loader:
        x = batch["images"].to(device)
        s_l, p_l, h_l, r_l, ctrl = model(x)
        loss = autopilot_loss(s_l, p_l, h_l, r_l, ctrl, batch, device, gt_alpha=gt_alpha)
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        n += bs

        pred_s = s_l.argmax(dim=-1)
        pred_p = p_l.argmax(dim=-1)
        pred_h = (torch.sigmoid(h_l.squeeze(-1)) >= 0.5).long()
        pred_r_score = (F.softmax(r_l, dim=-1) * levels).sum(dim=-1)

        t_s = batch["t_steer_probs"].to(device).argmax(dim=-1)
        t_p = batch["t_pedal_probs"].to(device).argmax(dim=-1)
        t_h = (batch["t_hazard_prob"].to(device) >= 0.5).long()
        t_r_score = batch["t_risk_score"].to(device)
        gt_s = batch["gt_steer_idx"].to(device)
        gt_p = batch["gt_pedal_idx"].to(device)
        gt_ctrl = batch["gt_controls"].to(device)

        agree_steer += int((pred_s == t_s).sum().item())
        agree_pedal += int((pred_p == t_p).sum().item())
        agree_hazard += int((pred_h == t_h).sum().item())
        gt_steer_ok += int((pred_s == gt_s).sum().item())
        gt_pedal_ok += int((pred_p == gt_p).sum().item())
        risk_mae += float((pred_r_score - t_r_score).abs().sum().item())
        steer_mae += float((ctrl[:, 0] - gt_ctrl[:, 0]).abs().sum().item())

    return {
        "loss": round(total_loss / max(1, n), 4),
        "teacher_steer_agreement": round(agree_steer / max(1, n), 4),
        "teacher_pedal_agreement": round(agree_pedal / max(1, n), 4),
        "teacher_hazard_agreement": round(agree_hazard / max(1, n), 4),
        "teacher_risk_mae": round(risk_mae / max(1, n), 4),
        "gt_steer_acc": round(gt_steer_ok / max(1, n), 4),
        "gt_pedal_acc": round(gt_pedal_ok / max(1, n), 4),
        "gt_steer_angle_mae": round(steer_mae / max(1, n), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill 4-camera autopilot student")
    parser.add_argument(
        "--labels", type=Path, default=Path("data/autopilot/teacher_labels.jsonl")
    )
    parser.add_argument(
        "--out-checkpoint", type=Path, default=Path("artifacts/autopilot/student_best.pt")
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--gt-alpha",
        type=float,
        default=0.0,
        help="0.0 = pure distillation from teacher; e.g. 0.5 = hybrid teacher + CARLA telemetry",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = pick_device(args.device)
    print(f"Training device: {device}")

    records = [
        json.loads(line)
        for line in args.labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_all = [r for r in records if r["split"] == "train"]
    test_recs = [r for r in records if r["split"] == "test"]

    rng = random.Random(args.seed)
    rng.shuffle(train_all)
    n_val = max(1, int(round(len(train_all) * 0.12)))
    val_recs = train_all[:n_val]
    train_recs = train_all[n_val:]
    print(f"Splits -> train: {len(train_recs)}, val: {len(val_recs)}, test: {len(test_recs)}")

    # Color jitter only (no horizontal flip so left/right steering stays consistent!)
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

    train_loader = DataLoader(
        MultiCamDistillDataset(train_recs, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        MultiCamDistillDataset(val_recs, eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        MultiCamDistillDataset(test_recs, eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = MultiCameraAutopilotModel(pretrained=True).to(device)
    n_params = count_parameters(model)
    print(f"Student architecture: 4-camera MobileNetV3-Small ({n_params:,} params)")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )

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
            loss = autopilot_loss(
                s_l, p_l, h_l, r_l, ctrl, batch, device, gt_alpha=args.gt_alpha
            )
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * x.size(0)
            seen += x.size(0)

        scheduler.step()
        train_loss = running / max(1, seen)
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
            f"Epoch {epoch:02d}/{args.epochs} | train={train_loss:.4f} | val={val_m['loss']:.4f} | "
            f"agree_steer={val_m['teacher_steer_agreement']*100:5.1f}% | "
            f"agree_pedal={val_m['teacher_pedal_agreement']*100:5.1f}% | "
            f"gt_steer={val_m['gt_steer_acc']*100:5.1f}%{mark}"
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
        "val_metrics": ckpt["val_metrics"],
        "test_metrics_pytorch": test_m,
    }
    summary_path = args.out_checkpoint.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nFinished in {elapsed:.1f}s (best epoch {ckpt['epoch']}). Held-out test metrics:")
    print(json.dumps(test_m, indent=2))


if __name__ == "__main__":
    main()
