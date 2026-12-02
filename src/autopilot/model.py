"""Lightweight 4-camera MobileNetV3-Small driving decision & control model."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from autopilot.schema import (
    CAMERA_NAMES,
    PEDAL_CLASSES,
    RISK_LEVELS,
    STEERING_CLASSES,
)

IMAGE_SIZE: int = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
NUM_CAMERAS: int = len(CAMERA_NAMES)


class MultiCameraAutopilotModel(nn.Module):
    """Shared-backbone 4-camera vision student (~1.5M params) for CPU ONNX inference.

    Input:
      - images: [B, 4, 3, 224, 224] ordered as [front, front_left, front_right, rear]

    Outputs (5 tensors):
      - steering_logits: [B, 5]  (hard_left, slight_left, straight, slight_right, hard_right)
      - pedal_logits:    [B, 3]  (brake, coast, accelerate)
      - hazard_logit:    [B, 1]  (noul probability via sigmoid)
      - risk_logits:     [B, 3]  (score distribution 0..2)
      - controls:        [B, 3]  (continuous [steer (-1..1), throttle (0..1), brake (0..1)])
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        weights = (
            models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        )
        backbone = models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool

        per_cam_dim = backbone.classifier[0].in_features  # 576
        fused_in = per_cam_dim * NUM_CAMERAS  # 2304
        hidden_dim = 256

        self.fusion = nn.Sequential(
            nn.Linear(fused_in, hidden_dim),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
        )

        self.steering_head = nn.Linear(hidden_dim, len(STEERING_CLASSES))
        self.pedal_head = nn.Linear(hidden_dim, len(PEDAL_CLASSES))
        self.hazard_head = nn.Linear(hidden_dim, 1)
        self.risk_head = nn.Linear(hidden_dim, len(RISK_LEVELS))
        self.control_head = nn.Linear(hidden_dim, 3)

    def forward(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n_cam, c, h, w = images.shape
        flat = images.reshape(b * n_cam, c, h, w)
        feat = self.features(flat)
        feat = self.avgpool(feat)
        feat = feat.reshape(b, -1)  # [B, 4 * 576]

        fused = self.fusion(feat)
        steering_logits = self.steering_head(fused)
        pedal_logits = self.pedal_head(fused)
        hazard_logit = self.hazard_head(fused)
        risk_logits = self.risk_head(fused)

        raw_ctrl = self.control_head(fused)
        steer_cont = torch.tanh(raw_ctrl[:, 0:1])
        pedal_cont = torch.sigmoid(raw_ctrl[:, 1:3])
        controls = torch.cat([steer_cont, pedal_cont], dim=-1)

        return steering_logits, pedal_logits, hazard_logit, risk_logits, controls


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
