"""Shared-backbone 8-camera Tesla-ring MobileNetV3-Small driving decision model."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from autopilot.schema import PEDAL_CLASSES, RISK_LEVELS, STEERING_CLASSES
from autopilot.step1_unify_datasets import TESLA_8_CAMERAS

IMAGE_SIZE: int = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
NUM_CAMERAS: int = len(TESLA_8_CAMERAS)  # 8


class Tesla8CamAutopilotModel(nn.Module):
    """Unified 8-camera surround vision decision model (~2.1M params, ~4.2 MB FP16 ONNX).

    Input:
      - images: [B, 8, 3, 224, 224] ordered by TESLA_8_CAMERAS:
        [front_center, front_left, front_right, side_left, side_right,
         rear_left, rear_right, rear_center]

    Outputs:
      - steering_logits: [B, 5]
      - pedal_logits:    [B, 3]
      - hazard_logit:    [B, 1]
      - risk_logits:     [B, 3]
      - controls:        [B, 3]  ([steer (-1..1), throttle (0..1), brake (0..1)])
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        weights = (
            models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        )
        backbone = models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool

        per_cam_dim = backbone.classifier[0].in_features  # 576
        fused_in = per_cam_dim * NUM_CAMERAS  # 4608
        hidden_dim = 256

        self.fusion = nn.Sequential(
            nn.Linear(fused_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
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
        feat = feat.reshape(b, -1)  # [B, 8 * 576]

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
