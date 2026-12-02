"""Tesla FSD v2: Temporal Multi-Camera Waypoint & Decision Model (MobileNetV3-Small + GRU).

Inputs:
  - images:    [B, 4, 3, 168, 224]  synced [front_wide, front_main, left_pillar, right_pillar]
  - ego_state: [B, 6]               [speed_kmh/60, nav_left, nav_straight, nav_right, prev_steer, yaw_rate/45]
  - hidden_in: [B, 256]             temporal GRU hidden state carried tick-to-tick in ONNX

Outputs:
  - waypoints:        [B, 8, 2]     8 ego-frame future path points [(lat_right_m, fwd_z_m)]
  - target_speed_mps: [B, 1]        desired safe speed (0..15 m/s)
  - hazard_logit:     [B, 1]        probability of obstacle / pedestrian / red-light stop
  - controls_aux:     [B, 3]        auxiliary [steer (-1..1), throttle (0..1), brake (0..1)]
  - hidden_out:       [B, 256]      updated temporal GRU hidden state
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

FSD_V2_CAMERAS: list[str] = [
    "front_wide",
    "front_main",
    "left_pillar",
    "right_pillar",
]
FSD_IMG_H: int = 168
FSD_IMG_W: int = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
NUM_WAYPOINTS: int = 8
EGO_STATE_DIM: int = 6
GRU_HIDDEN_DIM: int = 256


def encode_ego_state(
    speed_kmh: float,
    nav_cmd: int,
    prev_steer: float,
    yaw_rate_dps: float,
) -> list[float]:
    return [
        float(speed_kmh) / 60.0,
        1.0 if nav_cmd < 0 else 0.0,
        1.0 if nav_cmd == 0 else 0.0,
        1.0 if nav_cmd > 0 else 0.0,
        float(prev_steer),
        float(yaw_rate_dps) / 45.0,
    ]


class TeslaFSDv2Model(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.15) -> None:
        super().__init__()
        weights = (
            models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        )
        backbone = models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool

        per_cam_dim = backbone.classifier[0].in_features  # 576
        vis_in = per_cam_dim * len(FSD_V2_CAMERAS)  # 2304

        self.vis_proj = nn.Sequential(
            nn.Linear(vis_in, 256),
            nn.LayerNorm(256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.ego_proj = nn.Sequential(
            nn.Linear(EGO_STATE_DIM, 64),
            nn.LayerNorm(64),
            nn.Hardswish(inplace=True),
        )
        self.gru_cell = nn.GRUCell(256 + 64, GRU_HIDDEN_DIM)
        self.head_norm = nn.LayerNorm(GRU_HIDDEN_DIM)

        self.waypoint_head = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM, 128),
            nn.Hardswish(inplace=True),
            nn.Linear(128, NUM_WAYPOINTS * 2),
        )
        self.speed_head = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM, 64),
            nn.Hardswish(inplace=True),
            nn.Linear(64, 1),
        )
        self.hazard_head = nn.Linear(GRU_HIDDEN_DIM, 1)
        self.control_head = nn.Linear(GRU_HIDDEN_DIM, 3)

    def encode_step(
        self,
        images: torch.Tensor,
        ego_state: torch.Tensor,
        hidden_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n_cam, c, h, w = images.shape
        flat = images.reshape(b * n_cam, c, h, w)
        feat = self.avgpool(self.features(flat)).reshape(b, -1)

        vis_emb = self.vis_proj(feat)
        ego_emb = self.ego_proj(ego_state)
        fused = torch.cat([vis_emb, ego_emb], dim=-1)

        hidden_out = self.gru_cell(fused, hidden_in)
        h_norm = self.head_norm(hidden_out)

        wps = self.waypoint_head(h_norm).reshape(b, NUM_WAYPOINTS, 2)
        target_speed = torch.clamp(self.speed_head(h_norm), min=0.0, max=16.0)
        hazard_logit = self.hazard_head(h_norm)

        raw_ctrl = self.control_head(h_norm)
        steer = torch.tanh(raw_ctrl[:, 0:1])
        pedals = torch.sigmoid(raw_ctrl[:, 1:3])
        controls_aux = torch.cat([steer, pedals], dim=-1)

        return wps, target_speed, hazard_logit, controls_aux, hidden_out

    def forward(
        self,
        images: torch.Tensor,
        ego_state: torch.Tensor,
        hidden_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.encode_step(images, ego_state, hidden_in)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
