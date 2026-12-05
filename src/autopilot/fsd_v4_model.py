"""Tesla FSD v4.0: Neural World-Reconstruction (BEV Occupancy) + Telephoto Signal Crop + Pure End-to-End Autonomy.

Major architectural breakthroughs over FSD v3.0:
  1. BEV World-Reconstruction Decoder (`bev_occ` [B, 6, 32, 32] covering 40m x 40m around ego):
       Predicts 6 dense Bird's-Eye-View semantic channels purely from the 8 surround cameras:
         0: drivable_road | 1: curb/sidewalk | 2: double_yellow | 3: crosswalk | 4: vehicle | 5: pedestrian
       Gives the vision backbone 6,144 dense 3D spatial supervision signals per frame AND feeds
       a pooled BEV world summary directly into `control_head` & `hazard_head`!
       Also powers the live Team-Blue "Tesla FSD Neural World View" inside Godot & Web!
  2. Native-Resolution Upper-Horizon Traffic-Light CNN (`front_main` top band 80x224):
       Preserves native-pixel red/yellow/green overhead & corner signal bulbs across the entire
       upper field of view without stride-32 blurring (< 0.5 ms CPU).
  3. Deeper 2-Layer 4-Head 360-Degree Cross-Camera Self-Attention over CoordConv + 2x4 spatial strips
     + Stride-8 High-Res Front Skip (`front_wide` + `front_main` 21x28).
  4. 100% Pure End-to-End Neural Actuation (ZERO rules, ZERO simulator oracles) trained over
     longer temporal rollouts (seq_len=8) including Red->Green color-flip launch transitions.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from autopilot.fsd_v3_model import (
    CrossCameraAttentionBlock,
    EGO_STATE_DIM_V3,
    FSD_V3_CAMERAS,
    FSD_V3_IMG_SIZE,
    GRU_HIDDEN_DIM_V3,
    NUM_WAYPOINTS_V3,
    STEER_CLASS_ANCHORS_V3,
    encode_ego_state_v3,
)

FSD_V4_CAMERAS: tuple[str, ...] = FSD_V3_CAMERAS
FSD_V4_IMG_SIZE: tuple[int, int] = FSD_V3_IMG_SIZE
EGO_STATE_DIM_V4: int = EGO_STATE_DIM_V3
GRU_HIDDEN_DIM_V4: int = GRU_HIDDEN_DIM_V3
NUM_WAYPOINTS_V4: int = NUM_WAYPOINTS_V3

# Ego-centric 40m x 40m BEV grid: x in [-20, +20] (left..right), z in [-8, +32] (rear..ahead)
BEV_GRID_SIZE: int = 32
BEV_CHANNELS: int = 6
BEV_CHANNEL_NAMES: tuple[str, ...] = (
    "drivable_road",
    "curb_sidewalk",
    "double_yellow",
    "crosswalk",
    "vehicle",
    "pedestrian",
)
BEV_X_RANGE: tuple[float, float] = (-20.0, 20.0)
BEV_Z_RANGE: tuple[float, float] = (-8.0, 32.0)

encode_ego_state_v4 = encode_ego_state_v3


class TeslaFSDv4Model(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        dropout: float = 0.12,
        num_cameras: int = 8,
        with_aux_steer_cls: bool = True,
    ) -> None:
        super().__init__()
        self.num_cameras = num_cameras
        self.with_aux_steer_cls = with_aux_steer_cls

        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features  # [:4] -> [B*8, 24, 21, 28], [4:] -> [B*8, 576, 6, 7]

        # 1. Spatial-preserving CoordConv + learned 2x4 spatial strips per camera
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(576 + 2, 48, kernel_size=(3, 2), stride=(3, 2), padding=(0, 1), bias=False),
            nn.BatchNorm2d(48),
            nn.Hardswish(inplace=True),
        )
        cam_token_dim = 192
        self.cam_proj = nn.Sequential(
            nn.Linear(48 * 8, cam_token_dim),
            nn.LayerNorm(cam_token_dim),
            nn.Hardswish(inplace=True),
        )
        self.cam_pos_embed = nn.Parameter(torch.randn(1, num_cameras, cam_token_dim) * 0.02)

        # Deeper 2-layer 4-head 360-degree cross-camera Transformer
        self.cross_cam_attn1 = CrossCameraAttentionBlock(dim=cam_token_dim, num_heads=4, dropout=dropout)
        self.cross_cam_attn2 = CrossCameraAttentionBlock(dim=cam_token_dim, num_heads=4, dropout=dropout)

        self.vis_proj = nn.Sequential(
            nn.Linear(cam_token_dim * num_cameras, 384),
            nn.LayerNorm(384),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
        )

        # 2. Stride-8 high-res front skip (front_wide + front_main 21x28 -> 128-d)
        self.front_hires_conv = nn.Sequential(
            nn.Conv2d(48, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.Hardswish(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Hardswish(inplace=True),
        )
        self.front_hires_proj = nn.Sequential(
            nn.Linear(16 * 6 * 7, 128),
            nn.LayerNorm(128),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
        )

        # 3. Native-resolution Upper-Horizon Traffic-Light CNN on front_main[:, :, 8:88, :] (80x224)
        #    Preserves exact 4-8px red/yellow/green signal bulbs across all mast arms & corners!
        self.tl_crop_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),   # 40x112
            nn.BatchNorm2d(16),
            nn.Hardswish(inplace=True),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 20x56
            nn.BatchNorm2d(24),
            nn.Hardswish(inplace=True),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1, bias=False),  # 10x28
            nn.BatchNorm2d(32),
            nn.Hardswish(inplace=True),
            nn.Conv2d(32, 16, kernel_size=(5, 4), stride=(5, 4), padding=0, bias=False),  # 2x7 = 14
            nn.BatchNorm2d(16),
            nn.Hardswish(inplace=True),
        )
        self.tl_crop_proj = nn.Sequential(
            nn.Linear(16 * 2 * 7, 96),
            nn.LayerNorm(96),
            nn.Hardswish(inplace=True),
        )

        # 4. 14-dim coarse map & IMU encoder (ZERO obstacle or signal oracles)
        self.ego_proj = nn.Sequential(
            nn.Linear(EGO_STATE_DIM_V4, 96),
            nn.LayerNorm(96),
            nn.Hardswish(inplace=True),
            nn.Linear(96, 96),
            nn.LayerNorm(96),
            nn.Hardswish(inplace=True),
        )

        # 5. Recurrent 384-dim GRU temporal memory
        self.gru_cell = nn.GRUCell(384 + 128 + 96 + 96, GRU_HIDDEN_DIM_V4)
        self.head_norm = nn.LayerNorm(GRU_HIDDEN_DIM_V4)

        # 6. BEV World-Reconstruction Decoder (4x4 -> 8x8 -> 16x16 -> 32x32 x 6 channels)
        self.bev_seed = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM_V4 + 384, 64 * 4 * 4),
            nn.Hardswish(inplace=True),
        )
        self.bev_up1 = nn.Sequential(
            nn.ConvTranspose2d(64, 48, kernel_size=4, stride=2, padding=1, bias=False),  # 8x8
            nn.BatchNorm2d(48),
            nn.Hardswish(inplace=True),
        )
        self.bev_up2 = nn.Sequential(
            nn.ConvTranspose2d(48, 32, kernel_size=4, stride=2, padding=1, bias=False),  # 16x16
            nn.BatchNorm2d(32),
            nn.Hardswish(inplace=True),
        )
        self.bev_up3 = nn.Sequential(
            nn.ConvTranspose2d(32, 24, kernel_size=4, stride=2, padding=1, bias=False),  # 32x32
            nn.BatchNorm2d(24),
            nn.Hardswish(inplace=True),
            nn.Conv2d(24, BEV_CHANNELS, kernel_size=3, padding=1),
        )
        # Pool 16x16 BEV latent world state (4x4 spatial summary) back into driving heads!
        self.bev_to_policy = nn.Sequential(
            nn.Conv2d(32, 8, kernel_size=4, stride=4, padding=0, bias=False),  # 4x4 x 8 = 128
            nn.BatchNorm2d(8),
            nn.Hardswish(inplace=True),
        )

        # 7. Pure End-to-End Driving Heads (informed by GRU + High-Res Front + TL Crop + BEV World!)
        policy_in = GRU_HIDDEN_DIM_V4 + 128 + 96 + 128  # 736
        self.waypoint_head = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM_V4 + 128, 192),
            nn.Hardswish(inplace=True),
            nn.Linear(192, NUM_WAYPOINTS_V4 * 2),
        )
        self.speed_head = nn.Sequential(
            nn.Linear(policy_in, 128),
            nn.Hardswish(inplace=True),
            nn.Linear(128, 1),
        )
        self.hazard_head = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM_V4 + 128 + 128, 128),
            nn.Hardswish(inplace=True),
            nn.Linear(128, 1),
        )
        self.traffic_light_head = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM_V4 + 128 + 96, 128),
            nn.Hardswish(inplace=True),
            nn.Linear(128, 3),
        )
        self.control_head = nn.Sequential(
            nn.Linear(policy_in, 192),
            nn.Hardswish(inplace=True),
            nn.Linear(192, 3),
        )

        if with_aux_steer_cls:
            self.steer_cls_head = nn.Linear(GRU_HIDDEN_DIM_V4, 5)
            self.register_buffer("steer_anchors", torch.tensor(STEER_CLASS_ANCHORS_V3, dtype=torch.float32))
        else:
            self.steer_cls_head = None

        ys = torch.linspace(-1.0, 1.0, 6).view(1, 1, 6, 1).expand(1, 1, 6, 7)
        xs = torch.linspace(-1.0, 1.0, 7).view(1, 1, 1, 7).expand(1, 1, 6, 7)
        self.register_buffer("coord_grid_6x7", torch.cat([xs, ys], dim=1), persistent=False)

    def encode_step_with_aux(
        self,
        images: torch.Tensor,
        ego_state: torch.Tensor,
        hidden_in: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        b, n_cam, c, h, w = images.shape
        flat = images.reshape(b * n_cam, c, h, w)
        mid = self.features[:4](flat)   # [B*8, 24, 21, 28]
        fmap = self.features[4:](mid)   # [B*8, 576, 6, 7]

        # High-res stride-8 front skip (front_wide=0 + front_main=1)
        front_mid = mid.reshape(b, n_cam, 24, 21, 28)[:, :2].reshape(b, 48, 21, 28)
        front_hires = self.front_hires_proj(self.front_hires_conv(front_mid).flatten(1))  # [B, 128]

        # Native-resolution upper-horizon traffic-light crop on front_main (index 1)
        tl_band = images[:, 1, :, 8:88, :]  # [B, 3, 80, 224]
        tl_feat = self.tl_crop_proj(self.tl_crop_conv(tl_band).flatten(1))  # [B, 96]

        # CoordConv + 2x4 spatial strips + 2-layer 360° cross-camera attention
        coords = self.coord_grid_6x7.expand(b * n_cam, -1, -1, -1).to(dtype=fmap.dtype)
        sp = self.spatial_conv(torch.cat([fmap, coords], dim=1)).flatten(1)
        cam_tokens = self.cam_proj(sp).reshape(b, n_cam, -1) + self.cam_pos_embed[:, :n_cam, :]
        cam_tokens = self.cross_cam_attn1(cam_tokens)
        cam_tokens = self.cross_cam_attn2(cam_tokens)

        vis_feat = self.vis_proj(cam_tokens.reshape(b, -1))  # [B, 384]
        ego_feat = self.ego_proj(ego_state)                  # [B, 96]

        fused = torch.cat([vis_feat, front_hires, tl_feat, ego_feat], dim=-1)  # [B, 704]
        h_out = self.gru_cell(fused, hidden_in)                                # [B, 384]
        h_norm = self.head_norm(h_out)

        # Decode 32x32x6 Bird's-Eye-View World Occupancy purely from 8 cameras + GRU memory
        bev_z = self.bev_seed(torch.cat([h_norm, vis_feat], dim=-1)).reshape(b, 64, 4, 4)
        bev_8 = self.bev_up1(bev_z)
        bev_16 = self.bev_up2(bev_8)
        bev_logits = self.bev_up3(bev_16)                     # [B, 6, 32, 32]
        bev_ctx = self.bev_to_policy(bev_16).flatten(1)       # [B, 128]

        # Driving heads directly read from GRU + High-Res Front + TL Crop + Internal BEV World Model!
        policy_feat = torch.cat([h_norm, front_hires, tl_feat, bev_ctx], dim=-1)
        waypoints = self.waypoint_head(torch.cat([h_norm, bev_ctx], dim=-1)).reshape(b, NUM_WAYPOINTS_V4, 2)
        target_speed = torch.clamp(self.speed_head(policy_feat), min=0.0, max=14.0)
        hazard_logit = self.hazard_head(torch.cat([h_norm, front_hires, bev_ctx], dim=-1))
        tl_logits = self.traffic_light_head(torch.cat([h_norm, front_hires, tl_feat], dim=-1))
        raw_ctrl = self.control_head(policy_feat)
        controls = torch.cat(
            [torch.tanh(raw_ctrl[:, 0:1]), torch.sigmoid(raw_ctrl[:, 1:3])],
            dim=-1,
        )
        steer_logits = self.steer_cls_head(h_norm) if self.steer_cls_head is not None else None
        return waypoints, target_speed, hazard_logit, tl_logits, controls, bev_logits, h_out, steer_logits

    def forward(
        self,
        images: torch.Tensor,
        ego_state: torch.Tensor,
        hidden_in: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        wps, spd, haz, tl, ctrl, bev_logits, h_out, _ = self.encode_step_with_aux(images, ego_state, hidden_in)
        bev_occ = torch.sigmoid(bev_logits)
        return wps, spd, haz, tl, ctrl, bev_occ, h_out


def export_fsd_v4_onnx(
    model: TeslaFSDv4Model,
    out_dir: Path,
    prefix: str = "tesla_fsd_v4_8cam",
) -> dict[str, Any]:
    """Export TeslaFSDv4Model to FP32 + FP16 ONNX with embedded metadata and benchmark CPU latency."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / f"{prefix}_fp32.onnx"
    fp16_path = out_dir / f"{prefix}_fp16.onnx"

    model_cpu = model.to("cpu").eval()
    n_cam = model_cpu.num_cameras
    dummy_imgs = torch.randn(1, n_cam, 3, FSD_V4_IMG_SIZE[0], FSD_V4_IMG_SIZE[1], dtype=torch.float32)
    dummy_ego = torch.zeros(1, EGO_STATE_DIM_V4, dtype=torch.float32)
    dummy_h = torch.zeros(1, GRU_HIDDEN_DIM_V4, dtype=torch.float32)

    with torch.no_grad():
        pt_out = model_cpu(dummy_imgs, dummy_ego, dummy_h)

    torch.onnx.export(
        model_cpu,
        (dummy_imgs, dummy_ego, dummy_h),
        str(fp32_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["images", "ego_state", "hidden_in"],
        output_names=[
            "waypoints",
            "target_speed",
            "hazard_logit",
            "traffic_light_logits",
            "controls",
            "bev_occ",
            "hidden_out",
        ],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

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

    om.producer_name = "tesla-fsd-distill (Pritesh Bhavsar / pri-te-sh)"
    om.producer_version = "4.0.0"
    om.domain = "com.priteshbhavsar.tesla_fsd_distill"
    om.doc_string = (
        "Tesla FSD v4.0 Neural World-Reconstruction (BEV 6x32x32 Occupancy) + Native Upper-Horizon Traffic-Light "
        "Crop + Pure End-to-End 8-Camera Spatial-Attention Driving Model. Research use only."
    )
    for k, v in (
        ("author", "Pritesh Bhavsar (@pri-te-sh)"),
        ("repository", "https://github.com/pri-te-sh/tesla-fsd-distill"),
        ("homepage", "https://pri-te-sh.github.io/tesla-fsd-distill/"),
        ("model_version", "FSD v4.0 Neural World View (Pure E2E)"),
        ("cameras", ",".join(FSD_V4_CAMERAS)),
        ("bev_channels", ",".join(BEV_CHANNEL_NAMES)),
        ("bev_extent_m", "x=[-20,20],z=[-8,32],grid=32x32"),
        ("license", "CC-BY-NC-SA-4.0 (weights) / MIT (code)"),
    ):
        entry = om.metadata_props.add()
        entry.key = k
        entry.value = v
    onnx.save(om, str(fp16_path))

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    feed = {"images": dummy_imgs.numpy(), "ego_state": dummy_ego.numpy(), "hidden_in": dummy_h.numpy()}
    ort_out = sess_fp32.run(None, feed)
    max_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt_out, ort_out))

    sess_fp16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    for _ in range(5):
        sess_fp16.run(None, feed)
    times_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        sess_fp16.run(None, feed)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med_ms = float(np.median(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))

    return {
        "fp32_file": str(fp32_path),
        "fp16_file": str(fp16_path),
        "fp16_size_mb": round(fp16_path.stat().st_size / (1024 * 1024), 2),
        "pytorch_onnx_max_diff": round(max_diff, 7),
        "cpu_median_ms": round(med_ms, 2),
        "cpu_p95_ms": round(p95_ms, 2),
        "cpu_fps": round(1000.0 / max(med_ms, 0.1), 1),
    }


if __name__ == "__main__":
    m = TeslaFSDv4Model(pretrained=False, num_cameras=8)
    n_p = sum(p.numel() for p in m.parameters())
    print(f"TeslaFSDv4Model params: {n_p:,}")
    res = export_fsd_v4_onnx(m, Path("/tmp/fsd_v4_smoke"))
    print("ONNX smoke test:", res)
