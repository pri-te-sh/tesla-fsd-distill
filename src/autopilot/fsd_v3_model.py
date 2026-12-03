"""Tesla FSD v3.0: Spatial-Preserving, Cross-Camera Attention, End-to-End Neural Autonomy Model.

Key architectural breakthroughs over FSD v2.x:
  1. NO AdaptiveAvgPool2d(1,1) blindness! Uses explicit 2D CoordConv (normalized x,y pixel grids)
     + 1x1 channel compression + 2x4 Spatial Grid Pooling (Near/Far x Far-Left/Left/Right/Far-Right)
     so EVERY camera retains exact horizontal & depth geometry of curbs, double-yellow lines,
     crosswalks, poles, and pedestrians.
  2. 8-Camera Cross-Camera Multi-Head Self-Attention (4 heads) with learned camera-pose embeddings
     for genuine 360-degree surround spatial reasoning.
  3. Tesla-Style 14-Dim Navigation Map Conditioning (IMU + turn command + distance-to-turn +
     pre-turn lane-change cue + two-way road metadata + coarse GPS route lookahead), with ZERO
     oracle obstacle or traffic-light inputs.
  4. True End-to-End Output Heads:
       - `waypoints` [B, 8, 2]: predicted ego trajectory ribbon
       - `target_speed` [B, 1]: predicted target speed (m/s)
       - `hazard_logit` [B, 1]: physical obstacle hazard (pedestrians / vehicles / curb blockages)
       - `traffic_light_logits` [B, 3]: vision-only traffic signal perception (0=Green/None, 1=Yellow, 2=Red)
       - `controls` [B, 3]: direct end-to-end neural actuation [steer, throttle, brake]
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

FSD_V3_CAMERAS: tuple[str, ...] = (
    "front_wide",
    "front_main",
    "front_bumper",
    "left_pillar",
    "right_pillar",
    "left_repeater",
    "right_repeater",
    "rear",
)
FSD_V3_IMG_SIZE: tuple[int, int] = (168, 224)  # (H, W)
NUM_WAYPOINTS_V3: int = 8
EGO_STATE_DIM_V3: int = 14
GRU_HIDDEN_DIM_V3: int = 384
STEER_CLASS_ANCHORS_V3: tuple[float, ...] = (-0.52, -0.16, 0.0, 0.16, 0.52)


def encode_ego_state_v3(
    speed_kmh: float,
    prev_steer: float,
    yaw_rate_dps: float,
    nav_cmd: int,
    dist_to_turn_m: float = 60.0,
    lane_change_dir: int = 0,
    is_two_way: bool = False,
    gps_dx_10m: float = 0.0,
    gps_dz_10m: float = 10.0,
    gps_dx_25m: float = 0.0,
    gps_dz_25m: float = 25.0,
) -> list[float]:
    """Encode 14-dim Tesla-style IMU + coarse map navigation state (ZERO oracle obstacles/lights!)."""
    d_turn_norm = max(0.0, min(1.0, float(dist_to_turn_m) / 60.0))
    return [
        max(-0.5, min(1.5, float(speed_kmh) / 60.0)),
        max(-1.0, min(1.0, float(prev_steer))),
        max(-2.0, min(2.0, float(yaw_rate_dps) / 45.0)),
        1.0 if nav_cmd < 0 else 0.0,
        1.0 if nav_cmd == 0 else 0.0,
        1.0 if nav_cmd > 0 else 0.0,
        d_turn_norm,
        1.0 if lane_change_dir < 0 else 0.0,
        1.0 if lane_change_dir > 0 else 0.0,
        1.0 if is_two_way else 0.0,
        max(-2.0, min(2.0, float(gps_dx_10m) / 10.0)),
        max(-0.5, min(2.0, float(gps_dz_10m) / 15.0)),
        max(-2.0, min(2.0, float(gps_dx_25m) / 20.0)),
        max(-0.5, min(2.0, float(gps_dz_25m) / 30.0)),
    ]


class CrossCameraAttentionBlock(nn.Module):
    """Lightweight 4-head pre-norm Transformer block fusing all 8 surround cameras in 360 degrees."""

    def __init__(self, dim: int = 192, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.Hardswish(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N_cam, D] — pure matmul attention (100% ONNX opset-17 + FP16 clean!)
        b, n, d = x.shape
        h_in = self.norm1(x)
        qkv = self.qkv(h_in).reshape(b, n, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, N, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class TeslaFSDv3Model(nn.Module):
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
        self.features = backbone.features  # Output on 168x224: [B*8, 576, 6, 7]

        # Spatial-preserving CoordConv + learned 2x4 spatial compression (6x7 -> 2x4: Near/Far x 4 horizontal strips!)
        # Uses pure Conv2d (100% ONNX-native, zero AdaptiveAvgPool2d shape constraints!)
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
        self.cross_cam_attn = CrossCameraAttentionBlock(dim=cam_token_dim, num_heads=4, dropout=dropout)

        self.vis_proj = nn.Sequential(
            nn.Linear(cam_token_dim * num_cameras, 384),
            nn.LayerNorm(384),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
        )
        # High-resolution stride-8 (21x28) skip branch on front_wide + front_main (4x sharper traffic lights, peds & curbs!)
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
        self.ego_proj = nn.Sequential(
            nn.Linear(EGO_STATE_DIM_V3, 96),
            nn.LayerNorm(96),
            nn.Hardswish(inplace=True),
            nn.Linear(96, 96),
            nn.LayerNorm(96),
            nn.Hardswish(inplace=True),
        )
        self.gru_cell = nn.GRUCell(384 + 128 + 96, GRU_HIDDEN_DIM_V3)
        self.head_norm = nn.LayerNorm(GRU_HIDDEN_DIM_V3)

        # Multi-task End-to-End Heads
        self.waypoint_head = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM_V3, 192),
            nn.Hardswish(inplace=True),
            nn.Linear(192, NUM_WAYPOINTS_V3 * 2),
        )
        self.speed_head = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM_V3, 96),
            nn.Hardswish(inplace=True),
            nn.Linear(96, 1),
        )
        self.hazard_head = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM_V3 + 128, 96),
            nn.Hardswish(inplace=True),
            nn.Linear(96, 1),
        )
        # Vision-only Traffic Light Head (direct high-res front skip + GRU): 0=Green/Clear, 1=Yellow, 2=Red
        self.traffic_light_head = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM_V3 + 128, 96),
            nn.Hardswish(inplace=True),
            nn.Linear(96, 3),
        )
        # Direct End-to-End Neural Actuation Head: [steer, throttle, brake]
        self.control_head = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM_V3 + 128, 160),
            nn.Hardswish(inplace=True),
            nn.Linear(160, 3),
        )

        if with_aux_steer_cls:
            self.steer_cls_head = nn.Linear(GRU_HIDDEN_DIM_V3, 5)
            self.register_buffer(
                "steer_anchors",
                torch.tensor(STEER_CLASS_ANCHORS_V3, dtype=torch.float32),
            )
        else:
            self.steer_cls_head = None

        # Precompute fixed CoordConv grid for 168x224 feature map size (6x7) — ONNX-friendly constant buffer!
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
        torch.Tensor | None,
    ]:
        b, n_cam, c, h, w = images.shape
        flat = images.reshape(b * n_cam, c, h, w)
        mid = self.features[:4](flat)  # [B*8, 24, 21, 28] stride-8 high-res features
        fmap = self.features[4:](mid)  # [B*8, 576, 6, 7]

        # Stride-8 high-res front skip (front_wide + front_main) for crisp traffic lights, peds & lane curbs
        front_mid = mid.reshape(b, n_cam, 24, 21, 28)[:, :2].reshape(b, 48, 21, 28)
        front_hires = self.front_hires_proj(self.front_hires_conv(front_mid).flatten(1))  # [B, 128]

        coords = self.coord_grid_6x7.expand(b * n_cam, -1, -1, -1).to(dtype=fmap.dtype)
        sp = self.spatial_conv(torch.cat([fmap, coords], dim=1)).flatten(1)  # [B*8, 48*2*4 = 384]
        cam_tokens = self.cam_proj(sp).reshape(b, n_cam, -1)      # [B, 8, 192]
        cam_tokens = cam_tokens + self.cam_pos_embed[:, :n_cam, :]
        cam_tokens = self.cross_cam_attn(cam_tokens)              # [B, 8, 192]

        vis_feat = self.vis_proj(cam_tokens.reshape(b, -1))       # [B, 384]
        ego_feat = self.ego_proj(ego_state)                       # [B, 96]

        fused = torch.cat([vis_feat, front_hires, ego_feat], dim=-1)  # [B, 608]
        h_out = self.gru_cell(fused, hidden_in)                       # [B, 384]
        h_norm = self.head_norm(h_out)
        h_front = torch.cat([h_norm, front_hires], dim=-1)            # [B, 512]

        waypoints = self.waypoint_head(h_norm).reshape(b, NUM_WAYPOINTS_V3, 2)
        target_speed = torch.clamp(self.speed_head(h_norm), min=0.0, max=14.0)
        hazard_logit = self.hazard_head(h_front)
        tl_logits = self.traffic_light_head(h_front)
        raw_ctrl = self.control_head(h_front)
        controls = torch.cat(
            [torch.tanh(raw_ctrl[:, 0:1]), torch.sigmoid(raw_ctrl[:, 1:3])],
            dim=-1,
        )
        steer_logits = self.steer_cls_head(h_norm) if self.steer_cls_head is not None else None
        return waypoints, target_speed, hazard_logit, tl_logits, controls, h_out, steer_logits

    def forward(
        self,
        images: torch.Tensor,
        ego_state: torch.Tensor,
        hidden_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wps, spd, haz, tl, ctrl, h_out, _ = self.encode_step_with_aux(images, ego_state, hidden_in)
        return wps, spd, haz, tl, ctrl, h_out


def export_fsd_v3_onnx(
    model: TeslaFSDv3Model,
    out_dir: Path,
    prefix: str = "tesla_fsd_v3_8cam",
) -> dict[str, Any]:
    """Export TeslaFSDv3Model to FP32 + FP16 ONNX and verify numerical match & CPU latency."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / f"{prefix}_fp32.onnx"
    fp16_path = out_dir / f"{prefix}_fp16.onnx"

    model_cpu = model.to("cpu").eval()
    n_cam = model_cpu.num_cameras
    dummy_imgs = torch.randn(1, n_cam, 3, FSD_V3_IMG_SIZE[0], FSD_V3_IMG_SIZE[1], dtype=torch.float32)
    dummy_ego = torch.zeros(1, EGO_STATE_DIM_V3, dtype=torch.float32)
    dummy_h = torch.zeros(1, GRU_HIDDEN_DIM_V3, dtype=torch.float32)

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
        output_names=["waypoints", "target_speed", "hazard_logit", "traffic_light_logits", "controls", "hidden_out"],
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
    om.producer_version = "3.0.0"
    om.domain = "com.priteshbhavsar.tesla_fsd_distill"
    om.doc_string = (
        "Tesla FSD v3.0 Pure End-to-End 8-Camera Spatial-Attention Neural Driving Model "
        "(zero rule-based overrides or oracle signal flags). Research use only."
    )
    for k, v in (
        ("author", "Pritesh Bhavsar (@pri-te-sh)"),
        ("repository", "https://github.com/pri-te-sh/tesla-fsd-distill"),
        ("homepage", "https://pri-te-sh.github.io/tesla-fsd-distill/"),
        ("model_version", "FSD v3.0 Pure End-to-End Neural"),
        ("cameras", ",".join(FSD_V3_CAMERAS)),
        ("license", "CC-BY-NC-SA-4.0 (weights) / MIT (code)"),
    ):
        entry = om.metadata_props.add()
        entry.key = k
        entry.value = v
    onnx.save(om, str(fp16_path))

    # Numerical check on FP32 + CPU benchmark on FP16
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    feed = {
        "images": dummy_imgs.numpy(),
        "ego_state": dummy_ego.numpy(),
        "hidden_in": dummy_h.numpy(),
    }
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
    m = TeslaFSDv3Model(pretrained=False, num_cameras=8)
    n_p = sum(p.numel() for p in m.parameters())
    print(f"TeslaFSDv3Model params: {n_p:,}")
    res = export_fsd_v3_onnx(m, Path("/tmp/fsd_v3_smoke"))
    print("ONNX smoke test:", res)
