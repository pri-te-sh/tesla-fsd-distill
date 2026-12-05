"""Fast vectorized ego-frame [6, 32, 32] Bird's-Eye-View (BEV) World Rasterizer for Midtown Manhattan.

Pre-rasterizes the static NYC Open Data Midtown GIS (`manhattan_midtown.json`) ONCE at 0.5 m/px into
a compact 4-channel global lookup map:
  0: drivable_road
  1: curb_sidewalk (curb edge & sidewalk apron immediately bordering roadway)
  2: double_yellow (two-way street centerlines, `oneway == 0`)
  3: crosswalk     (signalized intersection zebra crosswalk zones)

Then for any frame `(ego_pos, ego_fwd, nearby_vehicles, nearby_peds)`, samples the exact ego-oriented
40m x 40m grid (`x in [-20, +20]` left..right, `z in [-8, +32]` rear..ahead) and splats dynamic
vehicles (ch 4) and pedestrians (ch 5) in < 0.1 ms per frame!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from autopilot.fsd_v4_model import BEV_CHANNELS, BEV_GRID_SIZE, BEV_X_RANGE, BEV_Z_RANGE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GIS_PATH = PROJECT_ROOT / "sim/godot_tesla_world/assets/gis/manhattan_midtown.json"


class MidtownBEVRasterizer:
    """Vectorized 0.5 m/px static GIS + dynamic vehicle/pedestrian BEV occupancy generator."""

    def __init__(self, gis_path: Path = DEFAULT_GIS_PATH, res_m: float = 0.5) -> None:
        self.res_m = res_m
        data = json.loads(gis_path.read_text(encoding="utf-8"))
        nodes = data["nodes"]
        edges = data["edges"]

        xs = [float(n["x"]) for n in nodes]
        zs = [float(n["z"]) for n in nodes]
        self.min_x = math.floor(min(xs) - 60.0)
        self.max_x = math.ceil(max(xs) + 60.0)
        self.min_z = math.floor(min(zs) - 60.0)
        self.max_z = math.ceil(max(zs) + 60.0)
        self.map_w = int(round((self.max_x - self.min_x) / res_m))
        self.map_h = int(round((self.max_z - self.min_z) / res_m))

        def to_px(wx: float, wz: float) -> tuple[float, float]:
            return ((wx - self.min_x) / res_m, (wz - self.min_z) / res_m)

        road_im = Image.new("L", (self.map_w, self.map_h), 0)
        wide_im = Image.new("L", (self.map_w, self.map_h), 0)
        dyel_im = Image.new("L", (self.map_w, self.map_h), 0)
        cwk_im = Image.new("L", (self.map_w, self.map_h), 0)

        d_road = ImageDraw.Draw(road_im)
        d_wide = ImageDraw.Draw(wide_im)
        d_dyel = ImageDraw.Draw(dyel_im)
        d_cwk = ImageDraw.Draw(cwk_im)

        # Compute per-node intersection pad radius (matches manhattan_graph.gd)
        node_pad_r = [7.0] * len(nodes)
        for ed in edges:
            w = float(ed["width_m"])
            pr = max(6.0, w * 0.62)
            node_pad_r[int(ed["u"])] = max(node_pad_r[int(ed["u"])], pr)
            node_pad_r[int(ed["v"])] = max(node_pad_r[int(ed["v"])], pr)

        # 1. Draw all street ribbons & two-way double-yellow centerlines
        for ed in edges:
            pts = ed["pts"]
            if len(pts) < 2:
                continue
            px_pts = [to_px(float(p[0]), float(p[1])) for p in pts]
            w_m = float(ed["width_m"])
            w_px = max(2, int(round(w_m / res_m)))
            curb_px = max(w_px + 6, int(round((w_m + 5.6) / res_m)))
            d_road.line(px_pts, fill=255, width=w_px, joint="curve")
            d_wide.line(px_pts, fill=255, width=curb_px, joint="curve")
            if int(ed["oneway"]) == 0:
                # 1.5m bold centerline so 1.25m BEV cells always capture double-yellow cleanly
                d_dyel.line(px_pts, fill=255, width=max(3, int(round(1.6 / res_m))), joint="curve")

        # 2. Draw intersection asphalt pads & signalized crosswalk bands
        for n in nodes:
            nid = int(n["id"])
            cx, cz = to_px(float(n["x"]), float(n["z"]))
            r_px = node_pad_r[nid] / res_m
            r_curb = (node_pad_r[nid] + 2.8) / res_m
            d_road.ellipse((cx - r_px, cz - r_px, cx + r_px, cz + r_px), fill=255)
            d_wide.ellipse((cx - r_curb, cz - r_curb, cx + r_curb, cz + r_curb), fill=255)

        for ed in edges:
            u, v = int(ed["u"]), int(ed["v"])
            pu = (float(nodes[u]["x"]), float(nodes[u]["z"]))
            pv = (float(nodes[v]["x"]), float(nodes[v]["z"]))
            dx, dz = pv[0] - pu[0], pv[1] - pu[1]
            seg_l = math.hypot(dx, dz)
            if seg_l < 18.0:
                continue
            ux, uz = dx / seg_l, dz / seg_l
            rx, rz = -uz, ux
            half_w = float(ed["width_m"]) * 0.48
            cw_w_px = max(3, int(round(3.0 / res_m)))
            for nid, base_p, sgn in ((u, pu, 1.0), (v, pv, -1.0)):
                if not bool(nodes[nid].get("signal", False)):
                    continue
                cw_d = min(node_pad_r[nid] + 1.5, seg_l * 0.35)
                mx = base_p[0] + ux * sgn * cw_d
                mz = base_p[1] + uz * sgn * cw_d
                p_l = to_px(mx - rx * half_w, mz - rz * half_w)
                p_r = to_px(mx + rx * half_w, mz + rz * half_w)
                d_cwk.line([p_l, p_r], fill=255, width=cw_w_px)

        road_arr = (np.asarray(road_im, dtype=np.uint8) > 127)
        wide_arr = (np.asarray(wide_im, dtype=np.uint8) > 127)
        curb_arr = wide_arr & (~road_arr)
        dyel_arr = (np.asarray(dyel_im, dtype=np.uint8) > 127)
        cwk_arr = (np.asarray(cwk_im, dtype=np.uint8) > 127) & road_arr

        # Compact [4, H, W] uint8 lookup (0 or 1)
        self.static_map = np.stack([road_arr, curb_arr, dyel_arr, cwk_arr], axis=0).astype(np.uint8)

        # Precompute ego-grid cell centers [32, 32]
        x_min, x_max = BEV_X_RANGE
        z_min, z_max = BEV_Z_RANGE
        xs_1d = np.linspace(x_min + (x_max - x_min) / (2 * BEV_GRID_SIZE), x_max - (x_max - x_min) / (2 * BEV_GRID_SIZE), BEV_GRID_SIZE, dtype=np.float32)
        zs_1d = np.linspace(z_max - (z_max - z_min) / (2 * BEV_GRID_SIZE), z_min + (z_max - z_min) / (2 * BEV_GRID_SIZE), BEV_GRID_SIZE, dtype=np.float32)
        self.grid_x, self.grid_z = np.meshgrid(xs_1d, zs_1d)  # [32, 32], row 0 = +32m ahead, col 0 = -20m left

    def rasterize(
        self,
        ego_x: float,
        ego_z: float,
        ego_yaw: float,
        nearby_vehicles: list[list[float]] | None = None,
        nearby_peds: list[list[float]] | None = None,
    ) -> np.ndarray:
        """Return float32 [6, 32, 32] BEV occupancy tensor in [0, 1]."""
        fx = math.sin(ego_yaw)
        fz = math.cos(ego_yaw)
        rx = -fz
        rz = fx

        wx = ego_x + self.grid_x * rx + self.grid_z * fx
        wz = ego_z + self.grid_x * rz + self.grid_z * fz

        px = np.clip(np.rint((wx - self.min_x) / self.res_m).astype(np.int32), 0, self.map_w - 1)
        pz = np.clip(np.rint((wz - self.min_z) / self.res_m).astype(np.int32), 0, self.map_h - 1)

        out = np.zeros((BEV_CHANNELS, BEV_GRID_SIZE, BEV_GRID_SIZE), dtype=np.float32)
        out[:4] = self.static_map[:, pz, px].astype(np.float32)

        # Channel 4: Dynamic Vehicles (oriented boxes in ego frame: [dx_right, dz_fwd, yaw_rel, half_w, half_l])
        if nearby_vehicles:
            veh_layer = out[4]
            for v in nearby_vehicles:
                vx, vz = float(v[0]), float(v[1])
                if vx < -23.0 or vx > 23.0 or vz < -11.0 or vz > 35.0:
                    continue
                vyaw = float(v[2]) if len(v) > 2 else 0.0
                hw = max(1.05, float(v[3]) if len(v) > 3 else 1.0)
                hl = max(2.2, float(v[4]) if len(v) > 4 else 2.4)
                dx = self.grid_x - vx
                dz = self.grid_z - vz
                c, s = math.cos(vyaw), math.sin(vyaw)
                # Rotate into vehicle local frame
                lx = dx * c - dz * s
                lz = dx * s + dz * c
                inside = (np.abs(lx) <= hw + 0.35) & (np.abs(lz) <= hl + 0.35)
                veh_layer[inside] = 1.0

        # Channel 5: Dynamic Pedestrians (Gaussian splat radius ~1.25m in ego frame: [dx_right, dz_fwd])
        if nearby_peds:
            ped_layer = out[5]
            for p in nearby_peds:
                px_e, pz_e = float(p[0]), float(p[1])
                if px_e < -22.0 or px_e > 22.0 or pz_e < -10.0 or pz_e > 34.0:
                    continue
                d2 = (self.grid_x - px_e) ** 2 + (self.grid_z - pz_e) ** 2
                blob = np.exp(-d2 / (2.0 * 0.95 * 0.95))
                np.maximum(ped_layer, np.where(blob >= 0.25, blob, 0.0), out=ped_layer)

        return out


def render_bev_preview(bev: np.ndarray, size: int = 256) -> Image.Image:
    """Render a crisp Team-Blue Tesla-style preview image from a [6, 32, 32] BEV tensor."""
    h, w = bev.shape[1], bev.shape[2]
    rgb = np.full((h, w, 3), (8, 13, 22), dtype=np.float32)
    # 0: Road (deep slate-blue)
    r0 = bev[0][..., None]
    rgb = rgb * (1.0 - r0) + np.array([28, 42, 62], dtype=np.float32) * r0
    # 1: Curb / Sidewalk (cool steel border)
    r1 = bev[1][..., None]
    rgb = rgb * (1.0 - r1 * 0.85) + np.array([78, 106, 140], dtype=np.float32) * (r1 * 0.85)
    # 3: Crosswalk (bright white)
    r3 = bev[3][..., None]
    rgb = rgb * (1.0 - r3 * 0.85) + np.array([210, 226, 245], dtype=np.float32) * (r3 * 0.85)
    # 2: Double-yellow centerline
    r2 = bev[2][..., None]
    rgb = rgb * (1.0 - r2 * 0.95) + np.array([245, 198, 36], dtype=np.float32) * (r2 * 0.95)
    # 4: Vehicles (electric Team-Blue / cyan)
    r4 = bev[4][..., None]
    rgb = rgb * (1.0 - r4 * 0.95) + np.array([34, 184, 245], dtype=np.float32) * (r4 * 0.95)
    # 5: Pedestrians (amber-coral)
    r5 = bev[5][..., None]
    rgb = rgb * (1.0 - r5 * 0.95) + np.array([255, 108, 64], dtype=np.float32) * (r5 * 0.95)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST)
    return im


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    rast = MidtownBEVRasterizer()
    print(f"Initialized MidtownBEVRasterizer ({rast.map_w}x{rast.map_h}) in {time.perf_counter()-t0:.2f}s")
    g = json.loads(DEFAULT_GIS_PATH.read_text())
    poi = next(p for p in g["pois"] if p["id"] == "bryant_park")
    n0 = g["nodes"][poi["node_id"]]
    t1 = time.perf_counter()
    for _ in range(100):
        bev = rast.rasterize(
            float(n0["x"]),
            float(n0["z"]),
            0.52,
            nearby_vehicles=[[0.0, 12.0, 0.0, 1.0, 2.4], [-3.8, 18.0, 3.14, 1.1, 4.5]],
            nearby_peds=[[2.5, 9.0], [-1.5, 14.0]],
        )
    print(f"100 BEV rasterizations: {(time.perf_counter()-t1)*10:.2f} ms/frame | shape={bev.shape} | road_cov={bev[0].mean()*100:.1f}%")
    render_bev_preview(bev, 256).save("/tmp/bev_gt_test.png")
    print("Saved preview -> /tmp/bev_gt_test.png")
