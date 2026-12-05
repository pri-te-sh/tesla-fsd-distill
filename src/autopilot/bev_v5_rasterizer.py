"""FSD v5.0 48x48 Ground-Truth BEV World + White Lanes + Animals + Motion Forecasting Rasterizer.

Pre-rasterizes Midtown Manhattan GIS geometry once at 0.35 m/px into a static 5-channel world map
and samples ego-oriented [12, 48, 48] float32 targets covering 40m x 40m (x in [-20, 20], z in [-8, 32],
0.833 m/cell) in < 0.08 ms/frame:

  Static & Dynamic World Channels (0..7, in [0, 1]):
    ch 0: drivable_road          (asphalt surface)
    ch 1: curb_sidewalk          (crisp road-to-sidewalk boundary)
    ch 2: double_yellow          (two-way road center divider)
    ch 3: white_lane_lines       (exact +/-0.25*w 2-way & +/-w/6 1-way dashed white dividers!)
    ch 4: crosswalk              (painted zebra crosswalk bars)
    ch 5: vehicle                (oriented cars/taxis/buses NOW at t = 0)
    ch 6: pedestrian             (walking/standing humans NOW at t = 0)
    ch 7: animal                 (street dogs / animals NOW at t = 0)

  Motion Forecasting Channels (8..9, in [0, 1]):
    ch 8: future_vehicle_1_5s    (predicted vehicle occupancy at t = +1.5s + 0.75s sweep)
    ch 9: future_ped_animal_1_5s (predicted pedestrian & animal occupancy at t = +1.5s + 0.75s)

  Actor Velocity Field (10..11, in [-1, 1], normalized by VEL_NORM_MPS = 15.0 m/s):
    ch 10: vel_x_right           (lateral velocity vx_right / 15.0 at occupied actor cells)
    ch 11: vel_z_fwd             (longitudinal velocity vz_fwd / 15.0 at occupied actor cells)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GIS_PATH = PROJECT_ROOT / "sim/godot_tesla_world/assets/gis/manhattan_midtown.json"

BEV_V5_GRID_SIZE = 48
BEV_V5_CHANNELS = 12
BEV_V5_X_RANGE = (-20.0, 20.0)
BEV_V5_Z_RANGE = (-8.0, 32.0)
VEL_NORM_MPS = 15.0

BEV_V5_CHANNEL_NAMES: tuple[str, ...] = (
    "drivable_road",
    "curb_sidewalk",
    "double_yellow",
    "white_lane_lines",
    "crosswalk",
    "vehicle",
    "pedestrian",
    "animal",
    "future_vehicle_1_5s",
    "future_ped_animal_1_5s",
    "vel_x_right",
    "vel_z_fwd",
)

# Upper-horizon traffic-light heatmap resolution (matches 80x224 stride-8 CNN output)
TL_HM_H = 20
TL_HM_W = 56
TL_BAND_Y0 = 8.0 / 168.0
TL_BAND_Y1 = 88.0 / 168.0


def _offset_polyline(pts: list[tuple[float, float]], offset_m: float) -> list[tuple[float, float]]:
    """Shift a 2D polyline laterally by `offset_m` along its right-hand normal (-dz, dx)."""
    out: list[tuple[float, float]] = []
    n = len(pts)
    for i in range(n):
        if i < n - 1:
            dx = pts[i + 1][0] - pts[i][0]
            dz = pts[i + 1][1] - pts[i][1]
        else:
            dx = pts[i][0] - pts[i - 1][0]
            dz = pts[i][1] - pts[i - 1][1]
        seg = math.hypot(dx, dz)
        if seg < 1e-4:
            rx, rz = 1.0, 0.0
        else:
            dx /= seg
            dz /= seg
            rx, rz = -dz, dx
        out.append((pts[i][0] + rx * offset_m, pts[i][1] + rz * offset_m))
    return out


class MidtownBEVv5Rasterizer:
    """High-resolution 48x48 Midtown BEV world + white-lane + velocity + +1.5s future motion rasterizer."""

    def __init__(self, gis_path: Path = DEFAULT_GIS_PATH, res_m: float = 0.35) -> None:
        self.res_m = res_m
        data = json.loads(gis_path.read_text(encoding="utf-8"))
        nodes = data["nodes"]
        edges = data["edges"]

        xs = [float(n["x"]) for n in nodes]
        zs = [float(n["z"]) for n in nodes]
        pad = 64.0
        self.min_x = min(xs) - pad
        self.min_z = min(zs) - pad
        self.max_x = max(xs) + pad
        self.max_z = max(zs) + pad
        self.map_w = int(math.ceil((self.max_x - self.min_x) / res_m))
        self.map_h = int(math.ceil((self.max_z - self.min_z) / res_m))

        road_im = Image.new("L", (self.map_w, self.map_h), 0)
        curb_outer_im = Image.new("L", (self.map_w, self.map_h), 0)
        dyel_im = Image.new("L", (self.map_w, self.map_h), 0)
        wlane_im = Image.new("L", (self.map_w, self.map_h), 0)
        cwk_im = Image.new("L", (self.map_w, self.map_h), 0)

        d_road = ImageDraw.Draw(road_im)
        d_outer = ImageDraw.Draw(curb_outer_im)
        d_dyel = ImageDraw.Draw(dyel_im)
        d_wlane = ImageDraw.Draw(wlane_im)
        d_cwk = ImageDraw.Draw(cwk_im)

        def to_px(x: float, z: float) -> tuple[float, float]:
            return ((x - self.min_x) / res_m, (z - self.min_z) / res_m)

        # Compute node pad radii for intersection boxes & crosswalks
        node_r = [7.5] * len(nodes)
        for ed in edges:
            w = float(ed.get("width_m", 10.0))
            u, v = int(ed["u"]), int(ed["v"])
            node_r[u] = max(node_r[u], w * 0.56)
            node_r[v] = max(node_r[v], w * 0.56)

        # 1. Roadway, Curb, Double-Yellow & White Dashed Lane Dividers
        for ed in edges:
            pts_raw = [(float(p[0]), float(p[1])) for p in ed["pts"]]
            if len(pts_raw) < 2:
                continue
            pts_px = [to_px(x, z) for x, z in pts_raw]
            w_m = float(ed.get("width_m", 10.0))
            oneway = int(ed.get("oneway", 0))
            w_px = max(4, int(round(w_m / res_m)))
            curb_px = w_px + max(6, int(round(2.4 / res_m)))
            d_road.line(pts_px, fill=255, width=w_px, joint="curve")
            d_outer.line(pts_px, fill=255, width=curb_px, joint="curve")

            line_w = max(2, int(round(0.75 / res_m)))
            if oneway == 0:
                # Two-way: golden double-yellow at 0.0, white dashed lane dividers at +/-0.25*w (if wide)
                d_dyel.line(pts_px, fill=255, width=max(2, int(round(0.85 / res_m))))
                if w_m >= 11.2:
                    for off in (-0.25 * w_m, 0.25 * w_m):
                        sh = [to_px(x, z) for x, z in _offset_polyline(pts_raw, off)]
                        d_wlane.line(sh, fill=255, width=line_w)
            else:
                # One-way avenue: white dashed lane dividers at +/-w/6 (matches manhattan_graph.gd!)
                if w_m >= 11.0:
                    for off in (-w_m / 6.0, w_m / 6.0):
                        sh = [to_px(x, z) for x, z in _offset_polyline(pts_raw, off)]
                        d_wlane.line(sh, fill=255, width=line_w)
                elif w_m >= 8.2:
                    # 2-lane one-way crosstown street: single white lane divider at 0.0
                    d_wlane.line(pts_px, fill=255, width=line_w)

        # 2. Intersection pads & crosswalk bars (clear white/yellow lines inside intersection boxes!)
        cwk_w_px = max(4, int(round(2.8 / res_m)))
        for idx, n in enumerate(nodes):
            cx, cz = float(n["x"]), float(n["z"])
            r_m = node_r[idx]
            px, pz = to_px(cx, cz)
            r_px = r_m / res_m
            r_out = (r_m + 1.2) / res_m
            d_road.ellipse((px - r_px, pz - r_px, px + r_px, pz + r_px), fill=255)
            d_outer.ellipse((px - r_out, pz - r_out, px + r_out, pz + r_out), fill=255)
            # Clear painted lane lines inside the intersection box itself (authentic NYC intersections!)
            r_clr = (r_m * 0.86) / res_m
            d_dyel.ellipse((px - r_clr, pz - r_clr, px + r_clr, pz + r_clr), fill=0)
            d_wlane.ellipse((px - r_clr, pz - r_clr, px + r_clr, pz + r_clr), fill=0)

        for ed in edges:
            pts = ed["pts"]
            if len(pts) < 2:
                continue
            w_m = float(ed.get("width_m", 10.0)) * 0.48
            for end_idx, (p_a, p_b) in ((int(ed["u"]), (pts[0], pts[1])), (int(ed["v"]), (pts[-1], pts[-2]))):
                dx = float(p_b[0]) - float(p_a[0])
                dz = float(p_b[1]) - float(p_a[1])
                seg = math.hypot(dx, dz)
                if seg < 1.0:
                    continue
                dx /= seg
                dz /= seg
                rx, rz = -dz, dx
                dist = node_r[end_idx] + 1.4
                mx = float(p_a[0]) + dx * dist
                mz = float(p_a[1]) + dz * dist
                p1 = to_px(mx - rx * w_m, mz - rz * w_m)
                p2 = to_px(mx + rx * w_m, mz + rz * w_m)
                d_cwk.line([p1, p2], fill=255, width=cwk_w_px)

        road_arr = np.asarray(road_im, dtype=np.uint8) > 127
        outer_arr = np.asarray(curb_outer_im, dtype=np.uint8) > 127
        curb_arr = outer_arr & (~road_arr)
        dyel_arr = (np.asarray(dyel_im, dtype=np.uint8) > 127) & road_arr
        wlane_arr = (np.asarray(wlane_im, dtype=np.uint8) > 127) & road_arr & (~dyel_arr)
        cwk_arr = (np.asarray(cwk_im, dtype=np.uint8) > 127) & road_arr

        # Static 5-channel map: [road, curb, double_yellow, white_lane_lines, crosswalk]
        self.static_map = np.stack([road_arr, curb_arr, dyel_arr, wlane_arr, cwk_arr], axis=0).astype(np.uint8)

        # Precompute ego-grid cell centers [48, 48] (row 0 = +32m ahead, col 0 = -20m left)
        x_min, x_max = BEV_V5_X_RANGE
        z_min, z_max = BEV_V5_Z_RANGE
        step_x = (x_max - x_min) / BEV_V5_GRID_SIZE
        step_z = (z_max - z_min) / BEV_V5_GRID_SIZE
        xs_1d = np.linspace(x_min + step_x * 0.5, x_max - step_x * 0.5, BEV_V5_GRID_SIZE, dtype=np.float32)
        zs_1d = np.linspace(z_max - step_z * 0.5, z_min + step_z * 0.5, BEV_V5_GRID_SIZE, dtype=np.float32)
        self.grid_x, self.grid_z = np.meshgrid(xs_1d, zs_1d)

    def _splat_oriented_box(
        self,
        layer: np.ndarray,
        vx: float,
        vz: float,
        vyaw: float,
        hw: float,
        hl: float,
        val: float = 1.0,
        vel_x_layer: np.ndarray | None = None,
        vel_z_layer: np.ndarray | None = None,
        vel_x_norm: float = 0.0,
        vel_z_norm: float = 0.0,
    ) -> None:
        if vx < -23.0 or vx > 23.0 or vz < -11.0 or vz > 35.0:
            return
        dx = self.grid_x - vx
        dz = self.grid_z - vz
        c, s = math.cos(vyaw), math.sin(vyaw)
        lx = dx * c - dz * s
        lz = dx * s + dz * c
        inside = (np.abs(lx) <= hw + 0.30) & (np.abs(lz) <= hl + 0.30)
        if not np.any(inside):
            return
        layer[inside] = np.maximum(layer[inside], val)
        if vel_x_layer is not None and vel_z_layer is not None:
            vel_x_layer[inside] = vel_x_norm
            vel_z_layer[inside] = vel_z_norm

    def _splat_gaussian_actor(
        self,
        layer: np.ndarray,
        px: float,
        pz: float,
        sigma: float = 0.78,
        scale: float = 1.0,
        vel_x_layer: np.ndarray | None = None,
        vel_z_layer: np.ndarray | None = None,
        vel_x_norm: float = 0.0,
        vel_z_norm: float = 0.0,
    ) -> None:
        if px < -22.0 or px > 22.0 or pz < -10.0 or pz > 34.0:
            return
        d2 = (self.grid_x - px) ** 2 + (self.grid_z - pz) ** 2
        blob = np.exp(-d2 / (2.0 * sigma * sigma)) * scale
        mask = blob >= 0.25
        if not np.any(mask):
            return
        layer[mask] = np.maximum(layer[mask], blob[mask])
        if vel_x_layer is not None and vel_z_layer is not None:
            core = d2 <= (sigma * 1.45) ** 2
            vel_x_layer[core] = vel_x_norm
            vel_z_layer[core] = vel_z_norm

    def rasterize(
        self,
        ego_x: float,
        ego_z: float,
        ego_yaw: float,
        nearby_vehicles: list[list[float]] | None = None,
        nearby_peds: list[list[float]] | None = None,
        nearby_animals: list[list[float]] | None = None,
    ) -> np.ndarray:
        """Return float32 [12, 48, 48] BEV tensor (ch 0..9 in [0,1], ch 10..11 in [-1,1])."""
        fx = math.sin(ego_yaw)
        fz = math.cos(ego_yaw)
        rx = -fz
        rz = fx

        wx = ego_x + self.grid_x * rx + self.grid_z * fx
        wz = ego_z + self.grid_x * rz + self.grid_z * fz

        px = np.clip(np.rint((wx - self.min_x) / self.res_m).astype(np.int32), 0, self.map_w - 1)
        pz = np.clip(np.rint((wz - self.min_z) / self.res_m).astype(np.int32), 0, self.map_h - 1)

        out = np.zeros((BEV_V5_CHANNELS, BEV_V5_GRID_SIZE, BEV_V5_GRID_SIZE), dtype=np.float32)
        out[:5] = self.static_map[:, pz, px].astype(np.float32)

        # Channel 5 (vehicles NOW), Channel 8 (vehicles +1.5s), Channels 10-11 (velocity)
        if nearby_vehicles:
            for v in nearby_vehicles:
                vx, vz = float(v[0]), float(v[1])
                vyaw = float(v[2]) if len(v) > 2 else 0.0
                hw = max(0.95, float(v[3]) if len(v) > 3 else 1.0)
                hl = max(2.1, float(v[4]) if len(v) > 4 else 2.4)
                vel_x = float(v[5]) if len(v) > 5 else 0.0
                vel_z = float(v[6]) if len(v) > 6 else 0.0
                vx_n = max(-1.0, min(1.0, vel_x / VEL_NORM_MPS))
                vz_n = max(-1.0, min(1.0, vel_z / VEL_NORM_MPS))

                self._splat_oriented_box(out[5], vx, vz, vyaw, hw, hl, 1.0, out[10], out[11], vx_n, vz_n)
                # Future trajectory at +0.75s (0.65 intensity) and +1.5s (1.0 intensity)!
                self._splat_oriented_box(out[8], vx + vel_x * 0.75, vz + vel_z * 0.75, vyaw, hw * 0.9, hl * 0.9, 0.65)
                self._splat_oriented_box(out[8], vx + vel_x * 1.50, vz + vel_z * 1.50, vyaw, hw, hl, 1.0)

        # Channel 6 (pedestrians NOW), Channel 9 (peds+animals +1.5s), Channels 10-11 (velocity)
        if nearby_peds:
            for p in nearby_peds:
                px_e, pz_e = float(p[0]), float(p[1])
                vel_x = float(p[2]) if len(p) > 2 else 0.0
                vel_z = float(p[3]) if len(p) > 3 else 0.0
                vx_n = max(-1.0, min(1.0, vel_x / VEL_NORM_MPS))
                vz_n = max(-1.0, min(1.0, vel_z / VEL_NORM_MPS))

                self._splat_gaussian_actor(out[6], px_e, pz_e, 0.80, 1.0, out[10], out[11], vx_n, vz_n)
                self._splat_gaussian_actor(out[9], px_e + vel_x * 0.75, pz_e + vel_z * 0.75, 0.75, 0.65)
                self._splat_gaussian_actor(out[9], px_e + vel_x * 1.50, pz_e + vel_z * 1.50, 0.82, 1.0)

        # Channel 7 (animals NOW), Channel 9 (peds+animals +1.5s), Channels 10-11 (velocity)
        if nearby_animals:
            for a in nearby_animals:
                ax_e, az_e = float(a[0]), float(a[1])
                vel_x = float(a[2]) if len(a) > 2 else 0.0
                vel_z = float(a[3]) if len(a) > 3 else 0.0
                vx_n = max(-1.0, min(1.0, vel_x / VEL_NORM_MPS))
                vz_n = max(-1.0, min(1.0, vel_z / VEL_NORM_MPS))

                self._splat_gaussian_actor(out[7], ax_e, az_e, 0.78, 1.0, out[10], out[11], vx_n, vz_n)
                self._splat_gaussian_actor(out[9], ax_e + vel_x * 0.75, az_e + vel_z * 0.75, 0.72, 0.65)
                self._splat_gaussian_actor(out[9], ax_e + vel_x * 1.50, az_e + vel_z * 1.50, 0.80, 1.0)

        return out


TL_WIDE_BAND_Y0 = 0.0 / 168.0
TL_WIDE_BAND_Y1 = 80.0 / 168.0


def build_tl_heatmap_gt(
    tl_loc: dict[str, Any] | None,
    band_y0: float = TL_BAND_Y0,
    band_y1: float = TL_BAND_Y1,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Build exact 2D Gaussian spatial traffic-light target [1, 10, 28], visible flag, and [u, v]."""
    hm = np.zeros((1, TL_HM_H, TL_HM_W), dtype=np.float32)
    default_uv = np.array([0.5, 0.5 * (band_y0 + band_y1)], dtype=np.float32)
    if not tl_loc or not bool(tl_loc.get("visible", False)):
        return hm, 0.0, default_uv

    u = float(tl_loc.get("u", 0.5))
    v = float(tl_loc.get("v", 0.25))
    if not (0.01 <= u <= 0.99 and band_y0 - 0.02 <= v <= band_y1 + 0.04):
        return hm, 0.0, default_uv

    v_rel = max(0.0, min(1.0, (v - band_y0) / (band_y1 - band_y0)))
    cx = u * (TL_HM_W - 1)
    cy = v_rel * (TL_HM_H - 1)
    yy, xx = np.meshgrid(np.arange(TL_HM_H, dtype=np.float32), np.arange(TL_HM_W, dtype=np.float32), indexing="ij")
    hm[0] = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 1.15 * 1.15))
    return hm, 1.0, np.array([u, v], dtype=np.float32)


def build_tl_distractor_mask(
    distractors: list[list[float]] | None,
    own_uv: np.ndarray | None = None,
    own_vis: float = 0.0,
    band_y0: float = TL_BAND_Y0,
    band_y1: float = TL_BAND_Y1,
) -> np.ndarray:
    """Build [1, 10, 28] hard-negative spatial mask over the 3 non-belonging cross-street / opposite signals."""
    mask = np.zeros((1, TL_HM_H, TL_HM_W), dtype=np.float32)
    if not distractors:
        return mask
    yy, xx = np.meshgrid(np.arange(TL_HM_H, dtype=np.float32), np.arange(TL_HM_W, dtype=np.float32), indexing="ij")
    for pt in distractors:
        if len(pt) < 2:
            continue
        du, dv = float(pt[0]), float(pt[1])
        if not (0.01 <= du <= 0.99 and band_y0 <= dv <= band_y1):
            continue
        if own_vis > 0.5 and own_uv is not None:
            if math.hypot((du - float(own_uv[0])) * 224.0, (dv - float(own_uv[1])) * 168.0) < 16.0:
                continue
        v_rel = max(0.0, min(1.0, (dv - band_y0) / (band_y1 - band_y0)))
        cx = du * (TL_HM_W - 1)
        cy = v_rel * (TL_HM_H - 1)
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mask[0] = np.maximum(mask[0], (d2 <= 2.25).astype(np.float32))
    return mask


def render_bev_v5_preview(bev: np.ndarray, size: int = 320) -> Image.Image:
    """Render a crisp Team-Blue Tesla-style 12-channel BEV + Motion preview image."""
    h, w = bev.shape[1], bev.shape[2]
    rgb = np.full((h, w, 3), (7, 12, 22), dtype=np.float32)

    # 0: Road
    r0 = np.clip(bev[0], 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - r0) + np.array([22, 36, 58], dtype=np.float32) * r0
    # 1: Curb / Sidewalk
    r1 = np.clip(bev[1], 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - r1 * 0.85) + np.array([72, 114, 158], dtype=np.float32) * (r1 * 0.85)
    # 3: White dashed lane dividers
    r3 = np.clip(bev[3], 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - r3 * 0.82) + np.array([196, 218, 240], dtype=np.float32) * (r3 * 0.82)
    # 4: Crosswalks
    r4 = np.clip(bev[4], 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - r4 * 0.85) + np.array([228, 238, 252], dtype=np.float32) * (r4 * 0.85)
    # 2: Double-yellow divider
    r2 = np.clip(bev[2], 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - r2 * 0.96) + np.array([248, 200, 32], dtype=np.float32) * (r2 * 0.96)
    # 8: Future Vehicles (+1.5s translucent sky-blue ghost)
    r8 = np.clip(bev[8], 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - r8 * 0.42) + np.array([18, 120, 210], dtype=np.float32) * (r8 * 0.42)
    # 9: Future Ped/Animal (+1.5s warm amber ghost)
    r9 = np.clip(bev[9], 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - r9 * 0.48) + np.array([245, 158, 32], dtype=np.float32) * (r9 * 0.48)
    # 5: Vehicles NOW (electric Team-Blue cyan)
    r5 = np.clip(bev[5], 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - r5 * 0.95) + np.array([42, 198, 255], dtype=np.float32) * (r5 * 0.95)
    # 6: Pedestrians NOW (vivid coral-orange)
    r6 = np.clip(bev[6], 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - r6 * 0.96) + np.array([255, 102, 58], dtype=np.float32) * (r6 * 0.96)
    # 7: Animals NOW (vivid magenta-violet)
    r7 = np.clip(bev[7], 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - r7 * 0.96) + np.array([224, 92, 255], dtype=np.float32) * (r7 * 0.96)

    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST)


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    rast = MidtownBEVv5Rasterizer()
    print(f"Initialized MidtownBEVv5Rasterizer ({rast.map_w}x{rast.map_h}) in {time.perf_counter()-t0:.2f}s")
    g = json.loads(DEFAULT_GIS_PATH.read_text())
    poi = next(p for p in g["pois"] if p["id"] == "bryant_park")
    n0 = g["nodes"][poi["node_id"]]
    t1 = time.perf_counter()
    for _ in range(100):
        bev = rast.rasterize(
            float(n0["x"]),
            float(n0["z"]),
            0.52,
            nearby_vehicles=[[0.0, 12.0, 0.0, 1.0, 2.4, 0.0, 8.0], [-3.8, 18.0, 3.14, 1.1, 4.5, 0.0, -7.0]],
            nearby_peds=[[3.0, 9.0, -1.6, 0.0]],
            nearby_animals=[[-2.5, 7.5, 1.8, 0.4]],
        )
    print(f"100 BEV v5 rasterizations: {(time.perf_counter()-t1)*10:.2f} ms/frame | shape={bev.shape} | wlane={bev[3].mean()*100:.1f}%")
    render_bev_v5_preview(bev, 320).save("/tmp/bev_v5_test.png")
    print("Saved preview -> /tmp/bev_v5_test.png")
