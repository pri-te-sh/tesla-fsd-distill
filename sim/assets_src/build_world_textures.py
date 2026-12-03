"""Generate seamless high-res PBR textures for the New York City Godot driving world."""

from __future__ import annotations

from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
TEX_DIR = REPO_ROOT / "sim" / "godot_tesla_world" / "assets" / "textures"


def tileable_noise(h: int, w: int, scale: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gh = max(2, h // scale)
    gw = max(2, w // scale)
    small = rng.random((gh, gw), dtype=np.float32)
    img = Image.fromarray((small * 255).astype(np.uint8), mode="L").resize(
        (w, h), Image.Resampling.BICUBIC
    )
    return np.asarray(img, dtype=np.float32) / 255.0


def height_to_normal(height: np.ndarray, strength: float = 2.0) -> Image.Image:
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    dz = np.ones_like(height)
    norm = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-8
    nx = (-dx / norm) * 0.5 + 0.5
    ny = (-dy / norm) * 0.5 + 0.5
    nz = (dz / norm) * 0.5 + 0.5
    rgb = np.stack([nx, ny, nz], axis=-1)
    return Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB")


def make_asphalt_base(size: int = 1024, seed: int = 11) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_coarse = tileable_noise(size, size, 64, seed)
    n_med = tileable_noise(size, size, 16, seed + 1)
    n_fine = tileable_noise(size, size, 4, seed + 2)
    rng = np.random.default_rng(seed + 3)
    speckle = rng.normal(0.0, 0.032, (size, size)).astype(np.float32)

    height = 0.25 * n_coarse + 0.35 * n_med + 0.40 * n_fine
    base_val = np.clip(0.135 + 0.042 * n_coarse + 0.028 * n_fine + speckle, 0.06, 0.26)
    rgb = np.stack([base_val * 0.96, base_val * 0.98, base_val * 1.03], axis=-1)
    rough = np.clip(0.84 - 0.12 * n_coarse + 0.08 * n_fine, 0.55, 0.96)
    return rgb, rough, height


def build_road_4lane(size: int = 1024) -> None:
    """NYC 4-lane avenue asphalt with exact lane centers at ±2.05m and ±5.80m (ROAD_W = 16.0m)."""
    rgb, rough, height = make_asphalt_base(size, seed=101)

    # ROAD_W = 16.0m -> u in [0, 1] maps x in [-8.0, +8.0]
    # Exact lane centers: -5.80m (0.1375), -2.05m (0.3719), +2.05m (0.6281), +5.80m (0.8625)
    x = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    for lc in (0.1375, 0.3719, 0.6281, 0.8625):
        for wheel_off in (-0.048, 0.048):
            track = np.exp(-((x - (lc + wheel_off)) / 0.022) ** 2)
            rgb *= (1.0 - 0.14 * track[..., None])
            rough -= 0.18 * track

    img = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Outer crisp solid white curb/edge lines at ±7.65m (u = 0.022, 0.978)
    edge_w = max(10, int(size * (0.18 / 16.0)))
    for ex in (int(size * 0.022), int(size * 0.978)):
        draw.rectangle([ex - edge_w // 2, 0, ex + edge_w // 2, size], fill=(238, 240, 244))

    # Bold NYC double-yellow centerline at 0.0m (clearly visible even at 224x168!)
    yellow = (248, 196, 28)
    cy = size // 2
    gap = max(8, int(size * (0.09 / 16.0)))
    line_w = max(10, int(size * (0.18 / 16.0)))
    draw.rectangle([cy - gap - line_w, 0, cy - gap, size], fill=yellow)
    draw.rectangle([cy + gap, 0, cy + gap + line_w, size], fill=yellow)

    # Crisp dashed white lane dividers at exact ±4.0m (u = 0.25, 0.75)
    dash_w = max(9, int(size * (0.16 / 16.0)))
    dash_len = size // 4
    dash_gap = size // 4
    for dx in (int(size * 0.25), int(size * 0.75)):
        for y0 in range(size // 16, size, dash_len + dash_gap):
            draw.rectangle(
                [dx - dash_w // 2, y0, dx + dash_w // 2, min(size, y0 + dash_len)],
                fill=(240, 242, 246),
            )

    img.save(TEX_DIR / "road_4lane_albedo.png")
    Image.fromarray(np.clip(rough * 255, 0, 255).astype(np.uint8), mode="L").save(
        TEX_DIR / "road_4lane_roughness.png"
    )
    height_to_normal(height, strength=3.0).save(TEX_DIR / "road_4lane_normal.png")

    # Authentic NYC One-Way Avenue/Street texture (crisp dashed white lane dividers, solid edge lines, no double yellow!)
    img_ow = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB")
    draw_ow = ImageDraw.Draw(img_ow)
    for ex in (int(size * 0.025), int(size * 0.975)):
        draw_ow.rectangle([ex - edge_w // 2, 0, ex + edge_w // 2, size], fill=(238, 240, 244))
    for dx in (int(size * 0.333), int(size * 0.667)):
        for y0 in range(size // 16, size, dash_len + dash_gap):
            draw_ow.rectangle(
                [dx - dash_w // 2, y0, dx + dash_w // 2, min(size, y0 + dash_len)],
                fill=(238, 240, 244),
            )
    img_ow.save(TEX_DIR / "road_oneway_albedo.png")


def build_intersection(size: int = 1024) -> None:
    """NYC 28m x 28m 4-way intersection: clean 16m central box, external zebra crosswalks at ±9.8m,
    and right-hand US stop bars at ±12.5m (aligned to Godot PlaneMesh +X=right, +Z=down UV!)."""
    rgb, _, _ = make_asphalt_base(size, seed=202)
    img = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    white = (240, 242, 246)
    yellow = (248, 196, 28)
    guide_white = (165, 170, 178)

    # World meters [-14.0, +14.0] -> pixel [0, size]
    def m2p(m: float) -> int:
        return int(round(((m + 14.0) / 28.0) * size))

    def rect_m(x0: float, z0: float, x1: float, z1: float, color: tuple[int, int, int]) -> None:
        xa, xb = min(m2p(x0), m2p(x1)), max(m2p(x0), m2p(x1))
        za, zb = min(m2p(z0), m2p(z1)), max(m2p(z0), m2p(z1))
        draw.rectangle([xa, za, xb, zb], fill=color)

    # 1. Four non-overlapping NYC Zebra Crosswalks on the 4 arms:
    #    Centered at ±9.8m (spanning ±8.4m to ±11.2m, 2.8m deep), across [-7.4m, +7.4m]
    cw_in, cw_out = 8.4, 11.2
    stripe_half = 0.30
    stripe_centers = [-6.6, -5.2, -3.8, -2.4, -1.0, 0.4, 1.8, 3.2, 4.6, 6.0]
    # Symmetrize cleanly across [-6.8, +6.8]
    stripe_centers = [(-6.65 + i * 1.33) for i in range(11)]
    for sc in stripe_centers:
        # North arm (z in [-11.2, -8.4]) & South arm (z in [+8.4, +11.2])
        rect_m(sc - stripe_half, -cw_out, sc + stripe_half, -cw_in, white)
        rect_m(sc - stripe_half, cw_in, sc + stripe_half, cw_out, white)
        # West arm (x in [-11.2, -8.4]) & East arm (x in [+8.4, +11.2])
        rect_m(-cw_out, sc - stripe_half, -cw_in, sc + stripe_half, white)
        rect_m(cw_in, sc - stripe_half, cw_out, sc + stripe_half, white)

    # Transverse crosswalk edge boundary lines (classic NYC high-visibility ladder framing)
    for edge in (cw_in, cw_out):
        rect_m(-7.5, -edge - 0.12, 7.5, -edge + 0.12, white)
        rect_m(-7.5, edge - 0.12, 7.5, edge + 0.12, white)
        rect_m(-edge - 0.12, -7.5, -edge + 0.12, 7.5, white)
        rect_m(edge - 0.12, -7.5, edge + 0.12, 7.5, white)

    # 2. Thick 0.65m white STOP BARS at ±12.2m to ±12.85m strictly on RIGHT-HAND incoming approaches!
    #    Godot PlaneMesh UV: +X = right (u+), +Z = down (v+)
    #    - Heading North (+Z) from z=-14: right-hand side is x < 0 -> x in [-7.55, -0.35], z in [-12.85, -12.20]
    #    - Heading South (-Z) from z=+14: right-hand side is x > 0 -> x in [+0.35, +7.55], z in [+12.20, +12.85]
    #    - Heading East  (+X) from x=-14: right-hand side is z > 0 -> z in [+0.35, +7.55], x in [-12.85, -12.20]
    #    - Heading West  (-X) from x=+14: right-hand side is z < 0 -> z in [-7.55, -0.35], x in [+12.20, +12.85]
    rect_m(-7.55, -12.85, -0.35, -12.20, white)
    rect_m(0.35, 12.20, 7.55, 12.85, white)
    rect_m(-12.85, 0.35, -12.20, 7.55, white)
    rect_m(12.20, -7.55, 12.85, -0.35, white)

    # 3. Seamless lane-line continuation from crosswalk/stop bar out to ±14.0m (matches road_4lane!)
    #    Double yellow at ±0.09..±0.27m, dashed white at ±4.0m, edge white at ±7.65m
    for sgn in (-1.0, 1.0):
        # N/S arms (z from 11.4 to 14.0)
        z_a, z_b = (11.4, 14.0) if sgn > 0 else (-14.0, -11.4)
        rect_m(-0.27, z_a, -0.09, z_b, yellow)
        rect_m(0.09, z_a, 0.27, z_b, yellow)
        rect_m(-7.74, z_a, -7.56, z_b, white)
        rect_m(7.56, z_a, 7.74, z_b, white)
        z_d0, z_d1 = (12.95, 14.0) if sgn > 0 else (-14.0, -12.95)
        rect_m(-4.08, z_d0, -3.92, z_d1, white)
        rect_m(3.92, z_d0, 4.08, z_d1, white)

        # E/W arms (x from 11.4 to 14.0)
        x_a, x_b = (11.4, 14.0) if sgn > 0 else (-14.0, -11.4)
        rect_m(x_a, -0.27, x_b, -0.09, yellow)
        rect_m(x_a, 0.09, x_b, 0.27, yellow)
        rect_m(x_a, -7.74, x_b, -7.56, white)
        rect_m(x_a, 7.56, x_b, 7.74, white)
        x_d0, x_d1 = (12.95, 14.0) if sgn > 0 else (-14.0, -12.95)
        rect_m(x_d0, -4.08, x_d1, -3.92, white)
        rect_m(x_d0, 3.92, x_d1, 4.08, white)

    # 4. Subtle NYC intersection box corner markings (keeps turning geometry legible)
    for sx in (-7.65, 7.65):
        for sz in (-7.65, 7.65):
            rect_m(sx - 0.12, sz - 0.12, sx + 0.12, sz + 0.12, guide_white)

    img.save(TEX_DIR / "road_intersection_albedo.png")


def build_sidewalk(size: int = 512) -> None:
    n1 = tileable_noise(size, size, 32, 301)
    n2 = tileable_noise(size, size, 6, 302)
    height = 0.4 * n1 + 0.6 * n2
    base = np.clip(0.54 + 0.08 * n1 + 0.05 * n2, 0.42, 0.72)
    rgb = np.stack([base * 1.00, base * 1.00, base * 0.98], axis=-1)

    step = size // 4
    for g in range(0, size, step):
        rgb[g : g + 3, :, :] *= 0.60
        rgb[:, g : g + 3, :] *= 0.60
        height[g : g + 3, :] -= 0.35
        height[:, g : g + 3] -= 0.35

    Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB").save(TEX_DIR / "sidewalk_albedo.png")
    height_to_normal(height, strength=2.6).save(TEX_DIR / "sidewalk_normal.png")


def build_grass(size: int = 512) -> None:
    n_macro = tileable_noise(size, size, 48, 401)
    n_mid = tileable_noise(size, size, 12, 402)
    n_blade = tileable_noise(size, size, 3, 403)
    h = 0.3 * n_macro + 0.3 * n_mid + 0.4 * n_blade

    r = np.clip(0.17 + 0.09 * n_macro + 0.05 * n_blade, 0.08, 0.36)
    g = np.clip(0.32 + 0.14 * n_mid + 0.08 * n_blade, 0.16, 0.58)
    b = np.clip(0.13 + 0.06 * n_macro + 0.03 * n_blade, 0.06, 0.25)
    rgb = np.stack([r, g, b], axis=-1)

    Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB").save(TEX_DIR / "grass_albedo.png")
    height_to_normal(h, strength=3.5).save(TEX_DIR / "grass_normal.png")


def build_nyc_facades(size: int = 512) -> None:
    rng = np.random.default_rng(777)

    # 1. Midtown Modern Glass Skyscraper Curtain Wall
    img = Image.new("RGB", (size, size), (34, 48, 66))
    rough = Image.new("L", (size, size), 185)
    draw = ImageDraw.Draw(img)
    rdraw = ImageDraw.Draw(rough)
    cols, rows = 8, 8
    cw, ch = size // cols, size // rows
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cw + 4, r * ch + 6
            x1, y1 = (c + 1) * cw - 4, (r + 1) * ch - 6
            lit = rng.random() < 0.28
            if lit:
                col = (int(185 + rng.integers(-18, 22)), int(176 + rng.integers(-15, 20)), int(148 + rng.integers(-12, 18)))
            else:
                v = int(rng.integers(22, 58))
                col = (v, int(v * 1.28), int(v * 1.62))
            draw.rectangle([x0, y0, x1, y1], fill=col)
            rdraw.rectangle([x0, y0, x1, y1], fill=24)
        draw.rectangle([0, r * ch, size, r * ch + 5], fill=(82, 90, 102))
        rdraw.rectangle([0, r * ch, size, r * ch + 5], fill=200)
    img.save(TEX_DIR / "building_glass_albedo.png")
    rough.save(TEX_DIR / "building_glass_roughness.png")

    # 2. Classic NYC Art Deco Limestone Skyscraper
    n = tileable_noise(size, size, 16, 601)
    base = np.clip(0.68 + 0.08 * n, 0.55, 0.80)
    rgb = np.stack([base * 1.04, base * 0.99, base * 0.91], axis=-1)
    img2 = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB")
    rough2 = Image.new("L", (size, size), 215)
    d2 = ImageDraw.Draw(img2)
    rd2 = ImageDraw.Draw(rough2)
    cols2, rows2 = 6, 6
    cw2, ch2 = size // cols2, size // rows2
    for r in range(rows2):
        for c in range(cols2):
            x0, y0 = c * cw2 + 12, r * ch2 + 12
            x1, y1 = (c + 1) * cw2 - 12, (r + 1) * ch2 - 12
            d2.rectangle([x0 - 3, y0 - 3, x1 + 3, y1 + 3], fill=(55, 58, 62))
            lit = rng.random() < 0.30
            col = (205, 188, 150) if lit else (34, 45, 58)
            d2.rectangle([x0, y0, x1, y1], fill=col)
            rd2.rectangle([x0, y0, x1, y1], fill=30)
        d2.rectangle([0, r * ch2, size, r * ch2 + 6], fill=(145, 138, 126))
    img2.save(TEX_DIR / "building_concrete_albedo.png")
    rough2.save(TEX_DIR / "building_concrete_roughness.png")

    # 3. Classic NYC Red Brick Pre-War Apartment / Brownstone
    n_b = tileable_noise(size, size, 8, 808)
    r_ch = np.clip(0.50 + 0.12 * n_b, 0.32, 0.68)
    g_ch = np.clip(0.24 + 0.07 * n_b, 0.14, 0.36)
    b_ch = np.clip(0.18 + 0.05 * n_b, 0.10, 0.28)
    brick_rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)
    # Subtle horizontal mortar lines
    brick_rgb[::12, :, :] *= 0.72
    img3 = Image.fromarray(np.clip(brick_rgb * 255, 0, 255).astype(np.uint8), mode="RGB")
    rough3 = Image.new("L", (size, size), 230)
    d3 = ImageDraw.Draw(img3)
    rd3 = ImageDraw.Draw(rough3)
    cols3, rows3 = 6, 6
    cw3, ch3 = size // cols3, size // rows3
    for r in range(rows3):
        for c in range(cols3):
            x0, y0 = c * cw3 + 13, r * ch3 + 12
            x1, y1 = (c + 1) * cw3 - 13, (r + 1) * ch3 - 14
            # Stone lintel & sill
            d3.rectangle([x0 - 4, y0 - 6, x1 + 4, y0], fill=(165, 155, 140))
            d3.rectangle([x0 - 4, y1, x1 + 4, y1 + 5], fill=(155, 145, 132))
            lit = rng.random() < 0.32
            col = (225, 198, 140) if lit else (28, 36, 48)
            d3.rectangle([x0, y0, x1, y1], fill=col)
            # Window mullion cross
            d3.line([x0, (y0 + y1) // 2, x1, (y0 + y1) // 2], fill=(42, 44, 48), width=2)
            rd3.rectangle([x0, y0, x1, y1], fill=28)
    img3.save(TEX_DIR / "nyc_brick_albedo.png")
    rough3.save(TEX_DIR / "nyc_brick_roughness.png")

    # 4. Times Square / Midtown Glowing Billboards
    billboards = [
        ("nyc_billboard_1.png", (12, 24, 62), (0, 210, 255), (255, 55, 120), "MIDTOWN NYC"),
        ("nyc_billboard_2.png", (38, 10, 48), (255, 196, 20), (255, 92, 30), "BROADWAY LIVE"),
        ("nyc_billboard_3.png", (8, 42, 34), (48, 245, 155), (80, 175, 255), "ELECTRIC FUTURE"),
    ]
    for fname, bg, c1, c2, _label in billboards:
        bb = Image.new("RGB", (512, 256), bg)
        bd = ImageDraw.Draw(bb)
        # Bold vibrant modernist billboard graphics (clean at distance in 3D!)
        bd.rectangle([0, 0, 512, 22], fill=c1)
        bd.rectangle([0, 234, 512, 256], fill=c2)
        for k in range(6):
            bd.polygon([(k * 95 - 20, 22), (k * 95 + 45, 22), (k * 95 + 10, 234), (k * 95 - 55, 234)], fill=c1 if k % 2 == 0 else c2)
        bd.rectangle([36, 54, 476, 202], fill=bg, outline=(255, 255, 255), width=4)
        bd.ellipse([64, 78, 168, 182], fill=c2)
        bd.rectangle([196, 86, 446, 120], fill=(245, 248, 255))
        bd.rectangle([196, 138, 390, 164], fill=c1)
        bb.save(TEX_DIR / fname)


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _draw_centered_text(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font: Any, fill: tuple[int, int, int]) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), text, font=font, fill=fill)


def build_nyc_road_signs() -> None:
    """Generate crisp, authentic US MUTCD / NYC DOT road sign textures (Speed Limit, One Way, Stop, Do Not Enter, Ped Crossing)."""
    white = (244, 246, 248)
    black = (18, 20, 24)
    red = (206, 26, 28)
    fy_green = (224, 232, 34)

    # 1. NYC SPEED LIMIT 25 (MUTCD R2-1, 384x480 portrait)
    im = Image.new("RGB", (384, 480), white)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([10, 10, 374, 470], radius=24, fill=white, outline=black, width=14)
    _draw_centered_text(d, 192, 86, "SPEED", _load_bold_font(74), black)
    _draw_centered_text(d, 192, 166, "LIMIT", _load_bold_font(74), black)
    _draw_centered_text(d, 192, 326, "25", _load_bold_font(206), black)
    im.save(TEX_DIR / "sign_speed_25.png")

    # 2. NYC ONE WAY -> & <- ONE WAY (MUTCD R6-1, 512x192 landscape)
    for fname, point_right in (("sign_oneway_right.png", True), ("sign_oneway_left.png", False)):
        im = Image.new("RGB", (512, 192), black)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([6, 6, 506, 186], radius=14, fill=black, outline=white, width=8)
        if point_right:
            arrow = [(26, 56), (344, 56), (344, 24), (484, 96), (344, 168), (344, 136), (26, 136)]
            d.polygon(arrow, fill=white)
            _draw_centered_text(d, 206, 96, "ONE WAY", _load_bold_font(62), black)
        else:
            arrow = [(486, 56), (168, 56), (168, 24), (28, 96), (168, 168), (168, 136), (486, 136)]
            d.polygon(arrow, fill=white)
            _draw_centered_text(d, 306, 96, "ONE WAY", _load_bold_font(62), black)
        im.save(TEX_DIR / fname)

    # 3. STOP SIGN (MUTCD R1-1, 512x512 RGBA transparent corners for crisp octagon!)
    im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    def oct_pts(r: float) -> list[tuple[float, float]]:
        return [(256 + r * math.cos(math.radians(22.5 + 45 * k)), 256 + r * math.sin(math.radians(22.5 + 45 * k))) for k in range(8)]
    d.polygon(oct_pts(248), fill=red + (255,))
    d.polygon(oct_pts(234), fill=white + (255,))
    d.polygon(oct_pts(218), fill=red + (255,))
    _draw_centered_text(d, 256, 256, "STOP", _load_bold_font(148), white + (255,))
    im.save(TEX_DIR / "sign_stop.png")

    # 4. DO NOT ENTER (MUTCD R5-1, 512x512 square)
    im = Image.new("RGB", (512, 512), white)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([8, 8, 504, 504], radius=24, fill=white, outline=black, width=10)
    d.ellipse([34, 34, 478, 478], fill=red)
    d.rectangle([82, 218, 430, 294], fill=white)
    _draw_centered_text(d, 256, 140, "DO NOT", _load_bold_font(74), white)
    _draw_centered_text(d, 256, 368, "ENTER", _load_bold_font(76), white)
    im.save(TEX_DIR / "sign_do_not_enter.png")

    # 5. PEDESTRIAN CROSSING (MUTCD W11-2, 512x512 RGBA diamond!)
    im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.polygon([(256, 12), (500, 256), (256, 500), (12, 256)], fill=fy_green + (255,))
    d.polygon([(256, 32), (480, 256), (256, 480), (32, 256)], fill=black + (255,))
    d.polygon([(256, 46), (466, 256), (256, 466), (46, 256)], fill=fy_green + (255,))
    # Crisp walking pedestrian silhouette
    d.ellipse([236, 134, 276, 174], fill=black + (255,))  # head
    d.line([(256, 176), (252, 272)], fill=black + (255,), width=24)  # torso
    d.line([(254, 198), (206, 246)], fill=black + (255,), width=16)  # back arm
    d.line([(254, 198), (306, 238)], fill=black + (255,), width=16)  # front arm
    d.line([(252, 268), (204, 356)], fill=black + (255,), width=20)  # back leg
    d.line([(252, 268), (304, 356)], fill=black + (255,), width=20)  # front leg
    # Crosswalk lines below feet
    d.rectangle([176, 366, 336, 382], fill=black + (255,))
    im.save(TEX_DIR / "sign_ped_crossing.png")


def main() -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    build_road_4lane()
    build_intersection()
    build_sidewalk()
    build_grass()
    build_nyc_facades()
    build_nyc_road_signs()
    print(f"Generated NYC PBR world textures & road signs in {TEX_DIR}")


if __name__ == "__main__":
    main()
