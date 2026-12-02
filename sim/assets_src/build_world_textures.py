"""Generate seamless high-res PBR textures for the New York City Godot driving world."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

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
    """NYC 4-lane avenue asphalt with double-yellow centerlines, dashed white lanes & tire wear."""
    rgb, rough, height = make_asphalt_base(size, seed=101)

    x = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    for lc in (0.14, 0.37, 0.63, 0.86):
        for wheel_off in (-0.045, 0.045):
            track = np.exp(-((x - (lc + wheel_off)) / 0.022) ** 2)
            rgb *= (1.0 - 0.14 * track[..., None])
            rough -= 0.18 * track

    img = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Outer crisp white edge lines
    edge_w = max(6, size // 128)
    for ex in (int(size * 0.025), int(size * 0.975)):
        draw.rectangle([ex - edge_w // 2, 0, ex + edge_w // 2, size], fill=(228, 230, 232))

    # NYC double-yellow centerline
    yellow = (238, 182, 32)
    cy = size // 2
    gap = max(8, size // 110)
    line_w = max(7, size // 130)
    draw.rectangle([cy - gap - line_w, 0, cy - gap, size], fill=yellow)
    draw.rectangle([cy + gap, 0, cy + gap + line_w, size], fill=yellow)

    # Dashed white lane dividers
    dash_len = size // 4
    dash_gap = size // 4
    for dx in (int(size * 0.255), int(size * 0.745)):
        for y0 in range(size // 16, size, dash_len + dash_gap):
            draw.rectangle(
                [dx - line_w // 2, y0, dx + line_w // 2, min(size, y0 + dash_len)],
                fill=(230, 232, 235),
            )

    img.save(TEX_DIR / "road_4lane_albedo.png")
    Image.fromarray(np.clip(rough * 255, 0, 255).astype(np.uint8), mode="L").save(
        TEX_DIR / "road_4lane_roughness.png"
    )
    height_to_normal(height, strength=3.0).save(TEX_DIR / "road_4lane_normal.png")


def build_intersection(size: int = 1024) -> None:
    """NYC 4-way intersection box with wide zebra crosswalks, stop bars & box-junction lines."""
    rgb, _, _ = make_asphalt_base(size, seed=202)
    img = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    white = (228, 230, 234)

    cw_depth = int(size * 0.105)
    cw_margin = int(size * 0.03)
    stripe_w = int(size * 0.034)
    stripe_step = int(size * 0.068)

    for x0 in range(int(size * 0.07), int(size * 0.93), stripe_step):
        draw.rectangle([x0, cw_margin, x0 + stripe_w, cw_margin + cw_depth], fill=white)
        draw.rectangle([x0, size - cw_margin - cw_depth, x0 + stripe_w, size - cw_margin], fill=white)
    for y0 in range(int(size * 0.07), int(size * 0.93), stripe_step):
        draw.rectangle([cw_margin, y0, cw_margin + cw_depth, y0 + stripe_w], fill=white)
        draw.rectangle([size - cw_margin - cw_depth, y0, size - cw_margin, y0 + stripe_w], fill=white)

    bar_w = int(size * 0.018)
    draw.rectangle([size // 2 + 12, 0, int(size * 0.96), bar_w], fill=white)
    draw.rectangle([int(size * 0.04), size - bar_w, size // 2 - 12, size], fill=white)
    draw.rectangle([0, int(size * 0.04), bar_w, size // 2 - 12], fill=white)
    draw.rectangle([size - bar_w, size // 2 + 12, size, int(size * 0.96)], fill=white)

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


def main() -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    build_road_4lane()
    build_intersection()
    build_sidewalk()
    build_grass()
    build_nyc_facades()
    print(f"Generated NYC PBR world textures in {TEX_DIR}")


if __name__ == "__main__":
    main()
