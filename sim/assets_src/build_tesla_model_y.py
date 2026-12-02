"""Generate a high-fidelity, realistic Tesla Model Y 3D asset (body + wheels) in Blender 5.2.

Outputs:
  - sim/godot_tesla_world/assets/models/tesla_model_y_body.glb
  - sim/godot_tesla_world/assets/models/tesla_model_y_wheel_left.glb
  - sim/godot_tesla_world/assets/models/tesla_model_y_wheel_right.glb

Coordinate convention:
  Built facing -Y in Blender so glTF 2.0 (+Y up) places:
    Nose  -> Godot +Z (forward for VehicleBody3D)
    Roof  -> Godot +Y
    Left  -> Godot +X
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "sim" / "godot_tesla_world" / "assets" / "models"
PREVIEW_FRONT = Path(
    os.environ.get(
        "MODEL_Y_PREVIEW_PATH",
        str(REPO_ROOT / "sim" / "assets_src" / "model_y_preview_front.png"),
    )
)
PREVIEW_REAR = REPO_ROOT / "sim" / "assets_src" / "model_y_preview_rear.png"


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_bsdf_input(bsdf, names: tuple[str, ...], value) -> None:
    for name in names:
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = value
            return


def make_pbr_mat(
    name: str,
    color: tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.4,
    coat: float = 0.0,
    coat_roughness: float = 0.05,
    emission: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    if hasattr(mat, "use_nodes") and not mat.use_nodes:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    set_bsdf_input(bsdf, ("Base Color",), color)
    set_bsdf_input(bsdf, ("Metallic",), metallic)
    set_bsdf_input(bsdf, ("Roughness",), roughness)
    if coat > 0.0:
        set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), coat)
        set_bsdf_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), coat_roughness)
    if emission is not None and emission_strength > 0.0:
        set_bsdf_input(bsdf, ("Emission Color", "Emission"), emission)
        set_bsdf_input(bsdf, ("Emission Strength",), emission_strength)
    return mat


def shade_smooth(obj: bpy.types.Object) -> None:
    mesh = obj.data
    if hasattr(mesh, "polygons"):
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()


def create_materials() -> dict[str, bpy.types.Material]:
    return {
        "paint": make_pbr_mat(
            "TeslaPearlWhite",
            color=(0.90, 0.915, 0.94, 1.0),
            metallic=0.30,
            roughness=0.13,
            coat=1.0,
            coat_roughness=0.025,
        ),
        "glass_dark": make_pbr_mat(
            "PanoramicGlass",
            color=(0.018, 0.025, 0.038, 1.0),
            metallic=0.22,
            roughness=0.035,
            coat=1.0,
            coat_roughness=0.01,
        ),
        "glass_side": make_pbr_mat(
            "SideTintedGlass",
            color=(0.028, 0.038, 0.052, 1.0),
            metallic=0.18,
            roughness=0.04,
            coat=1.0,
            coat_roughness=0.015,
        ),
        "matte_black": make_pbr_mat(
            "MatteBlackTrim",
            color=(0.032, 0.035, 0.038, 1.0),
            metallic=0.06,
            roughness=0.55,
        ),
        "gloss_black": make_pbr_mat(
            "GlossBlackTrim",
            color=(0.018, 0.02, 0.024, 1.0),
            metallic=0.18,
            roughness=0.10,
            coat=0.9,
            coat_roughness=0.02,
        ),
        "grille_dark": make_pbr_mat(
            "GrilleMesh",
            color=(0.015, 0.015, 0.018, 1.0),
            metallic=0.25,
            roughness=0.70,
        ),
        "headlight_housing": make_pbr_mat(
            "HeadlightHousing",
            color=(0.03, 0.035, 0.045, 1.0),
            metallic=0.5,
            roughness=0.12,
            coat=1.0,
        ),
        "headlight_led": make_pbr_mat(
            "HeadlightLED",
            color=(0.96, 0.98, 1.0, 1.0),
            metallic=0.0,
            roughness=0.06,
            emission=(0.94, 0.97, 1.0, 1.0),
            emission_strength=7.0,
        ),
        "taillight_housing": make_pbr_mat(
            "TaillightHousing",
            color=(0.14, 0.01, 0.012, 1.0),
            metallic=0.2,
            roughness=0.08,
            coat=1.0,
        ),
        "taillight_led": make_pbr_mat(
            "TaillightLED",
            color=(0.88, 0.03, 0.02, 1.0),
            metallic=0.0,
            roughness=0.08,
            emission=(1.0, 0.05, 0.03, 1.0),
            emission_strength=6.5,
        ),
        "chrome": make_pbr_mat(
            "SatinChrome",
            color=(0.82, 0.84, 0.87, 1.0),
            metallic=0.95,
            roughness=0.14,
        ),
        "tire_rubber": make_pbr_mat(
            "TireRubber",
            color=(0.032, 0.034, 0.038, 1.0),
            metallic=0.0,
            roughness=0.82,
        ),
        "alloy_dark": make_pbr_mat(
            "UberturbineAlloy",
            color=(0.14, 0.15, 0.175, 1.0),
            metallic=0.88,
            roughness=0.22,
        ),
        "brake_steel": make_pbr_mat(
            "BrakeSteel",
            color=(0.58, 0.60, 0.63, 1.0),
            metallic=0.92,
            roughness=0.32,
        ),
        "caliper_red": make_pbr_mat(
            "PerformanceRedCaliper",
            color=(0.85, 0.03, 0.03, 1.0),
            metallic=0.25,
            roughness=0.22,
            coat=0.9,
        ),
        "plate_white": make_pbr_mat(
            "LicensePlate",
            color=(0.92, 0.93, 0.95, 1.0),
            metallic=0.08,
            roughness=0.35,
        ),
        "interior_dark": make_pbr_mat(
            "InteriorDark",
            color=(0.055, 0.06, 0.07, 1.0),
            metallic=0.0,
            roughness=0.72,
        ),
        "dash_wood": make_pbr_mat(
            "DashWalnut",
            color=(0.24, 0.15, 0.09, 1.0),
            metallic=0.0,
            roughness=0.55,
        ),
        "screen_glow": make_pbr_mat(
            "TeslaScreen",
            color=(0.12, 0.20, 0.32, 1.0),
            metallic=0.0,
            roughness=0.08,
            emission=(0.25, 0.52, 0.90, 1.0),
            emission_strength=1.4,
        ),
    }


def make_hollow_cylinder(
    name: str,
    outer_r: float,
    inner_r: float,
    depth: float,
    segments: int,
    mat: bpy.types.Material,
    axis: str = "X",
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    """Create a smooth hollow ring/barrel centered at location along the X axis."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()

    half_d = depth * 0.5
    ring_out_a, ring_out_b = [], []
    ring_in_a, ring_in_b = [], []

    for i in range(segments):
        ang = (2.0 * math.pi * i) / segments
        ca, sa = math.cos(ang), math.sin(ang)
        if axis == "X":
            ring_out_a.append(bm.verts.new((-half_d, outer_r * ca, outer_r * sa)))
            ring_out_b.append(bm.verts.new((half_d, outer_r * ca, outer_r * sa)))
            ring_in_a.append(bm.verts.new((-half_d, inner_r * ca, inner_r * sa)))
            ring_in_b.append(bm.verts.new((half_d, inner_r * ca, inner_r * sa)))
        else:
            ring_out_a.append(bm.verts.new((outer_r * ca, -half_d, outer_r * sa)))
            ring_out_b.append(bm.verts.new((outer_r * ca, half_d, outer_r * sa)))
            ring_in_a.append(bm.verts.new((inner_r * ca, -half_d, inner_r * sa)))
            ring_in_b.append(bm.verts.new((inner_r * ca, half_d, inner_r * sa)))

    for i in range(segments):
        inext = (i + 1) % segments
        # Outer wall
        bm.faces.new((ring_out_a[i], ring_out_b[i], ring_out_b[inext], ring_out_a[inext]))
        # Inner wall
        bm.faces.new((ring_in_a[inext], ring_in_b[inext], ring_in_b[i], ring_in_a[i]))
        # Sidewall A (-half_d)
        bm.faces.new((ring_in_a[i], ring_out_a[i], ring_out_a[inext], ring_in_a[inext]))
        # Sidewall B (+half_d)
        bm.faces.new((ring_out_b[i], ring_in_b[i], ring_in_b[inext], ring_out_b[inext]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj.location = location
    obj.data.materials.append(mat)
    shade_smooth(obj)
    return obj


def build_wheel(mats: dict[str, bpy.types.Material], side: str) -> list[bpy.types.Object]:
    """20-inch Tesla Uberturbine wheel with visible 10 spokes, brake rotor, and red caliper."""
    objs: list[bpy.types.Object] = []
    # Outward direction along X: right side = +X, left side = -X
    sign = 1.0 if side == "right" else -1.0

    # Hollow tire with beveled shoulder so the rim opening is completely clear
    tire = make_hollow_cylinder(
        f"TeslaTire_{side}",
        outer_r=0.355,
        inner_r=0.252,
        depth=0.255,
        segments=44,
        mat=mats["tire_rubber"],
    )
    bevel = tire.modifiers.new("Bevel", "BEVEL")
    bevel.width = 0.032
    bevel.segments = 4
    objs.append(tire)

    # Hollow outer alloy rim lip (open center so spokes & brakes show clearly!)
    rim_lip = make_hollow_cylinder(
        f"TeslaRimLip_{side}",
        outer_r=0.258,
        inner_r=0.228,
        depth=0.242,
        segments=40,
        mat=mats["alloy_dark"],
    )
    objs.append(rim_lip)

    # Dark inner wheel drum set back toward car centerline
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32,
        radius=0.226,
        depth=0.04,
        location=(-sign * 0.08, 0.0, 0.0),
        rotation=(0.0, math.radians(90.0), 0.0),
    )
    backing = bpy.context.active_object
    backing.name = f"WheelBacking_{side}"
    backing.data.materials.append(mats["matte_black"])
    shade_smooth(backing)
    objs.append(backing)

    # Metallic brake rotor disc (sits just behind the turbine spokes)
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32,
        radius=0.185,
        depth=0.024,
        location=(sign * 0.03, 0.0, 0.0),
        rotation=(0.0, math.radians(90.0), 0.0),
    )
    rotor = bpy.context.active_object
    rotor.name = f"BrakeRotor_{side}"
    rotor.data.materials.append(mats["brake_steel"])
    shade_smooth(rotor)
    objs.append(rotor)

    # Red Tesla Performance brake caliper (clearly visible between the spokes!)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(sign * 0.048, 0.145, 0.055),
        rotation=(math.radians(-18.0), 0.0, 0.0),
        scale=(0.052, 0.072, 0.145),
    )
    caliper = bpy.context.active_object
    caliper.name = f"BrakeCaliper_{side}"
    bevel = caliper.modifiers.new("Bevel", "BEVEL")
    bevel.width = 0.012
    bevel.segments = 2
    caliper.data.materials.append(mats["caliper_red"])
    shade_smooth(caliper)
    objs.append(caliper)

    # 10 sculpted Uberturbine spokes (slightly dished outward at hub, sweeping into rim lip)
    n_spokes = 10
    for i in range(n_spokes):
        ang = (2.0 * math.pi * i) / n_spokes
        cy = math.cos(ang) * 0.135
        cz = math.sin(ang) * 0.135
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(sign * 0.095, cy, cz),
            rotation=(ang + 0.22 * sign, 0.0, 0.0),
            scale=(0.024, 0.215, 0.024),
        )
        spoke = bpy.context.active_object
        spoke.name = f"TurbineSpoke_{side}_{i}"
        spoke.data.materials.append(mats["alloy_dark"])
        objs.append(spoke)

    # Sculpted center hub + lug ring
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=28,
        radius=0.058,
        depth=0.036,
        location=(sign * 0.102, 0.0, 0.0),
        rotation=(0.0, math.radians(90.0), 0.0),
    )
    hub = bpy.context.active_object
    hub.name = f"CenterHub_{side}"
    hub.data.materials.append(mats["gloss_black"])
    shade_smooth(hub)
    objs.append(hub)

    return objs


def build_body_shell(mats: dict[str, bpy.types.Material]) -> list[bpy.types.Object]:
    """Build a unified smooth Model Y body where windshield, panoramic roof,
    and side greenhouse windows are flush material zones on the sculpted shell."""
    objs: list[bpy.types.Object] = []

    # Half-ring has 10 points (0..9), mirrored to 18 points around circumference:
    # 0: bottom-center          -> underbody (matte_black)
    # 1: rocker bottom outer    -> matte_black
    # 2: lower door             -> paint
    # 3: fender / door flare    -> paint
    # 4: beltline / window sill -> paint (below), glass_side (above in cabin spans!)
    # 5: upper side window      -> glass_side (in cabin spans)
    # 6: roof rail outer        -> paint (A/C pillar frame)
    # 7: roof rail inner edge   -> glass_dark (windshield / panoramic roof / rear glass)
    # 8: roof glass mid         -> glass_dark
    # 9: roof center            -> glass_dark
    def ring(
        w_bot: float,
        w_low: float,
        w_mid: float,
        w_belt: float,
        w_win: float,
        w_rail: float,
        z_bot: float,
        z_low: float,
        z_mid: float,
        z_belt: float,
        z_win: float,
        z_rail: float,
        z_roof: float,
    ) -> list[tuple[float, float]]:
        return [
            (0.00, z_bot),
            (w_bot, z_bot + 0.015),
            (w_low, z_low),
            (w_mid, z_mid),
            (w_belt, z_belt),
            (w_win, z_win),
            (w_rail, z_rail),
            (w_rail * 0.84, z_rail + (z_roof - z_rail) * 0.42),
            (w_rail * 0.44, z_roof - 0.012),
            (0.00, z_roof),
        ]

    # Carefully spaced sections with double-loop crisp transitions at windshield base & rear hatch
    sections: list[tuple[str, float, list[tuple[float, float]]]] = [
        ("nose_tip",   -2.34, ring(0.46, 0.58, 0.66, 0.62, 0.54, 0.46, 0.25, 0.34, 0.46, 0.56, 0.60, 0.63, 0.65)),
        ("nose_curve", -2.16, ring(0.70, 0.81, 0.88, 0.84, 0.76, 0.66, 0.22, 0.35, 0.53, 0.68, 0.72, 0.75, 0.77)),
        ("fender_f",   -1.84, ring(0.81, 0.90, 0.955, 0.92, 0.84, 0.74, 0.20, 0.38, 0.61, 0.80, 0.84, 0.87, 0.89)),
        ("wheel_f",    -1.445, ring(0.62, 0.70, 0.975, 0.94, 0.86, 0.76, 0.21, 0.52, 0.77, 0.89, 0.92, 0.95, 0.96)),
        ("cowl_pre",   -1.02, ring(0.80, 0.89, 0.955, 0.925, 0.86, 0.77, 0.20, 0.36, 0.64, 0.95, 0.98, 1.00, 1.015)),
        ("cowl_edge",  -0.95, ring(0.80, 0.90, 0.955, 0.925, 0.85, 0.76, 0.20, 0.36, 0.64, 0.96, 1.00, 1.02, 1.035)),
        ("ws_mid",     -0.52, ring(0.81, 0.91, 0.96, 0.925, 0.81, 0.71, 0.20, 0.35, 0.65, 1.01, 1.18, 1.32, 1.37)),
        ("ws_top",     -0.10, ring(0.82, 0.92, 0.965, 0.93, 0.78, 0.66, 0.20, 0.35, 0.66, 1.04, 1.30, 1.53, 1.60)),
        ("roof_peak",   0.35, ring(0.82, 0.92, 0.965, 0.935, 0.78, 0.66, 0.20, 0.35, 0.67, 1.06, 1.33, 1.56, 1.63)),
        ("roof_rear",   0.85, ring(0.81, 0.91, 0.97, 0.94, 0.78, 0.65, 0.20, 0.36, 0.68, 1.09, 1.30, 1.48, 1.545)),
        ("wheel_r",     1.445, ring(0.62, 0.70, 0.985, 0.945, 0.79, 0.64, 0.22, 0.54, 0.80, 1.12, 1.24, 1.34, 1.39)),
        ("hatch_end",   1.92, ring(0.77, 0.88, 0.945, 0.90, 0.79, 0.65, 0.24, 0.42, 0.73, 1.10, 1.13, 1.16, 1.185)),
        ("ducktail",    2.02, ring(0.76, 0.87, 0.935, 0.89, 0.78, 0.64, 0.25, 0.43, 0.73, 1.09, 1.12, 1.15, 1.17)),
        ("rear_fascia", 2.26, ring(0.64, 0.77, 0.85, 0.80, 0.71, 0.58, 0.28, 0.46, 0.73, 1.01, 1.03, 1.05, 1.065)),
        ("rear_tip",    2.35, ring(0.48, 0.60, 0.68, 0.62, 0.54, 0.44, 0.30, 0.46, 0.67, 0.89, 0.91, 0.93, 0.94)),
    ]

    mesh = bpy.data.meshes.new("ModelY_Body")
    body = bpy.data.objects.new("ModelY_Body", mesh)
    bpy.context.collection.objects.link(body)

    # Material slots on the unified body mesh
    mat_slots = [
        mats["paint"],        # 0: Pearl White clearcoat
        mats["glass_dark"],   # 1: Windshield + Panoramic Roof + Fastback Rear Glass
        mats["glass_side"],   # 2: Side Greenhouse Windows
        mats["matte_black"],  # 3: Underbody / rocker skirt / diffuser lip
        mats["gloss_black"],  # 4: Gloss black trim
    ]
    for m in mat_slots:
        body.data.materials.append(m)

    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    n_half = len(sections[0][2])  # 10 points -> 18 around ring
    for _tag, y, half_pts in sections:
        r_verts: list[bmesh.types.BMVert] = []
        for x, z in half_pts:
            r_verts.append(bm.verts.new((x, y, z)))
        for x, z in reversed(half_pts[1:-1]):
            r_verts.append(bm.verts.new((-x, y, z)))
        rings.append(r_verts)

    n_ring = len(rings[0])  # 18
    # Helper: map ring edge index j (0..17) to its symmetric half-index k (0..8)
    # Edges on right half: 0=(0-1), 1=(1-2), 2=(2-3), 3=(3-4), 4=(4-5), 5=(5-6), 6=(6-7), 7=(7-8), 8=(8-9)
    # Edges on left half:  9=(9-10 -> 8), 10=(10-11 -> 7), 11=(11-12 -> 6), 12=(12-13 -> 5), 13=(13-14 -> 4), ...
    def sym_edge(j: int) -> int:
        return j if j < (n_half - 1) else (n_ring - 1 - j)

    # Span indices:
    # 0: nose_tip -> nose_curve
    # 1: nose_curve -> fender_f
    # 2: fender_f -> wheel_f
    # 3: wheel_f -> cowl_pre
    # 4: cowl_pre -> cowl_edge
    # 5: cowl_edge -> ws_mid      (WINDSHIELD lower!)
    # 6: ws_mid -> ws_top         (WINDSHIELD upper + front side window!)
    # 7: ws_top -> roof_peak      (PANORAMIC ROOF + front door glass!)
    # 8: roof_peak -> roof_rear   (PANORAMIC ROOF + rear door glass!)
    # 9: roof_rear -> wheel_r     (REAR FASTBACK GLASS + rear quarter glass!)
    # 10: wheel_r -> hatch_end    (REAR FASTBACK GLASS!)
    # 11..13: ducktail -> rear_tip (PAINTED REAR HATCH & BUMPER)
    for i in range(len(rings) - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
            se = sym_edge(j)

            # Assign crisp material zone
            mat_idx = 0  # paint default
            if se == 0:
                mat_idx = 3  # underbody matte black
            elif se == 1 and 2 <= i <= 10:
                mat_idx = 3  # matte black lower rocker skirt
            elif 5 <= i <= 10:
                # Top panoramic glass canopy (edges 7 and 8; edge 6 is the continuous painted A/C-pillar roof rail!)
                if se in (7, 8):
                    mat_idx = 1  # glass_dark (windshield -> glass roof -> fastback rear glass!)
                # Side windows (edges 4 and 5 in cabin spans 6..9)
                elif se in (4, 5) and 6 <= i <= 9:
                    mat_idx = 2  # glass_side
                elif se == 5 and i == 5:
                    mat_idx = 4  # gloss black A-pillar mirror triangle
            f.material_index = mat_idx

    # Front & rear smooth caps
    y_f = sections[0][1] - 0.04
    cf = bm.verts.new((0.0, y_f, 0.46))
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        f = bm.faces.new((cf, rings[0][jn], rings[0][j]))
        f.material_index = 0

    y_r = sections[-1][1] + 0.04
    cr = bm.verts.new((0.0, y_r, 0.63))
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        f = bm.faces.new((cr, rings[-1][j], rings[-1][jn]))
        f.material_index = 0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    shade_smooth(body)
    sub = body.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    objs.append(body)

    # Dark recessed wheel-arch liners
    for axle_y, tag in ((-1.445, "Front"), (1.445, "Rear")):
        for side_x, side_tag in ((0.74, "R"), (-0.74, "L")):
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=28,
                radius=0.405,
                depth=0.34,
                location=(side_x, axle_y, 0.37),
                rotation=(0.0, math.radians(90.0), 0.0),
            )
            well = bpy.context.active_object
            well.name = f"WheelWell_{tag}_{side_tag}"
            well.data.materials.append(mats["matte_black"])
            shade_smooth(well)
            objs.append(well)

    # Signature Model Y matte-black fender arch cladding
    for axle_y, tag in ((-1.445, "Front"), (1.445, "Rear")):
        for side_sign, side_tag in ((1.0, "R"), (-1.0, "L")):
            bm_t = bmesh.new()
            m_t = bpy.data.meshes.new(f"FenderTrim_{tag}_{side_tag}")
            trim = bpy.data.objects.new(m_t.name, m_t)
            bpy.context.collection.objects.link(trim)
            n_seg = 22
            r_in = 0.392
            r_out = 0.438
            x_in = side_sign * 0.90
            x_out = side_sign * 0.962
            rings_t = []
            for i in range(n_seg + 1):
                ang = math.radians(-10.0 + 200.0 * (i / n_seg))
                cy = axle_y - math.cos(ang) * r_in
                cz = 0.36 + math.sin(ang) * r_in
                oy = axle_y - math.cos(ang) * r_out
                oz = 0.36 + math.sin(ang) * r_out
                rings_t.append((
                    bm_t.verts.new((x_in, cy, cz)),
                    bm_t.verts.new((x_out, cy, cz)),
                    bm_t.verts.new((x_out, oy, oz)),
                    bm_t.verts.new((x_in, oy, oz)),
                ))
            for i in range(n_seg):
                a, b = rings_t[i], rings_t[i + 1]
                for k in range(4):
                    kn = (k + 1) % 4
                    bm_t.faces.new((a[k], a[kn], b[kn], b[k]))
            bmesh.ops.recalc_face_normals(bm_t, faces=bm_t.faces)
            bm_t.to_mesh(m_t)
            bm_t.free()
            trim.data.materials.append(mats["matte_black"])
            shade_smooth(trim)
            objs.append(trim)

    # Flush-inset Front Lower Air Intake Grille (recessed cleanly inside nose contour!)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0, location=(0.0, -2.295, 0.31), scale=(0.98, 0.12, 0.11)
    )
    grille = bpy.context.active_object
    grille.name = "FrontLowerGrille"
    bevel = grille.modifiers.new("Bevel", "BEVEL")
    bevel.width = 0.028
    bevel.segments = 3
    grille.data.materials.append(mats["grille_dark"])
    shade_smooth(grille)
    objs.append(grille)

    # Sleek 2026 Model Y Juniper-style Front LED Lightbar + Smoked Lower Headlight Pods!
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, -2.33, 0.595),
        rotation=(math.radians(18.0), 0.0, 0.0),
        scale=(1.12, 0.055, 0.028),
    )
    front_bar = bpy.context.active_object
    front_bar.name = "FrontLightBar"
    bevel = front_bar.modifiers.new("Bevel", "BEVEL")
    bevel.width = 0.008
    front_bar.data.materials.append(mats["headlight_led"])
    shade_smooth(front_bar)
    objs.append(front_bar)

    for side in (-1.0, 1.0):
        # Swept side DRL wing blending from front lightbar along fenders
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(side * 0.67, -2.23, 0.615),
            rotation=(math.radians(15.0), side * math.radians(-10.0), side * math.radians(34.0)),
            scale=(0.30, 0.055, 0.032),
        )
        drl = bpy.context.active_object
        drl.name = f"HeadlightDRL_{'R' if side > 0 else 'L'}"
        bevel = drl.modifiers.new("Bevel", "BEVEL")
        bevel.width = 0.008
        drl.data.materials.append(mats["headlight_led"])
        shade_smooth(drl)
        objs.append(drl)

        # Smoked lower main projector housing
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(side * 0.66, -2.235, 0.48),
            rotation=(math.radians(6.0), 0.0, side * math.radians(30.0)),
            scale=(0.24, 0.075, 0.068),
        )
        hl_house = bpy.context.active_object
        hl_house.name = f"HeadlightHousing_{'R' if side > 0 else 'L'}"
        bevel = hl_house.modifiers.new("Bevel", "BEVEL")
        bevel.width = 0.015
        hl_house.data.materials.append(mats["headlight_housing"])
        shade_smooth(hl_house)
        objs.append(hl_house)

    # Sleek Flush Wrap-Around Rear Taillights + Juniper-style Full-Width Rear Light Bar!
    for side in (-1.0, 1.0):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=20, ring_count=12, radius=0.09,
            location=(side * 0.66, 2.255, 0.945),
        )
        tl_h = bpy.context.active_object
        tl_h.name = f"TaillightHousing_{'R' if side > 0 else 'L'}"
        tl_h.scale = (2.05, 0.95, 0.50)
        tl_h.rotation_euler = Euler(
            (math.radians(-6.0), side * math.radians(6.0), side * math.radians(-24.0)),
            "XYZ",
        )
        tl_h.data.materials.append(mats["taillight_housing"])
        shade_smooth(tl_h)
        objs.append(tl_h)

        # Glowing red LED signature taillight blade
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(side * 0.665, 2.295, 0.95),
            rotation=(math.radians(-4.0), 0.0, side * math.radians(-24.0)),
            scale=(0.34, 0.06, 0.042),
        )
        tl_led = bpy.context.active_object
        tl_led.name = f"TaillightLED_{'R' if side > 0 else 'L'}"
        bevel = tl_led.modifiers.new("Bevel", "BEVEL")
        bevel.width = 0.012
        tl_led.data.materials.append(mats["taillight_led"])
        shade_smooth(tl_led)
        objs.append(tl_led)

    # Full-width Juniper-style glowing rear lightbar across liftgate
    bpy.ops.mesh.primitive_cube_add(
        size=1.0, location=(0.0, 2.33, 0.955), scale=(1.22, 0.036, 0.030)
    )
    rear_bar = bpy.context.active_object
    rear_bar.name = "RearLightBar"
    bevel = rear_bar.modifiers.new("Bevel", "BEVEL")
    bevel.width = 0.008
    rear_bar.data.materials.append(mats["taillight_led"])
    shade_smooth(rear_bar)
    objs.append(rear_bar)

    # Rear matte-black diffuser nestled cleanly into lower rear bumper
    bpy.ops.mesh.primitive_cube_add(
        size=1.0, location=(0.0, 2.26, 0.34), scale=(1.22, 0.16, 0.15)
    )
    diffuser = bpy.context.active_object
    diffuser.name = "RearDiffuser"
    bevel = diffuser.modifiers.new("Bevel", "BEVEL")
    bevel.width = 0.03
    bevel.segments = 3
    diffuser.data.materials.append(mats["matte_black"])
    shade_smooth(diffuser)
    objs.append(diffuser)

    # Clean rear license plate + dark surround frame (proud of rear bumper)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, 2.375, 0.64),
        rotation=(math.radians(-6.0), 0.0, 0.0),
        scale=(0.33, 0.018, 0.17),
    )
    plate_frame = bpy.context.active_object
    plate_frame.name = "RearPlateFrame"
    plate_frame.data.materials.append(mats["gloss_black"])
    objs.append(plate_frame)

    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, 2.385, 0.64),
        rotation=(math.radians(-6.0), 0.0, 0.0),
        scale=(0.30, 0.012, 0.145),
    )
    plate = bpy.context.active_object
    plate.name = "RearLicensePlate"
    plate.data.materials.append(mats["plate_white"])
    objs.append(plate)

    # Carbon-black rear ducktail Performance lip spoiler
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, 2.09, 1.155),
        rotation=(math.radians(-12.0), 0.0, 0.0),
        scale=(1.24, 0.10, 0.022),
    )
    spoiler = bpy.context.active_object
    spoiler.name = "CarbonLipSpoiler"
    bevel = spoiler.modifiers.new("Bevel", "BEVEL")
    bevel.width = 0.006
    spoiler.data.materials.append(mats["gloss_black"])
    shade_smooth(spoiler)
    objs.append(spoiler)

    # Gloss-black B-pillar dividers, Autopilot fender repeater cameras, aero mirrors, flush handles
    for side in (-1.0, 1.0):
        # B-pillar bar (contains the side B-pillar Autopilot camera!)
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(side * 0.785, 0.24, 1.29),
            rotation=(0.0, side * math.radians(-26.0), 0.0),
            scale=(0.035, 0.11, 0.44),
        )
        bpillar = bpy.context.active_object
        bpillar.name = f"BPillar_{'R' if side > 0 else 'L'}"
        bpillar.data.materials.append(mats["gloss_black"])
        objs.append(bpillar)

        # Fender Autopilot repeater camera pod
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(side * 0.942, -0.96, 0.78),
            rotation=(0.0, 0.0, side * math.radians(4.0)),
            scale=(0.04, 0.17, 0.044),
        )
        rep = bpy.context.active_object
        rep.name = f"AutopilotRepeaterCam_{'R' if side > 0 else 'L'}"
        rep.data.materials.append(mats["gloss_black"])
        bevel = rep.modifiers.new("Bevel", "BEVEL")
        bevel.width = 0.008
        objs.append(rep)

        # Sleek aerodynamic side mirror
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(side * 0.94, -0.64, 1.015),
            rotation=(0.0, side * math.radians(-18.0), side * math.radians(16.0)),
            scale=(0.14, 0.055, 0.042),
        )
        stalk = bpy.context.active_object
        stalk.name = f"MirrorStalk_{'R' if side > 0 else 'L'}"
        stalk.data.materials.append(mats["matte_black"])
        objs.append(stalk)

        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=20, ring_count=12, radius=0.09,
            location=(side * 1.045, -0.63, 1.055),
        )
        mirror = bpy.context.active_object
        mirror.name = f"SideMirror_{'R' if side > 0 else 'L'}"
        mirror.scale = (1.18, 0.78, 0.58)
        mirror.data.materials.append(mats["paint"])
        shade_smooth(mirror)
        objs.append(mirror)

        # Flush matte-black Model Y door handles
        for handle_y, htag in ((0.02, "F"), (0.94, "R")):
            bpy.ops.mesh.primitive_cube_add(
                size=1.0,
                location=(side * 0.935, handle_y, 0.895),
                scale=(0.02, 0.165, 0.025),
            )
            handle = bpy.context.active_object
            handle.name = f"DoorHandle_{htag}_{'R' if side > 0 else 'L'}"
            handle.data.materials.append(mats["matte_black"])
            objs.append(handle)

    # Front & rear satin-chrome Tesla T badges
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, -2.18, 0.745),
        rotation=(math.radians(22.0), 0.0, 0.0),
        scale=(0.095, 0.014, 0.022),
    )
    badge_f = bpy.context.active_object
    badge_f.name = "TeslaBadgeFront"
    badge_f.data.materials.append(mats["chrome"])
    objs.append(badge_f)

    return objs


def export_selected_glb(filepath: Path, objs: list[bpy.types.Object]) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    filepath.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(filepath),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
    )
    print(f"Exported {filepath} ({filepath.stat().st_size / 1024:.1f} KB)")


def render_studio_previews(mats: dict[str, bpy.types.Material]) -> None:
    wheel_positions = [
        (0.83, -1.445, 0.355, "right"),
        (-0.83, -1.445, 0.355, "left"),
        (0.83, 1.445, 0.355, "right"),
        (-0.83, 1.445, 0.355, "left"),
    ]
    for wx, wy, wz, side in wheel_positions:
        for wo in build_wheel(mats, side):
            wo.location.x += wx
            wo.location.y += wy
            wo.location.z += wz

    bpy.ops.mesh.primitive_plane_add(size=28.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.data.materials.append(
        make_pbr_mat("StudioFloor", (0.11, 0.12, 0.14, 1.0), metallic=0.05, roughness=0.38)
    )

    world = bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    if hasattr(world, "use_nodes") and not world.use_nodes:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.42, 0.52, 0.68, 1.0)
    bg.inputs[1].default_value = 1.6

    bpy.ops.object.light_add(
        type="SUN",
        location=(6.0, -8.0, 10.0),
        rotation=(math.radians(46), 0.0, math.radians(32)),
    )
    bpy.context.active_object.data.energy = 3.8

    bpy.ops.object.light_add(
        type="AREA",
        location=(-6.0, 5.0, 6.0),
        rotation=(math.radians(52), 0.0, math.radians(-140)),
    )
    fill = bpy.context.active_object
    fill.data.energy = 500.0
    fill.data.size = 6.0

    bpy.ops.object.camera_add(location=(4.1, -5.0, 1.95))
    cam = bpy.context.active_object
    cam.data.lens = 45.0
    bpy.context.scene.camera = cam

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540

    for loc, out_path in (
        (Vector((4.1, -5.0, 1.95)), PREVIEW_FRONT),
        (Vector((-4.1, 5.0, 1.95)), PREVIEW_REAR),
    ):
        cam.location = loc
        direction = Vector((0.0, 0.0, 0.72)) - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"Rendered -> {out_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for side in ("left", "right"):
        clear_scene()
        mats = create_materials()
        wobjs = build_wheel(mats, side)
        export_selected_glb(OUT_DIR / f"tesla_model_y_wheel_{side}.glb", wobjs)

    clear_scene()
    mats = create_materials()
    body_objs = build_body_shell(mats)
    export_selected_glb(OUT_DIR / "tesla_model_y_body.glb", body_objs)

    if "--no-preview" not in sys.argv:
        render_studio_previews(mats)


if __name__ == "__main__":
    main()
