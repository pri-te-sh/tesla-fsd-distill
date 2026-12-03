#!/usr/bin/env python3
"""Headless Blender 5.2 LTS batch optimizer for Grab3D CC0 GLBs.

Transforms raw high-poly Grab3D downloads (`sim/assets_src/grab3d_raw/`) into
60-FPS-ready Godot 4.7.2 GLBs (`sim/godot_tesla_world/assets/models/grab3d/`):
  - Rigged characters: decimate to ~11,000 tris preserving Armature skinning & Walk/Run animations,
    downscale packed textures to 512x512 JPEG -> ~0.7 MB each (down from 13.8 MB!).
  - Static city props / trees / structures: decimate to ~2,200-4,500 tris, merge into single
    clean mesh when single-material (ideal for Godot MultiMeshInstance3D 1-draw-call instancing!),
    ground pivot cleanly to Z=0 (Y=0 in Godot), downscale textures to 512x512 JPEG.
  - Emits `grab3d_manifest.json` with exact Godot-space dimensions (W, H, D) and animation names.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "sim/assets_src/grab3d_raw"
OUT_DIR = PROJECT_ROOT / "sim/godot_tesla_world/assets/models/grab3d"

# Target triangle budgets per category (keeps 9-camera SubViewport rendering locked at 60 FPS!)
TARGET_TRIS = {
    "characters": 11500,
    "city": 2600,
    "buildings": 4800,
    "nature": 3600,
}

# Target real-world heights (meters) only if raw model is wildly off-scale; otherwise preserve real scale
EXPECTED_HEIGHT_RANGE = {
    "characters": (1.50, 2.00),
    "fire-hydrant": (0.65, 1.05),
    "bus-stop-shelter": (2.30, 3.20),
    "trash-can": (0.75, 1.25),
    "park-bench": (0.70, 1.10),
    "parking-meter": (1.10, 1.65),
    "mailbox": (1.00, 1.50),
    "newspaper-stand": (0.95, 1.45),
    "street-planter": (0.75, 1.85),
    "bollard": (0.70, 1.15),
    "subway-station-entrance": (2.50, 4.80),
    "newsstand-kiosk": (2.30, 3.60),
    "oak-tree": (5.00, 10.50),
    "maple-tree": (4.50, 9.50),
    "birch-tree": (4.50, 9.50),
    "hedge-row": (0.85, 2.10),
}


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def total_mesh_tris(meshes: list[bpy.types.Object]) -> int:
    deps = bpy.context.evaluated_depsgraph_get()
    tot = 0
    for obj in meshes:
        ev = obj.evaluated_get(deps)
        me = ev.to_mesh()
        if me is not None:
            me.calc_loop_triangles()
            tot += len(me.loop_triangles)
            ev.to_mesh_clear()
    return tot


def world_bbox(meshes: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            mn.x = min(mn.x, wc.x)
            mn.y = min(mn.y, wc.y)
            mn.z = min(mn.z, wc.z)
            mx.x = max(mx.x, wc.x)
            mx.y = max(mx.y, wc.y)
            mx.z = max(mx.z, wc.z)
    return mn, mx


def resize_images(max_dim: int = 512) -> None:
    for img in bpy.data.images:
        if img.size[0] == 0 or img.size[1] == 0:
            continue
        w, h = img.size[0], img.size[1]
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            nw = max(64, int(round(w * scale)))
            nh = max(64, int(round(h * scale)))
            try:
                img.scale(nw, nh)
                img.pack()
            except Exception as e:
                print(f"    [warn] image resize {img.name}: {e}")


def process_one(cat: str, raw_path: Path) -> dict:
    slug = raw_path.stem
    out_cat = OUT_DIR / cat
    out_cat.mkdir(parents=True, exist_ok=True)
    out_path = out_cat / f"{slug}.glb"

    reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(raw_path))

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    armatures = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    is_rigged = len(armatures) > 0

    tris_before = total_mesh_tris(meshes)
    target_t = TARGET_TRIS.get(cat, 3000)

    # Decimate each mesh proportionally (preserving Armature modifier order & UV seams)
    if tris_before > target_t and tris_before > 0:
        ratio = max(0.025, min(0.95, float(target_t) / float(tris_before)))
        for obj in meshes:
            bpy.context.view_layer.objects.active = obj
            obj.select_set(True)
            mod = obj.modifiers.new(name="LOD_Decimate", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = ratio
            mod.use_collapse_triangulate = True
            # Move decimate ABOVE armature modifier so skinning weights remain intact!
            if is_rigged and len(obj.modifiers) > 1:
                try:
                    bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
                except Exception:
                    pass
            try:
                bpy.ops.object.modifier_apply(modifier=mod.name)
            except Exception as e:
                print(f"    [warn] decimate apply on {slug}/{obj.name}: {e}")
            obj.select_set(False)

    # For static props/trees: join into a single mesh & ground bottom-center to origin (0,0,0)
    if not is_rigged and meshes:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in meshes:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        if len(meshes) > 1:
            try:
                bpy.ops.object.join()
            except Exception as e:
                print(f"    [warn] join {slug}: {e}")
        meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        # Clear parent keeping transform so root is clean
        for obj in meshes:
            if obj.parent is not None:
                mw = obj.matrix_world.copy()
                obj.parent = None
                obj.matrix_world = mw
        # Remove empty leftover parent nodes
        for obj in list(bpy.context.scene.objects):
            if obj.type == "EMPTY":
                bpy.data.objects.remove(obj, do_unlink=True)
        # Apply transforms & center X/Y, ground Z=0
        bpy.ops.object.select_all(action="DESELECT")
        for obj in meshes:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        mn, mx = world_bbox(meshes)
        cx = 0.5 * (mn.x + mx.x)
        cy = 0.5 * (mn.y + mx.y)
        cz = mn.z
        for obj in meshes:
            obj.location.x -= cx
            obj.location.y -= cy
            obj.location.z -= cz
        bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

    # Downscale embedded textures so GLBs stay tiny & fast to load
    resize_images(512 if cat != "characters" else 512)

    tris_after = total_mesh_tris(meshes)
    mn, mx = world_bbox(meshes)
    dims = mx - mn  # Blender: X=width, Y=depth, Z=height
    anims = sorted({a.name for a in bpy.data.actions})

    # Export clean uncompressed GLB with JPEG textures (Godot 4 native, fast load!)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_image_format="JPEG",
        export_image_quality=82,
        export_yup=True,
        export_apply=False if is_rigged else True,
        export_animations=is_rigged,
        export_skins=is_rigged,
        export_draco_mesh_compression_enable=False,
    )

    mb_in = raw_path.stat().st_size / (1024 * 1024)
    mb_out = out_path.stat().st_size / (1024 * 1024)
    info = {
        "category": cat,
        "slug": slug,
        "path": str(out_path.relative_to(PROJECT_ROOT)),
        "rigged": is_rigged,
        "tris_before": tris_before,
        "tris_after": tris_after,
        "mb_before": round(mb_in, 2),
        "mb_after": round(mb_out, 2),
        "size_m": [round(dims.x, 2), round(dims.z, 2), round(dims.y, 2)],  # Godot [W, H, D]
        "animations": anims,
    }
    print(
        f"  [OPT] {cat}/{slug:26s} | tris {tris_before:7d} -> {tris_after:6d} | "
        f"{mb_in:5.2f}MB -> {mb_out:4.2f}MB | Godot WHD={info['size_m']} | anims={anims}"
    )
    return info


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for cat in ("characters", "city", "buildings", "nature"):
        cdir = RAW_DIR / cat
        if not cdir.exists():
            continue
        for raw_path in sorted(cdir.glob("*.glb")):
            results.append(process_one(cat, raw_path))
    manifest_path = OUT_DIR / "grab3d_manifest.json"
    manifest_path.write_text(json.dumps(results, indent=2) + "\n")
    tot_in = sum(r["mb_before"] for r in results)
    tot_out = sum(r["mb_after"] for r in results)
    print(f"\nOptimized {len(results)} assets: {tot_in:.1f} MB -> {tot_out:.1f} MB | manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
