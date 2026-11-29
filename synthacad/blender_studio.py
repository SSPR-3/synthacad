"""Photoreal Studio Pipeline: BlenderMCP Probe + Cycles PBR Scene Exporter + 360° Turntable GIF Renderer."""

from __future__ import annotations

import base64
import json
import math
import os
import shutil
import socket
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw

from .config import EXPORTS_DIR, MATERIAL_CATALOG


def detect_blender_and_mcp(host: Optional[str] = None, port: Optional[int] = None) -> Dict[str, Any]:
    """Empirically check local Blender installation and BlenderMCP TCP server (127.0.0.1:9877)."""
    target_host = host or os.environ.get("SYNTHACAD_BLENDER_HOST", "127.0.0.1")
    target_port = int(port or os.environ.get("SYNTHACAD_BLENDER_PORT", "9877"))

    blender_exe = shutil.which("blender")
    if not blender_exe:
        for base in [Path(r"C:\Program Files\Blender Foundation"), Path(r"C:\Program Files (x86)\Blender Foundation")]:
            if base.exists():
                found = sorted(base.glob("**/blender.exe"))
                if found:
                    blender_exe = str(found[-1])
                    break

    mcp_connected = False
    mcp_error = None
    try:
        with socket.create_connection((target_host, target_port), timeout=0.6) as s:
            s.settimeout(0.6)
            s.sendall(json.dumps({"type": "get_scene_info", "params": {}}).encode("utf-8"))
            reply = s.recv(4096)
            mcp_connected = len(reply) > 0
    except Exception as exc:
        mcp_error = f"{type(exc).__name__}: {exc}"

    return {
        "blender_installed": bool(blender_exe),
        "blender_exe": blender_exe,
        "blender_mcp_online": mcp_connected,
        "blender_mcp_endpoint": f"{target_host}:{target_port}",
        "status": "ONLINE" if mcp_connected else ("CLI_READY" if blender_exe else "OFFLINE: blender.exe not installed & BlenderMCP offline"),
        "mcp_error": None if mcp_connected else mcp_error,
    }


def generate_blender_studio_script(
    stl_path: Path,
    material_name: str,
    out_dir: Path,
    frames: int = 72,
) -> Path:
    """Emit a self-contained Blender 4.x Cycles PBR + 360° turntable Python script."""
    mat = MATERIAL_CATALOG.get(material_name, MATERIAL_CATALOG["Aluminum 6061-T6"])
    rgb = [round(c / 255.0, 3) for c in mat.get("color_rgb", [180, 200, 220])]
    metallic = 0.05 if ("Concrete" in material_name or "Rubber" in material_name or "Glass" in material_name) else 0.92
    roughness = 0.05 if "Glass" in material_name else (0.78 if "Rubber" in material_name else 0.24)
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = out_dir / "blender_studio_scene.py"
    render_out = (out_dir / "cycles_turntable_").as_posix()

    script_text = f'''"""Auto-generated Blender 4.x Cycles Studio & 360-degree Turntable Script for SynthaCAD v4."""
import math
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 64
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.frame_start = 1
scene.frame_end = {int(frames)}

bpy.ops.wm.stl_import(filepath=r"{str(stl_path)}")
obj = bpy.context.selected_objects[0]
bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
obj.location = (0.0, 0.0, 0.0)

mat = bpy.data.materials.new(name="{material_name}")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = ({rgb[0]}, {rgb[1]}, {rgb[2]}, 1.0)
bsdf.inputs["Metallic"].default_value = {metallic}
bsdf.inputs["Roughness"].default_value = {roughness}
obj.data.materials.append(mat)

# Three-point studio lighting + pivot turntable camera
for name, loc, energy in [
    ("KeyLight", (4.0, -4.0, 5.0), 800.0),
    ("FillLight", (-4.5, -2.5, 3.0), 320.0),
    ("RimLight", (0.0, 5.0, 4.0), 500.0),
]:
    bpy.ops.object.light_add(type='AREA', location=loc)
    light = bpy.context.active_object
    light.name = name
    light.data.energy = energy

bpy.ops.object.empty_add(type='PLAIN_AXES', location=(0.0, 0.0, 0.0))
pivot = bpy.context.active_object
bpy.ops.object.camera_add(location=(0.0, -3.5, 1.8))
cam = bpy.context.active_object
cam.parent = pivot
scene.camera = cam

pivot.rotation_euler = (0.0, 0.0, 0.0)
pivot.keyframe_insert(data_path="rotation_euler", frame=1)
pivot.rotation_euler = (0.0, 0.0, 2.0 * math.pi)
pivot.keyframe_insert(data_path="rotation_euler", frame={int(frames) + 1})

scene.render.filepath = "{render_out}"
bpy.ops.render.render(animation=True)
'''
    script_path.write_text(script_text, encoding="utf-8")
    return script_path


def _rasterize_view(
    meshes: List[Dict[str, Any]],
    yaw: float,
    pitch: float,
    width: int = 420,
    height: int = 300,
    label: str = "",
) -> Image.Image:
    """Painter-sorted software 3D shaded rasterizer from tessellated triangle & heatmap buffers."""
    img = Image.new("RGB", (width, height), (9, 13, 22))
    draw = ImageDraw.Draw(img)

    # Subtle studio grid lines
    for gx in range(0, width, 42):
        draw.line([(gx, 0), (gx, height)], fill=(18, 25, 38), width=1)
    for gy in range(0, height, 42):
        draw.line([(0, gy), (width, gy)], fill=(18, 25, 38), width=1)

    if not meshes:
        draw.text((20, height // 2), "No mesh geometry", fill=(148, 163, 184))
        return img

    all_v = np.vstack([np.asarray(m["vertices"], dtype=np.float64) for m in meshes if m.get("vertices")])
    vmin = all_v.min(axis=0)
    vmax = all_v.max(axis=0)
    center = 0.5 * (vmin + vmax)
    span = float(max(10.0, np.max(vmax - vmin)))
    scale = min(width, height) * 0.70 / span

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    tri_queue = []
    for m in meshes:
        verts = np.asarray(m.get("vertices") or [], dtype=np.float64)
        faces = np.asarray(m.get("faces") or [], dtype=np.int64)
        if len(verts) == 0 or len(faces) == 0:
            continue
        stride = max(1, len(faces) // 4500)
        faces_sub = faces[::stride]
        face_cols = m.get("face_colors")
        if face_cols and len(face_cols) == len(faces):
            cols_arr = np.asarray(face_cols[::stride], dtype=np.float64)
        else:
            base_c = np.asarray(m.get("color_rgb") or [56, 189, 248], dtype=np.float64)
            cols_arr = np.tile(base_c, (len(faces_sub), 1))

        pts = verts - center
        x1 = pts[:, 0] * cy - pts[:, 1] * sy
        y1 = pts[:, 0] * sy + pts[:, 1] * cy
        y2 = y1 * cp - pts[:, 2] * sp
        z2 = y1 * sp + pts[:, 2] * cp
        sx = width * 0.5 + x1 * scale
        sy_px = height * 0.52 - z2 * scale

        p0 = np.stack([sx[faces_sub[:, 0]], sy_px[faces_sub[:, 0]]], axis=1)
        p1 = np.stack([sx[faces_sub[:, 1]], sy_px[faces_sub[:, 1]]], axis=1)
        p2 = np.stack([sx[faces_sub[:, 2]], sy_px[faces_sub[:, 2]]], axis=1)
        nz = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        keep = nz < 0.0
        if not np.any(keep):
            continue

        z_depth = (y2[faces_sub[keep, 0]] + y2[faces_sub[keep, 1]] + y2[faces_sub[keep, 2]]) / 3.0
        nz_k = np.abs(nz[keep])
        denom = np.abs((p1[keep, 0] - p0[keep, 0]) * (p2[keep, 1] - p0[keep, 1])) + 90.0
        shade = 0.42 + 0.58 * np.minimum(1.0, nz_k / denom)
        c_keep = np.clip(cols_arr[keep] * shade[:, None], 0, 255).astype(np.uint8)

        p0k, p1k, p2k = p0[keep], p1[keep], p2[keep]
        for i in range(len(z_depth)):
            tri_queue.append((
                float(z_depth[i]),
                (float(p0k[i, 0]), float(p0k[i, 1]), float(p1k[i, 0]), float(p1k[i, 1]), float(p2k[i, 0]), float(p2k[i, 1])),
                (int(c_keep[i, 0]), int(c_keep[i, 1]), int(c_keep[i, 2])),
            ))

    tri_queue.sort(key=lambda item: item[0])
    for _, coords, fill_rgb in tri_queue:
        draw.polygon(coords, fill=fill_rgb)

    if label:
        draw.text((10, 10), label, fill=(226, 232, 240))
    return img


def render_turntable_studio(
    assembly_id: str,
    title: str,
    meshes: List[Dict[str, Any]],
    stl_path: Optional[Path] = None,
    material_name: str = "Aluminum 6061-T6",
    frames: int = 24,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Probe live Blender/BlenderMCP, write ready Cycles PBR bpy script, and always render an
    offline 360° animated turntable .GIF + 4-angle studio sheet from real 3D meshes.
    """
    studio_dir = Path(out_dir) if out_dir else (EXPORTS_DIR / assembly_id / "studio")
    studio_dir.mkdir(parents=True, exist_ok=True)

    probe = detect_blender_and_mcp()
    script_path: Optional[str] = None
    if stl_path and Path(stl_path).exists():
        script_path = str(generate_blender_studio_script(Path(stl_path), material_name, studio_dir, frames=72))

    # Render 360° turntable GIF frames
    gif_frames: List[Image.Image] = []
    n_frames = max(8, min(36, int(frames)))
    for i in range(n_frames):
        ang = (2.0 * math.pi * i) / n_frames
        gif_frames.append(_rasterize_view(meshes, yaw=0.65 + ang, pitch=0.45, width=420, height=300, label=f"{title[:34]} • {round(i * 360 / n_frames)}°"))

    gif_path = studio_dir / f"{assembly_id}_turntable_360.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=85,
        loop=0,
    )

    # Render 2x2 quad studio contact sheet
    sheet = Image.new("RGB", (840, 600), (9, 13, 22))
    views = [
        ("ISO 3D", 0.65, 0.45, 0, 0),
        ("FRONT", 0.0, 0.05, 420, 0),
        ("SIDE", math.pi / 2.0, 0.05, 0, 300),
        ("TOP", 0.0, 1.48, 420, 300),
    ]
    for vname, yw, pt, ox, oy in views:
        sheet.paste(_rasterize_view(meshes, yaw=yw, pitch=pt, width=420, height=300, label=f"{title[:26]} [{vname}]"), (ox, oy))
    sheet_path = studio_dir / f"{assembly_id}_studio_views.png"
    sheet.save(sheet_path)

    gif_b64 = base64.b64encode(gif_path.read_bytes()).decode("ascii")
    return {
        "success": True,
        "blender_status": probe,
        "blender_cycles_script": script_path,
        "turntable_gif_path": str(gif_path),
        "studio_sheet_path": str(sheet_path),
        "frames_rendered": n_frames,
        "turntable_gif_data_uri": f"data:image/gif;base64,{gif_b64}",
    }
