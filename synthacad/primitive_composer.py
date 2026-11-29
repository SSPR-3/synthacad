"""Sandboxed Composable Primitive Scene-Graph Composer for Arbitrary Prompts."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

import httpx

from .assembly_schema import AssemblySpec, PartSpec
from .config import DEFAULT_CODER_MODEL, MATERIAL_CATALOG, resolve_ollama_base_url

ALLOWED_PRIMITIVES = {"box", "cylinder", "cone", "sphere", "hollow_ring"}

PRIMITIVE_SYSTEM_PROMPT = """CAD primitive architect. Decompose the requested 3D object into 3 to 15 clean geometric primitives.
Allowed types: "box" (width_mm, length_mm, depth_mm), "cylinder" (diameter_mm, length_mm), "cone" (bottom_radius_mm, top_radius_mm, height_mm), "sphere" (radius_mm), "hollow_ring" (od_mm, id_mm, height_mm).
Output ONLY raw JSON:
{
  "title": "string",
  "primitives": [
    {"name": "part", "type": "cylinder", "params": {"diameter_mm": 40, "length_mm": 120}, "origin_mm": [0, 0, 0], "rotation_deg": [0, 0, 0], "material": "Aluminum 6061-T6"}
  ]
}"""


def _deterministic_arbitrary_template(prompt: str) -> Dict[str, Any]:
    p = prompt.lower()
    if any(k in p for k in ["rocket", "missile", "spacecraft"]):
        return {
            "title": "Two-Stage Aerospace Launch Vehicle",
            "source": "Deterministic Primitive Composer",
            "primitives": [
                {"name": "Main Booster Stage", "type": "cylinder", "params": {"diameter_mm": 44, "length_mm": 150}, "origin_mm": [0, 0, 0], "material": "Aluminum 6061-T6", "color_rgb": [226, 232, 240]},
                {"name": "Interstage Adapter Cone", "type": "cone", "params": {"bottom_radius_mm": 22, "top_radius_mm": 16, "height_mm": 28}, "origin_mm": [0, 0, 150], "material": "Titanium Ti-6Al-4V", "color_rgb": [71, 85, 105]},
                {"name": "Upper Payload Fairing", "type": "cylinder", "params": {"diameter_mm": 32, "length_mm": 55}, "origin_mm": [0, 0, 178], "material": "Aluminum 6061-T6", "color_rgb": [56, 189, 248]},
                {"name": "Ogive Nose Cone", "type": "cone", "params": {"bottom_radius_mm": 16, "top_radius_mm": 1.5, "height_mm": 45}, "origin_mm": [0, 0, 233], "material": "Copper C110", "color_rgb": [245, 158, 11]},
                {"name": "Stabilizer Fin +X", "type": "box", "params": {"width_mm": 24, "length_mm": 3, "depth_mm": 36}, "origin_mm": [34, 0, 4], "material": "Titanium Ti-6Al-4V", "color_rgb": [16, 185, 129]},
                {"name": "Stabilizer Fin -X", "type": "box", "params": {"width_mm": 24, "length_mm": 3, "depth_mm": 36}, "origin_mm": [-34, 0, 4], "material": "Titanium Ti-6Al-4V", "color_rgb": [16, 185, 129]},
                {"name": "Stabilizer Fin +Y", "type": "box", "params": {"width_mm": 3, "length_mm": 24, "depth_mm": 36}, "origin_mm": [0, 34, 4], "material": "Titanium Ti-6Al-4V", "color_rgb": [16, 185, 129]},
                {"name": "Stabilizer Fin -Y", "type": "box", "params": {"width_mm": 3, "length_mm": 24, "depth_mm": 36}, "origin_mm": [0, -34, 4], "material": "Titanium Ti-6Al-4V", "color_rgb": [16, 185, 129]},
            ],
        }
    if any(k in p for k in ["lamp", "light"]):
        return {
            "title": "Articulated Studio Desk Lamp",
            "source": "Deterministic Primitive Composer",
            "primitives": [
                {"name": "Weighted Base Disc", "type": "cylinder", "params": {"diameter_mm": 120, "length_mm": 14}, "origin_mm": [0, 0, 0], "material": "Structural Steel A36", "color_rgb": [71, 85, 105]},
                {"name": "Lower Mast Column", "type": "cylinder", "params": {"diameter_mm": 14, "length_mm": 140}, "origin_mm": [0, 0, 14], "material": "Aluminum 6061-T6", "color_rgb": [56, 189, 248]},
                {"name": "Articulated Upper Arm", "type": "box", "params": {"width_mm": 110, "length_mm": 12, "depth_mm": 12}, "origin_mm": [48, 0, 154], "material": "Aluminum 6061-T6", "color_rgb": [16, 185, 129]},
                {"name": "Conical Lamp Shade", "type": "cone", "params": {"bottom_radius_mm": 44, "top_radius_mm": 18, "height_mm": 45}, "origin_mm": [95, 0, 108], "material": "Copper C110", "color_rgb": [245, 158, 11]},
            ],
        }
    # Default: precision workshop table / pedestal
    return {
        "title": "Parametric Engineering Table Assembly",
        "source": "Deterministic Primitive Composer",
        "primitives": [
            {"name": "Table Top Slab", "type": "box", "params": {"width_mm": 220, "length_mm": 140, "depth_mm": 14}, "origin_mm": [0, 0, 90], "material": "Aluminum 6061-T6", "color_rgb": [56, 189, 248]},
            {"name": "Leg Front Left", "type": "cylinder", "params": {"diameter_mm": 14, "length_mm": 90}, "origin_mm": [-95, -55, 0], "material": "Structural Steel A36", "color_rgb": [148, 163, 184]},
            {"name": "Leg Front Right", "type": "cylinder", "params": {"diameter_mm": 14, "length_mm": 90}, "origin_mm": [95, -55, 0], "material": "Structural Steel A36", "color_rgb": [148, 163, 184]},
            {"name": "Leg Rear Left", "type": "cylinder", "params": {"diameter_mm": 14, "length_mm": 90}, "origin_mm": [-95, 55, 0], "material": "Structural Steel A36", "color_rgb": [148, 163, 184]},
            {"name": "Leg Rear Right", "type": "cylinder", "params": {"diameter_mm": 14, "length_mm": 90}, "origin_mm": [95, 55, 0], "material": "Structural Steel A36", "color_rgb": [148, 163, 184]},
        ],
    }


def compile_primitives_to_assembly(prompt: str, scene: Dict[str, Any]) -> AssemblySpec:
    """Safely convert a bounded primitive JSON scene graph into a validated AssemblySpec."""
    raw_prims = scene.get("primitives") or []
    parts: List[PartSpec] = []
    type_map = {
        "box": "box_solid",
        "cylinder": "cylinder",
        "cone": "cone_solid",
        "sphere": "sphere_solid",
        "hollow_ring": "hollow_ring",
    }
    for idx, item in enumerate(raw_prims[:25]):
        ptype = str(item.get("type", "box")).lower()
        if ptype not in ALLOWED_PRIMITIVES:
            continue
        mat_name = item.get("material", "Aluminum 6061-T6")
        if mat_name not in MATERIAL_CATALOG:
            mat_name = "Aluminum 6061-T6"
        mat_info = MATERIAL_CATALOG[mat_name]
        color = item.get("color_rgb") or mat_info["color_rgb"]
        origin = item.get("origin_mm") or [0.0, 0.0, 0.0]
        rot = item.get("rotation_deg") or [0.0, 0.0, 0.0]
        parts.append(
            PartSpec(
                part_id=f"{idx + 1:02d}_{re.sub(r'[^a-zA-Z0-9]+', '_', str(item.get('name', 'part'))).strip('_').lower()}",
                name=str(item.get("name", f"Primitive {idx + 1}")),
                role="primitive",
                shape_type=type_map[ptype],
                params=dict(item.get("params") or {}),
                origin_mm=[float(origin[0]), float(origin[1]), float(origin[2])],
                rotation_deg=[float(rot[0]), float(rot[1]), float(rot[2])],
                material=mat_name,
                appearance=mat_info["fusion_appearance"],
                color_rgb=[int(c) for c in color[:3]],
            )
        )

    if not parts:
        fallback = _deterministic_arbitrary_template(prompt)
        return compile_primitives_to_assembly(prompt, fallback)

    return AssemblySpec(
        assembly_id="arbitrary_composer",
        title=str(scene.get("title", f"Custom CAD: {prompt[:40]}")),
        department="Generative",
        description=f"Sandboxed Composable Primitive Scene Graph ({scene.get('source', 'Composer')})",
        parts=parts,
        joints=[],
    )


async def generate_arbitrary_assembly(prompt: str, use_llm: bool = True) -> AssemblySpec:
    """Ask qwen2.5-coder:7b for a safe JSON primitive scene graph with deterministic fallback."""
    if not use_llm:
        return compile_primitives_to_assembly(prompt, _deterministic_arbitrary_template(prompt))

    base_url = resolve_ollama_base_url()
    payload = {
        "model": DEFAULT_CODER_MODEL,
        "messages": [
            {"role": "system", "content": PRIMITIVE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "format": "json",
        "stream": False,
        "options": {"num_predict": 320, "temperature": 0.15},
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=3.0)) as client:
            resp = await client.post(f"{base_url}/api/chat", json=payload)
            if resp.status_code == 200:
                parsed = json.loads(resp.json().get("message", {}).get("content", "{}"))
                if isinstance(parsed.get("primitives"), list) and len(parsed["primitives"]) >= 2:
                    parsed["source"] = f"Local Ollama ({DEFAULT_CODER_MODEL})"
                    return compile_primitives_to_assembly(prompt, parsed)
    except Exception:
        pass
    return compile_primitives_to_assembly(prompt, _deterministic_arbitrary_template(prompt))
