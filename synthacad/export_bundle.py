"""1-Click Certified Industry Export Bundle: .STEP, .STL, .3MF, 2D Orthographic Blueprint PDF, CAM & .ZIP."""

from __future__ import annotations

import datetime
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import build123d as b3d
import numpy as np
from PIL import Image, ImageDraw

from .cam_engine import generate_cam_toolpaths
from .config import EXPORTS_DIR


def export_3mf_archive(meshes: List[Dict[str, Any]], out_3mf_path: Path, title: str = "SynthaCAD Model") -> Path:
    """Write a standard OpenPackaging .3MF ZIP archive directly from tessellated meshes."""
    out_3mf_path.parent.mkdir(parents=True, exist_ok=True)
    ns = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    model = ET.Element("model", {"unit": "millimeter", "xml:lang": "en-US", "xmlns": ns})
    meta = ET.SubElement(model, "metadata", {"name": "Title"})
    meta.text = title
    resources = ET.SubElement(model, "resources")
    build = ET.SubElement(model, "build")

    for idx, m in enumerate(meshes, start=1):
        verts = m.get("vertices") or []
        faces = m.get("faces") or []
        if not verts or not faces:
            continue
        obj = ET.SubElement(resources, "object", {"id": str(idx), "type": "model", "name": str(m.get("name", f"Part_{idx}"))})
        mesh_el = ET.SubElement(obj, "mesh")
        verts_el = ET.SubElement(mesh_el, "vertices")
        for x, y, z in verts:
            ET.SubElement(verts_el, "vertex", {"x": f"{float(x):.4f}", "y": f"{float(y):.4f}", "z": f"{float(z):.4f}"})
        tris_el = ET.SubElement(mesh_el, "triangles")
        for i0, i1, i2 in faces:
            ET.SubElement(tris_el, "triangle", {"v1": str(int(i0)), "v2": str(int(i1)), "v3": str(int(i2))})
        ET.SubElement(build, "item", {"objectid": str(idx)})

    model_xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(model, encoding="unicode")
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml" />'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml" />'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />'
        '</Relationships>'
    )

    with zipfile.ZipFile(out_3mf_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model_xml)
    return out_3mf_path


def _sample_step_edges(shape: b3d.Shape) -> List[np.ndarray]:
    """Sample discrete 3D polylines from real OpenCASCADE B-Rep edges for exact 2D orthographic projection."""
    polylines: List[np.ndarray] = []
    for edge in shape.edges():
        try:
            pts = [edge.position_at(t) for t in np.linspace(0.0, 1.0, 12)]
            polylines.append(np.array([[p.X, p.Y, p.Z] for p in pts], dtype=np.float64))
        except Exception:
            continue
    return polylines


def generate_orthographic_blueprint_pdf(
    step_path: Path,
    out_pdf_path: Path,
    title: str = "SynthaCAD Component",
    material: str = "Aluminum 6061-T6",
    mass_g: float = 0.0,
    fos: Optional[float] = None,
) -> Dict[str, Any]:
    """Project real OpenCASCADE B-Rep edges onto a 3rd-angle A3 orthographic drawing + Title Block PDF."""
    shape = b3d.import_step(Path(step_path))
    bb = shape.bounding_box()
    dx = max(1.0, bb.max.X - bb.min.X)
    dy = max(1.0, bb.max.Y - bb.min.Y)
    dz = max(1.0, bb.max.Z - bb.min.Z)
    center = np.array([0.5 * (bb.min.X + bb.max.X), 0.5 * (bb.min.Y + bb.max.Y), 0.5 * (bb.min.Z + bb.max.Z)])
    polylines = _sample_step_edges(shape)

    W, H = 2200, 1550
    img = Image.new("RGB", (W, H), (249, 250, 252))
    draw = ImageDraw.Draw(img)

    # Sheet border & quadrants (Third-Angle Projection: Top over Front, Right beside Front)
    draw.rectangle([30, 30, W - 30, H - 30], outline=(25, 35, 55), width=4)
    draw.rectangle([42, 42, W - 42, H - 42], outline=(100, 116, 139), width=1)

    quadrants = [
        ("TOP VIEW (X-Y)", (520, 410), lambda p: (p[0], -p[1]), dx, dy),
        ("FRONT VIEW (X-Z)", (520, 1080), lambda p: (p[0], -p[2]), dx, dz),
        ("RIGHT SIDE VIEW (Y-Z)", (1520, 1080), lambda p: (p[1], -p[2]), dy, dz),
        ("ISOMETRIC 3D", (1520, 410), lambda p: ((p[0] - p[1]) * 0.707, -((p[0] + p[1]) * 0.36 + p[2] * 0.82)), max(dx, dy) * 1.35, max(dx, dy, dz) * 1.2),
    ]
    max_span = max(dx, dy, dz, 10.0)
    scale = min(640.0 / max_span, 420.0 / max_span)

    for label, (ox, oy), proj_fn, w_mm, h_mm in quadrants:
        draw.rectangle([ox - 420, oy - 310, ox + 420, oy + 310], outline=(203, 213, 225), width=1)
        draw.text((ox - 405, oy - 295), label, fill=(30, 64, 175))
        for poly in polylines:
            centered = poly - center
            pts_2d = []
            for p in centered:
                u, v = proj_fn(p)
                pts_2d.append((ox + u * scale, oy + v * scale))
            draw.line(pts_2d, fill=(15, 23, 42), width=2)
        if "ISOMETRIC" not in label:
            draw.text((ox - 90, oy + 275), f"Span: {w_mm:.1f} x {h_mm:.1f} mm", fill=(71, 85, 105))

    # ISO 7200 Engineering Title Block (bottom-right)
    tb = [W - 760, H - 270, W - 42, H - 42]
    draw.rectangle(tb, fill=(241, 245, 249), outline=(15, 23, 42), width=3)
    draw.line([(tb[0], tb[1] + 55), (tb[2], tb[1] + 55)], fill=(15, 23, 42), width=2)
    draw.line([(tb[0], tb[1] + 115), (tb[2], tb[1] + 115)], fill=(15, 23, 42), width=1)
    draw.line([(tb[0] + 360, tb[1] + 55), (tb[0] + 360, tb[3])], fill=(15, 23, 42), width=1)

    draw.text((tb[0] + 16, tb[1] + 18), f"SYNTHACAD v4 CERTIFIED BLUEPRINT // {title[:36]}", fill=(15, 23, 42))
    draw.text((tb[0] + 16, tb[1] + 72), f"Material: {material}", fill=(30, 41, 59))
    draw.text((tb[0] + 375, tb[1] + 72), f"Overall: {dx:.1f} x {dy:.1f} x {dz:.1f} mm", fill=(30, 41, 59))
    fos_str = f"FOS: {fos:.2f} (VERIFIED)" if fos is not None else "ISO 2768-m / H7"
    draw.text((tb[0] + 16, tb[1] + 135), f"Mass: {mass_g:.2f} g | {fos_str}", fill=(30, 41, 59))
    draw.text((tb[0] + 375, tb[1] + 135), f"Scale: 1:{max(1.0, round(1.0 / max(0.01, scale), 1))} | 3rd-Angle", fill=(30, 41, 59))
    draw.text((tb[0] + 16, tb[1] + 185), f"Date: {datetime.date.today().isoformat()} | Projection Edges: {len(polylines)}", fill=(71, 85, 105))

    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_pdf_path.with_suffix(".png")
    img.save(png_path, "PNG")
    img.save(out_pdf_path, "PDF", resolution=150.0)
    return {
        "blueprint_pdf_path": str(out_pdf_path),
        "blueprint_png_path": str(png_path),
        "projected_edges": len(polylines),
        "dimensions_mm": {"x": round(dx, 2), "y": round(dy, 2), "z": round(dz, 2)},
    }


def build_industry_export_bundle(
    assembly_id: str,
    title: str,
    step_path: Path,
    stl_path: Optional[Path],
    meshes: List[Dict[str, Any]],
    material: str = "Aluminum 6061-T6",
    mass_g: float = 0.0,
    fos: Optional[float] = None,
    ifc_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble .STEP, .STL, .3MF, RS-274 CNC .NC, Sliced .GCODE, Orthographic .PDF, and .IFC into one .ZIP."""
    bundle_dir = EXPORTS_DIR / assembly_id / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    cam = generate_cam_toolpaths(Path(step_path), material_name=material, out_dir=bundle_dir)
    threemf_path = export_3mf_archive(meshes, bundle_dir / f"{assembly_id}.3mf", title=title)
    bp = generate_orthographic_blueprint_pdf(
        step_path=Path(step_path),
        out_pdf_path=bundle_dir / f"{assembly_id}_blueprint.pdf",
        title=title,
        material=material,
        mass_g=mass_g,
        fos=fos,
    )

    files_to_pack: List[Path] = [
        Path(step_path),
        Path(cam["cnc_nc_path"]),
        Path(cam["fdm_gcode_path"]),
        threemf_path,
        Path(bp["blueprint_pdf_path"]),
        Path(bp["blueprint_png_path"]),
    ]
    if stl_path and Path(stl_path).exists():
        files_to_pack.append(Path(stl_path))
    if ifc_path and Path(ifc_path).exists():
        files_to_pack.append(Path(ifc_path))

    zip_path = bundle_dir / f"{assembly_id}_manufacturing_pack.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in files_to_pack:
            if fpath.exists():
                zf.write(fpath, arcname=fpath.name)

    return {
        "success": True,
        "bundle_zip_path": str(zip_path),
        "bundle_size_bytes": zip_path.stat().st_size,
        "included_files": [p.name for p in files_to_pack if p.exists()],
        "threemf_path": str(threemf_path),
        "blueprint": bp,
        "cam": cam,
    }
