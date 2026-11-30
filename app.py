"""
SynthACAD - Agentic CAD Parameter, BOM Decomposition & Pre-Flight Validation Server
Serves Web UI on http://127.0.0.1:8000
- 100% Local Ollama Vision-Language (qwen2.5vl:3b) Inference (timeout=45.0)
- Multi-Modal 2D Conceptual Sketch Upload Support (Base64 VLM Reasoning)
- Arbitrary Bolt Count (2 to 16) with dedicated numeric slider/input & exact SVG PCD rendering
- Live Animated VLM Progress Banner with 100ms precision elapsed-seconds counter & completion badge
- ISO Engineering Tolerances & Multi-Row BOM enforcement in qwen2.5vl:3b
- 4 CAD Topologies: circular_flange, l_bracket, slotted_plate, rectangular_plate
- shape_type and bolt_count in JSON Feature DAG & TCP 127.0.0.1:9876 Fusion 360 Bridge
"""

import asyncio
import math
import json
import re
import socket
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, List

import httpx
from pydantic import BaseModel, Field
from shapely.geometry import box, Point, Polygon, LineString
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from synthacad.agent_orchestrator import classify_design_intent, run_closed_loop_pipeline
from synthacad.assembly_schema import resolve_coupled_assembly
from synthacad.benchmark_suite import run_200_part_benchmark
from synthacad.bim_foundation import generate_bim_house_ifc, validate_bim_ifc
from synthacad.blender_studio import detect_blender_and_mcp, render_turntable_studio
from synthacad.cam_engine import detect_external_slicers, extract_gcode_toolpath_segments
from synthacad.catalog import list_catalog_metadata
from synthacad.civil_planner import build_civil_floorplan_assembly, parse_civil_prompt
from synthacad.config import (
    DEFAULT_TEXT_MODEL,
    DEFAULT_VLM_MODEL,
    EXPORTS_DIR,
    FUSION_DEFAULT_HOST,
    FUSION_DEFAULT_PORT,
    REPO_DIR,
    SCREENSHOTS_DIR,
    resolve_ollama_base_url,
)
from synthacad.export_bundle import build_industry_export_bundle
from synthacad.fea_engine import detect_calculix_binary, run_part_fea
from synthacad.fusion_launcher import get_fusion_setup_info, launch_fusion360
from synthacad.ip_publication import execute_7_act_demo_sequence, generate_month6_ip_and_manuscript
from synthacad.macro_conversational import parse_macro_conversation
from synthacad.macro_objects import list_macro_metadata, resolve_macro_object
from synthacad.ocp_validator import validate_and_export_assembly
from synthacad.primitive_composer import generate_arbitrary_assembly
from synthacad.simp_lightweight import simp_lightweight_part
from synthacad.vlm_critic import check_ollama_health, critique_viewport_images

app = FastAPI(
    title="SynthACAD v4.5 - Fusion 360 Native AI Assistant & CAD-CAE-CAM",
    description="Verifier-first multi-kernel OpenCASCADE, IfcOpenShell BIM, Gmsh/SciPy FEA, CAM slicer & Fusion 360 bridge",
    version="4.5.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
WEB_DIR = REPO_DIR / "web"
if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

# ---------------------------------------------------------
# CONSTANTS & CONFIGURATION
# ---------------------------------------------------------
AL_6061_DENSITY = 2.70  # g/cm^3
OLLAMA_MODEL = DEFAULT_VLM_MODEL
OLLAMA_TIMEOUT = httpx.Timeout(120.0, connect=5.0)  # Resilient timeout with fast connect limit

VALID_SHAPE_TYPES = ["circular_flange", "l_bracket", "slotted_plate", "rectangular_plate"]

SYSTEM_PROMPT = """Mechanical CAD engineer. Parse prompt or 2D sketch into compact valid JSON.
Allowed shape_type values: "circular_flange", "l_bracket", "slotted_plate", "rectangular_plate".
Output ONLY raw JSON:
{
  "product_title": "string",
  "recommended_material": "Aluminum 6061-T6",
  "shape_type": "circular_flange",
  "bolt_count": 4,
  "primary_part_params": {
    "width": 100.0, "length": 150.0, "depth": 20.0, "center_bore": 30.0, "fillet": 5.0
  }
}
All dimensions numeric in mm. Set bolt_count=0 unless circular_flange."""


def extract_parameters_nlp(prompt: str) -> dict:
    """
    High-precision mechanical NLP parameter extractor.
    Acts as a graceful zero-crash fallback if Ollama encounters a ReadTimeout or latency spike,
    guaranteeing the UI never crashes with a red timeout banner.
    """
    p_lower = prompt.lower().strip()

    # 1. Topology Classification
    if any(k in p_lower for k in ["flange", "pulley", "disc", "disk", "wheel", "ring", "cylinder", "round", "circular", "gear", "pcd"]):
        shape_type = "circular_flange"
    elif any(k in p_lower for k in ["l-bracket", "l bracket", "angle bracket", "corner mount", "bracket", "nema"]):
        shape_type = "l_bracket"
    elif any(k in p_lower for k in ["slot", "slider", "rail", "heat sink", "adjuster", "obround"]):
        shape_type = "slotted_plate"
    else:
        shape_type = "rectangular_plate"

    # 2. Bolt Count Extraction
    bolt_count = 4
    m_bc = re.search(r"\b(\d+)\s*[-_ ]?(?:hole|bolt|screw|lug|stud)\b", p_lower)
    if m_bc:
        try:
            bolt_count = max(2, min(32, int(m_bc.group(1))))
        except ValueError:
            pass
    elif shape_type == "circular_flange":
        if "6-bolt" in p_lower or "6 bolt" in p_lower:
            bolt_count = 6
        elif "8-bolt" in p_lower or "8 bolt" in p_lower:
            bolt_count = 8
        elif "9-bolt" in p_lower or "9 bolt" in p_lower:
            bolt_count = 9
        elif "12-bolt" in p_lower or "12 bolt" in p_lower:
            bolt_count = 12

    if shape_type != "circular_flange":
        bolt_count = 0

    # 3. Base dimensions by shape
    if shape_type == "circular_flange":
        width = 140.0
        length = 140.0
        depth = 15.0
        center_bore = 35.0
        fillet = 4.0
    elif shape_type == "l_bracket":
        if "nema" in p_lower or "17" in p_lower:
            width = 42.3
            length = 45.0
            depth = 4.0
            center_bore = 22.0
            fillet = 3.0
        else:
            width = 60.0
            length = 80.0
            depth = 6.0
            center_bore = 20.0
            fillet = 4.0
    elif shape_type == "slotted_plate":
        width = 80.0
        length = 160.0
        depth = 12.0
        center_bore = 12.0
        fillet = 4.0
    else:
        width = 120.0
        length = 160.0
        depth = 15.0
        center_bore = 30.0
        fillet = 6.0

    # 4. Pattern extraction from prompt
    # 4a. 3-way dimension (e.g. 140 by 90 by 15 or 140x90x15)
    m_3d = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:by|x|\*)\s*(\d+(?:\.\d+)?)\s*(?:by|x|\*)\s*(\d+(?:\.\d+)?)\b", p_lower)
    if m_3d:
        try:
            width = float(m_3d.group(1))
            length = float(m_3d.group(2))
            depth = float(m_3d.group(3))
        except ValueError:
            pass
    else:
        # 4b. 2-way dimension (e.g. 140 by 90 or 140x90)
        m_2d = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:by|x|\*)\s*(\d+(?:\.\d+)?)\b", p_lower)
        if m_2d:
            try:
                width = float(m_2d.group(1))
                length = float(m_2d.group(2))
            except ValueError:
                pass

    # 4c. Explicit thickness / depth (e.g. 12mm thick, 15 deep, 20 thick)
    m_thk = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:thick|depth|thickness|thk)\b", p_lower)
    if m_thk:
        try:
            depth = float(m_thk.group(1))
        except ValueError:
            pass

    # 4d. Explicit bore / hole (e.g. 30 center bore, 25 bore, 30mm hole)
    m_bore = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:center bore|bore|shaft hole|inner diameter|id|pilot bore)\b", p_lower)
    if not m_bore:
        m_bore = re.search(r"(?:bore|hole|id|inner diameter)\s*(?:of|is|:)?\s*(\d+(?:\.\d+)?)", p_lower)
    if m_bore:
        try:
            center_bore = float(m_bore.group(1))
        except ValueError:
            pass

    # 4e. Explicit OD / diameter (e.g. 120mm OD, 130 diameter)
    m_od = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:od|outer diameter|diameter|dia)\b", p_lower)
    if not m_od:
        m_od = re.search(r"(?:od|diameter|dia)\s*(?:of|is|:)?\s*(\d+(?:\.\d+)?)", p_lower)
    if m_od:
        try:
            width = float(m_od.group(1))
            if shape_type == "circular_flange":
                length = width
        except ValueError:
            pass

    # 4f. Explicit fillet / radius (e.g. 5 fillet, R4, 6mm radius)
    m_fillet = re.search(r"\b(?:r|radius|fillet)\s*(\d+(?:\.\d+)?)\b|\b(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:fillet|radius)\b", p_lower)
    if m_fillet:
        try:
            val = m_fillet.group(1) or m_fillet.group(2)
            fillet = float(val)
        except ValueError:
            pass

    if shape_type == "circular_flange":
        length = width

    primary_params = {
        "width": width,
        "length": length,
        "depth": depth,
        "center_bore": center_bore,
        "fillet": fillet,
        "shape_type": shape_type,
        "bolt_count": bolt_count if shape_type == "circular_flange" else 0
    }

    # Generate title
    clean_title = prompt.strip()
    if clean_title:
        title = " ".join(w.capitalize() for w in clean_title.split()[:7])
    else:
        title = f"Precision {shape_type.replace('_', ' ').title()}"

    # Generate 4-row constituent BOM
    if shape_type == "circular_flange":
        components = [
            {
                "part_name": "Base Flange Disc",
                "qty": 1,
                "dimensions_spec": f"Ø{width:.0f} mm OD x {depth:.0f} mm Thk",
                "cad_feature_ops": "Base Circular Face Profile Extrusion",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": "Shaft Bore & Relief Chamfer",
                "qty": 1,
                "dimensions_spec": f"Ø{center_bore:.0f} mm Through-Bore, ISO H7",
                "cad_feature_ops": "Through-All Cylindrical Bore Cut & 45° Chamfer",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": f"PCD Bolt Pattern ({bolt_count}-Hole Array)",
                "qty": bolt_count,
                "dimensions_spec": f"{bolt_count}x M10 on Ø{width*0.65:.0f} mm PCD",
                "cad_feature_ops": "Circular Pattern Hole Cut & C-Sink",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": "High-Tensile Fastener Hardware Kit",
                "qty": bolt_count,
                "dimensions_spec": f"ISO 4762 M10x{depth+15:.0f} Grade 8.8 Hex SHCS",
                "cad_feature_ops": "Hardware Component Mate (Threaded Fastener)",
                "phase3_status": "Queued for Multi-Body Assembly"
            }
        ]
        dimensions = [
            {"parameter": "Outer Diameter (OD)", "value_mm": width, "tolerance": "±0.05 mm (ISO 2768-m)", "constraint_rule": "Concentric outer datum"},
            {"parameter": "Center Shaft Bore", "value_mm": center_bore, "tolerance": "H7 (+0.021 / -0.000 mm)", "constraint_rule": "Precision locating fit"},
            {"parameter": "Flange Thickness", "value_mm": depth, "tolerance": "±0.03 mm", "constraint_rule": "Face planar parallelism"},
            {"parameter": "Pitch Circle Diameter (PCD)", "value_mm": round(width * 0.65, 1), "tolerance": "±0.10 mm (True Position Ø0.15)", "constraint_rule": "Symmetric bolt pattern circle"},
            {"parameter": "Corner Edge Fillet", "value_mm": fillet, "tolerance": "±0.25 mm", "constraint_rule": "Stress relief blend"}
        ]
    elif shape_type == "l_bracket":
        components = [
            {
                "part_name": "Base Vertical Mounting Flange",
                "qty": 1,
                "dimensions_spec": f"{width:.0f} x {length:.0f} x {depth:.0f} mm",
                "cad_feature_ops": "Base Sketch & Vertical Extrusion",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": "Horizontal Foot Support Flange",
                "qty": 1,
                "dimensions_spec": f"{width:.0f} x 45.0 x {depth:.0f} mm",
                "cad_feature_ops": "Orthogonal Planar Extrude & Corner Fillet",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": "Gusset Stiffener Ribs",
                "qty": 2,
                "dimensions_spec": "30 x 30 x 4.0 mm Triangular Ribs",
                "cad_feature_ops": "Rib Profile Web Extrusion",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": "Mounting Fastener & Washer Kit",
                "qty": 4,
                "dimensions_spec": "DIN 912 M4/M5 Hex Socket Cap Screws",
                "cad_feature_ops": "Mechanical Hardware Mate",
                "phase3_status": "Queued for Multi-Body Assembly"
            }
        ]
        dimensions = [
            {"parameter": "Bracket Width", "value_mm": width, "tolerance": "±0.05 mm (ISO 2768-m)", "constraint_rule": "Face width tolerance"},
            {"parameter": "Vertical Leg Length", "value_mm": length, "tolerance": "±0.05 mm (ISO 2768-m)", "constraint_rule": "Height envelope constraint"},
            {"parameter": "Flange Thickness", "value_mm": depth, "tolerance": "±0.03 mm", "constraint_rule": "Wall structural rigidity"},
            {"parameter": "Motor Pilot Center Bore", "value_mm": center_bore, "tolerance": "H7 (+0.021 / -0.000 mm)", "constraint_rule": "NEMA motor boss locating fit"},
            {"parameter": "Corner Bend Fillet", "value_mm": fillet, "tolerance": "±0.25 mm", "constraint_rule": "Bending stress concentration relief"}
        ]
    elif shape_type == "slotted_plate":
        components = [
            {
                "part_name": "Machined Slotted Carriage Bed",
                "qty": 1,
                "dimensions_spec": f"{width:.0f} x {length:.0f} x {depth:.0f} mm",
                "cad_feature_ops": "Billet Plate Extrusion & Surface Facing",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": "Linear Adjustment Stadium Slots",
                "qty": 2,
                "dimensions_spec": f"12.0 mm Slot Width x {length*0.4:.0f} mm Travel, ISO H9",
                "cad_feature_ops": "Obround Profile Through-All Pocket Cut",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": "High-Tensile T-Nut Slider Assembly",
                "qty": 2,
                "dimensions_spec": "M6/M8 Standard Aluminum Extrusion T-Nuts",
                "cad_feature_ops": "Sliding Joint Mate & Assembly Constraint",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": "Low-Profile Clamping Hardware Kit",
                "qty": 4,
                "dimensions_spec": "ISO 7380 M6 Button Head Screws & Washers",
                "cad_feature_ops": "Threaded Hardware Constraint",
                "phase3_status": "Queued for Multi-Body Assembly"
            }
        ]
        dimensions = [
            {"parameter": "Plate Width", "value_mm": width, "tolerance": "±0.05 mm (ISO 2768-m)", "constraint_rule": "Carriage width dimension"},
            {"parameter": "Slider Length", "value_mm": length, "tolerance": "±0.05 mm (ISO 2768-m)", "constraint_rule": "Linear travel rail constraint"},
            {"parameter": "Plate Thickness", "value_mm": depth, "tolerance": "±0.03 mm", "constraint_rule": "Planar flatness datum"},
            {"parameter": "Slot Clearance Width", "value_mm": center_bore, "tolerance": "H9 (+0.036 / -0.000 mm)", "constraint_rule": "Sliding T-nut clearance"},
            {"parameter": "Corner Edge Fillet", "value_mm": fillet, "tolerance": "±0.25 mm", "constraint_rule": "Edge deburring & ergonomic radius"}
        ]
    else:
        components = [
            {
                "part_name": "Billet Mounting Baseplate",
                "qty": 1,
                "dimensions_spec": f"{width:.0f} x {length:.0f} x {depth:.0f} mm",
                "cad_feature_ops": "Planar Sketch & Solid Extrusion",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": "Precision Shaft Pilot / Bore",
                "qty": 1,
                "dimensions_spec": f"Ø{center_bore:.0f} mm Through-Bore, ISO H7",
                "cad_feature_ops": "Central Hole Feature & Edge Chamfer",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": "Corner Perimeter Fillet Blends",
                "qty": 4,
                "dimensions_spec": f"R{fillet:.0f} mm Radius Blend",
                "cad_feature_ops": "Vertical Edge Fillet Operation",
                "phase3_status": "Queued for Multi-Body Assembly"
            },
            {
                "part_name": "Precision Alignment Dowel Pins",
                "qty": 2,
                "dimensions_spec": "ISO 2338 Ø6m6 x 20 mm Hardened Steel Pins",
                "cad_feature_ops": "Press-Fit Dowel Locating Constraint",
                "phase3_status": "Queued for Multi-Body Assembly"
            }
        ]
        dimensions = [
            {"parameter": "Plate Width", "value_mm": width, "tolerance": "±0.05 mm (ISO 2768-m)", "constraint_rule": "Transverse envelope datum"},
            {"parameter": "Plate Length", "value_mm": length, "tolerance": "±0.05 mm (ISO 2768-m)", "constraint_rule": "Longitudinal envelope datum"},
            {"parameter": "Plate Thickness", "value_mm": depth, "tolerance": "±0.03 mm", "constraint_rule": "Thickness parallelism"},
            {"parameter": "Center Bore Diameter", "value_mm": center_bore, "tolerance": "H7 (+0.021 / -0.000 mm)", "constraint_rule": "Precision locating bore"},
            {"parameter": "Corner Fillet Radius", "value_mm": fillet, "tolerance": "±0.25 mm", "constraint_rule": "Edge stress relief"}
        ]

    return {
        "success": True,
        "source": "Mechanical NLP Fallback (Ollama Timeout/Offline)",
        "engine_status": "FALLBACK",
        "product_title": title,
        "assembly_complexity": "Medium (Decomposed Multi-Part)",
        "recommended_material": "Aluminum 6061-T6",
        "target_fos": 1.5,
        "shape_type": shape_type,
        "bolt_count": bolt_count if shape_type == "circular_flange" else 0,
        "required_components": components,
        "required_dimensions": dimensions,
        "primary_part_params": primary_params,
        "params": primary_params,
        "raw_response": "Deterministic Mechanical NLP Fallback"
    }


# ---------------------------------------------------------
# PYDANTIC SCHEMAS
# ---------------------------------------------------------
class PromptRequest(BaseModel):
    prompt: str
    image_base64: Optional[str] = None
    current_params: Optional[Dict[str, Any]] = None


class ValidationRequest(BaseModel):
    width: float = Field(..., description="Plate width / flange OD in mm")
    length: float = Field(..., description="Plate length in mm")
    depth: float = Field(..., description="Plate depth/thickness in mm")
    center_bore: float = Field(0.0, description="Center bore diameter in mm")
    fillet: float = Field(0.0, description="Corner fillet radius in mm")
    shape_type: str = Field("rectangular_plate", description="CAD topology: circular_flange, l_bracket, slotted_plate, rectangular_plate")
    bolt_count: int = Field(4, ge=2, le=32, description="Arbitrary bolt count for circular_flange (e.g. 2 to 16)")
    send_socket: bool = Field(True, description="Transmit JSON to Fusion 360 TCP socket if valid")


# ---------------------------------------------------------
# GEOMETRY & SHAPELY PRE-FLIGHT VALIDATION (4 TOPOLOGIES)
# ---------------------------------------------------------
def validate_cad_geometry(
    width: float,
    length: float,
    depth: float,
    center_bore: float = 0.0,
    fillet: float = 0.0,
    shape_type: str = "rectangular_plate",
    bolt_count: int = 4
) -> Dict[str, Any]:
    """
    Performs rigorous Shapely 2D/3D pre-flight validation across all 4 CAD topologies:
    - circular_flange: circular outer OD = width, center bore, arbitrary bolt circle (2 to 16) with 2mm clearance
    - l_bracket: L-shaped profile with thickness and mounting bores
    - slotted_plate: rectangular plate with dual stadium adjustment slots
    - rectangular_plate: rectangular plate with center bore and corner fillets
    """
    errors: List[str] = []
    warnings: List[str] = []

    if shape_type not in VALID_SHAPE_TYPES:
        shape_type = "rectangular_plate"

    # 1. Non-negative / Non-zero checks
    if width <= 0:
        errors.append("Width / Flange OD must be strictly positive (> 0 mm).")
    if length <= 0:
        errors.append("Length must be strictly positive (> 0 mm).")
    if depth <= 0:
        errors.append("Depth / Thickness must be strictly positive (> 0 mm).")
    if center_bore < 0:
        errors.append("Center bore diameter cannot be negative (>= 0 mm).")
    if fillet < 0:
        errors.append("Fillet radius cannot be negative (>= 0 mm).")

    actual_bolt_count = max(2, int(bolt_count))

    if errors:
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "margin_mm": None,
            "telemetry": None,
            "dag": None,
            "shape_type": shape_type,
            "bolt_count": actual_bolt_count
        }

    min_dim = min(width, length)
    margin_mm = None
    net_poly = None
    plate_poly = None

    # 2. Topology-Specific Geometry Construction & Validation
    if shape_type == "circular_flange":
        outer_radius = width / 2.0
        plate_poly = Point(0.0, 0.0).buffer(outer_radius, resolution=64)

        if center_bore <= 0:
            center_bore = max(10.0, outer_radius * 0.3)

        bore_radius = center_bore / 2.0
        margin_mm = outer_radius - bore_radius

        if bore_radius + 2.0 > outer_radius:
            errors.append(
                f"Center bore (Ø{center_bore:.1f}mm) violates 2.0mm outer flange margin. Flange OD is {width:.1f}mm."
            )

        # Arbitrary Bolt circle validation (no clamping to 4 or 6!)
        pcd_mm = (width + center_bore) / 2.0
        bolt_dia_mm = min(14.0, max(4.0, (width - center_bore) / (actual_bolt_count * 0.8 + 2.0)))
        bolt_r = bolt_dia_mm / 2.0
        bolt_holes = []

        for i in range(actual_bolt_count):
            angle = (2.0 * math.pi * i) / actual_bolt_count - (math.pi / 2.0)
            bx = (pcd_mm / 2.0) * math.cos(angle)
            by = (pcd_mm / 2.0) * math.sin(angle)
            b_pt = Point(bx, by).buffer(bolt_r, resolution=32)
            bolt_holes.append(b_pt)

            if not plate_poly.covers(b_pt.buffer(2.0)):
                errors.append(f"Bolt hole {i+1} on PCD {pcd_mm:.1f}mm breaches outer edge with <2mm safety margin.")
            bore_pt = Point(0.0, 0.0).buffer(bore_radius + 2.0, resolution=32)
            if bore_pt.intersects(b_pt):
                errors.append(f"Bolt hole {i+1} encroaches on the center bore 2.0mm safety zone.")

        if not errors:
            hole_bore_poly = Point(0.0, 0.0).buffer(bore_radius, resolution=64)
            net_poly = plate_poly.difference(hole_bore_poly)
            for bh in bolt_holes:
                net_poly = net_poly.difference(bh)

    elif shape_type == "l_bracket":
        flange_t = max(2.5, min(depth, min(width, length) * 0.35))
        L1 = width   # vertical face height
        L2 = length  # horizontal base leg length

        if fillet > 0 and 2 * fillet >= min(L1, L2):
            errors.append(f"Invalid fillet: Fillet ({fillet:.1f}mm) too large for bracket legs ({min(L1, L2):.1f}mm).")

        min_face = min(L1, L2)
        margin_mm = (min_face / 2.0) - (center_bore / 2.0) if center_bore > 0 else (min_face / 2.0)

        if center_bore > 0 and center_bore + 4.0 > min_face:
            errors.append(
                f"Mounting bore (Ø{center_bore:.1f}mm) violates 2.0mm safety wall margin on bracket face ({min_face:.1f}mm). "
                f"Available margin is {margin_mm:.2f}mm."
            )

        try:
            x0 = -L2 / 2.0
            y0 = L1 / 2.0
            pts = [
                (x0, y0),
                (x0 + L2, y0),
                (x0 + L2, y0 - flange_t),
                (x0 + flange_t, y0 - flange_t),
                (x0 + flange_t, y0 - L1),
                (x0, y0 - L1)
            ]
            plate_poly = Polygon(pts)
            net_poly = plate_poly
            if center_bore > 0:
                h_bore = Point(x0 + flange_t / 2.0, y0 - L1 * 0.55).buffer(min(center_bore / 2.0, flange_t * 0.45), resolution=32)
                if plate_poly.covers(h_bore):
                    net_poly = plate_poly.difference(h_bore)
        except Exception as exc:
            errors.append(f"L-bracket geometry generation failed: {exc}")

    elif shape_type == "slotted_plate":
        if fillet > 0 and 2 * fillet >= min_dim:
            errors.append(f"Invalid fillet: 2 × Fillet ({2 * fillet:.1f}mm) meets or exceeds plate dimension ({min_dim:.1f}mm).")

        if fillet > 0 and 2 * fillet < min_dim:
            inner_box = box(-width / 2.0 + fillet, -length / 2.0 + fillet, width / 2.0 - fillet, length / 2.0 - fillet)
            plate_poly = inner_box.buffer(fillet, resolution=64)
        else:
            plate_poly = box(-width / 2.0, -length / 2.0, width / 2.0, length / 2.0)

        slot_w = max(6.0, min(center_bore if center_bore > 0 else 12.0, width * 0.25))
        slot_len = max(slot_w * 1.5, min(length * 0.5, length - 20.0))
        dx = width * 0.28

        half_travel = (slot_len - slot_w) / 2.0
        line1 = LineString([(-dx, -half_travel), (-dx, half_travel)])
        line2 = LineString([(dx, -half_travel), (dx, half_travel)])
        slot1 = line1.buffer(slot_w / 2.0, resolution=32)
        slot2 = line2.buffer(slot_w / 2.0, resolution=32)

        margin_mm = min(width / 2.0 - (dx + slot_w / 2.0), length / 2.0 - (slot_len / 2.0))

        if not plate_poly.covers(slot1.buffer(2.0)) or not plate_poly.covers(slot2.buffer(2.0)):
            errors.append(
                f"Pre-flight violation: Adjustment slots breach the 2.0mm safety wall margin. Available margin is {margin_mm:.2f}mm."
            )

        if not errors:
            net_poly = plate_poly.difference(slot1).difference(slot2)

    else:
        # Standard rectangular_plate
        if fillet > 0:
            if 2 * fillet >= min_dim:
                errors.append(f"Invalid fillet: 2 × Fillet ({2 * fillet:.1f}mm) meets or exceeds smallest dimension ({min_dim:.1f}mm).")
            if fillet > depth:
                warnings.append(f"Fillet radius ({fillet:.1f}mm) is greater than plate depth ({depth:.1f}mm).")

        if fillet > 0 and (2 * fillet < min_dim):
            inner_box = box(-width / 2.0 + fillet, -length / 2.0 + fillet, width / 2.0 - fillet, length / 2.0 - fillet)
            plate_poly = inner_box.buffer(fillet, resolution=64)
        else:
            plate_poly = box(-width / 2.0, -length / 2.0, width / 2.0, length / 2.0)

        if center_bore > 0:
            bore_radius = center_bore / 2.0
            margin_mm = (min_dim / 2.0) - bore_radius
            hole_poly = Point(0.0, 0.0).buffer(bore_radius, resolution=64)
            margin_poly = Point(0.0, 0.0).buffer(bore_radius + 2.0, resolution=64)

            if not plate_poly.covers(margin_poly):
                max_allowed_bore = max(0.0, min_dim - 4.0)
                errors.append(
                    f"Pre-Flight Violation: Center bore (Ø{center_bore:.1f}mm) violates 2.00mm safety wall margin. "
                    f"Available margin is {margin_mm:.2f}mm. Maximum allowable bore is {max_allowed_bore:.1f}mm."
                )
            if center_bore >= min_dim:
                errors.append(f"Center bore (Ø{center_bore:.1f}mm) completely breaches plate boundary ({min_dim:.1f}mm).")

            if not errors:
                net_poly = plate_poly.difference(hole_poly)
        else:
            net_poly = plate_poly

    if errors:
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "margin_mm": round(margin_mm, 2) if margin_mm is not None else None,
            "telemetry": None,
            "dag": None,
            "shape_type": shape_type,
            "bolt_count": actual_bolt_count
        }

    # 3. Compute Net Telemetry
    net_area_mm2 = net_poly.area if net_poly else (width * length)
    vol_mm3 = net_area_mm2 * depth
    vol_cm3 = vol_mm3 / 1000.0

    mass_g = vol_cm3 * AL_6061_DENSITY
    mass_kg = mass_g / 1000.0
    mass_lbs = mass_kg * 2.20462

    outer_perimeter = plate_poly.length if plate_poly else (2 * (width + length))
    surface_area_mm2 = (2.0 * net_area_mm2) + (outer_perimeter * depth)
    surface_area_cm2 = surface_area_mm2 / 100.0

    telemetry = {
        "material": "Aluminum 6061-T6",
        "density_g_cm3": AL_6061_DENSITY,
        "density_kg_m3": AL_6061_DENSITY * 1000.0,
        "shape_type": shape_type,
        "bolt_count": actual_bolt_count if shape_type == "circular_flange" else 0,
        "net_cross_section_mm2": round(net_area_mm2, 2),
        "net_volume_mm3": round(vol_mm3, 2),
        "net_volume_cm3": round(vol_cm3, 3),
        "mass_g": round(mass_g, 2),
        "mass_kg": round(mass_kg, 4),
        "mass_lbs": round(mass_lbs, 4),
        "surface_area_mm2": round(surface_area_mm2, 2),
        "surface_area_cm2": round(surface_area_cm2, 2),
        "margin_clearance_mm": round(margin_mm, 2) if margin_mm is not None else None,
        "min_wall_margin_rule_mm": 2.0,
        "preflight_status": "PASSED"
    }

    # 4. Generate JSON Feature DAG for Fusion 360
    dag = build_feature_dag(
        width=width,
        length=length,
        depth=depth,
        center_bore=center_bore,
        fillet=fillet,
        shape_type=shape_type,
        bolt_count=actual_bolt_count,
        telemetry=telemetry,
        margin_mm=margin_mm
    )

    return {
        "valid": True,
        "errors": [],
        "warnings": warnings,
        "margin_mm": round(margin_mm, 2) if margin_mm is not None else None,
        "telemetry": telemetry,
        "dag": dag,
        "shape_type": shape_type,
        "bolt_count": actual_bolt_count
    }


def build_feature_dag(
    width: float,
    length: float,
    depth: float,
    center_bore: float,
    fillet: float,
    shape_type: str,
    bolt_count: int,
    telemetry: dict,
    margin_mm: Optional[float]
) -> dict:
    """Constructs the procedural parametric Directed Acyclic Graph (DAG) for Autodesk Fusion 360."""
    actual_bolt_count = max(2, int(bolt_count))

    nodes = [
        {
            "id": "node_datum_xy",
            "name": "XY_Construction_Plane",
            "feature_type": "ConstructionPlane",
            "status": "VALID",
            "properties": {"plane": "XY", "normal": [0.0, 0.0, 1.0], "origin": [0.0, 0.0, 0.0]},
            "parent_ids": []
        }
    ]
    edges = []

    if shape_type == "circular_flange":
        nodes.extend([
            {
                "id": "node_sketch_flange",
                "name": "Circular_Flange_Profile",
                "feature_type": "Sketch",
                "status": "VALID",
                "properties": {"primitive": "Circle", "diameter": width, "center": [0.0, 0.0], "units": "mm"},
                "parent_ids": ["node_datum_xy"]
            },
            {
                "id": "node_extrude_base",
                "name": "Extrude_Flange_Disc",
                "feature_type": "ExtrudeFeature",
                "status": "VALID",
                "properties": {"distance": depth, "operation": "NewBodyFeatureOperation", "direction": "PositiveZ"},
                "parent_ids": ["node_sketch_flange"]
            },
            {
                "id": "node_bore_cut",
                "name": "Shaft_Bore_Hole",
                "feature_type": "HoleFeature",
                "status": "VALID",
                "properties": {"center": [0.0, 0.0, depth], "diameter": center_bore, "hole_type": "ThroughAllHole", "operation": "CutFeatureOperation"},
                "parent_ids": ["node_extrude_base"]
            },
            {
                "id": "node_bolt_circle",
                "name": "Bolt_Circle_Pattern",
                "feature_type": "CircularPatternFeature",
                "status": "VALID",
                "properties": {
                    "bolt_count": actual_bolt_count,
                    "pitch_circle_diameter_mm": round((width + center_bore) / 2.0, 1),
                    "hole_diameter_mm": round(min(14.0, max(4.0, (width - center_bore) / (actual_bolt_count * 0.8 + 2.0))), 1),
                    "operation": "CutFeatureOperation"
                },
                "parent_ids": ["node_extrude_base"]
            }
        ])
        edges = [
            {"from": "node_datum_xy", "to": "node_sketch_flange", "relationship": "hosts_sketch"},
            {"from": "node_sketch_flange", "to": "node_extrude_base", "relationship": "profile_input"},
            {"from": "node_extrude_base", "to": "node_bore_cut", "relationship": "boolean_cut"},
            {"from": "node_extrude_base", "to": "node_bolt_circle", "relationship": "pattern_cut"}
        ]

    elif shape_type == "l_bracket":
        flange_t = max(2.5, min(depth, min(width, length) * 0.35))
        nodes.extend([
            {
                "id": "node_sketch_l_profile",
                "name": "L_Bracket_Profile",
                "feature_type": "Sketch",
                "status": "VALID",
                "properties": {"primitive": "L_Polygon", "leg_1_height": width, "leg_2_length": length, "thickness": flange_t, "units": "mm"},
                "parent_ids": ["node_datum_xy"]
            },
            {
                "id": "node_extrude_bracket",
                "name": "Extrude_Bracket_Chassis",
                "feature_type": "ExtrudeFeature",
                "status": "VALID",
                "properties": {"distance": depth, "operation": "NewBodyFeatureOperation", "direction": "PositiveZ"},
                "parent_ids": ["node_sketch_l_profile"]
            },
            {
                "id": "node_mounting_holes",
                "name": "Leg_Mounting_Holes",
                "feature_type": "HoleFeature",
                "status": "VALID",
                "properties": {"diameter": center_bore if center_bore > 0 else 6.0, "hole_count": 4, "operation": "CutFeatureOperation"},
                "parent_ids": ["node_extrude_bracket"]
            }
        ])
        edges = [
            {"from": "node_datum_xy", "to": "node_sketch_l_profile", "relationship": "hosts_sketch"},
            {"from": "node_sketch_l_profile", "to": "node_extrude_bracket", "relationship": "profile_input"},
            {"from": "node_extrude_bracket", "to": "node_mounting_holes", "relationship": "boolean_cut"}
        ]

    elif shape_type == "slotted_plate":
        nodes.extend([
            {
                "id": "node_sketch_plate",
                "name": "Base_Rectangle_Profile",
                "feature_type": "Sketch",
                "status": "VALID",
                "properties": {"primitive": "CenterRectangle", "width": width, "length": length, "center": [0.0, 0.0], "units": "mm"},
                "parent_ids": ["node_datum_xy"]
            },
            {
                "id": "node_extrude_plate",
                "name": "Extrude_Base_Solid",
                "feature_type": "ExtrudeFeature",
                "status": "VALID",
                "properties": {"distance": depth, "operation": "NewBodyFeatureOperation"},
                "parent_ids": ["node_sketch_plate"]
            },
            {
                "id": "node_stadium_slots",
                "name": "Dual_Stadium_Adjustment_Slots",
                "feature_type": "SlotCutFeature",
                "status": "VALID",
                "properties": {
                    "slot_type": "Stadium_Obround",
                    "slot_count": 2,
                    "slot_width_mm": round(max(6.0, min(center_bore if center_bore > 0 else 12.0, width * 0.25)), 1),
                    "slot_length_mm": round(max(15.0, min(length * 0.5, length - 20.0)), 1),
                    "operation": "CutFeatureOperation"
                },
                "parent_ids": ["node_extrude_plate"]
            }
        ])
        edges = [
            {"from": "node_datum_xy", "to": "node_sketch_plate", "relationship": "hosts_sketch"},
            {"from": "node_sketch_plate", "to": "node_extrude_plate", "relationship": "profile_input"},
            {"from": "node_extrude_plate", "to": "node_stadium_slots", "relationship": "slot_cut"}
        ]

    else:
        nodes.extend([
            {
                "id": "node_sketch_plate",
                "name": "Base_Rectangle_Profile",
                "feature_type": "Sketch",
                "status": "VALID",
                "properties": {"primitive": "CenterRectangle", "width": width, "length": length, "center": [0.0, 0.0], "units": "mm"},
                "parent_ids": ["node_datum_xy"]
            },
            {
                "id": "node_extrude_base",
                "name": "Extrude_Base_Solid",
                "feature_type": "ExtrudeFeature",
                "status": "VALID",
                "properties": {"distance": depth, "operation": "NewBodyFeatureOperation"},
                "parent_ids": ["node_sketch_plate"]
            }
        ])
        edges = [
            {"from": "node_datum_xy", "to": "node_sketch_plate", "relationship": "hosts_sketch"},
            {"from": "node_sketch_plate", "to": "node_extrude_base", "relationship": "profile_input"}
        ]
        if center_bore > 0:
            nodes.append({
                "id": "node_bore_cut",
                "name": "Center_Bore_Through_Cut",
                "feature_type": "HoleFeature",
                "status": "VALID",
                "properties": {"center": [0.0, 0.0, depth], "diameter": center_bore, "hole_type": "ThroughAllHole", "operation": "CutFeatureOperation"},
                "parent_ids": ["node_extrude_base"]
            })
            edges.append({"from": "node_extrude_base", "to": "node_bore_cut", "relationship": "boolean_cut"})
        if fillet > 0:
            nodes.append({
                "id": "node_corner_fillet",
                "name": "Vertical_Corner_Fillets",
                "feature_type": "FilletFeature",
                "status": "VALID",
                "properties": {"radius": fillet, "operation": "FilletFeatureOperation"},
                "parent_ids": ["node_extrude_base"]
            })
            edges.append({"from": "node_extrude_base", "to": "node_corner_fillet", "relationship": "edge_blend"})

    w_val = float(width)
    l_val = float(length) if shape_type != "circular_flange" else float(width)
    d_val = float(depth)
    cb_val = float(center_bore)
    f_val = float(fillet)
    bc_val = actual_bolt_count if shape_type == "circular_flange" else 0

    return {
        "model_version": "2.4.0",
        "target_application": "Autodesk Fusion 360",
        "created_at": datetime.now(timezone.utc).isoformat(),
        # Flat top-level keys for Autodesk Fusion 360 (127.0.0.1:9876)
        "shape_type": shape_type,
        "width_mm": w_val,
        "length_mm": l_val,
        "depth_mm": d_val,
        "hole_diameter_mm": cb_val,
        "fillet_mm": f_val,
        "bolt_count": bc_val,
        # Direct aliases
        "width": w_val,
        "length": l_val,
        "depth": d_val,
        "center_bore": cb_val,
        "fillet": f_val,
        "parameters": {
            "shape_type": shape_type,
            "bolt_count": bc_val,
            "width": w_val,
            "length": l_val,
            "depth": d_val,
            "center_bore": cb_val,
            "fillet": f_val,
            "units": "mm"
        },
        "material": {
            "standard": "ASTM B209",
            "designation": "Aluminum 6061-T6",
            "density_g_cm3": AL_6061_DENSITY
        },
        "dag": {
            "shape_type": shape_type,
            "bolt_count": bc_val,
            "nodes": nodes,
            "edges": edges
        },
        "telemetry": telemetry
    }


# ---------------------------------------------------------
# LATEST STUDIO MODEL STATE + TCP TRANSMISSION TO FUSION 360
# ---------------------------------------------------------
LATEST_STUDIO_STATE: Dict[str, Any] = {
    "version": 0,
    "assembly_id": None,
    "title": None,
    "payload": None,
    "pending_fusion_sync": False,
    "updated_at": None,
}
BRIDGE_LOCK = threading.Lock()
BRIDGE_PENDING_JOBS: List[Dict[str, Any]] = []
BRIDGE_RESULTS: Dict[str, Dict[str, Any]] = {}
FUSION_HTML_BRIDGE_LAST_SEEN: float = 0.0


def _dispatch_via_html_bridge(payload: dict, timeout: float = 45.0) -> Optional[dict]:
    """Fallback dispatch through the docked Fusion widget's Chromium adsk.fusionSendData bridge."""
    if (time.time() - float(FUSION_HTML_BRIDGE_LAST_SEEN or 0.0)) > 5.0:
        return None
    job_id = str(uuid.uuid4())
    evt = threading.Event()
    with BRIDGE_LOCK:
        BRIDGE_RESULTS[job_id] = {"event": evt, "result": None}
        BRIDGE_PENDING_JOBS.append({"job_id": job_id, "payload": payload})
    if evt.wait(timeout=timeout):
        with BRIDGE_LOCK:
            return (BRIDGE_RESULTS.pop(job_id, None) or {}).get("result")
    with BRIDGE_LOCK:
        BRIDGE_RESULTS.pop(job_id, None)
    return None


def _record_latest_studio_model(payload: dict, pending: bool = True) -> None:
    """Remember the latest non-action CAD model so desktop & Fusion widget stay synced."""
    if not isinstance(payload, dict) or "action" in payload:
        return
    if not (isinstance(payload.get("parts"), list) or "shape_type" in payload):
        return
    title = (
        payload.get("title")
        or payload.get("assembly_id")
        or payload.get("shape_type")
        or "Custom Design"
    )
    LATEST_STUDIO_STATE["version"] = int(LATEST_STUDIO_STATE.get("version") or 0) + 1
    LATEST_STUDIO_STATE["assembly_id"] = payload.get("assembly_id") or payload.get("shape_type")
    LATEST_STUDIO_STATE["title"] = str(title)
    LATEST_STUDIO_STATE["payload"] = dict(payload)
    LATEST_STUDIO_STATE["pending_fusion_sync"] = bool(pending)
    LATEST_STUDIO_STATE["updated_at"] = time.time()


def transmit_json_to_fusion_socket(payload: dict, host: str = FUSION_DEFAULT_HOST, port: int = FUSION_DEFAULT_PORT, timeout: float = 30.0) -> dict:
    """Sends JSON (legacy single-part or v3 AssemblyDAG / action) over TCP to Fusion 360 and reads its UI-thread reply."""
    is_assembly_or_action = isinstance(payload.get("parts"), list) or ("action" in payload)
    if is_assembly_or_action:
        std_payload = dict(payload)
        label = std_payload.get("assembly_id") or std_payload.get("action") or "assembly"
    else:
        std_payload = dict(payload)
        params = payload.get("parameters", {})

        shape_type = std_payload.get("shape_type") or params.get("shape_type", "rectangular_plate")
        width = std_payload.get("width_mm") or std_payload.get("width") or params.get("width", 100.0)
        length = std_payload.get("length_mm") or std_payload.get("length") or params.get("length", 150.0)
        depth = std_payload.get("depth_mm") or std_payload.get("depth") or params.get("depth", 20.0)
        center_bore = (
            std_payload.get("hole_diameter_mm")
            if "hole_diameter_mm" in std_payload
            else (std_payload.get("center_bore") if "center_bore" in std_payload else params.get("center_bore", 0.0))
        )
        fillet = (
            std_payload.get("fillet_mm")
            if "fillet_mm" in std_payload
            else (std_payload.get("fillet") if "fillet" in std_payload else params.get("fillet", 0.0))
        )
        bolt_count = std_payload.get("bolt_count", params.get("bolt_count", 4))

        std_payload["shape_type"] = str(shape_type)
        std_payload["width_mm"] = float(width)
        std_payload["length_mm"] = float(length) if shape_type != "circular_flange" else float(width)
        std_payload["depth_mm"] = float(depth)
        std_payload["hole_diameter_mm"] = float(center_bore)
        std_payload["fillet_mm"] = float(fillet)
        std_payload["bolt_count"] = int(bolt_count) if shape_type == "circular_flange" else 0
        label = f"{shape_type} / {std_payload['bolt_count']} bolts"

    json_bytes = (json.dumps(std_payload) + "\n").encode("utf-8")
    try:
        with socket.create_connection((host, port), timeout=min(timeout, 0.5)) as sock:
            sock.settimeout(timeout)
            sock.sendall(json_bytes)
            reply_chunks = []
            try:
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    reply_chunks.append(chunk)
                    if b"\n" in chunk:
                        break
            except socket.timeout:
                pass
            fusion_reply = None
            if reply_chunks:
                try:
                    fusion_reply = json.loads(b"".join(reply_chunks).decode("utf-8").strip())
                except Exception:
                    fusion_reply = {"raw": b"".join(reply_chunks).decode("utf-8", errors="replace")}
            if isinstance(fusion_reply, dict) and fusion_reply.get("status") == "CUSTOM_EVENT_STALLED":
                bridge_res = _dispatch_via_html_bridge(std_payload, timeout=max(40.0, float(timeout)))
                if bridge_res is not None:
                    fusion_reply = bridge_res
            if not ("action" in std_payload):
                _record_latest_studio_model(std_payload, pending=False)
            return {
                "status": "SENT",
                "success": True,
                "target": f"{host}:{port}",
                "bytes_transferred": len(json_bytes),
                "fusion_reply": fusion_reply,
                "message": f"Streamed {len(json_bytes):,} bytes ({label}) to Fusion 360 on {host}:{port}",
            }
    except (ConnectionRefusedError, socket.timeout, OSError) as err:
        if not ("action" in std_payload):
            _record_latest_studio_model(std_payload, pending=True)
        return {
            "status": "STANDBY_OFFLINE",
            "success": False,
            "target": f"{host}:{port}",
            "bytes_transferred": 0,
            "error_type": type(err).__name__,
            "message": f"Autodesk Fusion 360 socket server on {host}:{port} is not listening. DAG generated & queued in memory.",
        }


# ---------------------------------------------------------
# LOCAL OLLAMA VLM / LLM INFERENCE (DYNAMIC PORT + NLP FALLBACK)
# ---------------------------------------------------------
async def parse_product_prompt_vlm(prompt: str, image_base64: Optional[str] = None) -> dict:
    """
    Local Ollama Execution via qwen2.5vl:7b (multi-modal) or qwen2.5:7b (text),
    dynamically probing OLLAMA_HOST (:11435 / :11434) with graceful regex NLP fallback.
    """
    user_message: Dict[str, Any] = {
        "role": "user",
        "content": prompt if prompt.strip() else "Analyze this uploaded 2D conceptual CAD sketch and generate full BOM decomposition with ISO tolerances."
    }

    use_vision = False
    if image_base64:
        clean_b64 = image_base64.split(",")[-1].strip()
        if clean_b64:
            user_message["images"] = [clean_b64]
            use_vision = True

    active_model = DEFAULT_VLM_MODEL if use_vision else DEFAULT_TEXT_MODEL
    ollama_base = resolve_ollama_base_url()
    ollama_chat_url = f"{ollama_base}/api/chat"

    ollama_payload = {
        "model": active_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            user_message
        ],
        "format": "json",
        "stream": False,
        "options": {
            "num_predict": 200,
            "temperature": 0.1
        }
    }

    try:
        timeout_config = httpx.Timeout(120.0, connect=5.0)
        async with httpx.AsyncClient(timeout=timeout_config) as client:
            resp = await client.post(ollama_chat_url, json=ollama_payload)
            if resp.status_code == 200:
                result_json = resp.json()
                content = result_json.get("message", {}).get("content", "{}")
                parsed = json.loads(content)

                shape_type = str(parsed.get("shape_type") or "rectangular_plate").lower().strip()
                if "flange" in shape_type or "circular" in shape_type or "ring" in shape_type:
                    shape_type = "circular_flange"
                elif "bracket" in shape_type:
                    shape_type = "l_bracket"
                elif "slot" in shape_type:
                    shape_type = "slotted_plate"
                if shape_type not in VALID_SHAPE_TYPES:
                    shape_type = "rectangular_plate"

                # Check if prompt explicitly requested arbitrary bolt count (e.g. 9 bolt holes)
                extracted_bc = None
                m_bc = re.search(r"\b(\d+)\s*[-_ ]?(?:hole|bolt|screw|lug)\b", prompt.lower())
                if m_bc:
                    try:
                        extracted_bc = int(m_bc.group(1))
                    except ValueError:
                        pass

                raw_bolt_count = parsed.get("bolt_count", 4)
                if extracted_bc is not None:
                    bolt_count = extracted_bc
                else:
                    try:
                        bolt_count = int(raw_bolt_count)
                    except (ValueError, TypeError):
                        bolt_count = 4

                bolt_count = max(2, min(32, bolt_count)) if shape_type == "circular_flange" else 0

                p = parsed.get("primary_part_params", {})
                sanitized_p = {
                    "width": float(p.get("width") or 100.0),
                    "length": float(p.get("length") or 150.0),
                    "depth": float(p.get("depth") or 20.0),
                    "center_bore": float(p.get("center_bore") or 30.0),
                    "fillet": float(p.get("fillet") or 5.0),
                    "shape_type": shape_type,
                    "bolt_count": bolt_count
                }

                # Ensure required_dimensions have realistic ISO tolerances
                dims = parsed.get("required_dimensions") or []
                for d in dims:
                    tol = str(d.get("tolerance", "")).strip()
                    param_name = str(d.get("parameter", "")).lower()
                    val = d.get("value_mm")
                    if isinstance(val, (int, float)) and val > 0:
                        if any(k in param_name for k in ["thick", "depth", "height"]):
                            sanitized_p["depth"] = float(val)
                        elif any(k in param_name for k in ["bore", "pilot", "inner", "shaft"]):
                            sanitized_p["center_bore"] = float(val)
                        elif shape_type == "circular_flange" and any(k in param_name for k in ["od", "outer", "diameter", "dia", "flange"]):
                            sanitized_p["width"] = float(val)
                            sanitized_p["length"] = float(val)

                    if not tol or tol.lower() in ["not specified", "none", "n/a", "undefined"]:
                        if any(k in param_name for k in ["bore", "hole", "shaft", "pilot"]):
                            d["tolerance"] = "H7 (+0.021 / -0.000 mm)"
                        elif any(k in param_name for k in ["pcd", "pitch", "bolt"]):
                            d["tolerance"] = "±0.10 mm (True Position Ø0.15)"
                        elif any(k in param_name for k in ["thick", "depth"]):
                            d["tolerance"] = "±0.03 mm"
                        else:
                            d["tolerance"] = "±0.05 mm (ISO 2768-m)"
                if not dims:
                    dims = [
                        {"parameter": "Outer Width / OD", "value_mm": sanitized_p["width"], "tolerance": "±0.05 mm (ISO 2768-m)", "constraint_rule": "Primary datum envelope"},
                        {"parameter": "Length", "value_mm": sanitized_p["length"], "tolerance": "±0.05 mm (ISO 2768-m)", "constraint_rule": "Planar boundary constraint"},
                        {"parameter": "Thickness / Depth", "value_mm": sanitized_p["depth"], "tolerance": "±0.03 mm", "constraint_rule": "Parallelism & rigidity"},
                        {"parameter": "Center Bore", "value_mm": sanitized_p["center_bore"], "tolerance": "H7 (+0.021 / -0.000 mm)", "constraint_rule": "Precision locating bore"},
                        {"parameter": "Edge Fillet", "value_mm": sanitized_p["fillet"], "tolerance": "±0.25 mm", "constraint_rule": "Stress concentration relief"},
                    ]

                if shape_type == "circular_flange":
                    sanitized_p["length"] = sanitized_p["width"]

                # Ensure rich 3-4 row Bill of Materials (BOM) decomposition
                components = parsed.get("required_components", [])
                if not isinstance(components, list):
                    components = []

                if len(components) < 3:
                    if shape_type == "circular_flange":
                        fallback_bom = [
                            {
                                "part_name": "Base Flange Disc",
                                "qty": 1,
                                "dimensions_spec": f"Ø{sanitized_p['width']:.0f} mm OD x {sanitized_p['depth']:.0f} mm Thk",
                                "cad_feature_ops": "Base Circular Face Profile Extrusion",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": "Shaft Bore & Relief Chamfer",
                                "qty": 1,
                                "dimensions_spec": f"Ø{sanitized_p['center_bore']:.0f} mm Through-Bore, ISO H7",
                                "cad_feature_ops": "Through-All Cylindrical Bore Cut & 45° Chamfer",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": f"PCD Bolt Pattern ({bolt_count}-Hole Array)",
                                "qty": bolt_count,
                                "dimensions_spec": f"{bolt_count}x M10 on Ø{sanitized_p['width']*0.65:.0f} mm PCD",
                                "cad_feature_ops": "Circular Pattern Hole Cut & C-Sink",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": "High-Tensile Fastener Hardware Kit",
                                "qty": bolt_count,
                                "dimensions_spec": f"ISO 4762 M10x{sanitized_p['depth']+15:.0f} Grade 8.8 Hex SHCS",
                                "cad_feature_ops": "Hardware Component Mate (Threaded Fastener)",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            }
                        ]
                    elif shape_type == "l_bracket":
                        fallback_bom = [
                            {
                                "part_name": "Base Vertical Mounting Flange",
                                "qty": 1,
                                "dimensions_spec": f"{sanitized_p['width']:.0f} x {sanitized_p['length']:.0f} x {sanitized_p['depth']:.0f} mm",
                                "cad_feature_ops": "Base Sketch & Vertical Extrusion",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": "Horizontal Foot Support Flange",
                                "qty": 1,
                                "dimensions_spec": f"{sanitized_p['width']:.0f} x 45.0 x {sanitized_p['depth']:.0f} mm",
                                "cad_feature_ops": "Orthogonal Planar Extrude & Corner Fillet",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": "Gusset Stiffener Ribs",
                                "qty": 2,
                                "dimensions_spec": "30 x 30 x 4.0 mm Triangular Ribs",
                                "cad_feature_ops": "Rib Profile Web Extrusion",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": "Mounting Fastener & Washer Kit",
                                "qty": 4,
                                "dimensions_spec": "DIN 912 M4/M5 Hex Socket Cap Screws",
                                "cad_feature_ops": "Mechanical Hardware Mate",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            }
                        ]
                    elif shape_type == "slotted_plate":
                        fallback_bom = [
                            {
                                "part_name": "Machined Slotted Carriage Bed",
                                "qty": 1,
                                "dimensions_spec": f"{sanitized_p['width']:.0f} x {sanitized_p['length']:.0f} x {sanitized_p['depth']:.0f} mm",
                                "cad_feature_ops": "Billet Plate Extrusion & Surface Facing",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": "Linear Adjustment Stadium Slots",
                                "qty": 2,
                                "dimensions_spec": f"12.0 mm Slot Width x {sanitized_p['length']*0.4:.0f} mm Travel, ISO H9",
                                "cad_feature_ops": "Obround Profile Through-All Pocket Cut",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": "High-Tensile T-Nut Slider Assembly",
                                "qty": 2,
                                "dimensions_spec": "M6/M8 Standard Aluminum Extrusion T-Nuts",
                                "cad_feature_ops": "Sliding Joint Mate & Assembly Constraint",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": "Low-Profile Clamping Hardware Kit",
                                "qty": 4,
                                "dimensions_spec": "ISO 7380 M6 Button Head Screws & Washers",
                                "cad_feature_ops": "Threaded Hardware Constraint",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            }
                        ]
                    else:
                        fallback_bom = [
                            {
                                "part_name": "Billet Mounting Baseplate",
                                "qty": 1,
                                "dimensions_spec": f"{sanitized_p['width']:.0f} x {sanitized_p['length']:.0f} x {sanitized_p['depth']:.0f} mm",
                                "cad_feature_ops": "Planar Sketch & Solid Extrusion",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": "Precision Shaft Pilot / Bore",
                                "qty": 1,
                                "dimensions_spec": f"Ø{sanitized_p['center_bore']:.0f} mm Through-Bore, ISO H7",
                                "cad_feature_ops": "Central Hole Feature & Edge Chamfer",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": "Corner Perimeter Fillet Blends",
                                "qty": 4,
                                "dimensions_spec": f"R{sanitized_p['fillet']:.0f} mm Radius Blend",
                                "cad_feature_ops": "Vertical Edge Fillet Operation",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            },
                            {
                                "part_name": "Precision Alignment Dowel Pins",
                                "qty": 2,
                                "dimensions_spec": "ISO 2338 Ø6m6 x 20 mm Hardened Steel Pins",
                                "cad_feature_ops": "Press-Fit Dowel Locating Constraint",
                                "phase3_status": "Queued for Multi-Body Assembly"
                            }
                        ]

                    # Append items from fallback_bom to make at least 4 items
                    existing_names = {c.get("part_name", "").lower() for c in components}
                    for fb in fallback_bom:
                        if len(components) >= 4:
                            break
                        if fb["part_name"].lower() not in existing_names:
                            components.append(fb)

                return {
                    "success": True,
                    "source": f"Local Ollama ({active_model} @ {ollama_base})",
                    "engine_status": "ONLINE",
                    "product_title": str(parsed.get("product_title", "Custom Mechanical Component")),
                    "assembly_complexity": str(parsed.get("assembly_complexity", "Medium (Decomposed)")),
                    "recommended_material": str(parsed.get("recommended_material", "Aluminum 6061-T6")),
                    "target_fos": 1.5,
                    "shape_type": shape_type,
                    "bolt_count": bolt_count,
                    "required_components": components,
                    "required_dimensions": dims,
                    "primary_part_params": sanitized_p,
                    "params": sanitized_p,
                    "raw_response": content
                }
            else:
                return {
                    "success": False,
                    "engine_status": "ERROR",
                    "error_type": "HTTP_ERROR",
                    "error": f"Ollama returned HTTP {resp.status_code}: {resp.text}",
                    "instruction": f"Ensure Ollama is running on {ollama_base} and model '{active_model}' is loaded."
                }
    except (httpx.TimeoutException, httpx.ReadTimeout) as exc:
        print(f"[SynthACAD] Ollama ReadTimeout ({exc}). Gracefully extracting dimensions via smart mechanical NLP parser.")
        return extract_parameters_nlp(prompt)
    except (httpx.ConnectError, httpx.RequestError) as exc:
        if prompt and prompt.strip():
            print(f"[SynthACAD] Ollama offline ({exc}). Using smart mechanical NLP parser.")
            return extract_parameters_nlp(prompt)
        return {
            "success": False,
            "engine_status": "OFFLINE",
            "error_type": type(exc).__name__,
            "error": f"Local Ollama unreachable on {ollama_chat_url} ({type(exc).__name__}).",
            "instruction": "Local Ollama is offline. Please launch Ollama by running 'ollama serve' in your terminal."
        }
    except Exception as exc:
        if prompt and prompt.strip():
            return extract_parameters_nlp(prompt)
        return {
            "success": False,
            "engine_status": "ERROR",
            "error_type": "JSON_PARSE_ERROR",
            "error": f"Failed to parse VLM response: {exc}",
            "instruction": "Model response was not valid JSON. Please try refining your prompt or sketch."
        }


# ---------------------------------------------------------
# API ROUTES
# ---------------------------------------------------------
class AssemblyBuildRequest(BaseModel):
    assembly_id: str = "flanged_shaft_coupling"
    drivers: Dict[str, Any] = Field(default_factory=dict)
    part_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    visibility: Dict[str, bool] = Field(default_factory=dict)
    explode_factor: float = 0.0
    drive_angle_deg: float = 0.0
    export_files: bool = True
    check_clashes: bool = True
    include_preview_mesh: bool = True
    send_socket: bool = True


class AssemblyDriveRequest(BaseModel):
    assembly_id: str = "flanged_shaft_coupling"
    drivers: Dict[str, Any] = Field(default_factory=dict)
    drive_angle_deg: float = 0.0
    send_socket: bool = True


class BimHouseRequest(BaseModel):
    stories: int = 2
    width_m: float = 8.0
    depth_m: float = 6.0
    floor_height_m: float = 3.0
    front_door: bool = True
    back_door: bool = True
    windows_per_side: int = 2
    door_width_mm: float = 950.0
    min_door_width_mm: float = 900.0


class CritiqueRequest(BaseModel):
    prompt: str
    image_paths: List[str] = Field(default_factory=list)
    capture_from_fusion: bool = False


class MacroBuildRequest(BaseModel):
    macro_id: str = "macro_house"
    drivers: Dict[str, Any] = Field(default_factory=dict)
    part_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    visibility: Dict[str, bool] = Field(default_factory=dict)
    explode_factor: float = 0.0
    drive_angle_deg: float = 0.0
    export_files: bool = True
    check_clashes: bool = True
    include_preview_mesh: bool = True
    send_socket: bool = True


class MacroChatRequest(BaseModel):
    prompt: str
    current_macro_id: Optional[str] = None
    current_drivers: Dict[str, Any] = Field(default_factory=dict)
    explode_factor: float = 0.0
    drive_angle_deg: float = 0.0
    use_llm: bool = True
    export_files: bool = True
    check_clashes: bool = True
    include_preview_mesh: bool = True
    send_socket: bool = True


class ArbitraryPromptRequest(BaseModel):
    prompt: str
    use_llm: bool = True
    export_files: bool = True
    check_clashes: bool = True
    include_preview_mesh: bool = True
    send_socket: bool = True


class FeaAnalyzeRequest(BaseModel):
    step_path: Optional[str] = None
    assembly_id: str = "flanged_shaft_coupling"
    part_index: int = 0
    material: str = "Aluminum 6061-T6"
    mode: str = "structural"
    load_case: str = "cantilever_z"
    force_n: float = 500.0
    heat_watts: float = 45.0
    mesh_density: str = "medium"
    send_socket: bool = True


class SimpLightweightRequest(BaseModel):
    step_path: Optional[str] = None
    assembly_id: str = "flanged_shaft_coupling"
    part_index: int = 0
    material: str = "Aluminum 6061-T6"
    load_case: str = "cantilever_z"
    force_n: float = 500.0
    target_reduction_pct: float = 28.0
    min_fos: float = 1.5
    send_socket: bool = True


class StudioTurntableRequest(BaseModel):
    assembly_id: str = "flanged_shaft_coupling"
    title: str = "SynthaCAD Studio Render"
    material: str = "Aluminum 6061-T6"
    meshes: List[Dict[str, Any]] = Field(default_factory=list)
    stl_path: Optional[str] = None
    frames: int = 24


class AutoLoopRequest(BaseModel):
    prompt: str
    run_fea: bool = True
    force_n: float = 1200.0
    auto_lightweight: bool = False
    run_cam: bool = True
    run_vlm: bool = False
    max_repairs: int = 3
    send_socket: bool = True


class CamBundleRequest(BaseModel):
    assembly_id: str = "flanged_shaft_coupling"
    title: str = "SynthaCAD Certified Part"
    step_path: Optional[str] = None
    stl_path: Optional[str] = None
    material: str = "Aluminum 6061-T6"
    mass_g: float = 0.0
    fos: Optional[float] = None
    meshes: List[Dict[str, Any]] = Field(default_factory=list)
    send_socket: bool = True


class FusionActionRequest(BaseModel):
    action: str
    params: Dict[str, Any] = Field(default_factory=dict)


class PromptToCadRequest(BaseModel):
    prompt: str
    domain: str = "auto"  # auto | mechanical | civil | aeronautical
    stacked: Optional[bool] = None
    drivers: Dict[str, Any] = Field(default_factory=dict)
    run_fea: bool = False
    send_socket: bool = True
    export_files: bool = True
    include_preview_mesh: bool = True


class CivilBuildRequest(BaseModel):
    prompt: str = ""
    built_up_sqft: Optional[float] = None
    floors: Optional[int] = None
    bedrooms: Optional[int] = None
    washrooms: Optional[int] = None
    balcony: Optional[bool] = None
    stacked: bool = False
    wall_height_mm: Optional[float] = None
    floor_gap_mm: Optional[float] = None
    drivers: Dict[str, Any] = Field(default_factory=dict)
    export_ifc: bool = True
    send_socket: bool = True
    export_files: bool = True
    include_preview_mesh: bool = True


class AeroAnalyzeRequest(BaseModel):
    model_id: str = "fixed_wing_uav"
    drivers: Dict[str, Any] = Field(default_factory=dict)
    run_fea: bool = False
    send_socket: bool = True
    export_files: bool = True
    include_preview_mesh: bool = True


@app.get("/api/ollama-status")
async def api_ollama_status():
    """Dynamically probes active Ollama instance (:11435 / :11434) and installed models."""
    health = await check_ollama_health()
    if health.get("status") == "ONLINE":
        return JSONResponse({
            **health,
            "target_model": DEFAULT_VLM_MODEL,
            "model_available": bool(health.get("vlm_ready")),
        })
    return JSONResponse({
        **health,
        "target_model": DEFAULT_VLM_MODEL,
        "model_available": False,
        "instruction": "Run 'ollama serve' and verify OLLAMA_HOST",
    })


@app.get("/api/assembly/catalog")
async def api_assembly_catalog(include_extended: bool = False):
    """Return metadata and driver schemas for department assemblies (12 core by default, +6 domain assemblies when requested)."""
    items = list_catalog_metadata(include_extended=include_extended)
    departments = sorted({item["department"] for item in items})
    return JSONResponse({"count": len(items), "departments": departments, "assemblies": items})


@app.post("/api/assembly/build")
def api_assembly_build(req: AssemblyBuildRequest):
    """Build a constraint-coupled multi-part assembly, validate in OpenCASCADE, and dispatch to Fusion 360."""
    spec = resolve_coupled_assembly(
        assembly_id=req.assembly_id,
        drivers=req.drivers,
        part_overrides=req.part_overrides,
        explode_factor=req.explode_factor,
        drive_angle_deg=req.drive_angle_deg,
        visibility=req.visibility,
    )
    ocp_report = validate_and_export_assembly(
        spec,
        export_files=req.export_files,
        check_clashes=req.check_clashes,
        include_preview_mesh=req.include_preview_mesh,
    )
    asm_payload = spec.model_dump()
    socket_status = None
    if ocp_report["valid"]:
        if req.send_socket:
            socket_status = transmit_json_to_fusion_socket(asm_payload, timeout=45.0)
        else:
            _record_latest_studio_model(asm_payload, pending=True)

    return JSONResponse({
        "success": ocp_report["valid"],
        "assembly": asm_payload,
        "ocp_validation": ocp_report,
        "socket_status": socket_status,
    })


@app.post("/api/assembly/drive")
def api_assembly_drive(req: AssemblyDriveRequest):
    """Drive Fusion 360 joints live (<30ms) without full STEP rebuild."""
    spec = resolve_coupled_assembly(
        assembly_id=req.assembly_id,
        drivers=req.drivers,
        drive_angle_deg=req.drive_angle_deg,
    )
    payload = {
        "action": "drive_joint",
        "drive_angle_deg": req.drive_angle_deg,
        "joints": [j.model_dump() for j in spec.joints],
    }
    socket_status = transmit_json_to_fusion_socket(payload, timeout=1.5) if req.send_socket else None
    return JSONResponse({
        "success": True,
        "drive_angle_deg": req.drive_angle_deg,
        "joints": payload["joints"],
        "socket_status": socket_status,
    })


@app.post("/api/bim/house")
async def api_bim_house(req: BimHouseRequest):
    """Generate an IFC4 parametric house model and audit it against buildingSMART IDS rules."""
    generated = generate_bim_house_ifc(
        stories=req.stories,
        width_m=req.width_m,
        depth_m=req.depth_m,
        floor_height_m=req.floor_height_m,
        front_door=req.front_door,
        back_door=req.back_door,
        windows_per_side=req.windows_per_side,
        door_width_mm=req.door_width_mm,
    )
    validation = validate_bim_ifc(Path(generated["ifc_path"]), min_door_width_mm=req.min_door_width_mm)
    return JSONResponse({
        "success": validation["valid"],
        "bim": generated,
        "validation": validation,
    })


@app.post("/api/fusion/critique")
async def api_fusion_critique(req: CritiqueRequest):
    """Capture Fusion 360 viewport angles (if requested) and run local qwen2.5vl:7b visual inspection."""
    from pathlib import Path as _Path
    paths = [_Path(p) for p in req.image_paths]
    if req.capture_from_fusion:
        cap = await asyncio.to_thread(transmit_json_to_fusion_socket, {"action": "capture_screenshots", "output_dir": str(SCREENSHOTS_DIR)}, timeout=15.0)
        reply = cap.get("fusion_reply") or {}
        if not cap.get("success") or reply.get("status") != "SCREENSHOTS_SAVED":
            return JSONResponse({"success": False, "error": "Failed to capture Fusion screenshots", "socket_status": cap})
        paths = [_Path(p) for p in reply.get("files", [])]

    verdict = await critique_viewport_images(req.prompt, paths)
    return JSONResponse(verdict)


def _run_macro_house_bim_if_applicable(macro_id: str, drivers: Dict[str, Any]) -> Dict[str, Any]:
    """Generate and audit IFC4 + buildingSMART IDS deliverables whenever macro_house is built."""
    if macro_id != "macro_house":
        return {"bim": None, "bim_validation": None}
    generated = generate_bim_house_ifc(
        stories=max(1, int(drivers.get("stories", 2))),
        width_m=float(drivers.get("width_m", 8.0)),
        depth_m=float(drivers.get("depth_m", 6.0)),
        floor_height_m=float(drivers.get("floor_height_m", 3.0)),
        front_door=bool(drivers.get("front_door", True)),
        back_door=bool(drivers.get("back_door", True)),
        windows_per_side=max(0, int(drivers.get("windows_per_wall", 2))),
        door_width_mm=float(drivers.get("door_width_mm", 950.0)),
    )
    validation = validate_bim_ifc(Path(generated["ifc_path"]))
    return {"bim": generated, "bim_validation": validation}


@app.get("/api/macro/catalog")
async def api_macro_catalog():
    """Return metadata and driver schemas for Month 3 parametric macro-objects (house, car, bike)."""
    items = list_macro_metadata()
    return JSONResponse({"count": len(items), "macros": items})


@app.post("/api/macro/build")
def api_macro_build(req: MacroBuildRequest):
    """Build a detailed macro-object (house/car/bike), run OCP + clash check + auto IFC4/IDS for house."""
    spec = resolve_macro_object(
        macro_id=req.macro_id,
        drivers=req.drivers,
        part_overrides=req.part_overrides,
        explode_factor=req.explode_factor,
        drive_angle_deg=req.drive_angle_deg,
        visibility=req.visibility,
    )
    ocp_report = validate_and_export_assembly(
        spec,
        export_files=req.export_files,
        check_clashes=req.check_clashes,
        include_preview_mesh=req.include_preview_mesh,
    )
    bim_info = _run_macro_house_bim_if_applicable(spec.assembly_id, spec.master_drivers) if ocp_report["valid"] else {"bim": None, "bim_validation": None}
    asm_payload = spec.model_dump()
    socket_status = None
    if ocp_report["valid"]:
        if req.send_socket:
            socket_status = transmit_json_to_fusion_socket(asm_payload, timeout=45.0)
        else:
            _record_latest_studio_model(asm_payload, pending=True)
    return JSONResponse({
        "success": ocp_report["valid"],
        "assembly": asm_payload,
        "ocp_validation": ocp_report,
        "bim": bim_info["bim"],
        "bim_validation": bim_info["bim_validation"],
        "socket_status": socket_status,
    })


@app.post("/api/macro/chat")
async def api_macro_chat(req: MacroChatRequest):
    """Parse conversational delta (e.g. '2-story house with back door, balcony, gable roof') and rebuild 3D."""
    parsed = await parse_macro_conversation(
        prompt=req.prompt,
        current_macro_id=req.current_macro_id,
        current_drivers=req.current_drivers,
        use_llm=req.use_llm,
    )
    macro_id = parsed["macro_id"]
    spec = resolve_macro_object(
        macro_id=macro_id,
        drivers=parsed.get("driver_patches") or {},
        explode_factor=req.explode_factor,
        drive_angle_deg=req.drive_angle_deg,
    )
    ocp_report = validate_and_export_assembly(
        spec,
        export_files=req.export_files,
        check_clashes=req.check_clashes,
        include_preview_mesh=req.include_preview_mesh,
    )
    bim_info = _run_macro_house_bim_if_applicable(spec.assembly_id, spec.master_drivers) if ocp_report["valid"] else {"bim": None, "bim_validation": None}
    asm_payload = spec.model_dump()
    socket_status = None
    if ocp_report["valid"]:
        if req.send_socket:
            socket_status = await asyncio.to_thread(transmit_json_to_fusion_socket, asm_payload, timeout=45.0)
        else:
            _record_latest_studio_model(asm_payload, pending=True)
    return JSONResponse({
        "success": ocp_report["valid"],
        "parser": parsed,
        "assembly": asm_payload,
        "ocp_validation": ocp_report,
        "bim": bim_info["bim"],
        "bim_validation": bim_info["bim_validation"],
        "socket_status": socket_status,
    })


@app.post("/api/macro/arbitrary")
async def api_macro_arbitrary(req: ArbitraryPromptRequest):
    """Compose an arbitrary prompt into a sandboxed OpenCASCADE primitive scene graph."""
    spec = await generate_arbitrary_assembly(prompt=req.prompt, use_llm=req.use_llm)
    ocp_report = validate_and_export_assembly(
        spec,
        export_files=req.export_files,
        check_clashes=req.check_clashes,
        include_preview_mesh=req.include_preview_mesh,
    )
    asm_payload = spec.model_dump()
    socket_status = None
    if ocp_report["valid"]:
        if req.send_socket:
            socket_status = await asyncio.to_thread(transmit_json_to_fusion_socket, asm_payload, timeout=45.0)
        else:
            _record_latest_studio_model(asm_payload, pending=True)
    return JSONResponse({
        "success": ocp_report["valid"],
        "assembly": asm_payload,
        "ocp_validation": ocp_report,
        "socket_status": socket_status,
    })


def _resolve_cae_target(
    step_path: Optional[str],
    assembly_id: str,
    part_index: int,
) -> Dict[str, Any]:
    """Resolve an existing .STEP part or compile the requested assembly to obtain a concrete .STEP target."""
    if step_path and Path(step_path).exists():
        return {"step_path": Path(step_path), "stl_path": None, "assembly_id": assembly_id}
    if assembly_id in {"macro_house", "macro_car", "macro_bike"}:
        spec = resolve_macro_object(assembly_id)
    else:
        spec = resolve_coupled_assembly(assembly_id)
    ocp = validate_and_export_assembly(spec, export_files=True, check_clashes=False, include_preview_mesh=False)
    parts = ocp.get("parts") or []
    idx = max(0, min(len(parts) - 1, int(part_index)))
    chosen_step = parts[idx]["step_path"] if parts else ocp.get("assembly_step_path")
    return {
        "step_path": Path(chosen_step),
        "stl_path": Path(ocp["assembly_stl_path"]) if ocp.get("assembly_stl_path") else None,
        "assembly_id": spec.assembly_id,
    }


@app.get("/api/studio/status")
async def api_studio_status():
    """Return raw empirical status for external CalculiX (ccx), Blender CLI, BlenderMCP & slicers."""
    return JSONResponse({
        "calculix": detect_calculix_binary(),
        "blender": detect_blender_and_mcp(),
        "slicers": detect_external_slicers(),
    })


@app.post("/api/fea/analyze")
def api_fea_analyze(req: FeaAnalyzeRequest):
    """Run Gmsh 3D tetrahedral meshing + structural/thermal Tet4 FEA solve on a part .STEP."""
    target = _resolve_cae_target(req.step_path, req.assembly_id, req.part_index)
    fea_res = run_part_fea(
        step_path=target["step_path"],
        material_name=req.material,
        mode=req.mode,
        load_case=req.load_case,
        force_n=req.force_n,
        heat_watts=req.heat_watts,
        mesh_density=req.mesh_density,
        export_inp=True,
    )
    fea_clean = {k: v for k, v in fea_res.items() if k != "_raw_solution"}
    socket_status = None
    if req.send_socket and fea_clean.get("preview_heatmap_mesh"):
        lbl = (
            f"Thermal Max {fea_clean.get('max_temp_c')}C"
            if req.mode == "thermal"
            else f"FOS {fea_clean.get('safety_factor_fos')} | Max {fea_clean.get('max_von_mises_mpa')} MPa"
        )
        socket_status = transmit_json_to_fusion_socket({
            "action": "overlay_fea_heatmap",
            "heatmap_mesh": fea_clean["preview_heatmap_mesh"],
            "label": lbl,
        }, timeout=45.0)
    return JSONResponse({"success": True, "fea": fea_clean, "socket_status": socket_status})


@app.post("/api/fea/lightweight")
def api_fea_lightweight(req: SimpLightweightRequest):
    """Run FEA-guided SIMP sensitivity ranking + OpenCASCADE pocket carving + post-FEA check."""
    target = _resolve_cae_target(req.step_path, req.assembly_id, req.part_index)
    lw_res = simp_lightweight_part(
        step_path=target["step_path"],
        material_name=req.material,
        load_case=req.load_case,
        force_n=req.force_n,
        target_reduction_pct=req.target_reduction_pct,
        min_fos=req.min_fos,
    )
    socket_status = None
    if req.send_socket and lw_res.get("success"):
        socket_status = transmit_json_to_fusion_socket({
            "action": "swap_lightweight",
            "lightweight_step_path": lw_res["lightweight_step_path"],
            "name": f"SIMP (-{lw_res['mass_reduction_pct']}% Mass | FOS {lw_res['post_fos']})",
            "replace_visible": True,
        }, timeout=45.0)
    return JSONResponse({"success": bool(lw_res.get("success")), "lightweight": lw_res, "socket_status": socket_status})


@app.post("/api/studio/turntable")
async def api_studio_turntable(req: StudioTurntableRequest):
    """Probe BlenderMCP, write Cycles PBR script, and render 360-degree animated GIF + studio sheet."""
    meshes = req.meshes
    stl_p = Path(req.stl_path) if req.stl_path and Path(req.stl_path).exists() else None
    if not meshes:
        spec = resolve_macro_object(req.assembly_id) if req.assembly_id in {"macro_house", "macro_car", "macro_bike"} else resolve_coupled_assembly(req.assembly_id)
        ocp = validate_and_export_assembly(spec, export_files=True, check_clashes=False, include_preview_mesh=True)
        meshes = ocp.get("preview_mesh") or []
        if ocp.get("assembly_stl_path"):
            stl_p = Path(ocp["assembly_stl_path"])
    studio = render_turntable_studio(
        assembly_id=req.assembly_id,
        title=req.title,
        meshes=meshes,
        stl_path=stl_p,
        material_name=req.material,
        frames=req.frames,
    )
    return JSONResponse(studio)


@app.post("/api/pipeline/autoloop")
async def api_pipeline_autoloop(req: AutoLoopRequest):
    """Run closed-loop Prompt -> CAD Repair -> Studio/VLM -> FEA/SIMP -> CAM Export Bundle."""
    res = await run_closed_loop_pipeline(
        prompt=req.prompt,
        run_fea=req.run_fea,
        force_n=req.force_n,
        auto_lightweight=req.auto_lightweight,
        run_cam=req.run_cam,
        run_vlm=req.run_vlm,
        max_repairs=req.max_repairs,
    )
    asm_payload = res.get("assembly")
    if res.get("success") and isinstance(asm_payload, dict):
        if req.send_socket:
            res["socket_status"] = await asyncio.to_thread(transmit_json_to_fusion_socket, asm_payload, timeout=45.0)
        else:
            _record_latest_studio_model(asm_payload, pending=True)
    return JSONResponse(res)


def _execute_civil_build(
    drivers: Dict[str, Any],
    *,
    export_ifc: bool = True,
    send_socket: bool = True,
    export_files: bool = True,
    include_preview_mesh: bool = True,
) -> Dict[str, Any]:
    """Shared helper to build a parametric civil floorplan assembly, validate B-Rep + IFC4, and stream to Fusion 360."""
    spec = build_civil_floorplan_assembly(drivers=drivers)
    ocp_report = validate_and_export_assembly(
        spec,
        export_files=export_files,
        check_clashes=True,
        include_preview_mesh=include_preview_mesh,
    )
    asm_payload = spec.model_dump()
    civil_plan = dict(spec.master_drivers or {})
    is_stacked = bool(civil_plan.get("stacked", drivers.get("stacked", False)))

    bim = None
    bim_validation = None
    if export_ifc:
        try:
            bim = generate_bim_house_ifc(
                stories=int(civil_plan.get("floors", 2)),
                width_m=float(civil_plan.get("width_m", 9.0)),
                depth_m=float(civil_plan.get("depth_m", 9.0)),
                floor_height_m=float(civil_plan.get("floor_height_m", 3.0)),
                front_door=True,
                back_door=True,
                windows_per_side=2,
                door_width_mm=950.0,
                rooms=civil_plan.get("room_schedule"),
                stacked=is_stacked,
            )
            bim_validation = validate_bim_ifc(Path(bim["ifc_path"]), min_door_width_mm=900.0)
        except Exception as exc:
            bim_validation = {"valid": False, "error": str(exc)}

    socket_status = None
    if ocp_report["valid"]:
        if send_socket:
            socket_status = transmit_json_to_fusion_socket(asm_payload, timeout=45.0)
        else:
            _record_latest_studio_model(asm_payload, pending=True)

    return {
        "success": bool(ocp_report["valid"]),
        "domain": "civil",
        "assembly_id": spec.assembly_id,
        "stacked": is_stacked,
        "civil_plan": civil_plan,
        "assembly": asm_payload,
        "ocp_validation": ocp_report,
        "bim": bim,
        "bim_validation": bim_validation,
        "socket_status": socket_status,
    }


@app.post("/api/civil/build")
def api_civil_build(req: CivilBuildRequest):
    """Build multi-floor civil residential 3D layout (separate floors on Z=0 by default, or stacked when stacked=True)."""
    drivers = parse_civil_prompt(req.prompt, req.drivers or None)
    if req.built_up_sqft is not None:
        drivers["total_built_up_area_sqft"] = float(req.built_up_sqft)
    if req.floors is not None:
        drivers["floors"] = int(req.floors)
    if req.bedrooms is not None:
        drivers["bedrooms"] = int(req.bedrooms)
    if req.washrooms is not None:
        drivers["washrooms"] = int(req.washrooms)
    if req.balcony is not None:
        drivers["balcony"] = bool(req.balcony)
    if req.wall_height_mm is not None:
        drivers["floor_height_m"] = float(req.wall_height_mm) / 1000.0
    drivers["stacked"] = bool(req.stacked)

    result = _execute_civil_build(
        drivers,
        export_ifc=req.export_ifc,
        send_socket=req.send_socket,
        export_files=req.export_files,
        include_preview_mesh=req.include_preview_mesh,
    )
    return JSONResponse(result)


def _execute_assembly_pipeline(
    spec: Any,
    *,
    domain: str,
    run_fea: bool = False,
    send_socket: bool = True,
    export_files: bool = True,
    include_preview_mesh: bool = True,
) -> Dict[str, Any]:
    """Validate an assembly in OpenCASCADE, optionally run coupled FEA, and stream to Fusion 360."""
    ocp_report = validate_and_export_assembly(
        spec,
        export_files=export_files,
        check_clashes=True,
        include_preview_mesh=include_preview_mesh,
    )
    asm_payload = spec.model_dump()
    aero_physics = (spec.master_drivers or {}).get("aero_physics")

    fea = None
    if run_fea and ocp_report["valid"] and ocp_report.get("parts"):
        p0 = ocp_report["parts"][0]
        if p0.get("step_path"):
            load_n = float((aero_physics or {}).get("fea_coupled_force_n") or 1200.0)
            fea_raw = run_part_fea(
                step_path=Path(p0["step_path"]),
                material_name=(spec.parts[0].material if spec.parts else "Aluminum 6061-T6"),
                mode="structural",
                load_case="cantilever_z",
                force_n=load_n,
                mesh_density="coarse",
                export_inp=False,
            )
            fea = {k: v for k, v in fea_raw.items() if k != "_raw_solution"}

    socket_status = None
    if ocp_report["valid"]:
        if send_socket:
            socket_status = transmit_json_to_fusion_socket(asm_payload, timeout=45.0)
        else:
            _record_latest_studio_model(asm_payload, pending=True)

    return {
        "success": bool(ocp_report["valid"]),
        "domain": domain,
        "assembly_id": spec.assembly_id,
        "aero_physics": aero_physics,
        "assembly": asm_payload,
        "ocp_validation": ocp_report,
        "fea": fea,
        "socket_status": socket_status,
    }


@app.post("/api/aero/analyze")
def api_aero_analyze(req: AeroAnalyzeRequest):
    """Build a real-life aeronautical 3D assembly, compute aerodynamics & stability telemetry, and optionally run coupled FEA."""
    spec = resolve_coupled_assembly(assembly_id=req.model_id, drivers=req.drivers or None)
    result = _execute_assembly_pipeline(
        spec,
        domain="aeronautical",
        run_fea=req.run_fea,
        send_socket=req.send_socket,
        export_files=req.export_files,
        include_preview_mesh=req.include_preview_mesh,
    )
    result["model_id"] = spec.assembly_id
    return JSONResponse(result)


@app.post("/api/prompt-to-cad")
async def api_prompt_to_cad(req: PromptToCadRequest):
    """Unified Prompt-to-CAD endpoint routing Mechanical, Civil (Z=0 / stacked toggle), and Aeronautical models to OpenCASCADE & Fusion 360."""
    intent = classify_design_intent(req.prompt, domain_hint=req.domain)
    route = intent.get("route", "catalog")
    target_id = intent.get("target_id", "flanged_shaft_coupling")

    if route == "civil_floorplan" or target_id == "civil_floorplan":
        seed_drivers = {**(intent.get("drivers") or {}), **(req.drivers or {})}
        civil_drivers = parse_civil_prompt(req.prompt, seed_drivers)
        if req.stacked is not None:
            civil_drivers["stacked"] = bool(req.stacked)
        elif "stacked" in req.drivers:
            civil_drivers["stacked"] = bool(req.drivers["stacked"])
        result = await asyncio.to_thread(
            _execute_civil_build,
            civil_drivers,
            export_ifc=True,
            send_socket=req.send_socket,
            export_files=req.export_files,
            include_preview_mesh=req.include_preview_mesh,
        )
        result["intent"] = intent
        return JSONResponse(result)

    aero_ids = {
        "naca_wing_assembly",
        "fixed_wing_uav",
        "wing_rib_spar_box",
        "ducted_fan_propulsor",
        "aerospace_rocket",
    }
    if target_id in aero_ids:
        domain = "aeronautical"
    elif route == "macro" and target_id == "macro_house":
        domain = "civil"
    else:
        domain = req.domain if req.domain != "auto" else "mechanical"

    merged_drivers = {**(intent.get("drivers") or {}), **(req.drivers or {})}
    if route == "macro":
        spec = resolve_macro_object(target_id, drivers=merged_drivers)
    elif route == "arbitrary":
        spec = await generate_arbitrary_assembly(req.prompt, use_llm=False)
    else:
        spec = resolve_coupled_assembly(assembly_id=target_id, drivers=merged_drivers)

    result = await asyncio.to_thread(
        _execute_assembly_pipeline,
        spec,
        domain=domain,
        run_fea=req.run_fea,
        send_socket=req.send_socket,
        export_files=req.export_files,
        include_preview_mesh=req.include_preview_mesh,
    )
    result["intent"] = intent
    return JSONResponse(result)


@app.post("/api/cam/bundle")
def api_cam_bundle(req: CamBundleRequest):
    """Export 1-Click Manufacturing Pack (.STEP, .STL, .3MF, RS-274 CNC .NC, FDM .GCODE, Blueprint .PDF, .ZIP)."""
    target = _resolve_cae_target(req.step_path, req.assembly_id, 0)
    meshes = req.meshes
    stl_p = Path(req.stl_path) if req.stl_path and Path(req.stl_path).exists() else target.get("stl_path")
    if not meshes:
        spec = resolve_macro_object(req.assembly_id) if req.assembly_id in {"macro_house", "macro_car", "macro_bike"} else resolve_coupled_assembly(req.assembly_id)
        ocp = validate_and_export_assembly(spec, export_files=True, check_clashes=False, include_preview_mesh=True)
        meshes = ocp.get("preview_mesh") or []
        if not stl_p and ocp.get("assembly_stl_path"):
            stl_p = Path(ocp["assembly_stl_path"])
    bundle = build_industry_export_bundle(
        assembly_id=target["assembly_id"],
        title=req.title,
        step_path=target["step_path"],
        stl_path=stl_p,
        meshes=meshes,
        material=req.material,
        mass_g=req.mass_g,
        fos=req.fos,
    )
    if req.send_socket and bundle.get("cam") and bundle["cam"].get("cnc_nc_path"):
        tool_payload = extract_gcode_toolpath_segments(Path(bundle["cam"]["cnc_nc_path"]))
        bundle["socket_status"] = transmit_json_to_fusion_socket(tool_payload, timeout=45.0)
    return JSONResponse(bundle)


@app.post("/api/fusion/action")
def api_fusion_action(req: FusionActionRequest):
    """Dispatch native Fusion 360 viewport theatre actions (play_kinematics, turntable_orbit, section_cut, clear_overlays)."""
    payload = {"action": req.action, **(req.params or {})}
    sock = transmit_json_to_fusion_socket(payload, timeout=45.0)
    return JSONResponse({"success": bool(sock.get("success")), "action": req.action, "socket_status": sock})


@app.post("/api/benchmark/run")
async def api_benchmark_run():
    """Execute full 214-case OpenCASCADE + Chamfer + Crash-Shield benchmark + Qwen LoRA SFT corpus export."""
    return JSONResponse(run_200_part_benchmark())


@app.get("/api/deliverables/month6")
async def api_deliverables_month6():
    """Generate and return Month 6 Indian Patent Draft & Journal Manuscript paths grounded in benchmark metrics."""
    return JSONResponse(generate_month6_ip_and_manuscript())


@app.post("/api/demo/sequence")
async def api_demo_sequence():
    """Run the 7-Act Evaluator Demo Playbook end-to-end across all branches."""
    return JSONResponse(await execute_7_act_demo_sequence())


@app.post("/api/parse-prompt")
async def api_parse_prompt(req: PromptRequest):
    result = await parse_product_prompt_vlm(req.prompt, req.image_base64)
    # Automatically compute pre-flight and stream standardized payload to Fusion 360
    if result.get("success") and "primary_part_params" in result:
        p = result["primary_part_params"]
        val = validate_cad_geometry(
            width=p["width"],
            length=p["length"],
            depth=p["depth"],
            center_bore=p["center_bore"],
            fillet=p["fillet"],
            shape_type=p["shape_type"],
            bolt_count=p.get("bolt_count", 4)
        )
        result["validation"] = val
        result["dag"] = val.get("dag")
        if val["valid"] and val.get("dag"):
            sock = await asyncio.to_thread(transmit_json_to_fusion_socket, val["dag"])
            result["socket_status"] = sock
    return JSONResponse(result)


@app.post("/api/generate")
@app.post("/api/stream")
async def api_generate_or_stream(request: Request):
    """
    Standardized CAD generation & socket streaming endpoint for Autodesk Fusion 360 (TCP 9876).
    Accepts either parametric dimensions or prompt text, validates geometry,
    builds the standardized payload with flat top-level keys, and transmits to TCP 9876.
    """
    try:
        body = await request.json()
    except Exception:
        body = {}

    if "prompt" in body and body["prompt"]:
        result = await parse_product_prompt_vlm(body["prompt"], body.get("image_base64"))
        p = result.get("primary_part_params", {})
        shape_type = p.get("shape_type", "rectangular_plate")
        width = float(p.get("width", 100.0))
        length = float(p.get("length", 150.0))
        depth = float(p.get("depth", 20.0))
        center_bore = float(p.get("center_bore", 30.0))
        fillet = float(p.get("fillet", 5.0))
        bolt_count = int(p.get("bolt_count", 4))
        title = result.get("product_title", "Prompt-Generated CAD Body")
    else:
        shape_type = body.get("shape_type", "rectangular_plate")
        width = float(body.get("width_mm", body.get("width", 100.0)))
        length = float(body.get("length_mm", body.get("length", 150.0)))
        depth = float(body.get("depth_mm", body.get("depth", 20.0)))
        center_bore = float(body.get("hole_diameter_mm", body.get("center_bore", 0.0)))
        fillet = float(body.get("fillet_mm", body.get("fillet", 0.0)))
        bolt_count = int(body.get("bolt_count", 4))
        title = "Parametric Slider CAD Body"

    val_result = validate_cad_geometry(
        width=width,
        length=length,
        depth=depth,
        center_bore=center_bore,
        fillet=fillet,
        shape_type=shape_type,
        bolt_count=bolt_count
    )

    socket_info = None
    if val_result["valid"] and val_result.get("dag"):
        socket_info = await asyncio.to_thread(transmit_json_to_fusion_socket, val_result["dag"])

    return JSONResponse({
        "success": val_result["valid"],
        "title": title,
        "shape_type": shape_type,
        "width_mm": width,
        "length_mm": length,
        "depth_mm": depth,
        "hole_diameter_mm": center_bore,
        "fillet_mm": fillet,
        "bolt_count": bolt_count if shape_type == "circular_flange" else 0,
        "validation": val_result,
        "socket_status": socket_info,
        "dag": val_result.get("dag")
    })


@app.post("/api/validate-and-send")
def api_validate_and_send(req: ValidationRequest):
    val_result = validate_cad_geometry(
        width=req.width,
        length=req.length,
        depth=req.depth,
        center_bore=req.center_bore,
        fillet=req.fillet,
        shape_type=req.shape_type,
        bolt_count=req.bolt_count
    )

    socket_info = None
    if val_result["valid"] and req.send_socket and val_result.get("dag"):
        socket_info = transmit_json_to_fusion_socket(val_result["dag"])

    return JSONResponse({
        "validation": val_result,
        "socket_status": socket_info,
        "shape_type": req.shape_type,
        "width_mm": req.width,
        "length_mm": req.length,
        "depth_mm": req.depth,
        "hole_diameter_mm": req.center_bore,
        "fillet_mm": req.fillet,
        "bolt_count": req.bolt_count if req.shape_type == "circular_flange" else 0
    })


@app.get("/api/fusion-ping")
async def api_fusion_ping():
    try:
        with socket.create_connection((FUSION_DEFAULT_HOST, FUSION_DEFAULT_PORT), timeout=0.3):
            return JSONResponse({"status": "CONNECTED", "host": FUSION_DEFAULT_HOST, "port": FUSION_DEFAULT_PORT})
    except Exception:
        return JSONResponse({"status": "OFFLINE", "host": FUSION_DEFAULT_HOST, "port": FUSION_DEFAULT_PORT})


@app.get("/api/studio/latest")
async def api_studio_latest():
    """Return metadata for the most recently built CAD model so desktop & Fusion widget stay synced."""
    has_model = LATEST_STUDIO_STATE.get("payload") is not None
    return JSONResponse({
        "has_model": has_model,
        "version": int(LATEST_STUDIO_STATE.get("version") or 0),
        "assembly_id": LATEST_STUDIO_STATE.get("assembly_id"),
        "title": LATEST_STUDIO_STATE.get("title"),
        "pending_fusion_sync": bool(LATEST_STUDIO_STATE.get("pending_fusion_sync")) if has_model else False,
        "updated_at": LATEST_STUDIO_STATE.get("updated_at"),
    })


@app.post("/api/fusion/sync-latest")
def api_fusion_sync_latest():
    """Push the latest queued/generated CAD model over TCP to Autodesk Fusion 360."""
    payload = LATEST_STUDIO_STATE.get("payload")
    if not payload:
        return JSONResponse({
            "success": False,
            "title": None,
            "assembly_id": None,
            "socket_status": None,
            "message": "No model has been created yet. Type an idea or pick a Ready Kit first.",
        })
    sock = transmit_json_to_fusion_socket(payload, timeout=45.0)
    return JSONResponse({
        "success": bool(sock.get("success")),
        "title": LATEST_STUDIO_STATE.get("title"),
        "assembly_id": LATEST_STUDIO_STATE.get("assembly_id"),
        "version": int(LATEST_STUDIO_STATE.get("version") or 0),
        "socket_status": sock,
        "message": sock.get("message", ""),
    })


@app.post("/api/fusion/launch")
def api_fusion_launch():
    """Launch Autodesk Fusion 360 natively using FusionLauncher.exe."""
    return JSONResponse(launch_fusion360())


@app.get("/api/fusion/setup-info")
def api_fusion_setup_info():
    """Return Fusion 360 launcher path, bridge connection status, add-in folder, and recent add-in log lines."""
    return JSONResponse(get_fusion_setup_info())


@app.get("/api/fusion/bridge-next")
async def api_fusion_bridge_next(has_adsk: str = "0"):
    """Polled by the Fusion docked palette wrapper when Fusion's Chromium adsk.fusionSendData bridge is active."""
    global FUSION_HTML_BRIDGE_LAST_SEEN
    if has_adsk == "1":
        FUSION_HTML_BRIDGE_LAST_SEEN = time.time()
    job = None
    if has_adsk == "1":
        with BRIDGE_LOCK:
            if BRIDGE_PENDING_JOBS:
                job = BRIDGE_PENDING_JOBS.pop(0)
    if job:
        return JSONResponse({"has_job": True, "job_id": job["job_id"], "payload": job["payload"]})
    return JSONResponse({"has_job": False})


@app.post("/api/fusion/bridge-result")
async def api_fusion_bridge_result(request: Request):
    """Receive execution reply posted back from Fusion's HTMLEventHandler."""
    body = await request.json()
    job_id = str(body.get("job_id") or "")
    result = body.get("result") or {"status": "OK"}
    with BRIDGE_LOCK:
        entry = BRIDGE_RESULTS.get(job_id)
        if entry:
            entry["result"] = result
            entry["event"].set()
    return JSONResponse({"ok": True})


@app.get("/api/files/download")
async def api_files_download(path: str):
    """Safely serve generated export files (.STEP, .STL, .3MF, .GCODE, .NC, .PDF, .ZIP) inside exports/."""
    if not path:
        raise HTTPException(status_code=400, detail="Missing path query parameter.")
    try:
        candidate = Path(path).resolve()
        exports_root = EXPORTS_DIR.resolve()
        docs_root = (REPO_DIR / "docs").resolve()
        allowed = candidate.is_relative_to(exports_root) or candidate.is_relative_to(docs_root)
    except Exception:
        allowed = False
    if not allowed or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Requested file not found or outside allowed export directories.")
    return FileResponse(path=str(candidate), filename=candidate.name)


# ---------------------------------------------------------
# SINGLE PAGE APPLICATION (SPA) WEB UI
# ---------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    index_path = WEB_DIR / "index.html"
    if not index_path.is_file():
        return HTMLResponse("<h1>SynthaCAD web UI missing: web/index.html</h1>", status_code=500)
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"), status_code=200)


# ---------------------------------------------------------
# ENTRYPOINT
# ---------------------------------------------------------
if __name__ == "__main__":
    print("=" * 78)
    print("  SYNTHACAD v4.5 // FUSION 360 NATIVE AI ASSISTANT & CAD-CAE-CAM ENGINE")
    print("  Serving Web UI at: http://127.0.0.1:8000")
    print(f"  Local Ollama Target: {resolve_ollama_base_url()} (VLM={DEFAULT_VLM_MODEL}, Text={DEFAULT_TEXT_MODEL})")
    print(f"  Autodesk Fusion 360 Bridge: {FUSION_DEFAULT_HOST}:{FUSION_DEFAULT_PORT}")
    print("=" * 78)
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
