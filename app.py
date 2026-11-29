"""
SynthACAD - Agentic CAD Parameter, BOM Decomposition & Pre-Flight Validation Server
Serves Web UI on http://127.0.0.1:8000
- 100% Local Ollama Vision-Language (qwen2.5vl:3b) Inference (timeout=30.0)
- Multi-Modal 2D Conceptual Sketch Upload Support (Base64 VLM Reasoning)
- Arbitrary Bolt Count (2 to 16) with dedicated numeric slider/input & exact SVG PCD rendering
- Live Animated VLM Progress Banner with 100ms precision elapsed-seconds counter & completion badge
- ISO Engineering Tolerances & Multi-Row BOM enforcement in qwen2.5vl:3b
- 4 CAD Topologies: circular_flange, l_bracket, slotted_plate, rectangular_plate
- shape_type and bolt_count in JSON Feature DAG & TCP 127.0.0.1:9876 Fusion 360 Bridge
"""

import math
import json
import re
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, List

import httpx
from pydantic import BaseModel, Field
from shapely.geometry import box, Point, Polygon, LineString
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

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
    FUSION_DEFAULT_HOST,
    FUSION_DEFAULT_PORT,
    SCREENSHOTS_DIR,
    resolve_ollama_base_url,
)
from synthacad.export_bundle import build_industry_export_bundle
from synthacad.fea_engine import detect_calculix_binary, run_part_fea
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
# TCP TRANSMISSION TO AUTODESK FUSION 360
# ---------------------------------------------------------
def transmit_json_to_fusion_socket(payload: dict, host: str = FUSION_DEFAULT_HOST, port: int = FUSION_DEFAULT_PORT, timeout: float = 3.0) -> dict:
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
            return {
                "status": "SENT",
                "success": True,
                "target": f"{host}:{port}",
                "bytes_transferred": len(json_bytes),
                "fusion_reply": fusion_reply,
                "message": f"Streamed {len(json_bytes):,} bytes ({label}) to Fusion 360 on {host}:{port}",
            }
    except (ConnectionRefusedError, socket.timeout, OSError) as err:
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
async def api_assembly_build(req: AssemblyBuildRequest):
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
    if ocp_report["valid"] and req.send_socket:
        socket_status = transmit_json_to_fusion_socket(asm_payload, timeout=15.0)

    return JSONResponse({
        "success": ocp_report["valid"],
        "assembly": asm_payload,
        "ocp_validation": ocp_report,
        "socket_status": socket_status,
    })


@app.post("/api/assembly/drive")
async def api_assembly_drive(req: AssemblyDriveRequest):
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
        cap = transmit_json_to_fusion_socket({"action": "capture_screenshots", "output_dir": str(SCREENSHOTS_DIR)}, timeout=8.0)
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
async def api_macro_build(req: MacroBuildRequest):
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
    if ocp_report["valid"] and req.send_socket:
        socket_status = transmit_json_to_fusion_socket(asm_payload, timeout=15.0)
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
    if ocp_report["valid"] and req.send_socket:
        socket_status = transmit_json_to_fusion_socket(asm_payload, timeout=15.0)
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
    if ocp_report["valid"] and req.send_socket:
        socket_status = transmit_json_to_fusion_socket(asm_payload, timeout=15.0)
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
async def api_fea_analyze(req: FeaAnalyzeRequest):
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
        }, timeout=5.0)
    return JSONResponse({"success": True, "fea": fea_clean, "socket_status": socket_status})


@app.post("/api/fea/lightweight")
async def api_fea_lightweight(req: SimpLightweightRequest):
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
        }, timeout=6.0)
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
    if ocp_report["valid"] and send_socket:
        socket_status = transmit_json_to_fusion_socket(asm_payload, timeout=15.0)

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
async def api_civil_build(req: CivilBuildRequest):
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
    if ocp_report["valid"] and send_socket:
        socket_status = transmit_json_to_fusion_socket(asm_payload, timeout=15.0)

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
async def api_aero_analyze(req: AeroAnalyzeRequest):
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
        result = _execute_civil_build(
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

    result = _execute_assembly_pipeline(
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
async def api_cam_bundle(req: CamBundleRequest):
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
        bundle["socket_status"] = transmit_json_to_fusion_socket(tool_payload, timeout=5.0)
    return JSONResponse(bundle)


@app.post("/api/fusion/action")
async def api_fusion_action(req: FusionActionRequest):
    """Dispatch native Fusion 360 viewport theatre actions (play_kinematics, turntable_orbit, section_cut, clear_overlays)."""
    payload = {"action": req.action, **(req.params or {})}
    sock = transmit_json_to_fusion_socket(payload, timeout=15.0)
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
            sock = transmit_json_to_fusion_socket(val["dag"])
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
        socket_info = transmit_json_to_fusion_socket(val_result["dag"])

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
async def api_validate_and_send(req: ValidationRequest):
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


# ---------------------------------------------------------
# SINGLE PAGE APPLICATION (SPA) WEB UI
# ---------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SynthaCAD v4.5 // Fusion 360 Native AI Assistant & CAD-CAE-CAM Engine</title>
  <style>
    :root {
      --bg-dark: #0a0d14;
      --card-bg: #111723;
      --card-border: #1e293b;
      --accent-blue: #38bdf8;
      --accent-cyan: #06b6d4;
      --accent-emerald: #10b981;
      --accent-rose: #f43f5e;
      --accent-amber: #f59e0b;
      --accent-purple: #a855f7;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --font-mono: "SF Mono", "Consolas", "Monaco", "Cascadia Code", monospace;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      background: var(--bg-dark);
      color: var(--text-main);
      font-family: var(--font-sans);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      overflow-x: hidden;
    }

    header {
      background: rgba(17, 23, 35, 0.95);
      border-bottom: 1px solid var(--card-border);
      backdrop-filter: blur(12px);
      padding: 12px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      position: sticky;
      top: 0;
      z-index: 50;
    }

    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-logo {
      width: 32px; height: 32px;
      background: linear-gradient(135deg, #0284c7, #06b6d4);
      border-radius: 8px; display: flex; align-items: center; justify-content: center;
      font-weight: 800; font-size: 16px; box-shadow: 0 0 15px rgba(6, 182, 212, 0.4);
    }
    .brand-title { font-size: 18px; font-weight: 700; letter-spacing: -0.5px; display: flex; align-items: center; gap: 8px; }
    .brand-tag {
      font-size: 11px; font-family: var(--font-mono); background: #1e293b; color: var(--accent-cyan);
      padding: 2px 8px; border-radius: 4px; border: 1px solid rgba(6, 182, 212, 0.3);
    }

    .system-badges { display: flex; align-items: center; gap: 12px; }
    .status-badge {
      display: flex; align-items: center; gap: 8px; font-size: 12px; font-family: var(--font-mono);
      background: #0f172a; padding: 6px 14px; border-radius: 20px; border: 1px solid var(--card-border);
    }
    .status-dot { width: 8px; height: 8px; border-radius: 50%; background: #64748b; }
    .status-dot.online { background: var(--accent-emerald); box-shadow: 0 0 10px var(--accent-emerald); }
    .status-dot.offline { background: var(--accent-rose); box-shadow: 0 0 10px var(--accent-rose); }

    .container {
      max-width: 1650px; width: 100%; margin: 0 auto; padding: 20px 24px;
      flex: 1; display: flex; flex-direction: column; gap: 20px;
    }

    /* TOP OLLAMA ERROR BANNER */
    .ollama-error-banner {
      display: none;
      background: rgba(244, 63, 94, 0.15);
      border: 1px solid rgba(244, 63, 94, 0.5);
      border-radius: 8px;
      padding: 14px 20px;
      color: #fca5a5;
      font-size: 13px;
      line-height: 1.5;
    }
    .ollama-error-banner.show { display: block; }

    /* ANIMATED VLM PROGRESS BANNER WITH LIVE TIMER */
    .vlm-progress-banner {
      display: none;
      background: linear-gradient(135deg, rgba(6, 182, 212, 0.15), rgba(14, 165, 233, 0.22));
      border: 1px solid rgba(56, 189, 248, 0.4);
      border-radius: 8px;
      padding: 12px 20px;
      align-items: center;
      justify-content: space-between;
      color: #e0f2fe;
      font-size: 13px;
      box-shadow: 0 4px 20px rgba(6, 182, 212, 0.2);
      animation: pulseGlow 1.8s infinite ease-in-out;
      position: relative;
      overflow: hidden;
    }
    .vlm-progress-banner.show { display: flex; }
    @keyframes pulseGlow {
      0%, 100% { border-color: rgba(56, 189, 248, 0.4); box-shadow: 0 0 15px rgba(6, 182, 212, 0.15); }
      50% { border-color: rgba(56, 189, 248, 0.8); box-shadow: 0 0 25px rgba(6, 182, 212, 0.35); }
    }
    .vlm-spinner {
      display: inline-block;
      width: 16px;
      height: 16px;
      border: 2px solid rgba(56, 189, 248, 0.3);
      border-top-color: #38bdf8;
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* PRODUCT PILLS */
    .demo-pills-bar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .demo-pills-label { font-size: 12px; font-family: var(--font-mono); color: var(--accent-cyan); text-transform: uppercase; letter-spacing: 0.5px; }

    .pill-btn {
      background: linear-gradient(135deg, #131d2e, #1a2538);
      border: 1px solid #2b394f; color: #e2e8f0; border-radius: 20px;
      padding: 7px 16px; font-size: 12px; font-weight: 600; cursor: pointer;
      display: flex; align-items: center; gap: 8px; transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .pill-btn:hover {
      background: linear-gradient(135deg, #1e293b, #2a3a54);
      border-color: var(--accent-cyan); color: #fff; transform: translateY(-2px);
      box-shadow: 0 4px 15px rgba(6, 182, 212, 0.25);
    }
    .pill-btn.active { border-color: var(--accent-cyan); background: rgba(6, 182, 212, 0.15); color: #38bdf8; }

    /* PROMPT & MULTI-MODAL SKETCH UPLOAD CARD */
    .prompt-card {
      background: var(--card-bg); border: 1px solid var(--card-border);
      border-radius: 12px; padding: 18px 24px; display: flex; flex-direction: column; gap: 14px;
      box-shadow: 0 8px 30px rgba(0,0,0,0.3);
    }
    .prompt-header { display: flex; justify-content: space-between; align-items: center; }
    .prompt-header h2 { font-size: 15px; text-transform: uppercase; letter-spacing: 0.5px; color: var(--accent-cyan); display: flex; align-items: center; gap: 8px; }

    .prompt-row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    .prompt-input {
      flex: 1; min-width: 320px; background: #0a0e17; border: 1px solid #27354a; border-radius: 8px;
      padding: 12px 16px; color: #fff; font-size: 14px; outline: none; transition: all 0.2s;
    }
    .prompt-input:focus { border-color: var(--accent-cyan); box-shadow: 0 0 0 2px rgba(6, 182, 212, 0.2); }

    .sketch-upload-wrap { display: flex; align-items: center; gap: 10px; }
    .sketch-upload-btn {
      background: #131d2e; border: 1px dashed var(--accent-cyan); border-radius: 8px;
      padding: 10px 16px; color: var(--accent-cyan); font-size: 12px; font-weight: 600;
      cursor: pointer; display: flex; align-items: center; gap: 8px; transition: all 0.2s;
      white-space: nowrap;
    }
    .sketch-upload-btn:hover { background: rgba(6, 182, 212, 0.15); }

    .sketch-preview-box {
      display: none; align-items: center; gap: 8px; background: #090e17;
      border: 1px solid #27354a; border-radius: 8px; padding: 4px 8px;
    }
    .sketch-preview-box.has-img { display: flex; }
    .sketch-thumb { width: 36px; height: 36px; object-fit: cover; border-radius: 4px; border: 1px solid #38bdf8; }
    .sketch-remove-btn {
      background: #1e293b; color: #fca5a5; border: none; border-radius: 4px;
      padding: 3px 6px; font-size: 11px; cursor: pointer;
    }
    .sketch-remove-btn:hover { background: #e11d48; color: #fff; }

    .btn {
      background: linear-gradient(135deg, #0284c7, #06b6d4); color: #fff; border: none;
      border-radius: 8px; padding: 0 22px; height: 42px; font-weight: 600; font-size: 13px; cursor: pointer;
      display: flex; align-items: center; gap: 8px; transition: all 0.2s; white-space: nowrap;
    }
    .btn:hover { opacity: 0.92; transform: translateY(-1px); box-shadow: 0 4px 14px rgba(6, 182, 212, 0.4); }
    .btn-secondary { background: #1e293b; border: 1px solid #334155; }
    .btn-secondary:hover { background: #27354a; box-shadow: none; }

    /* DECOMPOSITION & BOM STUDIO HUD */
    .decomp-hud {
      background: var(--card-bg); border: 1px solid var(--card-border);
      border-radius: 12px; padding: 20px 24px; display: flex; flex-direction: column; gap: 16px;
      box-shadow: 0 8px 30px rgba(0,0,0,0.3);
    }
    .decomp-top-bar {
      display: flex; justify-content: space-between; align-items: flex-start;
      flex-wrap: wrap; gap: 14px; border-bottom: 1px solid #1e293b; padding-bottom: 16px;
    }
    .product-title-group h3 { font-size: 20px; font-weight: 700; color: #fff; letter-spacing: -0.3px; }
    .product-meta-chips { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .meta-chip {
      font-family: var(--font-mono); font-size: 12px; padding: 5px 12px; border-radius: 6px;
      background: #0d131f; border: 1px solid #1e293b; display: flex; align-items: center; gap: 6px;
    }
    .meta-chip.topology { background: rgba(6, 182, 212, 0.15); border-color: rgba(6, 182, 212, 0.4); color: #38bdf8; font-weight: 700; }
    .meta-chip.fos { background: rgba(16, 185, 129, 0.12); border-color: rgba(16, 185, 129, 0.35); color: #6ee7b7; }
    .meta-chip.complexity { background: rgba(56, 189, 248, 0.12); border-color: rgba(56, 189, 248, 0.35); color: #7dd3fc; }
    .meta-chip.material { background: rgba(168, 85, 247, 0.12); border-color: rgba(168, 85, 247, 0.35); color: #d8b4fe; }

    .decomp-tables-grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 20px; }
    @media (max-width: 1250px) { .decomp-tables-grid { grid-template-columns: 1fr; } }

    .table-container {
      background: #090d16; border: 1px solid #1a2333; border-radius: 8px; padding: 14px;
      display: flex; flex-direction: column; gap: 10px; overflow-x: auto;
    }
    .table-heading { font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; color: var(--accent-cyan); display: flex; align-items: center; justify-content: space-between; }
    .table-subtext { font-size: 11px; color: var(--text-muted); margin-top: -6px; }

    table.hud-table { width: 100%; border-collapse: collapse; font-size: 12px; text-align: left; }
    table.hud-table th { background: #0f172a; color: var(--text-muted); font-family: var(--font-mono); font-size: 11px; font-weight: 600; text-transform: uppercase; padding: 9px 12px; border-bottom: 1px solid #1e293b; }
    table.hud-table td { padding: 10px 12px; border-bottom: 1px solid #162032; color: #cbd5e1; vertical-align: middle; }
    table.hud-table tr:hover td { background: rgba(255, 255, 255, 0.02); }
    .badge-phase3 { font-family: var(--font-mono); font-size: 10px; background: rgba(6, 182, 212, 0.12); color: var(--accent-cyan); border: 1px solid rgba(6, 182, 212, 0.3); padding: 3px 8px; border-radius: 12px; }
    .phase3-callout { background: rgba(6, 182, 212, 0.08); border: 1px dashed rgba(6, 182, 212, 0.35); border-radius: 6px; padding: 8px 14px; font-size: 11px; color: #7dd3fc; }

    /* WORKBENCH 3-COL GRID */
    .grid-workbench { display: grid; grid-template-columns: 360px 1fr 440px; gap: 20px; flex: 1; }
    @media (max-width: 1300px) { .grid-workbench { grid-template-columns: 1fr; } }

    .panel {
      background: var(--card-bg); border: 1px solid var(--card-border);
      border-radius: 12px; padding: 20px; display: flex; flex-direction: column; gap: 16px;
      box-shadow: 0 8px 24px rgba(0,0,0,0.25);
    }
    .panel-header { display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid #1e293b; padding-bottom: 12px; }
    .panel-title { font-size: 14px; font-weight: 700; letter-spacing: 0.5px; text-transform: uppercase; color: var(--text-muted); display: flex; align-items: center; gap: 8px; }

    .topology-selector { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
    .top-opt-btn {
      background: #0d131f; border: 1px solid #1e293b; color: #94a3b8; border-radius: 6px;
      padding: 6px 10px; font-size: 11px; font-family: var(--font-mono); cursor: pointer; text-align: center;
      transition: all 0.15s;
    }
    .top-opt-btn:hover { background: #1a2538; color: #fff; }
    .top-opt-btn.active { background: rgba(6, 182, 212, 0.2); border-color: var(--accent-cyan); color: #38bdf8; font-weight: 700; }

    .slider-card { background: #0d131f; border: 1px solid #1a2333; border-radius: 8px; padding: 12px 14px; display: flex; flex-direction: column; gap: 8px; }
    .slider-labels { display: flex; justify-content: space-between; align-items: center; font-size: 13px; }
    .slider-name { font-weight: 600; color: #cbd5e1; }
    .slider-val-box { font-family: var(--font-mono); background: #060910; border: 1px solid #27354a; border-radius: 4px; padding: 2px 8px; color: var(--accent-cyan); font-size: 13px; width: 72px; text-align: right; }

    input[type=range] { -webkit-appearance: none; width: 100%; height: 6px; border-radius: 3px; background: #1e293b; outline: none; }
    input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 16px; height: 16px; border-radius: 50%; background: var(--accent-cyan); cursor: pointer; box-shadow: 0 0 10px rgba(6, 182, 212, 0.7); }

    .toggle-row { display: flex; align-items: center; justify-content: space-between; font-size: 12px; color: var(--text-muted); padding: 6px 0; }

    .validation-banner { border-radius: 8px; padding: 14px 18px; display: flex; flex-direction: column; gap: 6px; transition: all 0.25s; }
    .validation-banner.valid { background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.35); color: #6ee7b7; }
    .validation-banner.invalid { background: rgba(244, 63, 94, 0.12); border: 1px solid rgba(244, 63, 94, 0.4); color: #fca5a5; }
    .val-headline { font-weight: 700; font-size: 14px; display: flex; align-items: center; gap: 8px; }
    .val-details { font-size: 12px; line-height: 1.5; }

    .cad-viewport {
      background: #070a10; border: 1px solid #1a2333; border-radius: 8px; flex: 1; min-height: 420px;
      display: flex; align-items: center; justify-content: center; position: relative; overflow: hidden;
      background-image: 
        linear-gradient(rgba(30, 41, 59, 0.3) 1px, transparent 1px),
        linear-gradient(90deg, rgba(30, 41, 59, 0.3) 1px, transparent 1px);
      background-size: 20px 20px;
    }
    .cad-overlay-badge {
      position: absolute; top: 10px; left: 10px; background: rgba(10, 14, 23, 0.85);
      border: 1px solid var(--card-border); font-family: var(--font-mono); font-size: 11px;
      padding: 4px 8px; border-radius: 4px; color: var(--text-muted); z-index: 5;
    }
    .cad-legend {
      position: absolute; bottom: 10px; right: 10px; background: rgba(10, 14, 23, 0.85);
      border: 1px solid var(--card-border); font-family: var(--font-mono); font-size: 10px;
      padding: 6px 10px; border-radius: 4px; display: flex; flex-direction: column; gap: 4px; z-index: 5;
    }
    .legend-item { display: flex; align-items: center; gap: 6px; }
    .legend-box { width: 10px; height: 10px; border-radius: 2px; }

    .telemetry-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .telemetry-card { background: #0d131f; border: 1px solid #1a2333; border-radius: 8px; padding: 12px; display: flex; flex-direction: column; gap: 4px; }
    .telem-label { font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; }
    .telem-val { font-family: var(--font-mono); font-size: 18px; font-weight: 700; color: #fff; }
    .telem-unit { font-size: 11px; color: var(--accent-cyan); margin-left: 3px; }

    .dag-container {
      background: #070a10; border: 1px solid #1a2333; border-radius: 8px; padding: 12px;
      flex: 1; display: flex; flex-direction: column; gap: 8px; overflow: hidden; min-height: 220px;
    }
    .dag-bar { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: var(--text-muted); }
    pre.json-view { font-family: var(--font-mono); font-size: 11px; color: #7dd3fc; overflow: auto; max-height: 260px; background: transparent; line-height: 1.45; }

    .socket-status-box { background: #0d131f; border: 1px solid #1a2333; border-radius: 8px; padding: 12px; font-size: 12px; display: flex; flex-direction: column; gap: 6px; }
    .socket-headline { display: flex; justify-content: space-between; align-items: center; font-weight: 600; }

    /* COMPACT DOCKED FUSION 360 SIDEBAR MODE (?ui=fusion) */
    body.fusion-sidebar { overflow-x: hidden; }
    body.fusion-sidebar header { flex-wrap: wrap; gap: 8px; padding: 10px 12px; }
    body.fusion-sidebar .container { padding: 10px 10px; gap: 12px; max-width: 100%; overflow-x: hidden; }
    body.fusion-sidebar .prompt-card, body.fusion-sidebar .panel { padding: 12px; max-width: 100%; overflow: hidden; }
    body.fusion-sidebar .prompt-card * { max-width: 100%; min-width: 0; }
    body.fusion-sidebar select.prompt-input { width: 100% !important; text-overflow: ellipsis; }
    body.fusion-sidebar div[style*="display: flex"] { flex-wrap: wrap !important; }
    body.fusion-sidebar .prompt-card div[style*="grid-template-columns"],
    body.fusion-sidebar .decomp-tables-grid,
    body.fusion-sidebar .grid-workbench { display: flex !important; flex-direction: column !important; grid-template-columns: 1fr !important; }
    body.fusion-sidebar .system-badges { flex-wrap: wrap; gap: 6px; }
    body.fusion-sidebar .status-badge { font-size: 10px; padding: 4px 8px; }
    body.fusion-sidebar .brand-title { font-size: 14px; }
    body.fusion-sidebar .brand-tag { font-size: 9px; }
    body.fusion-sidebar #hud-3d-canvas { height: 220px !important; }
  </style>
</head>
<body>

  <!-- HEADER -->
  <header>
    <div class="brand">
      <div class="brand-logo">Δ</div>
      <div class="brand-title">
        SYNTHACAD <span class="brand-tag">v4.5 // FUSION 360 NATIVE AI ASSISTANT &amp; CAE/CAM</span>
      </div>
    </div>

    <div class="system-badges">
      <div class="status-badge" id="badge-ollama">
        <span class="status-dot offline" id="dot-ollama"></span>
        <span id="label-ollama">Ollama VLM: Detecting...</span>
      </div>
      <div class="status-badge" id="badge-fusion">
        <span class="status-dot offline" id="dot-fusion"></span>
        <span>Fusion 360 (TCP 9876): <span id="label-fusion">Offline</span></span>
      </div>
    </div>
  </header>

  <!-- CONTAINER -->
  <div class="container">

    <!-- CRITICAL OLLAMA ERROR BANNER -->
    <div class="ollama-error-banner" id="banner-ollama-err">
      <strong>❌ Local Ollama VLM (qwen2.5vl:7b) Execution Failed:</strong><br>
      <span id="msg-ollama-err">Ollama is unreachable. Please start Ollama by running <code>ollama serve</code> in your terminal.</span>
    </div>

    <!-- ANIMATED VLM PROGRESS BANNER WITH LIVE TIMER -->
    <div class="vlm-progress-banner" id="banner-vlm-progress">
      <div style="display: flex; align-items: center; gap: 10px;">
        <span class="vlm-spinner"></span>
        <span><strong>Local Ollama (qwen2.5:7b / qwen2.5vl:7b)</strong> is analyzing prompt & decomposing BOM...</span>
      </div>
      <div style="font-family: var(--font-mono); font-weight: 700; color: #38bdf8; font-size: 14px;">
        <span id="vlm-timer">0.0s</span>
      </div>
    </div>

    <!-- MULTI-DOMAIN PROMPT-TO-CAD SWITCHER & 1-CLICK PRESETS -->
    <div class="demo-pills-bar" id="domain-switcher-bar" style="margin-bottom: 8px; border-color: #1e3a5f;">
      <div class="demo-pills-label">🎯 Target Domain:</div>
      <button class="pill-btn active" id="dom-auto" type="button" onclick="setDomainMode('auto')"><span>🤖 Auto-Detect</span></button>
      <button class="pill-btn" id="dom-mechanical" type="button" onclick="setDomainMode('mechanical')"><span>⚙️ Mechanical</span></button>
      <button class="pill-btn" id="dom-civil" type="button" onclick="setDomainMode('civil')"><span>🏢 Civil (Z=0 / Stacked)</span></button>
      <button class="pill-btn" id="dom-aeronautical" type="button" onclick="setDomainMode('aeronautical')"><span>✈️ Aeronautical &amp; Physics</span></button>
      <button class="btn btn-secondary" id="btn-civil-stack-toggle" type="button" onclick="toggleCivilStacked()" style="margin-left: auto; padding: 6px 12px; font-size: 12px;">
        <span>📐 Civil Mode: Separate Floors (Z=0)</span>
      </button>
    </div>

    <!-- 1-CLICK PRODUCT EXAMPLE PILLS -->
    <div class="demo-pills-bar">
      <div class="demo-pills-label">⚡ Prompt Presets:</div>
      <button class="pill-btn" id="pill-rover" onclick="selectDomainPreset('6-wheel planetary Mars rover with camera mast', 'mechanical', 'rover')">
        <span>🛸 6-Wheel Rover</span>
      </button>
      <button class="pill-btn" id="pill-rocket" onclick="selectDomainPreset('Aerodynamic 2-stage rocket with 4 delta fins and bell nozzle', 'aeronautical', 'rocket')">
        <span>🚀 Orbital Rocket</span>
      </button>
      <button class="pill-btn" id="pill-motor" onclick="selectDomainPreset('TEFC 3-phase electric induction motor with cooling fins', 'mechanical', 'motor')">
        <span>⚡ Electric Motor</span>
      </button>
      <button class="pill-btn" id="pill-screw" onclick="selectDomainPreset('M12 x 60mm ISO hex bolt screw and matching hex nut', 'mechanical', 'screw')">
        <span>🔩 ISO Screw &amp; Nut</span>
      </button>
      <button class="pill-btn" id="pill-civil" onclick="selectDomainPreset('2-floor 1800 sq ft residential house with 3 bedrooms, living room, dining hall, kitchen, 2 washrooms, balcony', 'civil', 'civil')">
        <span>🏢 1800 sqft 2-Floor House (Z=0)</span>
      </button>
      <button class="pill-btn" id="pill-uav" onclick="selectDomainPreset('Fixed-wing composite UAV aircraft NACA 2412 1800mm wingspan', 'aeronautical', 'uav')">
        <span>🛩️ Fixed-Wing UAV</span>
      </button>
      <button class="pill-btn" id="pill-wing" onclick="selectDomainPreset('Swept NACA 4412 tapered wing 1400mm span 15 deg sweep', 'aeronautical', 'wing')">
        <span>🌬️ NACA Swept Wing</span>
      </button>
      <button class="pill-btn" id="pill-fan" onclick="selectDomainPreset('120mm ducted fan electric propulsor with 7 NACA blades', 'aeronautical', 'fan')">
        <span>🌀 Ducted Turbofan</span>
      </button>
      <button class="pill-btn active" id="pill-flange" onclick="selectProductPreset('4-bolt pipe flange coupling', 'flange')">
        <span>⚙️ 4-Bolt Pipe Flange</span>
      </button>
      <button class="pill-btn" id="pill-flange9" onclick="selectProductPreset('circular flange 130mm OD with 9 bolt holes and 35mm bore', 'flange9')">
        <span>⚙️ 9-Bolt Flange</span>
      </button>
      <button class="pill-btn" id="pill-nema" onclick="selectProductPreset('NEMA 17 stepper motor L-bracket', 'nema')">
        <span>📐 NEMA-17 L-Bracket</span>
      </button>
      <button class="pill-btn" id="pill-slot" onclick="selectProductPreset('slotted plate with 2 rail adjusters', 'slot')">
        <span>🎚️ Slotted Plate</span>
      </button>
      <button class="pill-btn" id="pill-plate" onclick="selectProductPreset('140 by 90 mounting plate 15 thick with 25 center bore', 'plate')">
        <span>🛡️ Heavy Plate</span>
      </button>
    </div>

    <!-- PROMPT & MULTI-MODAL SKETCH UPLOAD CARD -->
    <div class="prompt-card">
      <div class="prompt-header">
        <h2>⚡ Prompt-to-CAD Engine (Mechanical • Civil Z=0 / Stacked • Aeronautical Physics • Fusion 360)</h2>
        <span style="font-size: 12px; color: var(--text-muted);" id="prompt-engine-label">Engine: Local Ollama (qwen2.5:7b + qwen2.5vl:7b)</span>
      </div>
      <div class="prompt-row">
        <input 
          type="text" 
          id="prompt-input" 
          class="prompt-input" 
          placeholder="Prompt anything: '6-wheel rover', 'M12 bolt screw', '2-floor 1800 sqft 3BHK house', 'NACA 4412 fixed-wing UAV'..." 
          value="4-bolt pipe flange coupling"
          onkeydown="if(event.key === 'Enter') handlePromptEnter();"
        />

        <!-- MULTI-MODAL 2D SKETCH UPLOAD INPUT -->
        <div class="sketch-upload-wrap">
          <label for="sketch-file-input" class="sketch-upload-btn">
            <span>📷 Upload 2D Conceptual Sketch (Optional PNG/JPG)</span>
          </label>
          <input type="file" id="sketch-file-input" accept="image/png,image/jpeg,image/webp" style="display: none;" onchange="handleSketchUpload(event)">
          
          <div class="sketch-preview-box" id="sketch-preview-box">
            <img id="sketch-thumb" class="sketch-thumb" src="" alt="Sketch">
            <button type="button" class="sketch-remove-btn" onclick="clearSketchUpload()">✕</button>
          </div>
        </div>

        <button class="btn" id="btn-parse-prompt" onclick="parsePrompt()">
          <span>⚡ Decompose Product &amp; BOM</span>
        </button>
        <button class="btn" id="btn-prompt-to-cad" type="button" onclick="runPromptToCad()" style="background: linear-gradient(135deg, #0ea5e9, #10b981);">
          <span>🚀 Prompt → 3D CAD (OpenCASCADE + Fusion)</span>
        </button>
      </div>
    </div>

    <!-- SECTION 2: PRODUCT DECOMPOSITION & BILL OF MATERIALS (BOM) HUD -->
    <div class="decomp-hud">
      <div class="decomp-top-bar">
        <div class="product-title-group">
          <span style="font-size: 11px; font-family: var(--font-mono); color: var(--accent-cyan);">PHASE-2 TOPOLOGY SPECIFICATION</span>
          <h3 id="hud-product-title">Class 150 Circular 4-Bolt Flange Coupling</h3>
        </div>
        <div class="product-meta-chips">
          <div class="meta-chip topology" id="hud-topology">
            <span>Topology:</span> <strong id="hud-topology-val">circular_flange</strong>
          </div>
          <div class="meta-chip complexity" id="hud-complexity">
            <span>Complexity:</span> <strong id="hud-complexity-val">Medium (Sub-Assembly)</strong>
          </div>
          <div class="meta-chip material" id="hud-material">
            <span>Material:</span> <strong id="hud-material-val">Aluminum 6061-T6</strong>
          </div>
          <div class="meta-chip fos" id="hud-fos">
            <span>Target FOS:</span> <strong>1.50</strong>
          </div>
        </div>
      </div>

      <!-- 2 TABLES: BOM & PARAMETRIC CONSTRAINTS -->
      <div class="decomp-tables-grid">
        
        <!-- TABLE 1: REQUIRED COMPONENTS & FEATURE OPERATIONS -->
        <div class="table-container">
          <div class="table-heading">
            <span>📦 Required Components & Feature Operations (Phase-2 BOM)</span>
            <span class="badge-phase3">Phase-3 Multi-Assembly Scheduled</span>
          </div>
          <div class="table-subtext">All constituent parts, fastener hardware kits, and sequential CAD procedural operations.</div>
          <table class="hud-table">
            <thead>
              <tr>
                <th style="width: 25%;">Part / Sub-Part</th>
                <th style="width: 8%;">Qty</th>
                <th style="width: 27%;">Dimensions Spec</th>
                <th style="width: 40%;">CAD Feature Operations</th>
              </tr>
            </thead>
            <tbody id="bom-table-body"></tbody>
          </table>
          <div class="phase3-callout">
            <span>⚡</span>
            <span><strong>Multi-Body Note:</strong> The primary base component is live-linked to the parametric sliders, Shapely pre-flight engine, and Autodesk Fusion 360 TCP streamer below. Full multi-part assembly synthesis is scheduled for Phase 3.</span>
          </div>
        </div>

        <!-- TABLE 2: REQUIRED PARAMETRIC DIMENSIONS & TOLERANCES -->
        <div class="table-container">
          <div class="table-heading">
            <span>📐 Required Parametric Dimensions & ISO Tolerances</span>
            <span style="font-family: var(--font-mono); font-size: 11px; color: var(--accent-emerald);">ISO Fit Class Compliant</span>
          </div>
          <div class="table-subtext">Extracted geometric dimensions, manufacturing fit tolerances (e.g. H7, ±0.05 mm), and engineering constraint rules.</div>
          <table class="hud-table">
            <thead>
              <tr>
                <th style="width: 32%;">Parameter</th>
                <th style="width: 18%;">Value (mm)</th>
                <th style="width: 22%;">Tolerance</th>
                <th style="width: 28%;">Constraint / Intent Rule</th>
              </tr>
            </thead>
            <tbody id="dim-table-body"></tbody>
          </table>
        </div>

      </div>
    </div>

    <!-- COUPLED MULTI-PART ASSEMBLY & BIM VERIFICATION PANEL (MULTI-DOMAIN KERNEL) -->
    <div class="prompt-card" style="margin-bottom: 16px;">
      <div class="prompt-header">
        <h2>🧩 Multi-Domain 3D Assembly Kernel (Mechanical + Civil Z=0/Stacked + Aeronautical Physics)</h2>
        <span style="font-size: 12px; color: var(--accent-emerald);" id="asm-status-chip">Loading Multi-Domain Catalog...</span>
      </div>

      <!-- DEPARTMENT FILTER PILLS -->
      <div id="asm-dept-pills" style="display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0;"></div>

      <div style="display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; align-items: start;">
        <div>
          <div style="display: grid; grid-template-columns: 1fr auto; gap: 10px; align-items: end; margin-bottom: 10px;">
            <div>
              <label style="font-size: 11px; color: var(--text-muted); display: block; margin-bottom: 4px;">Department Assembly Preset</label>
              <select id="asm-preset-select" class="prompt-input" style="padding: 8px 10px; width: 100%;" onchange="onSelectCatalogAssembly()"></select>
              <div id="asm-desc-text" style="font-size: 11px; color: var(--text-muted); margin-top: 4px;"></div>
            </div>
            <div style="display: flex; gap: 6px; flex-wrap: wrap;">
              <button class="btn" id="btn-asm-build" type="button" onclick="buildCoupledAssembly(true)">
                <span>⚙️ Build + STEP</span>
              </button>
              <button class="btn btn-secondary" type="button" id="btn-asm-animate" onclick="toggleAssemblyAnimate()">
                <span>▶ Animate</span>
              </button>
              <button class="btn btn-secondary" type="button" id="btn-studio-civil-toggle" onclick="toggleCivilStacked()">
                <span>📐 Civil Z=0 / Stack</span>
              </button>
              <button class="btn btn-secondary" type="button" onclick="testBimHouse()">
                <span>🏠 BIM IFC4</span>
              </button>
            </div>
          </div>

          <!-- DYNAMIC MASTER DRIVERS -->
          <div id="asm-drivers-box" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 8px; margin-bottom: 10px;"></div>

          <!-- EXPLODE & DRIVE MOTION CONTROLS -->
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; background: #0d131f; border: 1px solid #1a2333; border-radius: 8px; padding: 10px;">
            <div>
              <label style="font-size: 11px; color: var(--text-muted); display: flex; justify-content: space-between;">
                <span>Explode Assembly</span>
                <strong style="color: var(--accent-cyan); font-family: var(--font-mono);"><span id="asm-explode-val">0</span>%</strong>
              </label>
              <input type="range" id="asm-explode-slide" min="0" max="100" step="5" value="0" oninput="document.getElementById('asm-explode-val').innerText=this.value" onchange="buildCoupledAssembly(true)">
            </div>
            <div>
              <label style="font-size: 11px; color: var(--text-muted); display: flex; justify-content: space-between;">
                <span>Drive Joint Angle</span>
                <strong style="color: var(--accent-emerald); font-family: var(--font-mono);"><span id="asm-angle-val">0</span>°</strong>
              </label>
              <input type="range" id="asm-angle-slide" min="0" max="360" step="15" value="0" oninput="onDriveAngleInput(this.value)">
            </div>
          </div>

          <!-- PER-PART STACKUP & SOLO / OVERRIDE DRAWER -->
          <div style="background: #0d131f; border: 1px solid #1a2333; border-radius: 8px; padding: 10px;">
            <div style="font-size: 11px; font-family: var(--font-mono); color: var(--accent-cyan); margin-bottom: 6px;">PER-PART STACKUP, SOLO VISIBILITY &amp; FREE ADJUSTMENTS</div>
            <div id="asm-parts-drawer" style="display: flex; flex-direction: column; gap: 6px; max-height: 185px; overflow-y: auto;"></div>
          </div>
        </div>

        <!-- INTERACTIVE 3D SHADED ASSEMBLY VIEWPORT -->
        <div style="background: #070a10; border: 1px solid #1a2333; border-radius: 8px; position: relative; overflow: hidden;">
          <div style="position: absolute; top: 8px; left: 10px; font-family: var(--font-mono); font-size: 10px; color: var(--text-muted); z-index: 2;">
            3D OPENCASCADE B-REP VIEW (Drag to Orbit • Scroll to Zoom)
          </div>
          <canvas id="hud-3d-canvas" width="540" height="330" style="width: 100%; height: 330px; display: block; cursor: grab;"></canvas>
        </div>
      </div>

      <div id="domain-telemetry-hud" style="display: none; margin-top: 10px; background: #0d131f; border: 1px solid #1e3a5f; border-radius: 8px; padding: 10px; font-family: var(--font-mono); font-size: 11px;"></div>

      <div id="asm-report-box" style="margin-top: 10px; font-family: var(--font-mono); font-size: 11px; color: #94a3b8;">
        Select any department assembly to build 3D B-Rep geometry, verify zero clashes, export .STEP/.STL, and stream to Fusion 360.
      </div>
    </div>

    <!-- MACRO-OBJECT STUDIO & CONVERSATIONAL CAD MORPHING (MONTH 3) -->
    <div class="prompt-card" style="margin-bottom: 16px;">
      <div class="prompt-header">
        <h2>🏗️ Macro-Object Studio &amp; Conversational CAD (House / Car / Bike / Prompt Anything)</h2>
        <span style="font-size: 12px; color: var(--accent-cyan);" id="macro-status-chip">Loading Macro Modes...</span>
      </div>

      <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: start; margin-top: 8px;">
        <!-- LEFT: STRUCTURED MACRO PRESETS + SLIDERS + CONVERSATIONAL EDIT -->
        <div style="background: #0d131f; border: 1px solid #1a2333; border-radius: 8px; padding: 10px;">
          <div style="display: flex; gap: 8px; align-items: center; margin-bottom: 8px; flex-wrap: wrap;">
            <select id="macro-select" class="prompt-input" style="padding: 7px 10px; flex: 1;" onchange="onSelectMacro()"></select>
            <button class="btn" type="button" onclick="buildMacroObject(true)">⚙️ Build Macro + STEP/IFC</button>
          </div>
          <div id="macro-drivers-box" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin-bottom: 10px;"></div>
          <div style="display: flex; gap: 8px; margin-top: 6px;">
            <input type="text" id="macro-chat-input" class="prompt-input" style="flex: 1; padding: 8px 10px;" placeholder="e.g. Make it 2-story with back door, balcony, and gable roof" value="Make it 2-story with front and back door, gable roof, balcony">
            <button class="btn btn-secondary" type="button" onclick="submitMacroChat()">💬 Morph</button>
          </div>
        </div>

        <!-- RIGHT: SANDBOXED PROMPT ANYTHING COMPOSER -->
        <div style="background: #0d131f; border: 1px solid #1a2333; border-radius: 8px; padding: 10px;">
          <div style="font-size: 11px; font-family: var(--font-mono); color: var(--accent-emerald); margin-bottom: 6px;">SANDBOXED PRIMITIVE COMPOSER (PROMPT ANYTHING)</div>
          <div style="display: flex; gap: 8px; margin-bottom: 8px;">
            <input type="text" id="arbitrary-prompt-input" class="prompt-input" style="flex: 1; padding: 8px 10px;" placeholder="e.g. two-stage aerospace rocket with fins, desk lamp, table" value="aerospace rocket with conical nose and 4 stabilizer fins">
            <button class="btn" type="button" onclick="submitArbitraryComposer()">🚀 Compose 3D</button>
          </div>
          <div style="display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 8px;">
            <button type="button" class="pill-btn" onclick="document.getElementById('arbitrary-prompt-input').value='aerospace rocket with conical nose and 4 stabilizer fins';submitArbitraryComposer();">🚀 Rocket</button>
            <button type="button" class="pill-btn" onclick="document.getElementById('arbitrary-prompt-input').value='articulated studio desk lamp';submitArbitraryComposer();">💡 Desk Lamp</button>
            <button type="button" class="pill-btn" onclick="document.getElementById('arbitrary-prompt-input').value='precision workshop table';submitArbitraryComposer();">🪑 Table</button>
          </div>
          <div id="macro-report-box" style="font-family: var(--font-mono); font-size: 11px; color: #94a3b8;">
            Morph a parametric macro-object or compose arbitrary 3D primitives directly into the live viewport above.
          </div>
        </div>
      </div>
    </div>

    <!-- CAE 3D FEA, SIMP LIGHTWEIGHTING & 360 STUDIO (MONTH 4) -->
    <div class="prompt-card" style="margin-bottom: 16px;">
      <div class="prompt-header">
        <h2>🔬 CAE Physics (Gmsh Tet4 FEA + SIMP Lightweighting) &amp; 360° Studio</h2>
        <span style="font-size: 12px; color: var(--accent-emerald);" id="cae-status-chip">Probing Gmsh / CalculiX / BlenderMCP...</span>
      </div>
      <div style="display: grid; grid-template-columns: 1.35fr 1fr; gap: 14px; align-items: start; margin-top: 8px;">
        <div style="background: #0d131f; border: 1px solid #1a2333; border-radius: 8px; padding: 10px;">
          <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 10px;">
            <div>
              <label style="font-size: 10px; color: var(--text-muted); display: block; margin-bottom: 3px;">Load Case</label>
              <select id="cae-load-case" class="prompt-input" style="padding: 6px 8px; width: 100%;">
                <option value="cantilever_z">Cantilever Bending (-Z)</option>
                <option value="compression_z">Axial Compression (-Z)</option>
                <option value="tensile_x">Uniaxial Tension (+X)</option>
              </select>
            </div>
            <div>
              <label style="font-size: 10px; color: var(--text-muted); display: block; margin-bottom: 3px;">Force (N) / Heat (W)</label>
              <input type="number" id="cae-load-val" class="prompt-input" value="800" min="10" max="50000" step="50" style="padding: 6px 8px; width: 100%;">
            </div>
            <div>
              <label style="font-size: 10px; color: var(--text-muted); display: block; margin-bottom: 3px;">Target Mass Cut (%)</label>
              <input type="number" id="cae-target-cut" class="prompt-input" value="28" min="5" max="45" step="1" style="padding: 6px 8px; width: 100%;">
            </div>
          </div>
          <div style="display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px;">
            <button class="btn" type="button" onclick="runCaeAnalysis('structural')">🔥 3D Stress FEA</button>
            <button class="btn btn-secondary" type="button" onclick="runCaeAnalysis('thermal')">🌡️ Thermal FEA</button>
            <button class="btn btn-secondary" type="button" onclick="runSimpLightweight()">🪶 SIMP Lightweight</button>
            <button class="btn btn-secondary" type="button" onclick="runStudioTurntable()">🎬 360° Studio GIF</button>
            <button class="btn btn-secondary" type="button" onclick="runCamBundle()">📦 CAM + Blueprint ZIP</button>
            <button class="btn btn-secondary" type="button" onclick="runAutoLoopPrompt()">🔁 Closed-Loop AI</button>
            <button class="btn btn-secondary" type="button" onclick="runBenchmarkSuite()">📊 214-Case Benchmark</button>
          </div>
          <div style="display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; padding: 8px; background: #070a10; border: 1px solid #1e293b; border-radius: 6px;">
            <span style="font-size: 10px; font-family: var(--font-mono); color: var(--accent-cyan); align-self: center; margin-right: 4px;">FUSION VIEWPORT:</span>
            <button class="pill-btn" type="button" onclick="runFusionAction('play_kinematics', {steps: 24, sweep_deg: 360})">▶ Play Motion</button>
            <button class="pill-btn" type="button" onclick="runFusionAction('turntable_orbit', {steps: 36})">🔄 360° Fusion Orbit</button>
            <button class="pill-btn" type="button" onclick="runFusionAction('section_cut', {})">✂️ Section Cutaway</button>
            <button class="pill-btn" type="button" onclick="runFusionAction('clear_overlays', {})">🧹 Clear Overlays</button>
          </div>
          <div id="cae-report-box" style="font-family: var(--font-mono); font-size: 11px; color: #cbd5e1; background: #060910; border: 1px solid #1e293b; border-radius: 6px; padding: 8px;">
            Build any assembly or click "🔥 3D Stress FEA" to mesh .STEP into C3D4 tetrahedra, inspect rainbow von Mises stress in the 3D viewport above, or carve SIMP mass-reduction pockets.
          </div>
        </div>
        <div style="background: #060910; border: 1px solid #1a2333; border-radius: 8px; padding: 8px; text-align: center; min-height: 175px; display: flex; flex-direction: column; justify-content: center; align-items: center;">
          <div style="font-size: 10px; font-family: var(--font-mono); color: var(--text-muted); margin-bottom: 6px;">360° CYCLES / SHADED TURNTABLE PREVIEW</div>
          <img id="studio-gif-preview" alt="360 Turntable" style="max-width: 100%; max-height: 185px; border-radius: 6px; display: none; border: 1px solid #27354a;">
          <div id="studio-gif-empty" style="font-size: 11px; color: #475569; font-family: var(--font-mono);">Click "🎬 360° Studio GIF" to render turntable + Cycles script</div>
        </div>
      </div>
    </div>

    <!-- MAIN 3-COL WORKBENCH -->
    <div class="grid-workbench">

      <!-- LEFT: PARAMETER CONTROLS & TOPOLOGY SWITCHER -->
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">📐 Parametric Controls</div>
          <span style="font-size: 11px; color: var(--accent-cyan); font-family: var(--font-mono);">Units: mm</span>
        </div>

        <!-- TOPOLOGY SELECTOR -->
        <div>
          <div style="font-size: 11px; font-family: var(--font-mono); color: var(--text-muted); margin-bottom: 6px;">CAD TOPOLOGY (shape_type):</div>
          <div class="topology-selector">
            <div class="top-opt-btn active" id="btn-top-flange" onclick="setTopology('circular_flange')">circular_flange</div>
            <div class="top-opt-btn" id="top-lbracket" onclick="setTopology('l_bracket')">l_bracket</div>
            <div class="top-opt-btn" id="top-slotted" onclick="setTopology('slotted_plate')">slotted_plate</div>
            <div class="top-opt-btn" id="top-rect" onclick="setTopology('rectangular_plate')">rectangular_plate</div>
          </div>
        </div>

        <!-- ARBITRARY BOLT COUNT SLIDER (2 to 16) -->
        <div class="slider-card" id="card-bolt-count">
          <div class="slider-labels">
            <span class="slider-name">Bolt Count (PCD: 2 to 16)</span>
            <input type="number" id="num-bolt-count" class="slider-val-box" min="2" max="16" step="1" value="4" onchange="syncInputToBoltSlider()">
          </div>
          <input type="range" id="slide-bolt-count" min="2" max="16" step="1" value="4" oninput="syncBoltSliderToInput()">
        </div>

        <!-- WIDTH / FLANGE OD -->
        <div class="slider-card">
          <div class="slider-labels">
            <span class="slider-name" id="lbl-dim-width">Width / Flange OD (X)</span>
            <input type="number" id="num-width" class="slider-val-box" min="10" max="500" step="0.5" value="115" onchange="syncInputToSlider('width')">
          </div>
          <input type="range" id="slide-width" min="10" max="500" step="0.5" value="115" oninput="syncSliderToInput('width')">
        </div>

        <!-- LENGTH -->
        <div class="slider-card">
          <div class="slider-labels">
            <span class="slider-name" id="lbl-dim-length">Length / Bracket Base (Y)</span>
            <input type="number" id="num-length" class="slider-val-box" min="10" max="500" step="0.5" value="115" onchange="syncInputToSlider('length')">
          </div>
          <input type="range" id="slide-length" min="10" max="500" step="0.5" value="115" oninput="syncSliderToInput('length')">
        </div>

        <!-- DEPTH -->
        <div class="slider-card">
          <div class="slider-labels">
            <span class="slider-name">Depth / Thickness (Z)</span>
            <input type="number" id="num-depth" class="slider-val-box" min="1" max="100" step="0.5" value="14" onchange="syncInputToSlider('depth')">
          </div>
          <input type="range" id="slide-depth" min="1" max="100" step="0.5" value="14" oninput="syncSliderToInput('depth')">
        </div>

        <!-- CENTER BORE / SLOT WIDTH -->
        <div class="slider-card">
          <div class="slider-labels">
            <span class="slider-name" id="lbl-dim-bore">Center Shaft Bore (Ø)</span>
            <input type="number" id="num-bore" class="slider-val-box" min="0" max="250" step="0.5" value="35" onchange="syncInputToSlider('bore')">
          </div>
          <input type="range" id="slide-bore" min="0" max="250" step="0.5" value="35" oninput="syncSliderToInput('bore')">
        </div>

        <!-- FILLET RADIUS -->
        <div class="slider-card">
          <div class="slider-labels">
            <span class="slider-name">Fillet Radius (R)</span>
            <input type="number" id="num-fillet" class="slider-val-box" min="0" max="60" step="0.5" value="8" onchange="syncInputToSlider('fillet')">
          </div>
          <input type="range" id="slide-fillet" min="0" max="60" step="0.5" value="8" oninput="syncSliderToInput('fillet')">
        </div>

        <!-- TRANSMISSION SETTINGS -->
        <div class="toggle-row">
          <span>Auto-Stream to TCP 9876 on Change:</span>
          <input type="checkbox" id="chk-auto-send" checked>
        </div>

        <button class="btn" onclick="runValidation(true)">
          <span>🚀 Transmit to Fusion 360 (TCP:9876)</span>
        </button>
      </div>

      <!-- CENTER: 2D CAD VIEW & VALIDATION BANNER -->
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">🛡️ Shapely Pre-Flight Validation & Orthographic View</div>
          <span style="font-size: 11px; color: var(--text-muted); font-family: var(--font-mono);" id="clearance-margin-stat">Margin: --</span>
        </div>

        <!-- VALIDATION STATUS BANNER -->
        <div class="validation-banner valid" id="val-banner">
          <div class="val-headline" id="val-headline">
            <span>✅ PRE-FLIGHT VALIDATION PASSED</span>
          </div>
          <div class="val-details" id="val-details">
            Shapely 2D geometry verified: Non-negative dimensions, minimum 2.0mm safety wall margin compliant, valid non-overlapping corner fillets.
          </div>
        </div>

        <!-- INTERACTIVE SVG CAD VIEWPORT -->
        <div class="cad-viewport" id="viewport-container">
          <div class="cad-overlay-badge" id="cad-topology-badge">TOPOLOGY: CIRCULAR_FLANGE</div>
          <svg id="cad-svg" width="100%" height="100%" style="overflow: visible;"></svg>
          <div class="cad-legend">
            <div class="legend-item"><div class="legend-box" style="background: rgba(56, 189, 248, 0.4); border: 1px solid #38bdf8;"></div> Outer Boundary</div>
            <div class="legend-item"><div class="legend-box" style="background: rgba(16, 185, 129, 0.2); border: 1px solid #10b981;"></div> Bores / Slots</div>
            <div class="legend-item"><div class="legend-box" style="background: transparent; border: 1px dashed #f59e0b;"></div> 2mm Margin Zone</div>
          </div>
        </div>
      </div>

      <!-- RIGHT: TELEMETRY & JSON FEATURE DAG -->
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">📊 Aluminum 6061 Telemetry & Feature DAG</div>
          <span style="font-size: 11px; color: var(--accent-emerald); font-family: var(--font-mono);">ρ = 2.70 g/cm³</span>
        </div>

        <!-- TELEMETRY CARDS -->
        <div class="telemetry-grid">
          <div class="telemetry-card">
            <div class="telem-label">Al 6061 Mass</div>
            <div class="telem-val"><span id="tel-mass">345.2</span><span class="telem-unit">g</span></div>
            <div style="font-size: 10px; color: var(--text-muted);"><span id="tel-mass-kg">0.3452</span> kg</div>
          </div>
          <div class="telemetry-card">
            <div class="telem-label">Net Volume</div>
            <div class="telem-val"><span id="tel-vol">127.8</span><span class="telem-unit">cm³</span></div>
            <div style="font-size: 10px; color: var(--text-muted);"><span id="tel-vol-mm">127,850</span> mm³</div>
          </div>
          <div class="telemetry-card">
            <div class="telem-label">Total Surface Area</div>
            <div class="telem-val"><span id="tel-area">234.5</span><span class="telem-unit">cm²</span></div>
            <div style="font-size: 10px; color: var(--text-muted);">Face & internal walls</div>
          </div>
          <div class="telemetry-card">
            <div class="telem-label">Min Wall Margin</div>
            <div class="telem-val"><span id="tel-margin">22.5</span><span class="telem-unit">mm</span></div>
            <div style="font-size: 10px; color: var(--accent-emerald);">Safety Limit ≥ 2.0 mm</div>
          </div>
        </div>

        <!-- SOCKET LOG CARD -->
        <div class="socket-status-box">
          <div class="socket-headline">
            <span>Autodesk Fusion 360 Bridge (127.0.0.1:9876)</span>
            <span id="socket-badge" style="font-family: var(--font-mono); font-size: 11px; color: var(--accent-amber);">STANDBY</span>
          </div>
          <div style="font-size: 11px; color: var(--text-muted);" id="socket-msg">
            Waiting for validation trigger...
          </div>
        </div>

        <!-- JSON FEATURE DAG CODE BLOCK -->
        <div class="dag-container">
          <div class="dag-bar">
            <span>JSON FEATURE DAG (AUTODESK FUSION 360 TARGET)</span>
            <button class="btn btn-secondary" style="padding: 2px 8px; font-size: 10px;" onclick="copyDAG()">Copy JSON</button>
          </div>
          <pre class="json-view" id="dag-json">// JSON Feature DAG will appear here...</pre>
        </div>
      </div>

    </div>
  </div>

  <script>
    let currentDAG = null;
    let debounceTimer = null;
    let vlmTimerInterval = null;
    let vlmStartTime = 0;
    let currentShapeType = "circular_flange";
    let currentBoltCount = 4;
    let currentUploadedImageBase64 = null;

    function getParams() {
      return {
        width: parseFloat(document.getElementById('slide-width').value) || 0,
        length: parseFloat(document.getElementById('slide-length').value) || 0,
        depth: parseFloat(document.getElementById('slide-depth').value) || 0,
        center_bore: parseFloat(document.getElementById('slide-bore').value) || 0,
        fillet: parseFloat(document.getElementById('slide-fillet').value) || 0,
        shape_type: currentShapeType,
        bolt_count: currentBoltCount,
        send_socket: document.getElementById('chk-auto-send').checked
      };
    }

    function setParams(p) {
      if (p.width !== undefined) {
        document.getElementById('slide-width').value = p.width;
        document.getElementById('num-width').value = p.width;
      }
      if (p.length !== undefined) {
        document.getElementById('slide-length').value = p.length;
        document.getElementById('num-length').value = p.length;
      }
      if (p.depth !== undefined) {
        document.getElementById('slide-depth').value = p.depth;
        document.getElementById('num-depth').value = p.depth;
      }
      if (p.center_bore !== undefined) {
        document.getElementById('slide-bore').value = p.center_bore;
        document.getElementById('num-bore').value = p.center_bore;
      }
      if (p.fillet !== undefined) {
        document.getElementById('slide-fillet').value = p.fillet;
        document.getElementById('num-fillet').value = p.fillet;
      }
      if (p.shape_type) {
        updateTopologyButtons(p.shape_type);
      }
      if (p.bolt_count !== undefined) {
        setBoltCount(p.bolt_count);
      }
      runValidation(document.getElementById('chk-auto-send').checked);
    }

    function setTopology(top) {
      updateTopologyButtons(top);
      runValidation(document.getElementById('chk-auto-send').checked);
    }

    function updateTopologyButtons(top) {
      currentShapeType = top;
      document.querySelectorAll('.top-opt-btn').forEach(b => {
        if (b.id.startsWith('btn-top-') || b.id.startsWith('top-')) b.classList.remove('active');
      });
      const mapping = {
        'circular_flange': 'btn-top-flange',
        'l_bracket': 'top-lbracket',
        'slotted_plate': 'top-slotted',
        'rectangular_plate': 'top-rect'
      };
      const activeEl = document.getElementById(mapping[top]);
      if (activeEl) activeEl.classList.add('active');

      document.getElementById('cad-topology-badge').innerText = `TOPOLOGY: ${top.toUpperCase()}`;
      document.getElementById('hud-topology-val').innerText = top;

      const boltCard = document.getElementById('card-bolt-count');
      if (boltCard) {
        boltCard.style.display = (top === 'circular_flange') ? 'flex' : 'none';
      }

      if (top === 'circular_flange') {
        document.getElementById('lbl-dim-width').innerText = 'Flange OD (Ø mm)';
        document.getElementById('lbl-dim-length').innerText = 'Secondary Span (mm)';
        document.getElementById('lbl-dim-bore').innerText = 'Center Shaft Bore (Ø mm)';
      } else if (top === 'l_bracket') {
        document.getElementById('lbl-dim-width').innerText = 'Vertical Leg Height (mm)';
        document.getElementById('lbl-dim-length').innerText = 'Horizontal Foot Base (mm)';
        document.getElementById('lbl-dim-bore').innerText = 'Mounting Bore (Ø mm)';
      } else if (top === 'slotted_plate') {
        document.getElementById('lbl-dim-width').innerText = 'Plate Width (X mm)';
        document.getElementById('lbl-dim-length').innerText = 'Slider Length (Y mm)';
        document.getElementById('lbl-dim-bore').innerText = 'Slot Width (Clearance mm)';
      } else {
        document.getElementById('lbl-dim-width').innerText = 'Plate Width (X mm)';
        document.getElementById('lbl-dim-length').innerText = 'Plate Length (Y mm)';
        document.getElementById('lbl-dim-bore').innerText = 'Center Bore (Ø mm)';
      }
    }

    // ARBITRARY BOLT COUNT SLIDER (2 to 16)
    function setBoltCount(cnt) {
      currentBoltCount = Math.max(2, Math.min(32, parseInt(cnt) || 4));
      document.getElementById('slide-bolt-count').value = currentBoltCount;
      document.getElementById('num-bolt-count').value = currentBoltCount;
    }

    function syncBoltSliderToInput() {
      const val = parseInt(document.getElementById('slide-bolt-count').value) || 4;
      currentBoltCount = val;
      document.getElementById('num-bolt-count').value = val;
      debouncedValidation();
    }

    function syncInputToBoltSlider() {
      let val = parseInt(document.getElementById('num-bolt-count').value) || 4;
      val = Math.max(2, Math.min(32, val));
      currentBoltCount = val;
      document.getElementById('slide-bolt-count').value = val;
      document.getElementById('num-bolt-count').value = val;
      debouncedValidation();
    }

    function syncSliderToInput(name) {
      const s = document.getElementById('slide-' + name);
      const n = document.getElementById('num-' + name);
      n.value = s.value;
      debouncedValidation();
    }

    function syncInputToSlider(name) {
      const s = document.getElementById('slide-' + name);
      const n = document.getElementById('num-' + name);
      s.value = n.value;
      debouncedValidation();
    }

    function debouncedValidation() {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => {
        runValidation(document.getElementById('chk-auto-send').checked);
      }, 80);
    }

    // MULTI-MODAL SKETCH IMAGE UPLOAD
    function handleSketchUpload(e) {
      const file = e.target.files[0];
      if (!file) return;

      const reader = new FileReader();
      reader.onload = function(evt) {
        currentUploadedImageBase64 = evt.target.result;
        document.getElementById('sketch-thumb').src = currentUploadedImageBase64;
        document.getElementById('sketch-preview-box').classList.add('has-img');
      };
      reader.readAsDataURL(file);
    }

    function clearSketchUpload() {
      currentUploadedImageBase64 = null;
      document.getElementById('sketch-file-input').value = '';
      document.getElementById('sketch-preview-box').classList.remove('has-img');
    }

    async function runValidation(sendSocket = true) {
      const params = getParams();
      params.send_socket = sendSocket;

      renderCADPreview(params);

      try {
        const res = await fetch('/api/validate-and-send', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(params)
        });
        const data = await res.json();
        const v = data.validation;

        const banner = document.getElementById('val-banner');
        const headline = document.getElementById('val-headline');
        const details = document.getElementById('val-details');
        const clearanceLabel = document.getElementById('clearance-margin-stat');

        if (v.valid) {
          banner.className = 'validation-banner valid';
          headline.innerHTML = `<span>✅ PRE-FLIGHT VALIDATION PASSED (${params.shape_type})</span>`;
          
          let det = `Shapely topology check passed. Wall clearance margin: ${v.margin_mm !== null ? v.margin_mm.toFixed(2) + ' mm' : 'N/A'} (>= 2.0mm required).`;
          if (v.warnings && v.warnings.length > 0) {
            det += `<br><span style="color:#fcd34d;">⚠️ Warning: ${v.warnings.join(' ')}</span>`;
          }
          details.innerHTML = det;
          clearanceLabel.innerText = `Margin: ${v.margin_mm !== null ? v.margin_mm.toFixed(1) + 'mm' : 'N/A'}`;

          const t = v.telemetry;
          document.getElementById('tel-mass').innerText = t.mass_g.toFixed(1);
          document.getElementById('tel-mass-kg').innerText = t.mass_kg.toFixed(4);
          document.getElementById('tel-vol').innerText = t.net_volume_cm3.toFixed(1);
          document.getElementById('tel-vol-mm').innerText = Math.round(t.net_volume_mm3).toLocaleString();
          document.getElementById('tel-area').innerText = t.surface_area_cm2.toFixed(1);
          document.getElementById('tel-margin').innerText = t.margin_clearance_mm !== null ? t.margin_clearance_mm.toFixed(1) : '--';

          currentDAG = v.dag;
          document.getElementById('dag-json').innerText = JSON.stringify(v.dag, null, 2);

          if (data.socket_status) {
            updateSocketUI(data.socket_status);
          }
        } else {
          banner.className = 'validation-banner invalid';
          headline.innerHTML = `<span>🚫 PRE-FLIGHT VALIDATION BLOCKED (${params.shape_type})</span>`;
          details.innerHTML = v.errors.map(e => `• ${e}`).join('<br>');
          clearanceLabel.innerText = 'Margin: VIOLATION';

          document.getElementById('tel-mass').innerText = '0.0';
          document.getElementById('tel-vol').innerText = '0.0';
          document.getElementById('tel-area').innerText = '0.0';
          document.getElementById('tel-margin').innerText = v.margin_mm !== null ? v.margin_mm.toFixed(1) : 'FAIL';

          currentDAG = null;
          document.getElementById('dag-json').innerText = '// Pre-flight check blocked DAG generation due to geometric rule violation.';

          if (sendSocket) {
            document.getElementById('socket-badge').innerText = 'BLOCKED (INVALID CAD)';
            document.getElementById('socket-badge').style.color = '#f43f5e';
            document.getElementById('socket-msg').innerText = 'Geometric violation detected by Shapely. Socket transmission suppressed for safety.';
          }
        }

      } catch (err) {
        console.error("Validation error:", err);
      }
    }

    function updateSocketUI(sock) {
      const badge = document.getElementById('socket-badge');
      const msg = document.getElementById('socket-msg');
      const dot = document.getElementById('dot-fusion');
      const label = document.getElementById('label-fusion');

      if (sock.success) {
        badge.innerText = 'STREAMED (TCP 9876)';
        badge.style.color = '#10b981';
        msg.innerText = `${sock.message} at ${new Date().toLocaleTimeString()}`;
        dot.className = 'status-dot online';
        label.innerText = 'Online / Active';
      } else {
        badge.innerText = 'STANDBY (OFFLINE)';
        badge.style.color = '#f59e0b';
        msg.innerText = `${sock.message} (Will stream when Fusion 360 script launches).`;
        dot.className = 'status-dot fallback';
        label.innerText = 'Standby (Port 9876)';
      }
    }

    function updateDecompositionHUD(data) {
      if (data.product_title) {
        document.getElementById('hud-product-title').innerText = data.product_title;
      }
      if (data.assembly_complexity) {
        document.getElementById('hud-complexity-val').innerText = data.assembly_complexity;
      }
      if (data.recommended_material) {
        document.getElementById('hud-material-val').innerText = data.recommended_material;
      }
      if (data.shape_type) {
        updateTopologyButtons(data.shape_type);
      }
      if (data.bolt_count !== undefined) {
        setBoltCount(data.bolt_count);
      }

      const bomBody = document.getElementById('bom-table-body');
      if (data.required_components && data.required_components.length > 0) {
        let bHtml = '';
        data.required_components.forEach(c => {
          bHtml += `<tr>
            <td style="font-weight: 600; color: #fff;">${escapeHtml(c.part_name)}</td>
            <td style="font-family: var(--font-mono); color: var(--accent-cyan);">${c.qty}</td>
            <td style="font-size: 11px;">${escapeHtml(c.dimensions_spec)}</td>
            <td style="font-size: 11px; font-family: var(--font-mono); color: #94a3b8;">${escapeHtml(c.cad_feature_ops)}</td>
          </tr>`;
        });
        bomBody.innerHTML = bHtml;
      }

      const dimBody = document.getElementById('dim-table-body');
      if (data.required_dimensions && data.required_dimensions.length > 0) {
        let dHtml = '';
        data.required_dimensions.forEach(d => {
          dHtml += `<tr>
            <td style="font-weight: 600; color: #fff;">${escapeHtml(d.parameter)}</td>
            <td style="font-family: var(--font-mono); color: var(--accent-cyan); font-weight: 700;">${d.value_mm} mm</td>
            <td style="font-family: var(--font-mono); font-size: 11px; color: #a7f3d0; font-weight: 600;">${escapeHtml(d.tolerance)}</td>
            <td style="font-size: 11px; color: var(--text-muted);">${escapeHtml(d.constraint_rule)}</td>
          </tr>`;
        });
        dimBody.innerHTML = dHtml;
      }
    }

    function escapeHtml(str) {
      if (!str) return '';
      return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }

    async function parsePrompt() {
      const input = document.getElementById('prompt-input');
      const prompt = input.value.trim();
      if (!prompt && !currentUploadedImageBase64) return;

      const btn = document.getElementById('btn-parse-prompt');
      const origText = btn.innerHTML;
      btn.innerHTML = '<span>⏳ Processing VLM...</span>';

      const errBanner = document.getElementById('banner-ollama-err');
      errBanner.classList.remove('show');

      // START LIVE VLM PROGRESS BANNER & TIMER
      const progBanner = document.getElementById('banner-vlm-progress');
      const timerLabel = document.getElementById('vlm-timer');
      progBanner.classList.add('show');
      vlmStartTime = Date.now();
      timerLabel.innerText = '0.0s';

      clearInterval(vlmTimerInterval);
      vlmTimerInterval = setInterval(() => {
        const sec = ((Date.now() - vlmStartTime) / 1000).toFixed(1);
        timerLabel.innerText = `${sec}s`;
      }, 100);

      try {
        const res = await fetch('/api/parse-prompt', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: prompt,
            image_base64: currentUploadedImageBase64,
            current_params: getParams()
          })
        });
        const data = await res.json();
        const elapsedTotal = ((Date.now() - vlmStartTime) / 1000).toFixed(1);

        clearInterval(vlmTimerInterval);
        progBanner.classList.remove('show');

        if (!data.success) {
          errBanner.classList.add('show');
          document.getElementById('msg-ollama-err').innerText = `${data.error} Instruction: ${data.instruction || "Run 'ollama serve' in your terminal."}`;
          return;
        }

        // Show Completed in X.Xs badge
        document.getElementById('prompt-engine-label').innerHTML = `<span style="color: #6ee7b7; font-weight: 700;">✅ Completed in ${elapsedTotal}s</span> (${data.source})`;
        
        updateDecompositionHUD(data);

        const baseParams = data.primary_part_params || data.params;
        if (baseParams) {
          setParams(baseParams);
        }
      } catch (err) {
        clearInterval(vlmTimerInterval);
        progBanner.classList.remove('show');
        console.error("VLM Inference Error:", err);
        errBanner.classList.add('show');
        document.getElementById('msg-ollama-err').innerText = `Network/HTTP error reaching backend: ${err}. Ensure server and Ollama are active.`;
      } finally {
        btn.innerHTML = origText;
      }
    }

    function selectProductPreset(promptText, pillKey) {
      document.querySelectorAll('.pill-btn').forEach(b => b.classList.remove('active'));
      const activeBtn = document.getElementById('pill-' + pillKey);
      if (activeBtn) activeBtn.classList.add('active');

      document.getElementById('prompt-input').value = promptText;
      parsePrompt();
    }

    function copyDAG() {
      if (!currentDAG) return;
      navigator.clipboard.writeText(JSON.stringify(currentDAG, null, 2)).then(() => {
        alert("JSON Feature DAG copied to clipboard!");
      });
    }

    // ----------------------------------------------------
    // LIVE 2D CAD SVG RENDERER (ARBITRARY BOLT COUNT)
    // ----------------------------------------------------
    function renderCADPreview(p) {
      const svg = document.getElementById('cad-svg');
      const container = document.getElementById('viewport-container');
      const W = container.clientWidth || 500;
      const H = container.clientHeight || 420;
      svg.setAttribute('viewBox', `${-W/2} ${-H/2} ${W} ${H}`);

      let html = '';

      html += `<line x1="${-W/2}" y1="0" x2="${W/2}" y2="0" stroke="#1e293b" stroke-width="1" stroke-dasharray="4,4"/>`;
      html += `<line x1="0" y1="${-H/2}" x2="0" y2="${H/2}" stroke="#1e293b" stroke-width="1" stroke-dasharray="4,4"/>`;

      // 1. CIRCULAR_FLANGE (ARBITRARY BOLT COUNT: 2 to 16)
      if (p.shape_type === 'circular_flange') {
        const dia = p.width || 100;
        const scale = Math.min((W * 0.72) / dia, (H * 0.72) / dia);
        const r_outer = (dia / 2.0) * scale;
        const r_bore = (p.center_bore / 2.0) * scale;
        const r_margin = (p.center_bore / 2.0 + 2.0) * scale;

        html += `<circle cx="0" cy="0" r="${r_outer}" fill="rgba(56, 189, 248, 0.12)" stroke="#38bdf8" stroke-width="2.5" />`;

        const pcd_mm = (dia + p.center_bore) / 2.0;
        const pcd_r = (pcd_mm / 2.0) * scale;
        html += `<circle cx="0" cy="0" r="${pcd_r}" fill="none" stroke="rgba(56, 189, 248, 0.45)" stroke-width="1.2" stroke-dasharray="5,4" />`;

        // Render EXACT arbitrary bolt count (e.g. 2, 4, 6, 8, 9, 12, 16)
        const count = Math.max(2, parseInt(p.bolt_count) || 4);
        const bolt_dia_mm = Math.min(14.0, Math.max(4.0, (dia - p.center_bore) / (count * 0.8 + 2.0)));
        const bolt_r = (bolt_dia_mm / 2.0) * scale;
        const bolt_margin_r = (bolt_dia_mm / 2.0 + 2.0) * scale;

        for (let i = 0; i < count; i++) {
          const angle = (2.0 * Math.PI * i) / count - (Math.PI / 2.0); // start at top (12 o'clock)
          const bx = pcd_r * Math.cos(angle);
          const by = pcd_r * Math.sin(angle);

          html += `<circle cx="${bx}" cy="${by}" r="${bolt_margin_r}" fill="none" stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="3,3" />`;
          html += `<circle cx="${bx}" cy="${by}" r="${bolt_r}" fill="rgba(16, 185, 129, 0.35)" stroke="#10b981" stroke-width="1.5" />`;
          html += `<line x1="${bx - bolt_r * 1.3}" y1="${by}" x2="${bx + bolt_r * 1.3}" y2="${by}" stroke="#10b981" stroke-width="0.8"/>`;
          html += `<line x1="${bx}" y1="${by - bolt_r * 1.3}" x2="${bx}" y2="${by + bolt_r * 1.3}" stroke="#10b981" stroke-width="0.8"/>`;
        }

        if (p.center_bore > 0) {
          html += `<circle cx="0" cy="0" r="${r_margin}" fill="none" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="5,4"/>`;
          html += `<circle cx="0" cy="0" r="${r_bore}" fill="rgba(16, 185, 129, 0.25)" stroke="#10b981" stroke-width="2"/>`;
          html += `<line x1="${-r_bore * 1.4}" y1="0" x2="${r_bore * 1.4}" y2="0" stroke="#10b981" stroke-width="1"/>`;
          html += `<line x1="0" y1="${-r_bore * 1.4}" x2="0" y2="${r_bore * 1.4}" stroke="#10b981" stroke-width="1"/>`;
        }

        html += `<text x="0" y="${-r_outer - 14}" fill="#38bdf8" font-size="12" font-family="var(--font-mono)" text-anchor="middle">Flange OD: Ø ${dia} mm</text>`;
        html += `<text x="0" y="${r_bore + 18}" fill="#10b981" font-size="11" font-family="var(--font-mono)" text-anchor="middle">Shaft Bore: Ø ${p.center_bore} mm</text>`;
        html += `<text x="0" y="${r_outer + 20}" fill="#7dd3fc" font-size="11" font-family="var(--font-mono)" text-anchor="middle">${count}x Bolt Circle (PCD: ${pcd_mm.toFixed(1)} mm)</text>`;

      // 2. L_BRACKET
      } else if (p.shape_type === 'l_bracket') {
        const L1 = p.width || 50;
        const L2 = p.length || 50;
        const T = Math.max(3.0, Math.min(p.depth || 4, Math.min(L1, L2) * 0.35));

        const scale = Math.min((W * 0.65) / L2, (H * 0.65) / L1);
        const l1s = L1 * scale;
        const l2s = L2 * scale;
        const ts = T * scale;

        const x0 = -l2s / 2.0;
        const y0 = l1s / 2.0;

        const pts = [
          `${x0},${y0}`,
          `${x0 + l2s},${y0}`,
          `${x0 + l2s},${y0 - ts}`,
          `${x0 + ts},${y0 - ts}`,
          `${x0 + ts},${y0 - l1s}`,
          `${x0},${y0 - l1s}`
        ].join(' ');

        html += `<polygon points="${pts}" fill="rgba(56, 189, 248, 0.15)" stroke="#38bdf8" stroke-width="2.5" stroke-linejoin="round" />`;

        const hole_dia = Math.max(4.0, Math.min(p.center_bore > 0 ? p.center_bore : 8.0, T * 0.7));
        const hr = (hole_dia / 2.0) * scale;
        const hmr = (hole_dia / 2.0 + 2.0) * scale;

        const h1x = x0 + ts / 2.0;
        const h1y = y0 - l1s * 0.55;
        html += `<circle cx="${h1x}" cy="${h1y}" r="${hmr}" fill="none" stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="3,3" />`;
        html += `<circle cx="${h1x}" cy="${h1y}" r="${hr}" fill="rgba(16, 185, 129, 0.35)" stroke="#10b981" stroke-width="1.5" />`;

        const h2x = x0 + l2s * 0.6;
        const h2y = y0 - ts / 2.0;
        html += `<circle cx="${h2x}" cy="${h2y}" r="${hmr}" fill="none" stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="3,3" />`;
        html += `<circle cx="${h2x}" cy="${h2y}" r="${hr}" fill="rgba(16, 185, 129, 0.35)" stroke="#10b981" stroke-width="1.5" />`;

        html += `<text x="${x0 - 10}" y="0" fill="#38bdf8" font-size="11" font-family="var(--font-mono)" text-anchor="end">Height: ${L1} mm</text>`;
        html += `<text x="0" y="${y0 + 16}" fill="#38bdf8" font-size="11" font-family="var(--font-mono)" text-anchor="middle">Base Leg: ${L2} mm</text>`;
        html += `<text x="${x0 + ts + 8}" y="${y0 - ts - 8}" fill="#f59e0b" font-size="10" font-family="var(--font-mono)">Thick: ${T.toFixed(1)} mm</text>`;
        html += `<text x="0" y="${y0 - l1s - 12}" fill="#10b981" font-size="11" font-family="var(--font-mono)" text-anchor="middle">Mounting Bores: Ø ${hole_dia.toFixed(1)} mm</text>`;

      // 3. SLOTTED_PLATE
      } else if (p.shape_type === 'slotted_plate') {
        const pw_raw = p.width || 120;
        const pl_raw = p.length || 80;
        const scale = Math.min((W * 0.72) / pw_raw, (H * 0.72) / pl_raw);
        const pw = pw_raw * scale;
        const pl = pl_raw * scale;
        const pr = Math.min(p.fillet * scale, Math.min(pw, pl) / 2);

        html += `<rect x="${-pw/2}" y="${-pl/2}" width="${pw}" height="${pl}" rx="${pr}" ry="${pr}" fill="rgba(56, 189, 248, 0.12)" stroke="#38bdf8" stroke-width="2.5" />`;

        const slot_w_mm = Math.max(6.0, Math.min(p.center_bore > 0 ? p.center_bore : 12.0, pw_raw * 0.25));
        const slot_len_mm = Math.max(slot_w_mm * 1.5, Math.min(pl_raw * 0.5, pl_raw - 20.0));
        const sw = slot_w_mm * scale;
        const sl = slot_len_mm * scale;
        const dx = pw * 0.28;

        const sw_margin = (slot_w_mm + 4.0) * scale;
        const sl_margin = (slot_len_mm + 4.0) * scale;

        html += `<rect x="${-dx - sw_margin/2}" y="${-sl_margin/2}" width="${sw_margin}" height="${sl_margin}" rx="${sw_margin/2}" ry="${sw_margin/2}" fill="none" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="5,4" />`;
        html += `<rect x="${-dx - sw/2}" y="${-sl/2}" width="${sw}" height="${sl}" rx="${sw/2}" ry="${sw/2}" fill="rgba(16, 185, 129, 0.25)" stroke="#10b981" stroke-width="2" />`;
        html += `<line x1="${-dx}" y1="${-sl*0.4}" x2="${-dx}" y2="${sl*0.4}" stroke="#10b981" stroke-width="1" stroke-dasharray="2,2"/>`;

        html += `<rect x="${dx - sw_margin/2}" y="${-sl_margin/2}" width="${sw_margin}" height="${sl_margin}" rx="${sw_margin/2}" ry="${sw_margin/2}" fill="none" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="5,4" />`;
        html += `<rect x="${dx - sw/2}" y="${-sl/2}" width="${sw}" height="${sl}" rx="${sw/2}" ry="${sw/2}" fill="rgba(16, 185, 129, 0.25)" stroke="#10b981" stroke-width="2" />`;
        html += `<line x1="${dx}" y1="${-sl*0.4}" x2="${dx}" y2="${sl*0.4}" stroke="#10b981" stroke-width="1" stroke-dasharray="2,2"/>`;

        html += `<text x="0" y="${-pl/2 - 12}" fill="#38bdf8" font-size="12" font-family="var(--font-mono)" text-anchor="middle">Width: ${pw_raw} mm</text>`;
        html += `<text x="${pw/2 + 15}" y="0" fill="#38bdf8" font-size="12" font-family="var(--font-mono)" text-anchor="start" dominant-baseline="middle">Length: ${pl_raw} mm</text>`;
        html += `<text x="0" y="${pl/2 + 20}" fill="#10b981" font-size="11" font-family="var(--font-mono)" text-anchor="middle">Dual Stadium Slots: 2x (Ø ${slot_w_mm.toFixed(1)} × ${slot_len_mm.toFixed(1)} mm stroke)</text>`;

      // 4. RECTANGULAR_PLATE (DEFAULT)
      } else {
        const pw_raw = p.width || 100;
        const pl_raw = p.length || 150;
        const scale = Math.min((W * 0.72) / pw_raw, (H * 0.72) / pl_raw);
        const pw = pw_raw * scale;
        const pl = pl_raw * scale;
        const pr = Math.min(p.fillet * scale, Math.min(pw, pl) / 2);
        const pbore = p.center_bore * scale;
        const pmargin = (p.center_bore + 4.0) * scale;

        html += `<rect x="${-pw/2}" y="${-pl/2}" width="${pw}" height="${pl}" rx="${pr}" ry="${pr}" fill="rgba(56, 189, 248, 0.12)" stroke="#38bdf8" stroke-width="2.5" />`;

        if (p.center_bore > 0) {
          html += `<circle cx="0" cy="0" r="${pmargin/2}" fill="none" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="5,4"/>`;
          html += `<circle cx="0" cy="0" r="${pbore/2}" fill="rgba(16, 185, 129, 0.25)" stroke="#10b981" stroke-width="2"/>`;
          html += `<line x1="${-pbore*0.6}" y1="0" x2="${pbore*0.6}" y2="0" stroke="#10b981" stroke-width="1"/>`;
          html += `<line x1="0" y1="${-pbore*0.6}" x2="0" y2="${pbore*0.6}" stroke="#10b981" stroke-width="1"/>`;
        }

        html += `<text x="0" y="${-pl/2 - 12}" fill="#38bdf8" font-size="12" font-family="var(--font-mono)" text-anchor="middle">Width: ${pw_raw} mm</text>`;
        html += `<text x="${pw/2 + 15}" y="0" fill="#38bdf8" font-size="12" font-family="var(--font-mono)" text-anchor="start" dominant-baseline="middle">Length: ${pl_raw} mm</text>`;

        if (p.center_bore > 0) {
          html += `<text x="0" y="${pbore/2 + 18}" fill="#10b981" font-size="11" font-family="var(--font-mono)" text-anchor="middle">Ø ${p.center_bore} mm</text>`;
        }
        if (p.fillet > 0) {
          html += `<text x="${-pw/2 + pr}" y="${-pl/2 + pr - 4}" fill="#f59e0b" font-size="10" font-family="var(--font-mono)" text-anchor="start">R ${p.fillet} mm</text>`;
        }
      }

      svg.innerHTML = html;
    }

    let asmCatalog = [];
    let currentDeptFilter = 'All';
    let currentAsmDrivers = {};
    let currentPartOverrides = {};
    let currentPartVisibility = {};
    let currentPreviewMeshes = [];
    let orbitYaw = 0.65;
    let orbitPitch = 0.45;
    let orbitZoom = 1.0;
    let asmAnimTimer = null;

    function init3DCanvasOrbit() {
      const canvas = document.getElementById('hud-3d-canvas');
      if (!canvas) return;
      let dragging = false, lx = 0, ly = 0;
      canvas.addEventListener('mousedown', e => { dragging = true; lx = e.clientX; ly = e.clientY; canvas.style.cursor = 'grabbing'; });
      window.addEventListener('mouseup', () => { dragging = false; canvas.style.cursor = 'grab'; });
      window.addEventListener('mousemove', e => {
        if (!dragging) return;
        orbitYaw += (e.clientX - lx) * 0.01;
        orbitPitch = Math.max(-1.45, Math.min(1.45, orbitPitch + (e.clientY - ly) * 0.01));
        lx = e.clientX; ly = e.clientY;
        render3DMeshCanvas();
      });
      canvas.addEventListener('wheel', e => {
        e.preventDefault();
        orbitZoom = Math.max(0.35, Math.min(3.5, orbitZoom * (e.deltaY > 0 ? 0.9 : 1.1)));
        render3DMeshCanvas();
      }, { passive: false });
    }

    function render3DMeshCanvas() {
      const canvas = document.getElementById('hud-3d-canvas');
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      const W = canvas.width, H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = '#070a10';
      ctx.fillRect(0, 0, W, H);

      if (!currentPreviewMeshes || currentPreviewMeshes.length === 0) {
        ctx.fillStyle = '#475569';
        ctx.font = '12px monospace';
        ctx.textAlign = 'center';
        ctx.fillText('Click "Build + STEP" to render OpenCASCADE 3D B-Rep mesh', W / 2, H / 2);
        return;
      }

      let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9, minZ = 1e9, maxZ = -1e9;
      currentPreviewMeshes.forEach(m => {
        m.vertices.forEach(v => {
          if (v[0] < minX) minX = v[0]; if (v[0] > maxX) maxX = v[0];
          if (v[1] < minY) minY = v[1]; if (v[1] > maxY) maxY = v[1];
          if (v[2] < minZ) minZ = v[2]; if (v[2] > maxZ) maxZ = v[2];
        });
      });
      const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, cz = (minZ + maxZ) / 2;
      const span = Math.max(10, maxX - minX, maxY - minY, maxZ - minZ);
      const scale = (Math.min(W, H) * 0.72 / span) * orbitZoom;

      const cyaw = Math.cos(orbitYaw), syaw = Math.sin(orbitYaw);
      const cp = Math.cos(orbitPitch), sp = Math.sin(orbitPitch);

      const drawTris = [];
      currentPreviewMeshes.forEach(m => {
        const proj = m.vertices.map(v => {
          const x0 = v[0] - cx, y0 = v[1] - cy, z0 = v[2] - cz;
          const x1 = x0 * cyaw - y0 * syaw;
          const y1 = x0 * syaw + y0 * cyaw;
          const y2 = y1 * cp - z0 * sp;
          const z2 = y1 * sp + z0 * cp;
          return [W / 2 + x1 * scale, H / 2 - z2 * scale, y2];
        });
        const col = m.color_rgb || [56, 189, 248];
        const stride = m.faces.length > 14000 ? Math.ceil(m.faces.length / 10000) : 1;
        for (let i = 0; i < m.faces.length; i += stride) {
          const f = m.faces[i];
          const p0 = proj[f[0]], p1 = proj[f[1]], p2 = proj[f[2]];
          if (!p0 || !p1 || !p2) continue;
          const ax = p1[0] - p0[0], ay = p1[1] - p0[1];
          const bx = p2[0] - p0[0], by = p2[1] - p0[1];
          const nz = ax * by - ay * bx;
          if (nz >= 0) continue; // backface cull
          const len = Math.hypot(nz, ax * (p2[2] - p0[2]), ay * (p2[2] - p0[2])) || 1;
          const shade = 0.42 + 0.58 * Math.min(1.0, Math.abs(nz) / (Math.abs(ax * by) + Math.abs(ay * bx) + 80));
          const triCol = (m.face_colors && m.face_colors[i]) ? m.face_colors[i] : col;
          drawTris.push({
            z: (p0[2] + p1[2] + p2[2]) / 3,
            p0, p1, p2,
            r: Math.min(255, Math.round(triCol[0] * shade)),
            g: Math.min(255, Math.round(triCol[1] * shade)),
            b: Math.min(255, Math.round(triCol[2] * shade))
          });
        }
      });

      drawTris.sort((a, b) => a.z - b.z);
      for (let i = 0; i < drawTris.length; i++) {
        const t = drawTris[i];
        ctx.beginPath();
        ctx.moveTo(t.p0[0], t.p0[1]);
        ctx.lineTo(t.p1[0], t.p1[1]);
        ctx.lineTo(t.p2[0], t.p2[1]);
        ctx.closePath();
        ctx.fillStyle = `rgb(${t.r},${t.g},${t.b})`;
        ctx.fill();
      }
    }

    let currentDomainMode = 'auto';
    let civilStacked = false;
    let lastCivilPrompt = '2-floor 1800 sq ft residential house with 3 bedrooms, living room, dining hall, kitchen, 2 washrooms, balcony';

    function setDomainMode(mode) {
      currentDomainMode = mode || 'auto';
      document.querySelectorAll('#domain-switcher-bar .pill-btn').forEach(b => b.classList.remove('active'));
      const activeEl = document.getElementById('dom-' + currentDomainMode);
      if (activeEl) activeEl.classList.add('active');
    }

    function syncCivilToggleButtons() {
      const topBtn = document.getElementById('btn-civil-stack-toggle');
      const studioBtn = document.getElementById('btn-studio-civil-toggle');
      if (topBtn) {
        topBtn.innerHTML = civilStacked
          ? '<span>🏢 Civil Mode: Stacked Floors (+Roof)</span>'
          : '<span>📐 Civil Mode: Separate Floors (Z=0)</span>';
        topBtn.style.borderColor = civilStacked ? '#10b981' : '#38bdf8';
      }
      if (studioBtn) {
        studioBtn.innerHTML = civilStacked
          ? '<span>🏢 Stacked (Click for Z=0)</span>'
          : '<span>📐 Z=0 Separate (Click to Stack)</span>';
      }
    }

    function renderDomainTelemetry(data) {
      const hud = document.getElementById('domain-telemetry-hud');
      if (!hud) return;
      const asm = data.assembly || {};
      const md = asm.master_drivers || {};
      const aero = data.aero_physics || md.aero_physics || null;
      const civil = data.civil_plan || (asm.assembly_id === 'civil_floorplan' ? md : null);

      if (aero && typeof aero === 'object') {
        const items = [];
        if (aero.naca_code) items.push(`Airfoil: <strong>NACA ${escapeHtml(aero.naca_code)}</strong>`);
        if (aero.cl !== undefined) items.push(`C<sub>L</sub>: <strong>${aero.cl}</strong>`);
        if (aero.cd !== undefined) items.push(`C<sub>D</sub>: <strong>${aero.cd}</strong>`);
        if (aero.lift_to_drag !== undefined) items.push(`L/D: <strong>${aero.lift_to_drag}</strong>`);
        if (aero.reynolds_number !== undefined) items.push(`Re: <strong>${Number(aero.reynolds_number).toLocaleString()}</strong>`);
        if (aero.mach_number !== undefined) items.push(`Mach: <strong>${aero.mach_number}</strong>`);
        if (aero.stall_speed_ms !== undefined) items.push(`V<sub>stall</sub>: <strong>${aero.stall_speed_ms} m/s</strong>`);
        if (aero.lift_n !== undefined) items.push(`Lift: <strong>${aero.lift_n} N</strong>`);
        if (aero.drag_n !== undefined) items.push(`Drag: <strong>${aero.drag_n} N</strong>`);
        if (aero.thrust_n !== undefined) items.push(`Thrust: <strong>${aero.thrust_n} N</strong>`);
        if (aero.thrust_to_weight_ratio !== undefined) items.push(`TWR: <strong>${aero.thrust_to_weight_ratio}</strong>`);
        if (aero.stability_margin_calibers !== undefined) items.push(`Static Margin: <strong>${aero.stability_margin_calibers} cal</strong> (${aero.statically_stable ? 'STABLE' : 'MARGINAL'})`);
        if (aero.recommended_spar_mm !== undefined) items.push(`Spar Sizing: <strong>${aero.recommended_spar_mm} mm</strong>`);
        if (aero.fea_coupled_force_n !== undefined) items.push(`FEA Load: <strong>${aero.fea_coupled_force_n} N</strong>`);
        hud.style.display = 'block';
        hud.innerHTML = `<div style="color:#38bdf8;font-weight:700;margin-bottom:4px;">✈️ AERODYNAMICS &amp; FLIGHT PHYSICS TELEMETRY</div>
          <div style="display:flex;flex-wrap:wrap;gap:12px;color:#e2e8f0;">${items.join(' • ')}</div>`;
        return;
      }

      if (civil && typeof civil === 'object' && (civil.floors || civil.total_built_up_area_sqft)) {
        const modeTag = civil.stacked
          ? '<span style="color:#f59e0b;font-weight:700;">STACKED 3D BUILDING (+ROOF)</span>'
          : '<span style="color:#10b981;font-weight:700;">SEPARATE FLOORS ON Z=0 (SIDE-BY-SIDE)</span>';
        const roomsTxt = (civil.room_schedule || []).map(r => `${escapeHtml(r.room)} (${r.area_m2}m²)`).slice(0, 12).join(', ');
        hud.style.display = 'block';
        hud.innerHTML = `<div style="color:#38bdf8;font-weight:700;margin-bottom:4px;">🏢 CIVIL SPACE PLAN &amp; BIM SCHEDULE — ${modeTag}</div>
          <div style="color:#e2e8f0;">Floors: <strong>${civil.floors}</strong> | Built-Up: <strong>${civil.total_built_up_area_sqft} sq.ft (${civil.total_built_up_area_m2} m²)</strong> | Footprint: <strong>${civil.width_m}m × ${civil.depth_m}m</strong> | Concrete: <strong>${civil.estimated_concrete_m3} m³</strong> | Steel: <strong>${civil.estimated_steel_tons} t</strong></div>
          ${roomsTxt ? `<div style="color:#94a3b8;margin-top:4px;">Rooms: ${roomsTxt}</div>` : ''}`;
        return;
      }

      hud.style.display = 'none';
      hud.innerHTML = '';
    }

    async function applyPromptToCadResult(data, targetPrompt) {
      const box = document.getElementById('asm-report-box');
      const chip = document.getElementById('asm-status-chip');
      const ocp = data.ocp_validation || {};
      if (data.assembly) {
        renderPartsDrawer(data.assembly, ocp);
        document.getElementById('hud-product-title').innerText = data.assembly.title || targetPrompt;
        document.getElementById('hud-topology-val').innerText = data.assembly.assembly_id || data.domain;
        document.getElementById('dag-json').innerText = JSON.stringify(data.assembly, null, 2);
      }
      if (typeof data.stacked === 'boolean') {
        civilStacked = data.stacked;
        syncCivilToggleButtons();
      }
      renderDomainTelemetry(data);
      if (data.success) {
        currentPreviewMeshes = ocp.preview_mesh || [];
        window.lastCaeTarget = {
          assembly_id: data.assembly.assembly_id,
          title: data.assembly.title,
          step_path: (ocp.parts && ocp.parts[0] && ocp.parts[0].step_path) || ocp.assembly_step_path,
          stl_path: ocp.assembly_stl_path,
          material: (data.assembly.parts && data.assembly.parts[0] && data.assembly.parts[0].material) || 'Aluminum 6061-T6'
        };
        render3DMeshCanvas();
        chip.style.color = '#10b981';
        chip.innerText = `VALIDATED [${String(data.domain || '').toUpperCase()}] (${(ocp.parts || []).length} parts, 0 clashes, ${ocp.total_mass_g} g)`;
        const ifcTxt = data.bim && data.bim.ifc_path ? ` | IFC4: <code>${escapeHtml(data.bim.ifc_path)}</code>` : '';
        box.innerHTML = `✅ <strong>${escapeHtml(data.assembly.title)}</strong> | Mass: ${ocp.total_mass_g}g | STEP: <code>${escapeHtml(ocp.assembly_step_path || 'Preview Only')}</code>${ifcTxt} | Fusion: ${escapeHtml((data.socket_status && data.socket_status.status) || 'SKIPPED')}`;
        if (data.socket_status) updateSocketUI(data.socket_status);
      } else {
        chip.style.color = '#f43f5e';
        chip.innerText = 'CAD VALIDATION BLOCKED';
        box.innerText = '🚫 ' + ((ocp.errors || ['Unknown OpenCASCADE error']).join(' | '));
      }
    }

    function handlePromptEnter() {
      const val = ((document.getElementById('prompt-input') || {}).value || '').trim();
      if (!val) return;
      if (
        currentDomainMode !== 'auto' ||
        /(rover|rocket|motor|screw|hex bolt|fastener|uav|wing|airfoil|naca|propulsor|turbofan|sqft|sq[.]?ft|sqm|bhk|bedroom|washroom|bathroom|kitchen|living room|dining|unstacked|separate floor|apartment|villa)/i.test(val)
      ) {
        runPromptToCad();
      } else {
        parsePrompt();
      }
    }

    async function runPromptToCad() {
      const input = document.getElementById('prompt-input');
      const prompt = (input ? input.value : '').trim();
      if (!prompt) return;
      if (currentDomainMode === 'civil') lastCivilPrompt = prompt;
      const btn = document.getElementById('btn-prompt-to-cad');
      const box = document.getElementById('asm-report-box');
      const chip = document.getElementById('asm-status-chip');
      if (btn) {
        btn.disabled = true;
        btn.innerHTML = '<span>⏳ Synthesizing 3D CAD...</span>';
      }
      chip.style.color = '#f59e0b';
      chip.innerText = 'Synthesizing Multi-Domain OpenCASCADE Geometry & Streaming to Fusion 360...';
      box.innerText = `Synthesizing "${prompt}" (${currentDomainMode})...`;
      try {
        const res = await fetch('/api/prompt-to-cad', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt,
            domain: currentDomainMode,
            stacked: currentDomainMode === 'civil' ? civilStacked : null,
            export_files: true,
            include_preview_mesh: true,
            send_socket: document.getElementById('chk-auto-send').checked
          })
        });
        const data = await res.json();
        if (data.domain === 'civil') {
          lastCivilPrompt = prompt;
          setDomainMode('civil');
        }
        await applyPromptToCadResult(data, prompt);
      } catch (err) {
        box.innerText = 'Prompt-to-CAD Error: ' + err;
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.innerHTML = '<span>🚀 Prompt → 3D CAD (OpenCASCADE + Fusion)</span>';
        }
      }
    }

    async function toggleCivilStacked() {
      civilStacked = !civilStacked;
      syncCivilToggleButtons();
      setDomainMode('civil');
      const curPrompt = (document.getElementById('prompt-input').value || '').trim();
      const targetPrompt = /(floor|storey|story|bhk|house|apartment|villa|sqft|sq[.]ft|bedroom|washroom)/i.test(curPrompt)
        ? curPrompt
        : lastCivilPrompt;
      lastCivilPrompt = targetPrompt;
      document.getElementById('prompt-input').value = targetPrompt;
      const box = document.getElementById('asm-report-box');
      const chip = document.getElementById('asm-status-chip');
      chip.style.color = '#f59e0b';
      chip.innerText = civilStacked ? 'Stacking Floors Vertically...' : 'Laying Out Separate Floors on Z=0...';
      try {
        const res = await fetch('/api/civil/build', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: targetPrompt,
            stacked: civilStacked,
            export_ifc: true,
            export_files: true,
            include_preview_mesh: true,
            send_socket: document.getElementById('chk-auto-send').checked
          })
        });
        const data = await res.json();
        await applyPromptToCadResult(data, targetPrompt);
      } catch (err) {
        box.innerText = 'Civil Toggle Error: ' + err;
      }
    }

    function selectDomainPreset(promptText, domain, pillKey) {
      document.querySelectorAll('.demo-pills-bar .pill-btn').forEach(b => b.classList.remove('active'));
      const activeBtn = document.getElementById('pill-' + pillKey);
      if (activeBtn) activeBtn.classList.add('active');
      setDomainMode(domain);
      if (domain === 'civil') {
        civilStacked = false;
        syncCivilToggleButtons();
        lastCivilPrompt = promptText;
      }
      document.getElementById('prompt-input').value = promptText;
      runPromptToCad();
    }

    async function loadAssemblyCatalog() {
      try {
        const res = await fetch('/api/assembly/catalog?include_extended=true');
        const data = await res.json();
        asmCatalog = data.assemblies || [];
        const depts = ['All', ...(data.departments || [])];
        const pillBox = document.getElementById('asm-dept-pills');
        pillBox.innerHTML = depts.map(d =>
          `<button type="button" class="pill-btn ${d === currentDeptFilter ? 'active' : ''}" onclick="filterDept('${d}')">${d}</button>`
        ).join('');
        populateCatalogSelect();
        document.getElementById('asm-status-chip').innerText = `${asmCatalog.length} Department Assemblies Loaded`;
      } catch (e) {
        console.error('Catalog error', e);
      }
    }

    function filterDept(dept) {
      currentDeptFilter = dept;
      document.querySelectorAll('#asm-dept-pills .pill-btn').forEach(b => {
        b.classList.toggle('active', b.innerText === dept);
      });
      populateCatalogSelect();
    }

    function populateCatalogSelect() {
      const sel = document.getElementById('asm-preset-select');
      const filtered = currentDeptFilter === 'All' ? asmCatalog : asmCatalog.filter(a => a.department === currentDeptFilter);
      sel.innerHTML = filtered.map(a =>
        `<option value="${a.assembly_id}">[${a.department}] ${escapeHtml(a.title)} (${a.part_count} parts)</option>`
      ).join('');
      onSelectCatalogAssembly(false);
    }

    function onSelectCatalogAssembly(autoBuild = true) {
      const id = document.getElementById('asm-preset-select').value;
      const meta = asmCatalog.find(a => a.assembly_id === id);
      if (!meta) return;
      document.getElementById('asm-desc-text').innerText = meta.description || '';
      currentAsmDrivers = { ...(meta.master_drivers || {}) };
      currentPartOverrides = {};
      currentPartVisibility = {};
      const box = document.getElementById('asm-drivers-box');
      box.innerHTML = (meta.driver_schema || []).map(f => {
        const val = currentAsmDrivers[f.key] !== undefined ? currentAsmDrivers[f.key] : f.default;
        return `<div style="background:#0d131f;border:1px solid #1a2333;border-radius:6px;padding:8px;">
          <div style="display:flex;justify-content:space-between;font-size:11px;color:#cbd5e1;">
            <span>${escapeHtml(f.label)}</span>
            <strong id="drv-val-${f.key}" style="color:var(--accent-cyan);font-family:var(--font-mono);">${val} ${escapeHtml(f.unit)}</strong>
          </div>
          <input type="range" min="${f.min}" max="${f.max}" step="${f.step}" value="${val}"
            oninput="currentAsmDrivers['${f.key}']=parseFloat(this.value);document.getElementById('drv-val-${f.key}').innerText=this.value+' ${escapeHtml(f.unit)}';"
            onchange="buildCoupledAssembly(true)">
        </div>`;
      }).join('');
      if (autoBuild) buildCoupledAssembly(true);
    }

    function renderPartsDrawer(asm, ocp) {
      const drawer = document.getElementById('asm-parts-drawer');
      const metricMap = {};
      (ocp.parts || []).forEach(pm => { metricMap[pm.part_id] = pm; });
      drawer.innerHTML = (asm.parts || []).map(part => {
        const m = metricMap[part.part_id] || {};
        const checked = part.visible !== false ? 'checked' : '';
        const editors = (part.editable_fields || []).map(fld => {
          const val = (currentPartOverrides[part.part_id] && currentPartOverrides[part.part_id][fld] !== undefined)
            ? currentPartOverrides[part.part_id][fld]
            : (part.params[fld] !== undefined ? part.params[fld] : 10);
          return `<label style="font-size:10px;color:#94a3b8;display:inline-flex;align-items:center;gap:4px;margin-left:8px;">
            ${fld}: <input type="number" step="1" min="2" max="400" value="${val}" style="width:52px;background:#060910;border:1px solid #27354a;color:#38bdf8;border-radius:4px;padding:1px 4px;font-size:10px;"
              onchange="setPartOverride('${part.part_id}','${fld}',parseFloat(this.value))">
          </label>`;
        }).join('');
        return `<div style="display:flex;justify-content:space-between;align-items:center;background:#060910;border:1px solid #1e293b;border-radius:6px;padding:5px 8px;font-size:11px;">
          <div style="display:flex;align-items:center;gap:6px;">
            <input type="checkbox" ${checked} onchange="togglePartVis('${part.part_id}', this.checked)">
            <span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:rgb(${(part.color_rgb||[56,189,248]).join(',')});"></span>
            <strong style="color:#e2e8f0;">${escapeHtml(part.name)}</strong>
            ${editors}
          </div>
          <span style="font-family:var(--font-mono);font-size:10px;color:#6ee7b7;">${m.mass_g !== undefined ? m.mass_g + 'g' : 'HIDDEN'}</span>
        </div>`;
      }).join('');
    }

    function setPartOverride(partId, field, val) {
      if (!currentPartOverrides[partId]) currentPartOverrides[partId] = {};
      currentPartOverrides[partId][field] = val;
      buildCoupledAssembly(true);
    }

    function togglePartVis(partId, isVis) {
      currentPartVisibility[partId] = isVis;
      buildCoupledAssembly(true);
    }

    function onDriveAngleInput(val) {
      document.getElementById('asm-angle-val').innerText = val;
      const asmId = document.getElementById('asm-preset-select').value;
      if (['planetary_gear_train', 'piston_crank_slider'].includes(asmId)) {
        buildCoupledAssembly(false);
      } else {
        fetch('/api/assembly/drive', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            assembly_id: asmId,
            drivers: currentAsmDrivers,
            drive_angle_deg: parseFloat(val) || 0,
            send_socket: document.getElementById('chk-auto-send').checked
          })
        }).catch(() => {});
      }
    }

    function toggleAssemblyAnimate() {
      const btn = document.getElementById('btn-asm-animate');
      if (asmAnimTimer) {
        clearInterval(asmAnimTimer);
        asmAnimTimer = null;
        btn.innerHTML = '<span>▶ Animate</span>';
        return;
      }
      btn.innerHTML = '<span>⏹ Stop</span>';
      asmAnimTimer = setInterval(() => {
        const s = document.getElementById('asm-angle-slide');
        const next = (parseFloat(s.value || 0) + 15) % 360;
        s.value = next;
        onDriveAngleInput(next);
      }, 450);
    }

    async function buildCoupledAssembly(exportFiles = true) {
      const asmId = document.getElementById('asm-preset-select').value;
      if (!asmId) return;
      const explodeF = (parseFloat(document.getElementById('asm-explode-slide').value) || 0) / 100.0;
      const driveAng = parseFloat(document.getElementById('asm-angle-slide').value) || 0;
      const box = document.getElementById('asm-report-box');
      const chip = document.getElementById('asm-status-chip');
      const btn = document.getElementById('btn-asm-build');
      if (btn) {
        btn.disabled = true;
        btn.innerHTML = '<span>⏳ Building...</span>';
      }
      chip.style.color = '#f59e0b';
      chip.innerText = 'Compiling 3D OpenCASCADE + STEP + Streaming to Fusion...';
      box.innerText = 'Compiling 3D OpenCASCADE B-Rep + bd_warehouse hardware + clash check...';
      try {
        const res = await fetch('/api/assembly/build', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            assembly_id: asmId,
            drivers: currentAsmDrivers,
            part_overrides: currentPartOverrides,
            visibility: currentPartVisibility,
            explode_factor: explodeF,
            drive_angle_deg: driveAng,
            export_files: exportFiles,
            include_preview_mesh: true,
            send_socket: document.getElementById('chk-auto-send').checked
          })
        });
        const data = await res.json();
        const ocp = data.ocp_validation || {};
        renderPartsDrawer(data.assembly, ocp);
        if (data.success) {
          currentPreviewMeshes = ocp.preview_mesh || [];
          window.lastCaeTarget = {
            assembly_id: data.assembly.assembly_id,
            title: data.assembly.title,
            step_path: (ocp.parts && ocp.parts[0] && ocp.parts[0].step_path) || ocp.assembly_step_path,
            stl_path: ocp.assembly_stl_path,
            material: (data.assembly.parts && data.assembly.parts[0] && data.assembly.parts[0].material) || 'Aluminum 6061-T6'
          };
          render3DMeshCanvas();
          renderDomainTelemetry(data);
          chip.style.color = '#10b981';
          chip.innerText = `VALIDATED (${ocp.parts.length} parts, 0 clashes, ${ocp.total_mass_g} g)`;
          box.innerHTML = `✅ <strong>${escapeHtml(data.assembly.title)}</strong> | Mass: ${ocp.total_mass_g}g | STEP: <code>${escapeHtml(ocp.assembly_step_path || 'Preview Only')}</code> | Fusion: ${escapeHtml((data.socket_status && data.socket_status.status) || 'SKIPPED')}`;
          document.getElementById('dag-json').innerText = JSON.stringify(data.assembly, null, 2);
          if (data.socket_status) updateSocketUI(data.socket_status);
        } else {
          chip.style.color = '#f43f5e';
          chip.innerText = 'OCP VALIDATION BLOCKED';
          box.innerText = '🚫 ' + (ocp.errors || ['Unknown OCP error']).join(' | ');
        }
      } catch (err) {
        box.innerText = 'Error: ' + err;
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.innerHTML = '<span>⚙️ Build + STEP</span>';
        }
      }
    }

    async function testBimHouse() {
      const box = document.getElementById('asm-report-box');
      const chip = document.getElementById('asm-status-chip');
      box.innerText = 'Generating IFC4 2-story house & running buildingSMART IDS compliance audit...';
      try {
        const res = await fetch('/api/bim/house', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ stories: 2, front_door: true, back_door: true, door_width_mm: 950 })
        });
        const data = await res.json();
        const v = data.validation || {};
        chip.style.color = data.success ? '#10b981' : '#f43f5e';
        chip.innerText = data.success ? 'IFC4 + IDS COMPLIANT' : 'IDS AUDIT FAILED';
        box.innerHTML = `🏠 <strong>IFC4 (${data.bim.stories}-Story, ${data.bim.elements.walls} walls, ${data.bim.elements.doors} doors)</strong> | Schema errors: ${v.schema_error_count} | IDS passed: ${v.ids_passed} | File: <code>${escapeHtml(data.bim.ifc_path)}</code>`;
      } catch (err) {
        box.innerText = 'BIM Error: ' + err;
      }
    }

    async function checkServices() {
      try {
        const o = await fetch('/api/ollama-status');
        const od = await o.json();
        const dotO = document.getElementById('dot-ollama');
        const labO = document.getElementById('label-ollama');
        if (od.status === 'ONLINE' && (od.vlm_ready || od.text_ready)) {
          dotO.className = 'status-dot online';
          labO.innerText = `Ollama (${od.base_url}): VLM=${od.vlm_ready ? 'OK' : 'NO'} / Text=${od.text_ready ? 'OK' : 'NO'}`;
          document.getElementById('banner-ollama-err').classList.remove('show');
        } else if (od.status === 'ONLINE') {
          dotO.className = 'status-dot fallback';
          labO.innerText = `Ollama (${od.base_url}): Target Models Missing`;
        } else {
          dotO.className = 'status-dot offline';
          labO.innerText = "Ollama Offline (Run 'ollama serve')";
        }
      } catch (_) {
        document.getElementById('dot-ollama').className = 'status-dot offline';
        document.getElementById('label-ollama').innerText = "Ollama Offline (Run 'ollama serve')";
      }

      try {
        const f = await fetch('/api/fusion-ping');
        const fd = await f.json();
        const dotF = document.getElementById('dot-fusion');
        const labF = document.getElementById('label-fusion');
        if (fd.status === 'CONNECTED') {
          dotF.className = 'status-dot online';
          labF.innerText = 'Connected (127.0.0.1:9876)';
        } else {
          dotF.className = 'status-dot fallback';
          labF.innerText = 'Standby (Port 9876)';
        }
      } catch (_) {}
    }

    let macroCatalog = [];
    let currentMacroDrivers = {};

    async function loadMacroCatalog() {
      try {
        const res = await fetch('/api/macro/catalog');
        const data = await res.json();
        macroCatalog = data.macros || [];
        const sel = document.getElementById('macro-select');
        if (!sel) return;
        sel.innerHTML = macroCatalog.map(m =>
          `<option value="${m.macro_id}">[${escapeHtml(m.department)}] ${escapeHtml(m.title)}</option>`
        ).join('');
        onSelectMacro(false);
        document.getElementById('macro-status-chip').innerText = `${macroCatalog.length} Macro Modes Ready`;
      } catch (e) {
        console.error('Macro catalog error', e);
      }
    }

    function onSelectMacro(autoBuild = true, overrideDrivers = null) {
      const sel = document.getElementById('macro-select');
      if (!sel) return;
      const meta = macroCatalog.find(m => m.macro_id === sel.value);
      if (!meta) return;
      currentMacroDrivers = { ...(meta.master_drivers || {}), ...(overrideDrivers || {}) };
      const box = document.getElementById('macro-drivers-box');
      box.innerHTML = (meta.driver_schema || []).map(f => {
        const val = currentMacroDrivers[f.key] !== undefined ? currentMacroDrivers[f.key] : f.default;
        return `<div style="background:#060910;border:1px solid #1e293b;border-radius:6px;padding:6px 8px;">
          <div style="display:flex;justify-content:space-between;font-size:11px;color:#cbd5e1;">
            <span>${escapeHtml(f.label)}</span>
            <strong id="m-drv-${f.key}" style="color:var(--accent-cyan);font-family:var(--font-mono);">${val} ${escapeHtml(f.unit)}</strong>
          </div>
          <input type="range" min="${f.min}" max="${f.max}" step="${f.step}" value="${val}"
            oninput="currentMacroDrivers['${f.key}']=parseFloat(this.value);document.getElementById('m-drv-${f.key}').innerText=this.value+' ${escapeHtml(f.unit)}';"
            onchange="buildMacroObject(true)">
        </div>`;
      }).join('');
      if (autoBuild) buildMacroObject(true);
    }

    function _renderMacroResult(data, prefixLabel) {
      const ocp = data.ocp_validation || {};
      const chip = document.getElementById('macro-status-chip');
      const box = document.getElementById('macro-report-box');
      if (data.assembly) renderPartsDrawer(data.assembly, ocp);
      if (data.success) {
        currentPreviewMeshes = ocp.preview_mesh || [];
        window.lastCaeTarget = {
          assembly_id: data.assembly.assembly_id,
          title: data.assembly.title,
          step_path: (ocp.parts && ocp.parts[0] && ocp.parts[0].step_path) || ocp.assembly_step_path,
          stl_path: ocp.assembly_stl_path,
          material: (data.assembly.parts && data.assembly.parts[0] && data.assembly.parts[0].material) || 'Aluminum 6061-T6'
        };
        render3DMeshCanvas();
        chip.style.color = '#10b981';
        chip.innerText = `${prefixLabel} (${ocp.parts.length} parts, 0 clashes)`;
        const bimTxt = data.bim_validation ? ` | IFC4 IDS: ${data.bim_validation.ids_passed}` : '';
        box.innerHTML = `✅ <strong>${escapeHtml(data.assembly.title)}</strong> | Mass: ${ocp.total_mass_g}g${bimTxt} | STEP: <code>${escapeHtml(ocp.assembly_step_path || 'Preview')}</code>`;
        document.getElementById('dag-json').innerText = JSON.stringify(data.assembly, null, 2);
        if (data.socket_status) updateSocketUI(data.socket_status);
      } else {
        chip.style.color = '#f43f5e';
        chip.innerText = 'MACRO VALIDATION BLOCKED';
        box.innerText = '🚫 ' + (ocp.errors || ['OpenCASCADE validation failed']).join(' | ');
      }
    }

    async function buildMacroObject(exportFiles = true) {
      const mid = document.getElementById('macro-select').value;
      const chip = document.getElementById('macro-status-chip');
      chip.style.color = '#38bdf8';
      chip.innerText = 'Building Macro B-Rep...';
      const res = await fetch('/api/macro/build', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          macro_id: mid,
          drivers: currentMacroDrivers,
          explode_factor: parseFloat(document.getElementById('asm-explode-slide').value || 0) / 100.0,
          drive_angle_deg: parseFloat(document.getElementById('asm-angle-slide').value || 0),
          export_files: exportFiles,
          include_preview_mesh: true,
          send_socket: document.getElementById('chk-auto-send').checked
        })
      });
      _renderMacroResult(await res.json(), 'MACRO VALIDATED');
    }

    async function submitMacroChat() {
      const prompt = document.getElementById('macro-chat-input').value.trim();
      if (!prompt) return;
      const chip = document.getElementById('macro-status-chip');
      chip.style.color = '#f59e0b';
      chip.innerText = 'Morphing via Ollama + Guardrails...';
      const mid = document.getElementById('macro-select').value;
      const res = await fetch('/api/macro/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt,
          current_macro_id: mid,
          current_drivers: currentMacroDrivers,
          use_llm: true,
          export_files: true,
          include_preview_mesh: true,
          send_socket: document.getElementById('chk-auto-send').checked
        })
      });
      const data = await res.json();
      if (data.parser && data.parser.macro_id && data.assembly) {
        document.getElementById('macro-select').value = data.parser.macro_id;
        onSelectMacro(false, data.assembly.master_drivers || {});
      }
      _renderMacroResult(data, 'MORPHED');
    }

    async function submitArbitraryComposer() {
      const prompt = document.getElementById('arbitrary-prompt-input').value.trim();
      if (!prompt) return;
      const chip = document.getElementById('macro-status-chip');
      chip.style.color = '#f59e0b';
      chip.innerText = 'Composing Primitives in OCP...';
      const res = await fetch('/api/macro/arbitrary', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt,
          use_llm: true,
          export_files: true,
          include_preview_mesh: true,
          send_socket: document.getElementById('chk-auto-send').checked
        })
      });
      _renderMacroResult(await res.json(), 'COMPOSED');
    }

    async function checkStudioStatus() {
      try {
        const res = await fetch('/api/studio/status');
        const st = await res.json();
        const chip = document.getElementById('cae-status-chip');
        if (!chip) return;
        const ccx = (st.calculix && st.calculix.available) ? 'CalculiX: ONLINE' : 'Solver: Gmsh+SciPy Tet4 (ccx offline)';
        const bl = (st.blender && st.blender.blender_mcp_online) ? 'BlenderMCP: ONLINE' : 'Studio: 360 GIF + Cycles Script';
        chip.innerText = `${ccx} | ${bl}`;
      } catch (_) {}
    }

    function _activeCaeRequestBase() {
      const t = window.lastCaeTarget || {};
      const selAsm = document.getElementById('asm-preset-select') ? document.getElementById('asm-preset-select').value : 'flanged_shaft_coupling';
      return {
        step_path: t.step_path || null,
        assembly_id: t.assembly_id || selAsm || 'flanged_shaft_coupling',
        title: t.title || 'SynthaCAD CAE Part',
        material: t.material || 'Aluminum 6061-T6',
        stl_path: t.stl_path || null
      };
    }

    async function runCaeAnalysis(mode = 'structural') {
      const box = document.getElementById('cae-report-box');
      const chip = document.getElementById('cae-status-chip');
      const base = _activeCaeRequestBase();
      const loadCase = document.getElementById('cae-load-case').value;
      const val = parseFloat(document.getElementById('cae-load-val').value || 800);
      chip.style.color = '#f59e0b';
      chip.innerText = `Meshing .STEP in Gmsh & solving 3D Tet4 ${mode} FEA...`;
      try {
        const res = await fetch('/api/fea/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            step_path: base.step_path,
            assembly_id: base.assembly_id,
            material: base.material,
            mode,
            load_case: loadCase,
            force_n: val,
            heat_watts: Math.max(5, Math.min(350, val)),
            send_socket: document.getElementById('chk-auto-send').checked
          })
        });
        const data = await res.json();
        const f = data.fea || {};
        if (f.preview_heatmap_mesh) {
          currentPreviewMeshes = [f.preview_heatmap_mesh];
          window.lastCaeTarget = { ...base, heatmap: f.preview_heatmap_mesh };
          render3DMeshCanvas();
        }
        if (mode === 'thermal') {
          chip.style.color = '#38bdf8';
          chip.innerText = `THERMAL SOLVED (${f.tet_count} C3D4 tets, max ${f.max_temp_c}°C)`;
          box.innerHTML = `🌡️ <strong>${escapeHtml(f.material)} Thermal Conduction</strong> | Tmax: <strong>${f.max_temp_c}°C</strong> | Tmin: ${f.min_temp_c}°C | Elements: ${f.tet_count} C3D4 | Time: ${f.solve_time_ms}ms`;
        } else {
          chip.style.color = f.fos_passed ? '#10b981' : '#f43f5e';
          chip.innerText = `FEA: FOS ${f.safety_factor_fos} | σmax ${f.max_von_mises_mpa} MPa`;
          box.innerHTML = `🔥 <strong>3D Tet4 Stress FEA</strong> | Max VM: <strong>${f.max_von_mises_mpa} MPa</strong> | Max Disp: ${f.max_displacement_mm} mm | FOS: <strong>${f.safety_factor_fos}</strong> (${f.fos_passed ? 'PASS >= 1.5' : 'LOW FOS'}) | INP: <code>${escapeHtml(f.calculix_inp_path || '')}</code>`;
        }
      } catch (err) {
        box.innerText = 'FEA Error: ' + err;
      }
    }

    async function runSimpLightweight() {
      const box = document.getElementById('cae-report-box');
      const chip = document.getElementById('cae-status-chip');
      const base = _activeCaeRequestBase();
      const loadCase = document.getElementById('cae-load-case').value;
      const val = parseFloat(document.getElementById('cae-load-val').value || 800);
      const cutPct = parseFloat(document.getElementById('cae-target-cut').value || 28);
      chip.style.color = '#f59e0b';
      chip.innerText = 'Running SIMP compliance ranking & OpenCASCADE pocket carving...';
      try {
        const res = await fetch('/api/fea/lightweight', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            step_path: base.step_path,
            assembly_id: base.assembly_id,
            material: base.material,
            load_case: loadCase,
            force_n: val,
            target_reduction_pct: cutPct,
            send_socket: document.getElementById('chk-auto-send').checked
          })
        });
        const data = await res.json();
        const lw = data.lightweight || {};
        if (lw.preview_mesh) {
          currentPreviewMeshes = lw.preview_heatmap_mesh ? [lw.preview_heatmap_mesh] : lw.preview_mesh;
          window.lastCaeTarget = {
            ...base,
            step_path: lw.lightweight_step_path,
            stl_path: lw.lightweight_stl_path
          };
          render3DMeshCanvas();
        }
        chip.style.color = lw.fos_passed ? '#10b981' : '#f43f5e';
        chip.innerText = `SIMP: -${lw.mass_reduction_pct}% Mass | Post FOS ${lw.post_fos}`;
        box.innerHTML = `🪶 <strong>SIMP Lightweighting (${lw.pockets_carved} pockets)</strong> | Mass: ${lw.original_mass_g}g → <strong>${lw.lightweight_mass_g}g (-${lw.mass_reduction_pct}%)</strong> | Post FOS: <strong>${lw.post_fos}</strong> | STEP: <code>${escapeHtml(lw.lightweight_step_path || '')}</code>`;
      } catch (err) {
        box.innerText = 'SIMP Error: ' + err;
      }
    }

    async function runStudioTurntable() {
      const box = document.getElementById('cae-report-box');
      const chip = document.getElementById('cae-status-chip');
      const base = _activeCaeRequestBase();
      chip.style.color = '#f59e0b';
      chip.innerText = 'Rendering 360° Studio GIF + Blender Cycles Script...';
      try {
        const res = await fetch('/api/studio/turntable', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            assembly_id: base.assembly_id,
            title: base.title,
            material: base.material,
            meshes: currentPreviewMeshes || [],
            stl_path: base.stl_path,
            frames: 20
          })
        });
        const st = await res.json();
        if (st.turntable_gif_data_uri) {
          const img = document.getElementById('studio-gif-preview');
          const empty = document.getElementById('studio-gif-empty');
          img.src = st.turntable_gif_data_uri;
          img.style.display = 'block';
          if (empty) empty.style.display = 'none';
        }
        const blStat = (st.blender_status && st.blender_status.status) || 'Script Ready';
        chip.style.color = '#10b981';
        chip.innerText = `STUDIO READY (${st.frames_rendered} frames)`;
        box.innerHTML = `🎬 <strong>360° Turntable Rendered</strong> | Blender: ${escapeHtml(blStat)} | GIF: <code>${escapeHtml(st.turntable_gif_path || '')}</code> | Script: <code>${escapeHtml(st.blender_cycles_script || 'N/A')}</code>`;
      } catch (err) {
        box.innerText = 'Studio Error: ' + err;
      }
    }

    async function runCamBundle() {
      const box = document.getElementById('cae-report-box');
      const chip = document.getElementById('cae-status-chip');
      const base = _activeCaeRequestBase();
      chip.style.color = '#f59e0b';
      chip.innerText = 'Generating RS-274 CNC .NC, FDM .GCODE, .3MF & Orthographic Blueprint .PDF...';
      try {
        const res = await fetch('/api/cam/bundle', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            assembly_id: base.assembly_id,
            title: base.title,
            step_path: base.step_path,
            stl_path: base.stl_path,
            material: base.material,
            meshes: currentPreviewMeshes || [],
            send_socket: document.getElementById('chk-auto-send').checked
          })
        });
        const b = await res.json();
        const cnc = (b.cam && b.cam.cnc_metrics) || {};
        const fdm = (b.cam && b.cam.fdm_metrics) || {};
        chip.style.color = '#10b981';
        chip.innerText = `CAM PACK READY (${(b.included_files || []).length} files)`;
        box.innerHTML = `📦 <strong>Certified Pack Exported</strong> | CNC: ${cnc.estimated_time_min}m (₹${cnc.estimated_cost_inr}) | Print: ${fdm.estimated_time_min}m (${fdm.filament_grams}g, ₹${fdm.estimated_cost_inr}) | ZIP: <code>${escapeHtml(b.bundle_zip_path || '')}</code>`;
      } catch (err) {
        box.innerText = 'CAM Error: ' + err;
      }
    }

    async function runAutoLoopPrompt() {
      const box = document.getElementById('cae-report-box');
      const chip = document.getElementById('cae-status-chip');
      const promptTxt = (document.getElementById('prompt-input') && document.getElementById('prompt-input').value.trim()) || 'flanged shaft coupling with 6 bolts';
      chip.style.color = '#f59e0b';
      chip.innerText = 'Executing Closed-Loop Prompt -> CAD -> FEA -> CAM...';
      try {
        const res = await fetch('/api/pipeline/autoloop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt: promptTxt, run_fea: true, auto_lightweight: true, run_cam: true, run_vlm: false })
        });
        const d = await res.json();
        if (d.ocp_validation && d.ocp_validation.preview_mesh) {
          currentPreviewMeshes = (d.fea && d.fea.preview_heatmap_mesh) ? [d.fea.preview_heatmap_mesh] : d.ocp_validation.preview_mesh;
          render3DMeshCanvas();
        }
        chip.style.color = d.success ? '#10b981' : '#f43f5e';
        chip.innerText = d.success ? `CLOSED-LOOP PASS (${(d.iteration_log || []).length} steps)` : 'CLOSED-LOOP FAILED';
        box.innerHTML = `🔁 <strong>Closed-Loop Pipeline</strong> | Route: ${escapeHtml((d.intent && d.intent.route) || '')} | Stages: ${(d.iteration_log || []).map(x => x.stage).join(' → ')} | Bundle: <code>${escapeHtml((d.bundle && d.bundle.bundle_zip_path) || '')}</code>`;
      } catch (err) {
        box.innerText = 'AutoLoop Error: ' + err;
      }
    }

    async function runBenchmarkSuite() {
      const box = document.getElementById('cae-report-box');
      const chip = document.getElementById('cae-status-chip');
      chip.style.color = '#f59e0b';
      chip.innerText = 'Running 214-Case OpenCASCADE Benchmark & LoRA SFT Corpus...';
      try {
        const res = await fetch('/api/benchmark/run', { method: 'POST' });
        const d = await res.json();
        const m = d.empirical_metrics || {};
        await fetch('/api/deliverables/month6');
        chip.style.color = '#10b981';
        chip.innerText = `BENCHMARK: ${m.topological_validity_rate_tvr_pct}% TVR (${d.total_cases_executed} cases)`;
        box.innerHTML = `📊 <strong>Month 5–6 Complete</strong> | TVR: <strong>${m.topological_validity_rate_tvr_pct}%</strong> | 0-Clash: ${m.zero_clash_rate_pct}% | Crash-Shield: ${m.crash_shield_interception_rate_pct}% | Chamfer: ${m.mean_symmetric_chamfer_error_mm}mm | JSONL: ${(d.lora_sft_corpus && d.lora_sft_corpus.sample_count) || 0} samples`;
      } catch (err) {
        box.innerText = 'Benchmark Error: ' + err;
      }
    }

    async function runFusionAction(action, params = {}) {
      const box = document.getElementById('cae-report-box');
      const chip = document.getElementById('cae-status-chip');
      chip.style.color = '#38bdf8';
      chip.innerText = `Fusion Viewport: ${action}...`;
      try {
        const res = await fetch('/api/fusion/action', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action, params })
        });
        const d = await res.json();
        const sock = d.socket_status || {};
        if (sock.success) {
          updateSocketUI(sock);
          chip.style.color = '#10b981';
          chip.innerText = `FUSION: ${(sock.fusion_reply && sock.fusion_reply.status) || action.toUpperCase()}`;
          box.innerHTML = `🎭 <strong>Fusion Viewport Action</strong>: ${escapeHtml(action)} → ${escapeHtml(JSON.stringify(sock.fusion_reply || {}))}`;
        } else {
          chip.style.color = '#f59e0b';
          chip.innerText = `FUSION STANDBY (${sock.status || 'OFFLINE'})`;
          box.innerText = `Fusion 360 (127.0.0.1:9876) is standby/offline — open Fusion 360 and run FusionAIAssistant add-in.`;
        }
      } catch (err) {
        box.innerText = 'Fusion Action Error: ' + err;
      }
    }

    window.addEventListener('DOMContentLoaded', () => {
      if (new URLSearchParams(window.location.search).get('ui') === 'fusion') {
        document.body.classList.add('fusion-sidebar');
      }
      init3DCanvasOrbit();
      syncCivilToggleButtons();
      loadAssemblyCatalog();
      loadMacroCatalog();
      checkServices();
      checkStudioStatus();
      setInterval(checkServices, 8000);
      parsePrompt();
      window.addEventListener('resize', () => renderCADPreview(getParams()));
    });
  </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content, status_code=200)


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
