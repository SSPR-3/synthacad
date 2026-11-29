"""Hierarchical constraint-coupled AssemblyDAG schema & master-slave solver."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

JointType = Literal[
    "rigid", "revolute", "slider", "cylindrical", "pin_slot", "planar", "ball"
]


class DriverField(BaseModel):
    """UI slider definition for a master assembly driver."""

    key: str
    label: str
    min: float
    max: float
    step: float
    default: float
    unit: str = "mm"


class StandardHardwareSpec(BaseModel):
    """Reference to an ISO/DIN/ANSI parametric component from bd_warehouse."""

    library: Literal["bd_warehouse"] = "bd_warehouse"
    family: Literal[
        "SocketHeadCapScrew",
        "HexNut",
        "PlainWasher",
        "DeepGrooveBallBearing",
        "SpurGear",
    ]
    standard: str = "iso4762"
    size: str = "M8-1.25"
    length_mm: float = 25.0
    extra: Dict[str, Any] = Field(default_factory=dict)


class PartSpec(BaseModel):
    """Single parametric component (Occurrence) within a multi-part assembly."""

    part_id: str
    name: str
    role: str
    shape_type: str
    params: Dict[str, Any] = Field(default_factory=dict)
    origin_mm: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_deg: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    explode_offset_mm: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    material: str = "Aluminum 6061-T6"
    appearance: str = "Aluminum - Anodized Glossy (Blue)"
    color_rgb: List[int] = Field(default_factory=lambda: [180, 200, 220])
    visible: bool = True
    step_path: Optional[str] = None
    standard_part: Optional[StandardHardwareSpec] = None
    editable_fields: List[str] = Field(default_factory=list)


class JointSpec(BaseModel):
    """Native Fusion 360 kinematic joint linking parent and child occurrences."""

    joint_id: str
    parent_part_id: str
    child_part_id: str
    joint_type: JointType = "rigid"
    axis: List[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0])
    origin_mm: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    drive_angle_deg: float = 0.0
    drive_offset_mm: float = 0.0


class AssemblySpec(BaseModel):
    """Complete multi-component coupled assembly specification."""

    schema_version: str = "3.1.0"
    assembly_id: str
    title: str
    department: str = "Mechanical"
    description: str = ""
    master_drivers: Dict[str, Any] = Field(default_factory=dict)
    driver_schema: List[DriverField] = Field(default_factory=list)
    explode_factor: float = Field(default=0.0, ge=0.0, le=1.0)
    drive_angle_deg: float = 0.0
    target_fos: float = 1.5
    parts: List[PartSpec] = Field(default_factory=list)
    joints: List[JointSpec] = Field(default_factory=list)


def _select_iso_bolt_size(flange_od: float, shaft_dia: float, bolt_count: int) -> Dict[str, Any]:
    """Select closest standard ISO metric fastener matching radial clearance."""
    radial_band = max(8.0, (flange_od - shaft_dia) / 2.0)
    arc_pitch = math.pi * ((flange_od + shaft_dia) / 2.0) / max(2, bolt_count)
    target_d = min(14.0, max(4.0, min(radial_band * 0.36, arc_pitch * 0.38)))
    table = [
        (4.5, "M4-0.7", 4.0, 4.5),
        (5.5, "M5-0.8", 5.0, 5.5),
        (7.0, "M6-1", 6.0, 6.6),
        (9.0, "M8-1.25", 8.0, 9.0),
        (11.0, "M10-1.5", 10.0, 11.0),
        (99.0, "M12-1.75", 12.0, 13.5),
    ]
    for limit, size_str, nom_d, clearance_d in table:
        if target_d <= limit:
            return {"size": size_str, "nominal_mm": nom_d, "clearance_mm": clearance_d}
    return {"size": "M10-1.5", "nominal_mm": 10.0, "clearance_mm": 11.0}


def resolve_coupled_assembly(
    assembly_id: str,
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    from .catalog import ALL_CATALOG_BUILDERS, CATALOG_BUILDERS
    from .civil_planner import build_civil_floorplan_assembly

    if assembly_id == "civil_floorplan":
        return build_civil_floorplan_assembly(
            drivers=drivers,
            part_overrides=part_overrides,
            explode_factor=explode_factor,
            drive_angle_deg=drive_angle_deg,
            visibility=visibility,
        )

    builder = ALL_CATALOG_BUILDERS.get(assembly_id)
    if builder is None:
        builder = CATALOG_BUILDERS["flanged_shaft_coupling"]
    return builder(
        drivers=drivers,
        part_overrides=part_overrides,
        explode_factor=explode_factor,
        drive_angle_deg=drive_angle_deg,
        visibility=visibility,
    )
