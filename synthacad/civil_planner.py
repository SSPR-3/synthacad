"""Civil Architectural Space Planner: Built-Up Area, Room Partitions & Unstacked (Z=0) Floor Layout."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from .assembly_schema import AssemblySpec, DriverField, PartSpec
from .config import MATERIAL_CATALOG


def _mat(name: str) -> Dict[str, Any]:
    return MATERIAL_CATALOG.get(name, MATERIAL_CATALOG["Architectural Concrete"])


def parse_civil_prompt(prompt: str, current_drivers: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Extract built-up area, floor count, room counts, and unstacked/stacked preference from prompt."""
    p = re.sub(r"(?<=\d),(?=\d{3}\b)", "", (prompt or "").lower().strip())
    d: Dict[str, Any] = {
        "floors": 2,
        "total_built_up_area_sqft": 1800.0,
        "bedrooms": 2,
        "washrooms": 2,
        "kitchens": 1,
        "living_room": True,
        "dining_area": True,
        "balcony": True,
        "floor_height_m": 3.0,
        "wall_thickness_m": 0.20,
        "stacked": False,
    }
    if current_drivers:
        d.update(current_drivers)

    # Floors
    m_fl = re.search(r"\b(\d+)\s*[- ]?(?:floor|floors|storey|storeys|story|stories|level|levels)\b", p)
    if m_fl:
        d["floors"] = max(1, min(8, int(m_fl.group(1))))
    elif "g+1" in p or "two story" in p or "two-story" in p or "duplex" in p:
        d["floors"] = 2
    elif "g+2" in p or "three story" in p or "three-story" in p:
        d["floors"] = 3
    elif "g+3" in p:
        d["floors"] = 4
    elif "single floor" in p or "1-floor" in p or "ground floor only" in p:
        d["floors"] = 1

    # Built-up area (sq ft or sq m)
    m_sqft = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:sq\.?\s*ft|sqft|sft|square\s*feet)\b", p)
    m_sqm = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:sq\.?\s*m|sqm|m2|m²|square\s*meters?)\b", p)
    if m_sqft:
        d["total_built_up_area_sqft"] = max(450.0, min(25000.0, float(m_sqft.group(1))))
    elif m_sqm:
        d["total_built_up_area_sqft"] = max(450.0, min(25000.0, float(m_sqm.group(1)) * 10.76391))

    # Rooms: bedrooms, washrooms, kitchen, dining, balcony
    m_bed = re.search(r"\b(\d+)\s*[- ]?(?:bhk|bed|bedroom|bedrooms|br)\b", p)
    if m_bed:
        d["bedrooms"] = max(1, min(6, int(m_bed.group(1))))
    m_wr = re.search(r"\b(\d+)\s*[- ]?(?:attached\s*)?(?:washroom|washrooms|bathroom|bathrooms|bath|toilet|toilets|wc)\b", p)
    if m_wr:
        d["washrooms"] = max(1, min(6, int(m_wr.group(1))))
    elif m_bed and not m_wr:
        d["washrooms"] = max(1, min(4, int(d["bedrooms"])))

    if "no balcony" in p:
        d["balcony"] = False
    elif "balcony" in p:
        d["balcony"] = True

    if "no dining" in p:
        d["dining_area"] = False
    if "stacked" in p and "not stacked" not in p and "unstacked" not in p:
        d["stacked"] = True
    if "not stacked" in p or "separate" in p or "unstacked" in p or "side by side" in p:
        d["stacked"] = False

    # Explicit width x depth in meters (e.g. 12m by 10m)
    m_dim = re.search(r"\b(\d+(?:\.\d+)?)\s*m?\s*(?:by|x|\*)\s*(\d+(?:\.\d+)?)\s*m\b", p)
    if m_dim:
        wm = max(5.5, min(24.0, float(m_dim.group(1))))
        dm = max(5.5, min(22.0, float(m_dim.group(2))))
        d["total_built_up_area_sqft"] = round(wm * dm * int(d["floors"]) * 10.76391, 1)
        d["width_m"] = wm
        d["depth_m"] = dm

    m_fh = re.search(r"(?:floor|ceiling)\s*height\s*(?:of|is|:)?\s*(\d+(?:\.\d+)?)\s*m\b", p)
    if m_fh:
        d["floor_height_m"] = max(2.6, min(4.5, float(m_fh.group(1))))

    return d


def _plan_floor_rooms(
    floor_idx: int,
    floors: int,
    width_mm: float,
    depth_mm: float,
    wall_t_mm: float,
    bedrooms: int,
    washrooms: int,
    has_dining: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generate non-overlapping interior partition wall rectangles (with doorway gaps)
    and a clean room area schedule for a single floor centered at (0, 0).
    """
    x0, x1 = -width_mm / 2.0 + wall_t_mm, width_mm / 2.0 - wall_t_mm
    y0, y1 = -depth_mm / 2.0 + wall_t_mm, depth_mm / 2.0 - wall_t_mm
    iw = x1 - x0
    id_ = y1 - y0
    door_w = min(950.0, iw * 0.14)
    partitions: List[Dict[str, Any]] = []
    rooms: List[Dict[str, Any]] = []

    def _add_wall_with_door(xa: float, ya: float, xb: float, yb: float, door_frac: Optional[float] = 0.5):
        if abs(xb - xa) > abs(yb - ya):
            # Horizontal partition along X
            yc = 0.5 * (ya + yb)
            if door_frac is None or abs(xb - xa) < door_w * 1.6:
                partitions.append({"x1": xa, "y1": yc - wall_t_mm / 2.0, "x2": xb, "y2": yc + wall_t_mm / 2.0})
            else:
                dc = xa + (xb - xa) * door_frac
                if dc - door_w / 2.0 - xa > 80.0:
                    partitions.append({"x1": xa, "y1": yc - wall_t_mm / 2.0, "x2": dc - door_w / 2.0, "y2": yc + wall_t_mm / 2.0})
                if xb - (dc + door_w / 2.0) > 80.0:
                    partitions.append({"x1": dc + door_w / 2.0, "y1": yc - wall_t_mm / 2.0, "x2": xb, "y2": yc + wall_t_mm / 2.0})
        else:
            # Vertical partition along Y
            xc = 0.5 * (xa + xb)
            if door_frac is None or abs(yb - ya) < door_w * 1.6:
                partitions.append({"x1": xc - wall_t_mm / 2.0, "y1": ya, "x2": xc + wall_t_mm / 2.0, "y2": yb})
            else:
                dc = ya + (yb - ya) * door_frac
                if dc - door_w / 2.0 - ya > 80.0:
                    partitions.append({"x1": xc - wall_t_mm / 2.0, "y1": ya, "x2": xc + wall_t_mm / 2.0, "y2": dc - door_w / 2.0})
                if yb - (dc + door_w / 2.0) > 80.0:
                    partitions.append({"x1": xc - wall_t_mm / 2.0, "y1": dc + door_w / 2.0, "x2": xc + wall_t_mm / 2.0, "y2": yb})

    # Divide floor into 3 functional bands:
    # Left/Center Front = Living / Foyer (+ Dining on ground floor), Rear-Left = Kitchen, Right Band = Bedrooms + Washrooms
    x_split = x0 + iw * 0.52
    y_mid = y0 + id_ * 0.54

    # Main central spine wall dividing Living/Kitchen side from Bedroom side
    _add_wall_with_door(x_split, y0, x_split, y1, door_frac=0.35)

    # Rear-left Kitchen / Utility split (Ground floor has Kitchen + Dining; upper floors have Lounge/Study)
    _add_wall_with_door(x0, y_mid, x_split - wall_t_mm / 2.0, y_mid, door_frac=0.65)
    if floor_idx == 1:
        rooms.append({"floor": floor_idx, "room": "Living Room", "area_m2": round((x_split - x0) * (y_mid - y0) / 1e6, 2)})
        if has_dining:
            rooms.append({"floor": floor_idx, "room": "Kitchen & Dining", "area_m2": round((x_split - x0) * (y1 - y_mid) / 1e6, 2)})
        else:
            rooms.append({"floor": floor_idx, "room": "Kitchen", "area_m2": round((x_split - x0) * (y1 - y_mid) / 1e6, 2)})
    else:
        rooms.append({"floor": floor_idx, "room": f"Floor {floor_idx} Family Lounge", "area_m2": round((x_split - x0) * (y_mid - y0) / 1e6, 2)})
        rooms.append({"floor": floor_idx, "room": "Utility / Terrace Lobby" if floors > 1 else "Study", "area_m2": round((x_split - x0) * (y1 - y_mid) / 1e6, 2)})

    # Right band: distribute bedrooms across floors (at least 1 bedroom zone per floor if requested)
    beds_on_floor = max(1, math.ceil(bedrooms / floors)) if floor_idx == 1 or bedrooms >= floors else 1
    if beds_on_floor == 1:
        y_wr = y0 + id_ * 0.70
        _add_wall_with_door(x_split + wall_t_mm / 2.0, y_wr, x1, y_wr, door_frac=0.35)
        rooms.append({"floor": floor_idx, "room": f"Bedroom {floor_idx}", "area_m2": round((x1 - x_split) * (y_wr - y0) / 1e6, 2)})
        if washrooms > 0:
            rooms.append({"floor": floor_idx, "room": f"Attached Washroom {floor_idx}", "area_m2": round((x1 - x_split) * (y1 - y_wr) / 1e6, 2)})
    else:
        y_b_split = y0 + id_ * 0.50
        _add_wall_with_door(x_split + wall_t_mm / 2.0, y_b_split, x1, y_b_split, door_frac=0.25)
        y_wr1 = y0 + id_ * 0.34
        y_wr2 = y0 + id_ * 0.84
        if washrooms >= 1:
            _add_wall_with_door(x_split + wall_t_mm / 2.0, y_wr1, x1, y_wr1, door_frac=0.35)
            rooms.append({"floor": floor_idx, "room": f"Master Bedroom (F{floor_idx})", "area_m2": round((x1 - x_split) * (y_b_split - y_wr1) / 1e6, 2)})
            rooms.append({"floor": floor_idx, "room": f"Washroom A (F{floor_idx})", "area_m2": round((x1 - x_split) * (y_wr1 - y0) / 1e6, 2)})
        else:
            rooms.append({"floor": floor_idx, "room": f"Master Bedroom (F{floor_idx})", "area_m2": round((x1 - x_split) * (y_b_split - y0) / 1e6, 2)})
        if washrooms >= 2:
            _add_wall_with_door(x_split + wall_t_mm / 2.0, y_wr2, x1, y_wr2, door_frac=0.35)
            rooms.append({"floor": floor_idx, "room": f"Bedroom 2 (F{floor_idx})", "area_m2": round((x1 - x_split) * (y_wr2 - y_b_split) / 1e6, 2)})
            rooms.append({"floor": floor_idx, "room": f"Washroom B (F{floor_idx})", "area_m2": round((x1 - x_split) * (y1 - y_wr2) / 1e6, 2)})
        else:
            rooms.append({"floor": floor_idx, "room": f"Bedroom 2 (F{floor_idx})", "area_m2": round((x1 - x_split) * (y1 - y_b_split) / 1e6, 2)})

    if floors > 1:
        # Staircase bay marker at rear-left corner
        sx = x0 + (x_split - x0) * 0.42
        _add_wall_with_door(sx, y_mid + wall_t_mm / 2.0, sx, y1, door_frac=0.25)
        rooms.append({"floor": floor_idx, "room": "Staircase Core", "area_m2": round((sx - x0) * (y1 - y_mid) / 1e6, 2)})

    return partitions, rooms


def build_civil_floorplan_assembly(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    """
    Build a multi-floor architectural building with interior room partitions.
    By default (stacked=False), each floor is placed separately side-by-side at Z=0
    so every room on every floor can be inspected clearly; toggling stacked=True
    stacks the floors vertically with roof.
    """
    d: Dict[str, Any] = {
        "floors": 2,
        "total_built_up_area_sqft": 1800.0,
        "bedrooms": 2,
        "washrooms": 2,
        "dining_area": True,
        "balcony": True,
        "floor_height_m": 3.0,
        "wall_thickness_m": 0.20,
        "stacked": False,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    floors = max(1, min(8, int(d["floors"])))
    total_sqft = max(450.0, float(d["total_built_up_area_sqft"]))
    total_m2 = total_sqft * 0.092903
    per_floor_m2 = total_m2 / floors

    if "width_m" in d and "depth_m" in d:
        width_m = float(d["width_m"])
        depth_m = float(d["depth_m"])
    else:
        depth_m = max(6.0, round(math.sqrt(per_floor_m2 / 1.25), 2))
        width_m = max(7.0, round(per_floor_m2 / depth_m, 2))

    w_mm = width_m * 1000.0
    d_mm = depth_m * 1000.0
    h_mm = float(d.get("floor_height_m", 3.0)) * 1000.0
    wt_mm = float(d.get("wall_thickness_m", 0.20)) * 1000.0
    slab_t = 180.0
    stacked = bool(d.get("stacked", False))
    exp = max(0.0, min(1.0, float(explode_factor)))
    bedrooms = max(1, int(d.get("bedrooms", 2)))
    washrooms = max(1, int(d.get("washrooms", 2)))
    has_dining = bool(d.get("dining_area", True))
    balcony = bool(d.get("balcony", True))

    parts: List[PartSpec] = []
    room_schedule: List[Dict[str, Any]] = []
    gap_mm = 2600.0

    for f_i in range(floors):
        f_num = f_i + 1
        if stacked:
            ox = 0.0
            oy = 0.0
            oz = f_i * (slab_t + h_mm + exp * 900.0)
        else:
            # Side-by-side separate floors all sitting cleanly on Z = 0
            total_span_x = floors * w_mm + (floors - 1) * gap_mm
            ox = -total_span_x / 2.0 + w_mm / 2.0 + f_i * (w_mm + gap_mm)
            oy = 0.0
            oz = 0.0

        partitions, f_rooms = _plan_floor_rooms(
            floor_idx=f_num,
            floors=floors,
            width_mm=w_mm,
            depth_mm=d_mm,
            wall_t_mm=wt_mm,
            bedrooms=bedrooms,
            washrooms=washrooms,
            has_dining=has_dining,
        )
        room_schedule.extend(f_rooms)

        slab_id = f"01_floor_{f_num:02d}_slab"
        walls_id = f"02_floor_{f_num:02d}_walls"

        parts.append(
            PartSpec(
                part_id=slab_id,
                name=f"Floor {f_num} Structural Slab ({width_m:.1f}x{depth_m:.1f}m)",
                role="slab",
                shape_type="box_solid",
                params={"width_mm": w_mm + 200.0, "length_mm": d_mm + 200.0, "depth_mm": slab_t},
                origin_mm=[ox, oy, oz],
                material="Architectural Concrete",
                appearance=_mat("Architectural Concrete")["fusion_appearance"],
                color_rgb=[148, 163, 184],
                visible=vis.get(slab_id, True),
            )
        )
        parts.append(
            PartSpec(
                part_id=walls_id,
                name=f"Floor {f_num} Perimeter & Room Partition Walls",
                role="walls",
                shape_type="civil_floor_walls",
                params={
                    "width_mm": w_mm,
                    "depth_mm": d_mm,
                    "height_mm": h_mm,
                    "wall_t_mm": wt_mm,
                    "front_door": (f_num == 1),
                    "back_door": (f_num == 1),
                    "windows_per_wall": 2,
                    "partitions": partitions,
                },
                origin_mm=[ox, oy, oz + slab_t + 2.0],
                material="Architectural Concrete",
                appearance=_mat("Architectural Concrete")["fusion_appearance"],
                color_rgb=[56, 189, 248] if f_num % 2 == 1 else [16, 185, 129],
                visible=vis.get(walls_id, True),
            )
        )
        if balcony and f_num >= 2:
            bal_id = f"03_floor_{f_num:02d}_balcony"
            parts.append(
                PartSpec(
                    part_id=bal_id,
                    name=f"Floor {f_num} Front Balcony Deck",
                    role="balcony",
                    shape_type="box_solid",
                    params={"width_mm": w_mm * 0.52, "length_mm": 1200.0, "depth_mm": 160.0},
                    origin_mm=[ox, oy - d_mm / 2.0 - 720.0, oz],
                    material="Structural Steel A36",
                    appearance=_mat("Structural Steel A36")["fusion_appearance"],
                    color_rgb=[245, 158, 11],
                    visible=vis.get(bal_id, True),
                )
            )

    if stacked:
        z_roof = floors * (slab_t + h_mm + exp * 900.0) + 12.0
        parts.append(
            PartSpec(
                part_id="99_roof_structure",
                name="Pitched Gable Roof",
                role="roof",
                shape_type="house_roof",
                params={"width_mm": w_mm + 800.0, "depth_mm": d_mm + 800.0, "roof_style": "gable", "pitch_h_mm": 1700.0},
                origin_mm=[0.0, 0.0, z_roof],
                material="Structural Steel A36",
                appearance=_mat("Structural Steel A36")["fusion_appearance"],
                color_rgb=[71, 85, 105],
                visible=vis.get("99_roof_structure", True),
            )
        )

    concrete_m3 = round((total_m2 * 0.18) + (floors * 2.0 * (width_m + depth_m) * float(d.get("wall_thickness_m", 0.20)) * 0.45), 2)
    steel_tons = round(concrete_m3 * 0.095, 2)

    d["width_m"] = width_m
    d["depth_m"] = depth_m
    d["total_built_up_area_m2"] = round(total_m2, 2)
    d["estimated_concrete_m3"] = concrete_m3
    d["estimated_steel_tons"] = steel_tons
    d["room_schedule"] = room_schedule

    driver_schema = [
        DriverField(key="floors", label="Floors", min=1, max=8, step=1, default=2, unit="floors"),
        DriverField(key="total_built_up_area_sqft", label="Built-Up Area", min=600, max=12000, step=100, default=1800, unit="sqft"),
        DriverField(key="bedrooms", label="Bedrooms", min=1, max=6, step=1, default=2, unit="BR"),
        DriverField(key="washrooms", label="Washrooms", min=1, max=6, step=1, default=2, unit="WC"),
    ]

    mode_lbl = "Stacked 3D Building" if stacked else "Separate Unstacked Floors (Z=0)"
    return AssemblySpec(
        assembly_id="civil_floorplan",
        title=f"{floors}-Floor House ({total_sqft:.0f} sq.ft, {bedrooms}BR/{washrooms}WR) — {mode_lbl}",
        department="Civil",
        description="Architectural floor-by-floor 3D building with room partitions and built-up area solver.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=[],
    )
