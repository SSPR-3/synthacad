"""Detailed Macro-Object Builders: Architectural House, Automobile, and Motorcycle."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional

from .assembly_schema import AssemblySpec, DriverField, JointSpec, PartSpec
from .config import MATERIAL_CATALOG


def _mat(name: str) -> Dict[str, Any]:
    return MATERIAL_CATALOG.get(name, MATERIAL_CATALOG["Aluminum 6061-T6"])


def build_macro_house(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d: Dict[str, Any] = {
        "stories": 2,
        "width_m": 8.0,
        "depth_m": 6.0,
        "floor_height_m": 3.0,
        "roof_style": "gable",
        "front_door": True,
        "back_door": True,
        "windows_per_wall": 2,
        "balcony": True,
        "porch_pillars": True,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    stories = max(1, min(4, int(d["stories"])))
    w_mm = float(d["width_m"]) * 1000.0
    d_mm = float(d["depth_m"]) * 1000.0
    h_mm = float(d["floor_height_m"]) * 1000.0
    roof_style = str(d.get("roof_style", "gable")).lower()
    front_door = bool(d.get("front_door", True))
    back_door = bool(d.get("back_door", True))
    wins = max(0, min(4, int(d.get("windows_per_wall", 2))))
    balcony = bool(d.get("balcony", True)) and stories >= 2
    porch_pillars = bool(d.get("porch_pillars", True))
    exp = max(0.0, min(1.0, float(explode_factor)))

    plinth_h = 300.0
    slab_t = 220.0
    wall_t = 250.0
    total_wall_z_top = plinth_h + stories * (slab_t + h_mm)

    parts: List[PartSpec] = [
        PartSpec(
            part_id="01_foundation_plinth",
            name="Concrete Foundation Plinth",
            role="foundation",
            shape_type="box_solid",
            params={"width_mm": w_mm + 800.0, "length_mm": d_mm + 800.0, "depth_mm": plinth_h},
            origin_mm=[0.0, 0.0, 0.0],
            material="Architectural Concrete",
            appearance=_mat("Architectural Concrete")["fusion_appearance"],
            color_rgb=[100, 116, 139],
            visible=vis.get("01_foundation_plinth", True),
        )
    ]
    joints: List[JointSpec] = []

    for s in range(stories):
        z_slab = plinth_h + s * (slab_t + h_mm) + exp * (s * 800.0 + 250.0)
        z_wall = z_slab + slab_t + 2.0
        slab_id = f"02_slab_L{s + 1}"
        wall_id = f"03_walls_L{s + 1}"
        parts.append(
            PartSpec(
                part_id=slab_id,
                name=f"Level {s + 1} Concrete Floor Slab",
                role="slab",
                shape_type="box_solid",
                params={"width_mm": w_mm + 200.0, "length_mm": d_mm + 200.0, "depth_mm": slab_t},
                origin_mm=[0.0, 0.0, z_slab],
                material="Architectural Concrete",
                appearance=_mat("Architectural Concrete")["fusion_appearance"],
                color_rgb=[148, 163, 184],
                visible=vis.get(slab_id, True),
            )
        )
        parts.append(
            PartSpec(
                part_id=wall_id,
                name=f"Level {s + 1} Perimeter Walls (Cut Doors/Windows)",
                role="walls",
                shape_type="house_wall_shell",
                params={
                    "width_mm": w_mm,
                    "depth_mm": d_mm,
                    "height_mm": h_mm,
                    "wall_t_mm": wall_t,
                    "front_door": front_door and (s == 0),
                    "back_door": back_door and (s == 0),
                    "windows_per_wall": wins,
                },
                origin_mm=[0.0, 0.0, z_wall],
                material="Architectural Concrete",
                appearance=_mat("Architectural Concrete")["fusion_appearance"],
                color_rgb=[226, 232, 240],
                visible=vis.get(wall_id, True),
            )
        )
        if wins > 0:
            win_id = f"04_glass_windows_L{s + 1}"
            parts.append(
                PartSpec(
                    part_id=win_id,
                    name=f"Level {s + 1} Glazed Glass Windows ({wins * 4}x)",
                    role="glazing",
                    shape_type="house_window_panes",
                    params={
                        "width_mm": w_mm,
                        "depth_mm": d_mm,
                        "height_mm": h_mm,
                        "wall_t_mm": wall_t,
                        "front_door": front_door and (s == 0),
                        "back_door": back_door and (s == 0),
                        "windows_per_wall": wins,
                    },
                    origin_mm=[0.0, 0.0, z_wall],
                    material="Architectural Glass",
                    appearance=_mat("Architectural Glass")["fusion_appearance"],
                    color_rgb=[56, 189, 248],
                    visible=vis.get(win_id, True),
                )
            )
        if s == 0 and (front_door or back_door):
            parts.append(
                PartSpec(
                    part_id="05_entry_doors",
                    name=f"Entry Doors ({'Front' if front_door else ''}{'+' if front_door and back_door else ''}{'Back' if back_door else ''})",
                    role="doors",
                    shape_type="house_door_panels",
                    params={
                        "width_mm": w_mm,
                        "depth_mm": d_mm,
                        "wall_t_mm": wall_t,
                        "front_door": front_door,
                        "back_door": back_door,
                    },
                    origin_mm=[0.0, 0.0, z_wall],
                    material="Copper C110",
                    appearance=_mat("Copper C110")["fusion_appearance"],
                    color_rgb=[217, 119, 6],
                    visible=vis.get("05_entry_doors", True),
                )
            )

    if balcony:
        z_bal = plinth_h + (slab_t + h_mm) + exp * 1200.0
        parts.append(
            PartSpec(
                part_id="06_upper_balcony",
                name="Level 2 Cantilever Balcony & Rail",
                role="balcony",
                shape_type="box_solid",
                params={"width_mm": w_mm * 0.55, "length_mm": 1300.0, "depth_mm": 180.0},
                origin_mm=[0.0, -d_mm / 2.0 - 760.0, z_bal],
                material="Structural Steel A36",
                appearance=_mat("Structural Steel A36")["fusion_appearance"],
                color_rgb=[245, 158, 11],
                visible=vis.get("06_upper_balcony", True),
            )
        )

    if porch_pillars:
        parts.append(
            PartSpec(
                part_id="07_porch_pillars",
                name="Twin Front Porch Columns",
                role="pillars",
                shape_type="grid_box_array",
                params={
                    "nx": 2,
                    "ny": 1,
                    "dx_mm": 2200.0,
                    "dy_mm": 0.0,
                    "box_w": 260.0,
                    "box_l": 260.0,
                    "box_h": h_mm,
                },
                origin_mm=[0.0, -d_mm / 2.0 - 520.0, plinth_h + exp * 400.0],
                material="Architectural Concrete",
                appearance=_mat("Architectural Concrete")["fusion_appearance"],
                color_rgb=[203, 213, 225],
                visible=vis.get("07_porch_pillars", True),
            )
        )

    z_roof = total_wall_z_top + stories * 6.0 + exp * (stories * 1100.0 + 700.0)
    parts.append(
        PartSpec(
            part_id="08_roof_structure",
            name=f"{roof_style.title()} Architectural Roof",
            role="roof",
            shape_type="house_roof",
            params={"width_mm": w_mm + 900.0, "depth_mm": d_mm + 900.0, "roof_style": roof_style, "pitch_h_mm": 1800.0},
            origin_mm=[0.0, 0.0, z_roof],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[71, 85, 105],
            visible=vis.get("08_roof_structure", True),
        )
    )

    driver_schema = [
        DriverField(key="stories", label="Stories", min=1, max=4, step=1, default=2, unit="floors"),
        DriverField(key="width_m", label="House Width", min=6, max=16, step=0.5, default=8.0, unit="m"),
        DriverField(key="depth_m", label="House Depth", min=5, max=12, step=0.5, default=6.0, unit="m"),
        DriverField(key="windows_per_wall", label="Windows / Wall", min=0, max=4, step=1, default=2, unit="win"),
    ]
    return AssemblySpec(
        assembly_id="macro_house",
        title=f"{stories}-Story {roof_style.title()}-Roof House ({w_mm/1000:.1f}x{d_mm/1000:.1f}m)",
        department="Architecture",
        description="Parametric multi-story house with boolean door/window cutouts, glazing, balcony, and roof.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_macro_car(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d: Dict[str, Any] = {
        "body_style": "coupe",
        "wheelbase_mm": 2700.0,
        "track_width_mm": 1620.0,
        "ground_clearance_mm": 160.0,
        "wheel_diameter_mm": 660.0,
        "spoke_count": 5,
        "rear_spoiler": True,
        "sunroof": True,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    style = str(d.get("body_style", "coupe")).lower()
    wb = float(d["wheelbase_mm"])
    track = float(d["track_width_mm"])
    clr = float(d["ground_clearance_mm"])
    wd = float(d["wheel_diameter_mm"])
    spokes = max(3, min(10, int(d.get("spoke_count", 5))))
    spoiler = bool(d.get("rear_spoiler", True))
    exp = max(0.0, min(1.0, float(explode_factor)))

    total_len = wb + 1500.0
    body_w = track + 120.0
    belt_h = 560.0 if style != "suv" else 740.0
    cabin_h = 420.0 if style == "coupe" else (480.0 if style == "sedan" else 560.0)
    wheel_r = wd / 2.0
    tire_w = 235.0
    arch_r = wheel_r + 35.0

    parts: List[PartSpec] = [
        PartSpec(
            part_id="01_aerodynamic_body",
            name=f"{style.upper()} Sculpted Body Shell (Wheel-Arch Cutouts)",
            role="body",
            shape_type="car_body_shell",
            params={
                "length_mm": total_len,
                "width_mm": body_w,
                "height_mm": belt_h,
                "wheelbase_mm": wb,
                "arch_radius_mm": arch_r,
                "clearance_mm": clr,
                "wheel_z_mm": wheel_r,
            },
            origin_mm=[0.0, 0.0, clr + exp * 250.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("01_aerodynamic_body", True),
        ),
        PartSpec(
            part_id="02_cabin_greenhouse",
            name="Tapered Glazed Cabin Greenhouse",
            role="cabin",
            shape_type="car_cabin_glass",
            params={
                "length_mm": total_len * 0.48,
                "width_mm": body_w * 0.80,
                "height_mm": cabin_h,
                "body_style": style,
            },
            origin_mm=[-total_len * 0.04, 0.0, clr + belt_h + 2.0 + exp * 520.0],
            material="Architectural Glass",
            appearance=_mat("Architectural Glass")["fusion_appearance"],
            color_rgb=[130, 195, 235],
            visible=vis.get("02_cabin_greenhouse", True),
        ),
    ]

    joints: List[JointSpec] = []
    wheel_coords = [
        ("03_wheel_fl", "Front Left Wheel", wb / 2.0, -track / 2.0),
        ("04_wheel_fr", "Front Right Wheel", wb / 2.0, track / 2.0),
        ("05_wheel_rl", "Rear Left Wheel", -wb / 2.0, -track / 2.0),
        ("06_wheel_rr", "Rear Right Wheel", -wb / 2.0, track / 2.0),
    ]
    for wid, wname, wx, wy in wheel_coords:
        wy_exp = wy + (math.copysign(320.0, wy) * exp)
        parts.append(
            PartSpec(
                part_id=wid,
                name=f"{wname} ({spokes}-Spoke)",
                role="wheel",
                shape_type="spoked_wheel",
                params={"outer_dia_mm": wd, "width_mm": tire_w, "spokes": spokes},
                origin_mm=[wx, wy_exp, wheel_r],
                rotation_deg=[0.0, float(drive_angle_deg), 0.0],
                material="Matte Rubber",
                appearance=_mat("Matte Rubber")["fusion_appearance"],
                color_rgb=[38, 42, 50],
                visible=vis.get(wid, True),
            )
        )
        joints.append(
            JointSpec(
                joint_id=f"j_{wid}",
                parent_part_id="01_aerodynamic_body",
                child_part_id=wid,
                joint_type="revolute",
                axis=[0.0, 1.0, 0.0],
                drive_angle_deg=drive_angle_deg,
            )
        )

    if spoiler:
        parts.append(
            PartSpec(
                part_id="07_rear_spoiler",
                name="Aerodynamic Rear Spoiler Wing",
                role="spoiler",
                shape_type="car_spoiler",
                params={"wing_span_mm": body_w * 0.92, "chord_mm": 220.0, "pylon_h_mm": 130.0},
                origin_mm=[-total_len / 2.0 + 180.0, 0.0, clr + belt_h + 2.0 + exp * 680.0],
                material="Structural Steel A36",
                appearance=_mat("Structural Steel A36")["fusion_appearance"],
                color_rgb=[245, 158, 11],
                visible=vis.get("07_rear_spoiler", True),
            )
        )

    driver_schema = [
        DriverField(key="wheelbase_mm", label="Wheelbase", min=2200, max=3200, step=50, default=2700, unit="mm"),
        DriverField(key="track_width_mm", label="Track Width", min=1400, max=1900, step=20, default=1620, unit="mm"),
        DriverField(key="ground_clearance_mm", label="Ride Height", min=110, max=260, step=10, default=160, unit="mm"),
        DriverField(key="wheel_diameter_mm", label="Wheel Ø", min=560, max=760, step=10, default=660, unit="mm"),
        DriverField(key="spoke_count", label="Wheel Spokes", min=3, max=10, step=1, default=5, unit="pcs"),
    ]
    return AssemblySpec(
        assembly_id="macro_car",
        title=f"{style.title()} Automobile (WB {wb:.0f}mm, {spokes}-Spoke{', Spoiler' if spoiler else ''})",
        department="Automotive",
        description="Sculpted vehicle body with boolean wheel arches, glass cabin, 4 spinning wheels, and spoiler.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_macro_bike(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d: Dict[str, Any] = {
        "bike_type": "sport_moto",
        "wheelbase_mm": 1440.0,
        "wheel_diameter_mm": 640.0,
        "rake_angle_deg": 25.0,
        "frame_tube_dia_mm": 38.0,
        "handlebar_width_mm": 740.0,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    btype = str(d.get("bike_type", "sport_moto")).lower()
    wb = float(d["wheelbase_mm"])
    wd = float(d["wheel_diameter_mm"])
    rake = float(d["rake_angle_deg"])
    tube_d = float(d["frame_tube_dia_mm"])
    hb_w = float(d["handlebar_width_mm"])
    exp = max(0.0, min(1.0, float(explode_factor)))

    wr = wd / 2.0
    tire_w = 150.0 if "moto" in btype or "cruiser" in btype else 42.0
    fork_len = wr + 360.0
    head_x = wb / 2.0 - fork_len * math.sin(math.radians(rake))
    head_z = wr + fork_len * math.cos(math.radians(rake))

    parts: List[PartSpec] = [
        PartSpec(
            part_id="01_tubular_frame",
            name=f"Tubular Space Frame ({btype.replace('_', ' ').title()})",
            role="frame",
            shape_type="bike_tubular_frame",
            params={
                "wheelbase_mm": wb,
                "wheel_r_mm": wr,
                "head_x_mm": head_x,
                "head_z_mm": head_z,
                "tube_dia_mm": tube_d,
            },
            origin_mm=[0.0, 0.0, exp * 180.0],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("01_tubular_frame", True),
        ),
        PartSpec(
            part_id="02_front_fork_bars",
            name=f"Telescopic Fork & Handlebars ({rake:.0f}° Rake)",
            role="fork",
            shape_type="bike_fork_assembly",
            params={
                "fork_len_mm": fork_len,
                "rake_angle_deg": rake,
                "wheel_x_mm": wb / 2.0,
                "wheel_r_mm": wr,
                "handlebar_w_mm": hb_w,
                "tire_w_mm": tire_w,
            },
            origin_mm=[0.0, 0.0, exp * 320.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("02_front_fork_bars", True),
        ),
        PartSpec(
            part_id="03_tank_saddle",
            name="Sculpted Tank & Rider Saddle",
            role="saddle",
            shape_type="box_solid",
            params={"width_mm": wb * 0.44, "length_mm": 220.0, "depth_mm": 130.0},
            origin_mm=[-wb * 0.04, 0.0, head_z + 25.0 + exp * 460.0],
            material="Copper C110",
            appearance=_mat("Copper C110")["fusion_appearance"],
            color_rgb=[217, 119, 6],
            visible=vis.get("03_tank_saddle", True),
        ),
        PartSpec(
            part_id="04_front_wheel",
            name="Front Spoked Wheel & Brake Rotor",
            role="wheel",
            shape_type="spoked_wheel",
            params={"outer_dia_mm": wd, "width_mm": tire_w, "spokes": 6},
            origin_mm=[wb / 2.0 + exp * 200.0, 0.0, wr],
            rotation_deg=[0.0, float(drive_angle_deg), 0.0],
            material="Matte Rubber",
            appearance=_mat("Matte Rubber")["fusion_appearance"],
            color_rgb=[38, 42, 50],
            visible=vis.get("04_front_wheel", True),
        ),
        PartSpec(
            part_id="05_rear_wheel",
            name="Rear Drive Wheel & Sprocket",
            role="wheel",
            shape_type="spoked_wheel",
            params={"outer_dia_mm": wd, "width_mm": tire_w * 1.15, "spokes": 6},
            origin_mm=[-wb / 2.0 - exp * 200.0, 0.0, wr],
            rotation_deg=[0.0, float(drive_angle_deg), 0.0],
            material="Matte Rubber",
            appearance=_mat("Matte Rubber")["fusion_appearance"],
            color_rgb=[38, 42, 50],
            visible=vis.get("05_rear_wheel", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_front_wheel", parent_part_id="02_front_fork_bars", child_part_id="04_front_wheel", joint_type="revolute", axis=[0.0, 1.0, 0.0], drive_angle_deg=drive_angle_deg),
        JointSpec(joint_id="j_rear_wheel", parent_part_id="01_tubular_frame", child_part_id="05_rear_wheel", joint_type="revolute", axis=[0.0, 1.0, 0.0], drive_angle_deg=drive_angle_deg),
    ]
    driver_schema = [
        DriverField(key="wheelbase_mm", label="Wheelbase", min=1100, max=1750, step=20, default=1440, unit="mm"),
        DriverField(key="wheel_diameter_mm", label="Wheel Ø", min=520, max=720, step=10, default=640, unit="mm"),
        DriverField(key="rake_angle_deg", label="Fork Rake", min=18, max=38, step=1, default=25, unit="°"),
        DriverField(key="handlebar_width_mm", label="Handlebar Width", min=560, max=900, step=20, default=740, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="macro_bike",
        title=f"{btype.replace('_', ' ').title()} (WB {wb:.0f}mm, {rake:.0f}° Rake)",
        department="Automotive",
        description="Tubular frame two-wheeler with angled telescopic fork, handlebars, tank/saddle, and spinning wheels.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


MACRO_BUILDERS: Dict[str, Callable[..., AssemblySpec]] = {
    "macro_house": build_macro_house,
    "macro_car": build_macro_car,
    "macro_bike": build_macro_bike,
}


def resolve_macro_object(
    macro_id: str,
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    builder = MACRO_BUILDERS.get(macro_id, build_macro_house)
    return builder(
        drivers=drivers,
        part_overrides=part_overrides,
        explode_factor=explode_factor,
        drive_angle_deg=drive_angle_deg,
        visibility=visibility,
    )


def list_macro_metadata() -> List[Dict[str, Any]]:
    items = []
    for mid, fn in MACRO_BUILDERS.items():
        spec = fn()
        items.append({
            "macro_id": spec.assembly_id,
            "title": spec.title,
            "department": spec.department,
            "description": spec.description,
            "master_drivers": spec.master_drivers,
            "driver_schema": [f.model_dump() for f in spec.driver_schema],
        })
    return items
