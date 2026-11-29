"""12-Department Coupled Engineering Assembly Catalog & Parametric Propagators."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional

from .aero_physics import (
    compute_propulsor_physics,
    compute_rocket_aerodynamics,
    compute_wing_aerodynamics,
)
from .assembly_schema import (
    AssemblySpec,
    DriverField,
    JointSpec,
    PartSpec,
    StandardHardwareSpec,
    _select_iso_bolt_size,
)
from .config import MATERIAL_CATALOG


def _mat(name: str) -> Dict[str, Any]:
    return MATERIAL_CATALOG.get(name, MATERIAL_CATALOG["Aluminum 6061-T6"])


def build_flanged_shaft_coupling(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "shaft_diameter_mm": 30.0,
        "shaft_length_mm": 110.0,
        "flange_od_mm": 130.0,
        "flange_thickness_mm": 14.0,
        "bolt_count": 6,
        "fillet_mm": 2.0,
        "clearance_mm": 0.2,
    }
    if drivers:
        d.update(drivers)
    ov = part_overrides or {}
    vis = visibility or {}

    shaft_d = float(d["shaft_diameter_mm"])
    shaft_len = float(ov.get("01_drive_shaft", {}).get("length_mm", d["shaft_length_mm"]))
    flange_od = float(d["flange_od_mm"])
    t1 = float(ov.get("02_flange_left", {}).get("depth_mm", d["flange_thickness_mm"]))
    t2 = float(ov.get("03_flange_right", {}).get("depth_mm", d["flange_thickness_mm"]))
    bolt_count = max(2, min(16, int(d["bolt_count"])))
    fillet = float(ov.get("02_flange_left", {}).get("fillet_mm", d["fillet_mm"]))
    bore_d = round(shaft_d + float(d["clearance_mm"]), 2)

    iso_bolt = _select_iso_bolt_size(flange_od, bore_d, bolt_count)
    pcd_mm = round((flange_od + bore_d) / 2.0, 2)
    bolt_len = max(16.0, float(math.ceil((t1 + t2 + iso_bolt["nominal_mm"] * 1.1) / 5.0) * 5))
    exp = max(0.0, min(1.0, float(explode_factor)))

    z_left = -t1 - exp * 25.0
    z_right = 0.0 + exp * 25.0
    z_shaft = -shaft_len / 2.0 - exp * 55.0
    z_bolts = -t1 - exp * 48.0
    z_nuts = t2 + exp * 48.0

    parts = [
        PartSpec(
            part_id="01_drive_shaft",
            name="Precision Drive Shaft (ISO h6)",
            role="shaft",
            shape_type="cylinder",
            params={"diameter_mm": shaft_d, "length_mm": shaft_len},
            origin_mm=[0.0, 0.0, z_shaft],
            rotation_deg=[0.0, 0.0, drive_angle_deg],
            explode_offset_mm=[0.0, 0.0, -55.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[148, 163, 184],
            visible=vis.get("01_drive_shaft", True),
            editable_fields=["length_mm"],
        ),
        PartSpec(
            part_id="02_flange_left",
            name="Drive Flange Left (ISO H7 Bore)",
            role="flange",
            shape_type="circular_flange",
            params={
                "width_mm": flange_od,
                "length_mm": flange_od,
                "depth_mm": t1,
                "center_bore": bore_d,
                "bolt_count": bolt_count,
                "bolt_hole_mm": iso_bolt["clearance_mm"],
                "pcd_mm": pcd_mm,
                "fillet_mm": fillet,
            },
            origin_mm=[0.0, 0.0, z_left],
            rotation_deg=[0.0, 0.0, drive_angle_deg],
            explode_offset_mm=[0.0, 0.0, -25.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("02_flange_left", True),
            editable_fields=["depth_mm", "fillet_mm"],
        ),
        PartSpec(
            part_id="03_flange_right",
            name="Driven Flange Right (ISO H7 Bore)",
            role="flange",
            shape_type="circular_flange",
            params={
                "width_mm": flange_od,
                "length_mm": flange_od,
                "depth_mm": t2,
                "center_bore": bore_d,
                "bolt_count": bolt_count,
                "bolt_hole_mm": iso_bolt["clearance_mm"],
                "pcd_mm": pcd_mm,
                "fillet_mm": fillet,
            },
            origin_mm=[0.0, 0.0, z_right],
            rotation_deg=[0.0, 0.0, drive_angle_deg],
            explode_offset_mm=[0.0, 0.0, 25.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[16, 185, 129],
            visible=vis.get("03_flange_right", True),
            editable_fields=["depth_mm", "fillet_mm"],
        ),
        PartSpec(
            part_id="04_fastener_ring",
            name=f"ISO 4762 SHCS Bolt Array ({bolt_count}x {iso_bolt['size']})",
            role="fastener_array",
            shape_type="bolt_circle_array",
            params={
                "bolt_count": bolt_count,
                "pcd_mm": pcd_mm,
                "nominal_mm": iso_bolt["nominal_mm"],
                "length_mm": bolt_len,
            },
            origin_mm=[0.0, 0.0, z_bolts],
            rotation_deg=[0.0, 0.0, drive_angle_deg],
            explode_offset_mm=[0.0, 0.0, -48.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("04_fastener_ring", True),
            standard_part=StandardHardwareSpec(
                family="SocketHeadCapScrew", standard="iso4762", size=iso_bolt["size"], length_mm=bolt_len
            ),
        ),
        PartSpec(
            part_id="05_hex_nuts",
            name=f"ISO 4032 Hex Nut Array ({bolt_count}x {iso_bolt['size']})",
            role="nut_array",
            shape_type="nut_circle_array",
            params={"bolt_count": bolt_count, "pcd_mm": pcd_mm, "nominal_mm": iso_bolt["nominal_mm"]},
            origin_mm=[0.0, 0.0, z_nuts],
            rotation_deg=[0.0, 0.0, drive_angle_deg],
            explode_offset_mm=[0.0, 0.0, 48.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[217, 119, 6],
            visible=vis.get("05_hex_nuts", True),
            standard_part=StandardHardwareSpec(
                family="HexNut", standard="iso4032", size=iso_bolt["size"], length_mm=iso_bolt["nominal_mm"]
            ),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_shaft_flange_l", parent_part_id="01_drive_shaft", child_part_id="02_flange_left", joint_type="revolute", drive_angle_deg=drive_angle_deg),
        JointSpec(joint_id="j_flange_mate", parent_part_id="02_flange_left", child_part_id="03_flange_right", joint_type="rigid"),
        JointSpec(joint_id="j_flange_bolts", parent_part_id="02_flange_left", child_part_id="04_fastener_ring", joint_type="rigid"),
        JointSpec(joint_id="j_flange_nuts", parent_part_id="03_flange_right", child_part_id="05_hex_nuts", joint_type="rigid"),
    ]
    driver_schema = [
        DriverField(key="shaft_diameter_mm", label="Master Shaft Ø", min=10, max=60, step=1, default=30, unit="mm"),
        DriverField(key="flange_od_mm", label="Flange OD", min=70, max=260, step=5, default=130, unit="mm"),
        DriverField(key="flange_thickness_mm", label="Flange Thickness", min=6, max=40, step=1, default=14, unit="mm"),
        DriverField(key="bolt_count", label="Bolt Count (PCD)", min=2, max=16, step=1, default=6, unit="pcs"),
    ]
    return AssemblySpec(
        assembly_id="flanged_shaft_coupling",
        title=f"Coupled {bolt_count}-Bolt Flanged Shaft Coupling (Ø{shaft_d:.0f}mm)",
        department="Mechanical",
        description="Twin-flange shaft coupling with ISO 4762 fasteners, ISO 4032 nuts, and auto-sized PCD.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_planetary_gear_train(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "module_mm": 2.0,
        "sun_teeth": 16,
        "planet_teeth": 12,
        "gear_thickness_mm": 12.0,
        "shaft_diameter_mm": 10.0,
    }
    if drivers:
        d.update(drivers)
    ov = part_overrides or {}
    vis = visibility or {}

    m = float(d["module_mm"])
    z_sun = max(10, min(32, int(d["sun_teeth"])))
    z_pln = max(8, min(24, int(d["planet_teeth"])))
    thk = float(ov.get("02_sun_gear", {}).get("thickness_mm", d["gear_thickness_mm"]))
    shaft_d = min(m * z_sun * 0.55, float(d["shaft_diameter_mm"]))
    exp = max(0.0, min(1.0, float(explode_factor)))

    sun_rot = float(drive_angle_deg)
    # Center distance with 0.65mm backlash
    center_dist = m * (z_sun + z_pln) / 2.0 + 0.65
    ring_id = 2.0 * (center_dist + m * z_pln / 2.0 + m * 1.2)
    ring_od = ring_id + 14.0
    carrier_t = 6.0

    parts = [
        PartSpec(
            part_id="01_carrier_plate",
            name="Planetary Carrier Baseplate",
            role="housing",
            shape_type="circular_flange",
            params={
                "width_mm": ring_od,
                "length_mm": ring_od,
                "depth_mm": carrier_t,
                "center_bore": shaft_d + 0.4,
                "bolt_count": 3,
                "bolt_hole_mm": 6.2,
                "pcd_mm": center_dist * 2.0,
                "fillet_mm": 1.0,
            },
            origin_mm=[0.0, 0.0, -carrier_t - exp * 22.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[71, 85, 105],
            visible=vis.get("01_carrier_plate", True),
            editable_fields=["depth_mm"],
        ),
        PartSpec(
            part_id="02_sun_gear",
            name=f"Sun Spur Gear (Z={z_sun}, m={m})",
            role="gear",
            shape_type="spur_gear",
            params={"module_mm": m, "tooth_count": z_sun, "thickness_mm": thk, "bore_mm": shaft_d + 0.2},
            origin_mm=[0.0, 0.0, 0.0 + exp * 12.0],
            rotation_deg=[0.0, 0.0, sun_rot],
            material="Copper C110",
            appearance=_mat("Copper C110")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("02_sun_gear", True),
            editable_fields=["thickness_mm"],
        ),
        PartSpec(
            part_id="03_outer_ring_housing",
            name="Outer Annular Housing Shroud",
            role="housing",
            shape_type="hollow_ring",
            params={"od_mm": ring_od, "id_mm": ring_id, "height_mm": thk + 2.0},
            origin_mm=[0.0, 0.0, 0.0 + exp * 35.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("03_outer_ring_housing", True),
        ),
        PartSpec(
            part_id="04_input_shaft",
            name="Central Sun Input Shaft",
            role="shaft",
            shape_type="cylinder",
            params={"diameter_mm": shaft_d, "length_mm": thk + 34.0},
            origin_mm=[0.0, 0.0, -14.0 - exp * 42.0],
            rotation_deg=[0.0, 0.0, sun_rot],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[148, 163, 184],
            visible=vis.get("04_input_shaft", True),
        ),
    ]

    for idx in range(3):
        ang = 2.0 * math.pi * idx / 3.0
        px = center_dist * math.cos(ang)
        py = center_dist * math.sin(ang)
        pid = f"05_planet_gear_{idx + 1}"
        # Exact epicyclic tooth meshing phase at planet azimuth ang
        p_phase = -sun_rot * (z_sun / z_pln) + math.degrees(ang) * (1.0 + z_sun / z_pln) + (180.0 / z_pln)
        parts.append(
            PartSpec(
                part_id=pid,
                name=f"Planet Gear #{idx + 1} (Z={z_pln})",
                role="gear",
                shape_type="spur_gear",
                params={"module_mm": m, "tooth_count": z_pln, "thickness_mm": thk, "bore_mm": 6.2},
                origin_mm=[px, py, exp * 20.0],
                rotation_deg=[0.0, 0.0, p_phase],
                material="Aluminum 6061-T6",
                appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
                color_rgb=[16, 185, 129],
                visible=vis.get(pid, True),
            )
        )

    planet_rot = -sun_rot * (z_sun / z_pln) + (180.0 / z_pln)

    joints = [
        JointSpec(joint_id="j_sun_shaft", parent_part_id="04_input_shaft", child_part_id="02_sun_gear", joint_type="revolute", drive_angle_deg=sun_rot),
        JointSpec(joint_id="j_carrier_ring", parent_part_id="01_carrier_plate", child_part_id="03_outer_ring_housing", joint_type="rigid"),
        JointSpec(joint_id="j_planet_1", parent_part_id="01_carrier_plate", child_part_id="05_planet_gear_1", joint_type="revolute", drive_angle_deg=planet_rot),
        JointSpec(joint_id="j_planet_2", parent_part_id="01_carrier_plate", child_part_id="05_planet_gear_2", joint_type="revolute", drive_angle_deg=planet_rot),
        JointSpec(joint_id="j_planet_3", parent_part_id="01_carrier_plate", child_part_id="05_planet_gear_3", joint_type="revolute", drive_angle_deg=planet_rot),
    ]
    driver_schema = [
        DriverField(key="module_mm", label="Gear Module", min=1.5, max=4.0, step=0.5, default=2.0, unit="mm"),
        DriverField(key="sun_teeth", label="Sun Teeth", min=12, max=28, step=2, default=16, unit="T"),
        DriverField(key="planet_teeth", label="Planet Teeth", min=10, max=20, step=2, default=12, unit="T"),
        DriverField(key="gear_thickness_mm", label="Gear Face Width", min=6, max=28, step=2, default=12, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="planetary_gear_train",
        title=f"Epicyclic Planetary Gear Train ({z_sun}T Sun / 3x{z_pln}T Planets)",
        department="Mechanical",
        description="Meshed involute spur gear system with inverse planetary kinematics.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_piston_crank_slider(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "bore_mm": 64.0,
        "stroke_mm": 48.0,
        "rod_length_mm": 88.0,
        "piston_height_mm": 38.0,
    }
    if drivers:
        d.update(drivers)
    ov = part_overrides or {}
    vis = visibility or {}

    bore = float(d["bore_mm"])
    stroke = float(d["stroke_mm"])
    crank_r = stroke / 2.0
    rod_l = max(crank_r * 2.4, float(d["rod_length_mm"]))
    piston_h = float(ov.get("02_piston_head", {}).get("height_mm", d["piston_height_mm"]))
    exp = max(0.0, min(1.0, float(explode_factor)))

    theta = math.radians(drive_angle_deg)
    # Slider-crank exact vertical kinematics
    pin_x = crank_r * math.sin(theta)
    pin_z = crank_r * math.cos(theta)
    piston_z = pin_z + math.sqrt(max(1.0, rod_l ** 2 - pin_x ** 2))
    dx_rod = -pin_x
    dz_rod = max(12.0, (piston_z - 2.6) - pin_z)
    rod_eff_len = math.hypot(dx_rod, dz_rod)
    rod_tilt_deg = math.degrees(math.atan2(dx_rod, dz_rod))

    sleeve_z_min = rod_l - crank_r - 2.0
    sleeve_h = stroke + piston_h + 10.0
    crank_disc_d = stroke + 26.0

    parts = [
        PartSpec(
            part_id="01_cylinder_sleeve",
            name=f"Honed Cylinder Liner (Ø{bore:.0f}mm Bore)",
            role="housing",
            shape_type="hollow_ring",
            params={"od_mm": bore + 16.0, "id_mm": bore, "height_mm": sleeve_h},
            origin_mm=[0.0, 0.0, sleeve_z_min + exp * 40.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("01_cylinder_sleeve", True),
        ),
        PartSpec(
            part_id="02_piston_head",
            name="Forged Aluminum Piston Crown",
            role="piston",
            shape_type="cylinder",
            params={"diameter_mm": bore - 0.6, "length_mm": piston_h},
            origin_mm=[0.0, 0.0, piston_z + exp * 18.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("02_piston_head", True),
            editable_fields=["length_mm"],
        ),
        PartSpec(
            part_id="03_connecting_rod",
            name=f"Forged Connecting Rod (L={rod_l:.0f}mm)",
            role="rod",
            shape_type="box_solid",
            params={"width_mm": 12.0, "length_mm": 10.0, "depth_mm": rod_eff_len},
            origin_mm=[pin_x, 0.0 - exp * 25.0, pin_z],
            rotation_deg=[0.0, rod_tilt_deg, 0.0],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[16, 185, 129],
            visible=vis.get("03_connecting_rod", True),
        ),
        PartSpec(
            part_id="04_crank_web",
            name="Counterweighted Crankshaft Web",
            role="crank",
            shape_type="cylinder",
            params={"diameter_mm": crank_disc_d, "length_mm": 14.0},
            origin_mm=[0.0, -14.0 - exp * 45.0, 0.0],
            rotation_deg=[90.0, 0.0, 0.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[148, 163, 184],
            visible=vis.get("04_crank_web", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_crank_rev", parent_part_id="01_cylinder_sleeve", child_part_id="04_crank_web", joint_type="revolute", axis=[0.0, 1.0, 0.0], drive_angle_deg=drive_angle_deg),
        JointSpec(joint_id="j_piston_slide", parent_part_id="01_cylinder_sleeve", child_part_id="02_piston_head", joint_type="slider", axis=[0.0, 0.0, 1.0], drive_offset_mm=piston_z),
    ]
    driver_schema = [
        DriverField(key="bore_mm", label="Cylinder Bore", min=40, max=110, step=2, default=64, unit="mm"),
        DriverField(key="stroke_mm", label="Crank Stroke", min=28, max=80, step=2, default=48, unit="mm"),
        DriverField(key="rod_length_mm", label="Con-Rod Length", min=70, max=150, step=2, default=88, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="piston_crank_slider",
        title=f"Slider-Crank Piston Assembly (Ø{bore:.0f}x{stroke:.0f}mm)",
        department="Mechanical",
        description="Single-cylinder crank-rod-piston mechanism driven by real slider-crank kinematics.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_warren_truss_bridge(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "span_mm": 600.0,
        "bay_count": 6,
        "deck_width_mm": 140.0,
        "truss_height_mm": 95.0,
        "pier_height_mm": 45.0,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    span = float(d["span_mm"])
    bays = max(3, min(12, int(d["bay_count"])))
    deck_w = float(d["deck_width_mm"])
    truss_h = float(d["truss_height_mm"])
    pier_h = float(d["pier_height_mm"])
    deck_t = 12.0
    chord_t = 8.0
    exp = max(0.0, min(1.0, float(explode_factor)))

    parts = [
        PartSpec(
            part_id="01_pier_west",
            name="West Concrete Abutment Pier",
            role="pier",
            shape_type="box_solid",
            params={"width_mm": 32.0, "length_mm": deck_w + 16.0, "depth_mm": pier_h},
            origin_mm=[-span / 2.0 + 16.0, 0.0, 0.0],
            material="Architectural Concrete",
            appearance=_mat("Architectural Concrete")["fusion_appearance"],
            color_rgb=[148, 163, 184],
            visible=vis.get("01_pier_west", True),
        ),
        PartSpec(
            part_id="02_pier_east",
            name="East Concrete Abutment Pier",
            role="pier",
            shape_type="box_solid",
            params={"width_mm": 32.0, "length_mm": deck_w + 16.0, "depth_mm": pier_h},
            origin_mm=[span / 2.0 - 16.0, 0.0, 0.0],
            material="Architectural Concrete",
            appearance=_mat("Architectural Concrete")["fusion_appearance"],
            color_rgb=[148, 163, 184],
            visible=vis.get("02_pier_east", True),
        ),
        PartSpec(
            part_id="03_road_deck",
            name="Reinforced Bridge Roadway Deck",
            role="deck",
            shape_type="box_solid",
            params={"width_mm": span, "length_mm": deck_w, "depth_mm": deck_t},
            origin_mm=[0.0, 0.0, pier_h + exp * 18.0],
            material="Architectural Concrete",
            appearance=_mat("Architectural Concrete")["fusion_appearance"],
            color_rgb=[100, 116, 139],
            visible=vis.get("03_road_deck", True),
        ),
        PartSpec(
            part_id="04_truss_north",
            name=f"North Steel Warren Truss ({bays} Bays)",
            role="truss",
            shape_type="warren_truss_wall",
            params={"span_mm": span, "bay_count": bays, "height_mm": truss_h, "member_mm": chord_t},
            origin_mm=[0.0, deck_w / 2.0 - chord_t / 2.0 + exp * 28.0, pier_h + deck_t + exp * 35.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("04_truss_north", True),
        ),
        PartSpec(
            part_id="05_truss_south",
            name=f"South Steel Warren Truss ({bays} Bays)",
            role="truss",
            shape_type="warren_truss_wall",
            params={"span_mm": span, "bay_count": bays, "height_mm": truss_h, "member_mm": chord_t},
            origin_mm=[0.0, -deck_w / 2.0 + chord_t / 2.0 - exp * 28.0, pier_h + deck_t + exp * 35.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[16, 185, 129],
            visible=vis.get("05_truss_south", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_deck_west", parent_part_id="01_pier_west", child_part_id="03_road_deck", joint_type="rigid"),
        JointSpec(joint_id="j_truss_n", parent_part_id="03_road_deck", child_part_id="04_truss_north", joint_type="rigid"),
        JointSpec(joint_id="j_truss_s", parent_part_id="03_road_deck", child_part_id="05_truss_south", joint_type="rigid"),
    ]
    driver_schema = [
        DriverField(key="span_mm", label="Bridge Span (scale)", min=300, max=1000, step=20, default=600, unit="mm"),
        DriverField(key="bay_count", label="Warren Bays", min=3, max=12, step=1, default=6, unit="bays"),
        DriverField(key="truss_height_mm", label="Truss Height", min=50, max=160, step=5, default=95, unit="mm"),
        DriverField(key="deck_width_mm", label="Deck Width", min=80, max=240, step=10, default=140, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="warren_truss_bridge",
        title=f"{bays}-Bay Steel Warren Truss Bridge ({span:.0f}mm Span)",
        department="Civil",
        description="Civil structural bridge with concrete abutments, road deck, and twin Warren trusses.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_rcc_column_beam_frame(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "bay_width_mm": 160.0,
        "bay_depth_mm": 140.0,
        "stories": 2,
        "story_height_mm": 80.0,
        "column_size_mm": 16.0,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    bw = float(d["bay_width_mm"])
    bd = float(d["bay_depth_mm"])
    stories = max(1, min(4, int(d["stories"])))
    sh = float(d["story_height_mm"])
    col_s = float(d["column_size_mm"])
    foot_h = 12.0
    slab_t = 10.0
    exp = max(0.0, min(1.0, float(explode_factor)))

    total_col_h = stories * sh - slab_t
    parts = [
        PartSpec(
            part_id="01_pad_footings",
            name="4x Isolated RCC Pad Footings",
            role="footing",
            shape_type="grid_box_array",
            params={"nx": 2, "ny": 2, "dx_mm": bw, "dy_mm": bd, "box_w": col_s * 2.2, "box_l": col_s * 2.2, "box_h": foot_h},
            origin_mm=[0.0, 0.0, 0.0],
            material="Architectural Concrete",
            appearance=_mat("Architectural Concrete")["fusion_appearance"],
            color_rgb=[148, 163, 184],
            visible=vis.get("01_pad_footings", True),
        ),
        PartSpec(
            part_id="02_rcc_columns",
            name=f"4x Continuous Structural Columns ({stories} Stories)",
            role="columns",
            shape_type="grid_box_array",
            params={"nx": 2, "ny": 2, "dx_mm": bw, "dy_mm": bd, "box_w": col_s, "box_l": col_s, "box_h": total_col_h},
            origin_mm=[0.0, 0.0, foot_h + exp * 15.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("02_rcc_columns", True),
        ),
    ]
    joints: List[JointSpec] = [
        JointSpec(joint_id="j_foot_col", parent_part_id="01_pad_footings", child_part_id="02_rcc_columns", joint_type="rigid")
    ]
    for s_idx in range(stories):
        pid = f"03_floor_slab_{s_idx + 1}"
        # Slabs sit cleanly between column heights or flush above columns on top story
        z_slab = foot_h + (s_idx + 1) * sh - slab_t + exp * (25.0 + s_idx * 18.0)
        parts.append(
            PartSpec(
                part_id=pid,
                name=f"Floor Slab Level {s_idx + 1}",
                role="slab",
                shape_type="box_solid",
                params={"width_mm": bw + col_s + 16.0, "length_mm": bd + col_s + 16.0, "depth_mm": slab_t},
                origin_mm=[0.0, 0.0, z_slab if s_idx == stories - 1 else (foot_h + total_col_h + 0.5)],
                material="Architectural Concrete",
                appearance=_mat("Architectural Concrete")["fusion_appearance"],
                color_rgb=[16, 185, 129] if s_idx % 2 == 0 else [245, 158, 11],
                visible=vis.get(pid, True),
            )
        )
    # Keep intermediate slabs cleanly notched/spaced inside bay so columns never overlap slabs!
    if stories > 1:
        for s_idx in range(stories - 1):
            pid = f"03_floor_slab_{s_idx + 1}"
            p_obj = next(p for p in parts if p.part_id == pid)
            p_obj.params["width_mm"] = bw - col_s - 0.5
            p_obj.params["length_mm"] = bd - col_s - 0.5
            p_obj.origin_mm = [0.0, 0.0, foot_h + (s_idx + 1) * sh - slab_t + exp * (20.0 + s_idx * 14.0)]

    driver_schema = [
        DriverField(key="stories", label="Story Count", min=1, max=4, step=1, default=2, unit="floors"),
        DriverField(key="bay_width_mm", label="Bay Width", min=100, max=260, step=10, default=160, unit="mm"),
        DriverField(key="story_height_mm", label="Story Height", min=50, max=120, step=5, default=80, unit="mm"),
        DriverField(key="column_size_mm", label="Column Size", min=10, max=28, step=2, default=16, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="rcc_column_beam_frame",
        title=f"{stories}-Story RCC Structural Frame ({bw:.0f}x{bd:.0f}mm Bay)",
        department="Civil",
        description="Multi-story pad-footing, column, and floor-slab structural building skeleton.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_ducted_fan_propulsor(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "rotor_diameter_mm": 160.0,
        "hub_diameter_mm": 38.0,
        "blade_count": 5,
        "pitch_angle_deg": 24.0,
        "shroud_height_mm": 44.0,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    r_dia = float(d["rotor_diameter_mm"])
    hub_d = min(r_dia * 0.45, float(d["hub_diameter_mm"]))
    blades = max(2, min(8, int(d["blade_count"])))
    pitch = float(d["pitch_angle_deg"])
    shroud_h = float(d["shroud_height_mm"])
    tip_clear = 2.0
    shroud_id = r_dia + 2.0 * tip_clear
    shroud_od = shroud_id + 12.0
    exp = max(0.0, min(1.0, float(explode_factor)))

    parts = [
        PartSpec(
            part_id="01_duct_shroud",
            name="Aerodynamic Cowling Shroud",
            role="shroud",
            shape_type="hollow_ring",
            params={"od_mm": shroud_od, "id_mm": shroud_id, "height_mm": shroud_h},
            origin_mm=[0.0, 0.0, 0.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("01_duct_shroud", True),
        ),
        PartSpec(
            part_id="02_rotor_hub",
            name="Central Propeller Hub & Spinner",
            role="hub",
            shape_type="cylinder",
            params={"diameter_mm": hub_d, "length_mm": 22.0},
            origin_mm=[0.0, 0.0, shroud_h * 0.35 + exp * 25.0],
            rotation_deg=[0.0, 0.0, drive_angle_deg],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("02_rotor_hub", True),
        ),
        PartSpec(
            part_id="03_rotor_blades",
            name=f"{blades}-Blade Pitched Airfoil Impeller ({pitch:.0f}°)",
            role="blades",
            shape_type="fan_blade_array",
            params={
                "blade_count": blades,
                "hub_diameter_mm": hub_d,
                "rotor_diameter_mm": r_dia,
                "pitch_angle_deg": pitch,
                "blade_chord_mm": 18.0,
                "blade_thickness_mm": 3.0,
            },
            origin_mm=[0.0, 0.0, shroud_h * 0.35 + 11.0 + exp * 25.0],
            rotation_deg=[0.0, 0.0, drive_angle_deg],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[16, 185, 129],
            visible=vis.get("03_rotor_blades", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_hub_blades", parent_part_id="02_rotor_hub", child_part_id="03_rotor_blades", joint_type="rigid"),
        JointSpec(joint_id="j_shroud_rotor", parent_part_id="01_duct_shroud", child_part_id="02_rotor_hub", joint_type="revolute", drive_angle_deg=drive_angle_deg),
    ]
    d["aero_physics"] = compute_propulsor_physics(
        rotor_diameter_mm=r_dia,
        hub_diameter_mm=hub_d,
        blade_count=blades,
        pitch_angle_deg=pitch,
    )

    driver_schema = [
        DriverField(key="rotor_diameter_mm", label="Rotor Ø", min=90, max=260, step=10, default=160, unit="mm"),
        DriverField(key="blade_count", label="Blade Count", min=2, max=8, step=1, default=5, unit="blades"),
        DriverField(key="pitch_angle_deg", label="Blade Pitch", min=10, max=45, step=2, default=24, unit="°"),
        DriverField(key="shroud_height_mm", label="Duct Depth", min=24, max=80, step=4, default=44, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="ducted_fan_propulsor",
        title=f"{blades}-Blade Ducted UAV Propulsor (Ø{r_dia:.0f}mm, {pitch:.0f}° Pitch)",
        department="Aeronautical",
        description="Aerodynamic shrouded propulsor with pitched NACA impeller blades, tip-clearance lock & momentum thrust physics.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_wing_rib_spar_box(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "wingspan_mm": 280.0,
        "chord_mm": 120.0,
        "rib_count": 5,
        "spar_diameter_mm": 10.0,
        "rib_thickness_mm": 5.0,
        "naca_code": "2412",
        "airspeed_ms": 28.0,
        "aoa_deg": 5.0,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    span = float(d["wingspan_mm"])
    chord = float(d["chord_mm"])
    ribs = max(2, min(10, int(d["rib_count"])))
    spar_d = min(18.0, float(d["spar_diameter_mm"]))
    rib_t = float(d["rib_thickness_mm"])
    naca_code = str(d.get("naca_code", "2412"))
    exp = max(0.0, min(1.0, float(explode_factor)))

    d["aero_physics"] = compute_wing_aerodynamics(
        naca_code=naca_code,
        wingspan_mm=span,
        root_chord_mm=chord,
        tip_chord_mm=chord,
        sweep_deg=0.0,
        airspeed_ms=float(d.get("airspeed_ms", 28.0)),
        aoa_deg=float(d.get("aoa_deg", 5.0)),
    )

    front_x = -chord * 0.22
    rear_x = chord * 0.22
    parts = [
        PartSpec(
            part_id="01_front_spar",
            name=f"Front Tubular Main Spar (Ø{spar_d:.0f}mm)",
            role="spar",
            shape_type="cylinder",
            params={"diameter_mm": spar_d, "length_mm": span},
            origin_mm=[front_x, 0.0, -exp * 28.0],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("01_front_spar", True),
        ),
        PartSpec(
            part_id="02_rear_spar",
            name=f"Rear Auxiliary Spar (Ø{spar_d * 0.8:.1f}mm)",
            role="spar",
            shape_type="cylinder",
            params={"diameter_mm": spar_d * 0.8, "length_mm": span},
            origin_mm=[rear_x, 0.0, exp * 28.0],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("02_rear_spar", True),
        ),
        PartSpec(
            part_id="03_wing_ribs",
            name=f"{ribs}x NACA {naca_code} Airfoil Wing Ribs",
            role="ribs",
            shape_type="wing_rib_array",
            params={
                "wingspan_mm": span,
                "chord_mm": chord,
                "rib_count": ribs,
                "rib_thickness_mm": rib_t,
                "naca_code": naca_code,
                "front_spar_x": front_x,
                "rear_spar_x": rear_x,
                "front_bore_mm": spar_d + 0.3,
                "rear_bore_mm": spar_d * 0.8 + 0.3,
            },
            origin_mm=[0.0, 0.0, 0.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("03_wing_ribs", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_front_spar", parent_part_id="01_front_spar", child_part_id="03_wing_ribs", joint_type="rigid"),
        JointSpec(joint_id="j_rear_spar", parent_part_id="02_rear_spar", child_part_id="03_wing_ribs", joint_type="rigid"),
    ]
    driver_schema = [
        DriverField(key="wingspan_mm", label="Wingspan", min=120, max=500, step=20, default=280, unit="mm"),
        DriverField(key="chord_mm", label="Chord Length", min=70, max=200, step=10, default=120, unit="mm"),
        DriverField(key="rib_count", label="Rib Count", min=2, max=10, step=1, default=5, unit="ribs"),
        DriverField(key="spar_diameter_mm", label="Main Spar Ø", min=6, max=18, step=1, default=10, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="wing_rib_spar_box",
        title=f"{ribs}-Rib NACA {naca_code} Wing Box & Twin Spar ({span:.0f}mm Span)",
        department="Aeronautical",
        description="Aeronautical NACA airfoil wing structure with twin spars aligned through matched rib bores.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_robotic_arm_3dof(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "base_diameter_mm": 90.0,
        "link1_length_mm": 110.0,
        "link2_length_mm": 90.0,
        "arm_width_mm": 24.0,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    base_d = float(d["base_diameter_mm"])
    l1 = float(d["link1_length_mm"])
    l2 = float(d["link2_length_mm"])
    aw = float(d["arm_width_mm"])
    base_h = 22.0
    exp = max(0.0, min(1.0, float(explode_factor)))
    yaw = float(drive_angle_deg)

    parts = [
        PartSpec(
            part_id="01_turntable_base",
            name="360° Turntable Servo Base",
            role="base",
            shape_type="cylinder",
            params={"diameter_mm": base_d, "length_mm": base_h},
            origin_mm=[0.0, 0.0, 0.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[71, 85, 105],
            visible=vis.get("01_turntable_base", True),
        ),
        PartSpec(
            part_id="02_shoulder_link",
            name=f"Primary Shoulder Link ({l1:.0f}mm)",
            role="link",
            shape_type="box_solid",
            params={"width_mm": aw, "length_mm": aw, "depth_mm": l1},
            origin_mm=[0.0, 0.0, base_h + 0.5 + exp * 20.0],
            rotation_deg=[0.0, 0.0, yaw],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("02_shoulder_link", True),
        ),
        PartSpec(
            part_id="03_elbow_forearm",
            name=f"Forearm Extension Link ({l2:.0f}mm)",
            role="link",
            shape_type="box_solid",
            params={"width_mm": l2, "length_mm": aw * 0.85, "depth_mm": aw * 0.85},
            origin_mm=[l2 / 2.0 - aw * 0.3, 0.0, base_h + l1 + 1.0 + exp * 38.0],
            rotation_deg=[0.0, 0.0, yaw],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[16, 185, 129],
            visible=vis.get("03_elbow_forearm", True),
        ),
        PartSpec(
            part_id="04_end_effector",
            name="Parallel Servo Gripper Flange",
            role="gripper",
            shape_type="cylinder",
            params={"diameter_mm": aw * 1.4, "length_mm": 16.0},
            origin_mm=[l2 - aw * 0.3, 0.0, base_h + l1 + 1.0 - 16.5 - exp * 18.0],
            rotation_deg=[0.0, 0.0, yaw],
            material="Copper C110",
            appearance=_mat("Copper C110")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("04_end_effector", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_base_yaw", parent_part_id="01_turntable_base", child_part_id="02_shoulder_link", joint_type="revolute", drive_angle_deg=yaw),
        JointSpec(joint_id="j_elbow", parent_part_id="02_shoulder_link", child_part_id="03_elbow_forearm", joint_type="rigid"),
        JointSpec(joint_id="j_wrist", parent_part_id="03_elbow_forearm", child_part_id="04_end_effector", joint_type="revolute", drive_angle_deg=yaw),
    ]
    driver_schema = [
        DriverField(key="base_diameter_mm", label="Base Turntable Ø", min=60, max=160, step=5, default=90, unit="mm"),
        DriverField(key="link1_length_mm", label="Shoulder Link", min=60, max=200, step=10, default=110, unit="mm"),
        DriverField(key="link2_length_mm", label="Forearm Link", min=50, max=180, step=10, default=90, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="robotic_arm_3dof",
        title=f"3-DOF Articulated Robotic Arm ({l1 + l2:.0f}mm Reach)",
        department="Robotics",
        description="Multi-axis manipulator with turntable revolute base, shoulder/forearm links, and wrist flange.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_bearing_pillow_block(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "shaft_diameter_mm": 10.0,
        "bearing_od_mm": 30.0,
        "bearing_width_mm": 9.0,
        "housing_width_mm": 76.0,
        "housing_height_mm": 58.0,
        "housing_depth_mm": 18.0,
        "shaft_length_mm": 70.0,
    }
    if drivers:
        d.update(drivers)
    ov = part_overrides or {}
    vis = visibility or {}

    shaft_d = float(d["shaft_diameter_mm"])
    brg_od = max(shaft_d + 12.0, float(d["bearing_od_mm"]))
    brg_w = float(d["bearing_width_mm"])
    h_w = max(brg_od + 20.0, float(ov.get("01_housing_plate", {}).get("width_mm", d["housing_width_mm"])))
    h_h = max(brg_od + 16.0, float(ov.get("01_housing_plate", {}).get("length_mm", d["housing_height_mm"])))
    h_d = max(brg_w, float(ov.get("01_housing_plate", {}).get("depth_mm", d["housing_depth_mm"])))
    shaft_len = float(ov.get("03_journal_shaft", {}).get("length_mm", d["shaft_length_mm"]))
    exp = max(0.0, min(1.0, float(explode_factor)))
    skt_size = f"M{int(round(shaft_d))}-{int(round(brg_od))}-{int(round(brg_w))}"

    parts = [
        PartSpec(
            part_id="01_housing_plate",
            name="Pillow Block Housing Plate",
            role="housing",
            shape_type="rectangular_plate",
            params={"width_mm": h_w, "length_mm": h_h, "depth_mm": h_d, "center_bore": round(brg_od + 0.1, 2), "fillet_mm": 6.0},
            origin_mm=[0.0, 0.0, 0.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("01_housing_plate", True),
            editable_fields=["width_mm", "length_mm", "depth_mm"],
        ),
        PartSpec(
            part_id="02_ball_bearing",
            name=f"ISO Deep Groove Bearing ({skt_size})",
            role="bearing",
            shape_type="bearing_ring",
            params={"id_mm": shaft_d, "od_mm": brg_od, "width_mm": brg_w},
            origin_mm=[0.0, 0.0, (h_d - brg_w) / 2.0 + exp * 32.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("02_ball_bearing", True),
            standard_part=StandardHardwareSpec(
                family="DeepGrooveBallBearing", standard="SKT", size=skt_size, length_mm=brg_w, extra={"id_mm": shaft_d, "od_mm": brg_od, "width_mm": brg_w}
            ),
        ),
        PartSpec(
            part_id="03_journal_shaft",
            name="Rotating Journal Shaft",
            role="shaft",
            shape_type="cylinder",
            params={"diameter_mm": shaft_d, "length_mm": shaft_len},
            origin_mm=[0.0, 0.0, (h_d - shaft_len) / 2.0 - exp * 48.0],
            rotation_deg=[0.0, 0.0, drive_angle_deg],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[148, 163, 184],
            visible=vis.get("03_journal_shaft", True),
            editable_fields=["length_mm"],
        ),
    ]
    joints = [
        JointSpec(joint_id="j_housing_bearing", parent_part_id="01_housing_plate", child_part_id="02_ball_bearing", joint_type="rigid"),
        JointSpec(joint_id="j_bearing_shaft", parent_part_id="02_ball_bearing", child_part_id="03_journal_shaft", joint_type="revolute", drive_angle_deg=drive_angle_deg),
    ]
    driver_schema = [
        DriverField(key="shaft_diameter_mm", label="Journal Shaft Ø", min=6, max=25, step=1, default=10, unit="mm"),
        DriverField(key="bearing_od_mm", label="Bearing OD", min=22, max=55, step=1, default=30, unit="mm"),
        DriverField(key="housing_depth_mm", label="Housing Depth", min=12, max=40, step=2, default=18, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="bearing_pillow_block",
        title=f"Coupled Pillow Block & SKT Bearing (Ø{shaft_d:.0f}mm)",
        department="Robotics",
        description="Precision bearing housing with standard SKT ball bearing and rotating journal shaft.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_skived_cpu_heatsink(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "base_width_mm": 90.0,
        "base_length_mm": 90.0,
        "fin_count": 12,
        "fin_height_mm": 32.0,
        "fin_thickness_mm": 2.0,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    bw = float(d["base_width_mm"])
    bl = float(d["base_length_mm"])
    fins = max(4, min(28, int(d["fin_count"])))
    fh = float(d["fin_height_mm"])
    ft = min(4.0, float(d["fin_thickness_mm"]))
    base_t = 6.0
    exp = max(0.0, min(1.0, float(explode_factor)))
    fan_od = min(bw, bl) * 0.88

    parts = [
        PartSpec(
            part_id="01_copper_baseplate",
            name="Copper Coldplate Base",
            role="baseplate",
            shape_type="box_solid",
            params={"width_mm": bw, "length_mm": bl, "depth_mm": base_t},
            origin_mm=[0.0, 0.0, 0.0],
            material="Copper C110",
            appearance=_mat("Copper C110")["fusion_appearance"],
            color_rgb=[217, 119, 6],
            visible=vis.get("01_copper_baseplate", True),
        ),
        PartSpec(
            part_id="02_cooling_fins",
            name=f"{fins}-Fin Skived Aluminum Array",
            role="fins",
            shape_type="heatsink_fin_array",
            params={"width_mm": bw - 4.0, "length_mm": bl - 4.0, "fin_count": fins, "fin_height_mm": fh, "fin_thickness_mm": ft},
            origin_mm=[0.0, 0.0, base_t + 0.1 + exp * 18.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("02_cooling_fins", True),
        ),
        PartSpec(
            part_id="03_axial_fan_shroud",
            name="Top Axial Cooling Fan Frame",
            role="shroud",
            shape_type="hollow_ring",
            params={"od_mm": fan_od, "id_mm": fan_od - 10.0, "height_mm": 16.0},
            origin_mm=[0.0, 0.0, base_t + fh + 1.5 + exp * 38.0],
            material="Matte Rubber",
            appearance=_mat("Matte Rubber")["fusion_appearance"],
            color_rgb=[71, 85, 105],
            visible=vis.get("03_axial_fan_shroud", True),
        ),
        PartSpec(
            part_id="04_fan_impeller",
            name="7-Blade Axial Cooling Impeller",
            role="blades",
            shape_type="fan_blade_array",
            params={"blade_count": 7, "hub_diameter_mm": fan_od * 0.32, "rotor_diameter_mm": fan_od - 12.5, "pitch_angle_deg": 28.0, "blade_chord_mm": 12.0, "blade_thickness_mm": 2.0},
            origin_mm=[0.0, 0.0, base_t + fh + 9.5 + exp * 46.0],
            rotation_deg=[0.0, 0.0, drive_angle_deg],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[16, 185, 129],
            visible=vis.get("04_fan_impeller", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_base_fins", parent_part_id="01_copper_baseplate", child_part_id="02_cooling_fins", joint_type="rigid"),
        JointSpec(joint_id="j_fins_shroud", parent_part_id="02_cooling_fins", child_part_id="03_axial_fan_shroud", joint_type="rigid"),
        JointSpec(joint_id="j_shroud_impeller", parent_part_id="03_axial_fan_shroud", child_part_id="04_fan_impeller", joint_type="revolute", drive_angle_deg=drive_angle_deg),
    ]
    driver_schema = [
        DriverField(key="base_width_mm", label="Footprint Width", min=60, max=140, step=5, default=90, unit="mm"),
        DriverField(key="fin_count", label="Cooling Fins", min=4, max=24, step=1, default=12, unit="fins"),
        DriverField(key="fin_height_mm", label="Fin Height", min=16, max=60, step=2, default=32, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="skived_cpu_heatsink",
        title=f"{fins}-Fin Copper-Aluminum Thermal Heatsink + Axial Fan",
        department="Thermal",
        description="Thermal dissipation stack with copper coldplate, skived fin array, and spinning axial fan.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_enclosure_pcb_chassis(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "box_width_mm": 120.0,
        "box_length_mm": 85.0,
        "box_height_mm": 36.0,
        "wall_thickness_mm": 3.0,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    bw = float(d["box_width_mm"])
    bl = float(d["box_length_mm"])
    bh = float(d["box_height_mm"])
    wt = max(2.0, min(6.0, float(d["wall_thickness_mm"])))
    pcb_w = bw - 2.0 * wt - 6.0
    pcb_l = bl - 2.0 * wt - 6.0
    exp = max(0.0, min(1.0, float(explode_factor)))

    parts = [
        PartSpec(
            part_id="01_bottom_shell",
            name="Anodized Aluminum Chassis Shell",
            role="housing",
            shape_type="enclosure_shell",
            params={"width_mm": bw, "length_mm": bl, "height_mm": bh, "wall_mm": wt},
            origin_mm=[0.0, 0.0, 0.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("01_bottom_shell", True),
        ),
        PartSpec(
            part_id="02_pcb_board",
            name="Embedded Controller PCB",
            role="pcb",
            shape_type="box_solid",
            params={"width_mm": pcb_w, "length_mm": pcb_l, "depth_mm": 2.0},
            origin_mm=[0.0, 0.0, wt + 4.0 + exp * 22.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[16, 185, 129],
            visible=vis.get("02_pcb_board", True),
        ),
        PartSpec(
            part_id="03_top_cover_lid",
            name="Protective Top Access Lid",
            role="lid",
            shape_type="rectangular_plate",
            params={"width_mm": bw, "length_mm": bl, "depth_mm": wt, "center_bore": 0.0, "fillet_mm": 4.0},
            origin_mm=[0.0, 0.0, bh + 0.2 + exp * 44.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[148, 163, 184],
            visible=vis.get("03_top_cover_lid", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_shell_pcb", parent_part_id="01_bottom_shell", child_part_id="02_pcb_board", joint_type="rigid"),
        JointSpec(joint_id="j_shell_lid", parent_part_id="01_bottom_shell", child_part_id="03_top_cover_lid", joint_type="rigid"),
    ]
    driver_schema = [
        DriverField(key="box_width_mm", label="Enclosure Width", min=70, max=220, step=5, default=120, unit="mm"),
        DriverField(key="box_length_mm", label="Enclosure Length", min=60, max=180, step=5, default=85, unit="mm"),
        DriverField(key="box_height_mm", label="Enclosure Height", min=20, max=80, step=2, default=36, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="enclosure_pcb_chassis",
        title=f"Electronics Chassis & PCB Assembly ({bw:.0f}x{bl:.0f}x{bh:.0f}mm)",
        department="Thermal",
        description="CNC aluminum electronics enclosure with internal PCB clearance envelope and cover lid.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_orthopedic_bone_plate(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d = {
        "plate_length_mm": 110.0,
        "plate_width_mm": 16.0,
        "plate_thickness_mm": 4.5,
        "hole_count": 6,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    pl = float(d["plate_length_mm"])
    pw = float(d["plate_width_mm"])
    pt = float(d["plate_thickness_mm"])
    holes = max(2, min(10, int(d["hole_count"])))
    screw_nom = 4.0
    screw_hole_d = 4.5
    screw_len = 20.0
    exp = max(0.0, min(1.0, float(explode_factor)))

    parts = [
        PartSpec(
            part_id="01_titanium_bone_plate",
            name=f"Ti-6Al-4V {holes}-Hole DCP Fixation Plate",
            role="plate",
            shape_type="bone_plate",
            params={"length_mm": pl, "width_mm": pw, "thickness_mm": pt, "hole_count": holes, "hole_dia_mm": screw_hole_d},
            origin_mm=[0.0, 0.0, 0.0],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("01_titanium_bone_plate", True),
        ),
        PartSpec(
            part_id="02_cortical_screws",
            name=f"{holes}x ISO Cortical Locking Screws (M4)",
            role="fastener_array",
            shape_type="screw_line_array",
            params={"length_mm": pl, "plate_width_mm": pw, "hole_count": holes, "nominal_mm": screw_nom, "screw_length_mm": screw_len},
            origin_mm=[0.0, 0.0, pt + exp * 26.0],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("02_cortical_screws", True),
            standard_part=StandardHardwareSpec(
                family="SocketHeadCapScrew", standard="iso4762", size="M4-0.7", length_mm=screw_len
            ),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_plate_screws", parent_part_id="01_titanium_bone_plate", child_part_id="02_cortical_screws", joint_type="rigid")
    ]
    driver_schema = [
        DriverField(key="plate_length_mm", label="Plate Length", min=60, max=180, step=5, default=110, unit="mm"),
        DriverField(key="plate_width_mm", label="Plate Width", min=12, max=26, step=1, default=16, unit="mm"),
        DriverField(key="hole_count", label="Locking Holes", min=2, max=10, step=1, default=6, unit="holes"),
    ]
    return AssemblySpec(
        assembly_id="orthopedic_bone_plate",
        title=f"Ti-6Al-4V Orthopedic Bone Plate ({holes} Locking Screws)",
        department="Biomedical",
        description="Biomedical titanium DCP fixation plate with matched ISO cortical locking screws.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_planetary_rover(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d: Dict[str, Any] = {
        "wheel_count": 6,
        "wheel_diameter_mm": 65.0,
        "chassis_width_mm": 160.0,
        "chassis_length_mm": 240.0,
        "chassis_height_mm": 55.0,
        "has_mast": True,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    wc = 4 if int(d["wheel_count"]) <= 4 else 6
    wd = max(35.0, float(d["wheel_diameter_mm"]))
    wr = wd / 2.0
    ww = max(18.0, wd * 0.44)
    cw = max(90.0, float(d["chassis_width_mm"]))
    cl = max(140.0, float(d["chassis_length_mm"]))
    ch = max(30.0, float(d["chassis_height_mm"]))
    has_mast = bool(d.get("has_mast", True))
    exp = max(0.0, min(1.0, float(explode_factor)))

    z_bot = wr * 0.70 + exp * 18.0
    z_top = z_bot + ch
    deck_t = max(3.5, ch * 0.12)
    arm_gap = 18.0
    axle_r = max(4.0, wr * 0.20)

    parts: List[PartSpec] = [
        PartSpec(
            part_id="01_rover_chassis",
            name=f"Rover Electronics Chassis ({cw:.0f}x{cl:.0f}mm)",
            role="chassis",
            shape_type="box_solid",
            params={"width_mm": cw, "length_mm": cl, "depth_mm": ch},
            origin_mm=[0.0, 0.0, z_bot],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("01_rover_chassis", True),
        ),
        PartSpec(
            part_id="02_top_equipment_deck",
            name="Top Solar & Avionics Deck Plate",
            role="deck",
            shape_type="box_solid",
            params={"width_mm": cw * 0.92, "length_mm": cl * 0.92, "depth_mm": deck_t},
            origin_mm=[0.0, 0.0, z_top + 0.5 + exp * 12.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[148, 163, 184],
            visible=vis.get("02_top_equipment_deck", True),
        ),
        PartSpec(
            part_id="03_axle_bars",
            name=f"{wc}x Horizontal Suspension Axle Bars",
            role="axles",
            shape_type="rover_axle_array",
            params={
                "chassis_width_mm": cw,
                "chassis_length_mm": cl,
                "wheel_count": wc,
                "arm_gap_mm": arm_gap,
                "axle_radius_mm": axle_r,
            },
            origin_mm=[0.0, 0.0, wr],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("03_axle_bars", True),
        ),
        PartSpec(
            part_id="04_drive_wheels",
            name=f"{wc}x Drive Wheels & Hub Rings (Ø{wd:.0f}mm)",
            role="wheels",
            shape_type="rover_wheel_array",
            params={
                "chassis_width_mm": cw,
                "chassis_length_mm": cl,
                "wheel_count": wc,
                "wheel_diameter_mm": wd,
                "wheel_width_mm": ww,
                "arm_gap_mm": arm_gap,
            },
            origin_mm=[0.0, 0.0, wr],
            rotation_deg=[float(drive_angle_deg), 0.0, 0.0],
            material="Matte Rubber",
            appearance=_mat("Matte Rubber")["fusion_appearance"],
            color_rgb=[38, 42, 50],
            visible=vis.get("04_drive_wheels", True),
        ),
    ]
    joints: List[JointSpec] = [
        JointSpec(joint_id="j_chassis_deck", parent_part_id="01_rover_chassis", child_part_id="02_top_equipment_deck", joint_type="rigid"),
        JointSpec(joint_id="j_chassis_axles", parent_part_id="01_rover_chassis", child_part_id="03_axle_bars", joint_type="rigid"),
        JointSpec(joint_id="j_axles_wheels", parent_part_id="03_axle_bars", child_part_id="04_drive_wheels", joint_type="revolute", axis=[1.0, 0.0, 0.0], drive_angle_deg=drive_angle_deg),
    ]

    if has_mast:
        mast_d = max(10.0, min(cw, cl) * 0.09)
        mast_h = max(45.0, ch * 1.15)
        y_mast = cl * 0.28
        z_mast = z_top + deck_t + 1.0 + exp * 26.0
        parts.append(
            PartSpec(
                part_id="05_mast_column",
                name="Vertical Camera Mast Post",
                role="mast",
                shape_type="cylinder",
                params={"diameter_mm": mast_d, "length_mm": mast_h},
                origin_mm=[0.0, y_mast, z_mast],
                material="Aluminum 6061-T6",
                appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
                color_rgb=[226, 232, 240],
                visible=vis.get("05_mast_column", True),
            )
        )
        parts.append(
            PartSpec(
                part_id="06_stereo_camera_head",
                name="Twin-Lens Stereo Camera Housing",
                role="sensor_head",
                shape_type="box_solid",
                params={"width_mm": max(36.0, cw * 0.34), "length_mm": max(18.0, cl * 0.12), "depth_mm": max(15.0, ch * 0.36)},
                origin_mm=[0.0, y_mast, z_mast + mast_h + 0.5 + exp * 12.0],
                material="Copper C110",
                appearance=_mat("Copper C110")["fusion_appearance"],
                color_rgb=[16, 185, 129],
                visible=vis.get("06_stereo_camera_head", True),
            )
        )
        joints.append(JointSpec(joint_id="j_mast", parent_part_id="02_top_equipment_deck", child_part_id="05_mast_column", joint_type="rigid"))
        joints.append(JointSpec(joint_id="j_cam_head", parent_part_id="05_mast_column", child_part_id="06_stereo_camera_head", joint_type="rigid"))

    driver_schema = [
        DriverField(key="wheel_count", label="Wheel Count", min=4, max=6, step=2, default=6, unit="wheels"),
        DriverField(key="wheel_diameter_mm", label="Wheel Ø", min=40, max=110, step=5, default=65, unit="mm"),
        DriverField(key="chassis_width_mm", label="Chassis Width", min=100, max=260, step=10, default=160, unit="mm"),
        DriverField(key="chassis_length_mm", label="Chassis Length", min=150, max=360, step=10, default=240, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="planetary_rover",
        title=f"{wc}WD Planetary Exploration Rover (Ø{wd:.0f}mm Wheels)",
        department="Mechanical",
        description="Multi-wheel planetary rover with raised chassis, deck plate, direct axle bars, wheels & twin-lens mast.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_aerospace_rocket(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d: Dict[str, Any] = {
        "body_diameter_mm": 80.0,
        "booster_length_mm": 280.0,
        "nose_length_mm": 120.0,
        "fin_count": 4,
        "fin_span_mm": 52.0,
        "chamber_pressure_bar": 35.0,
        "velocity_ms": 180.0,
        "altitude_m": 1000.0,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    bd = max(36.0, float(d["body_diameter_mm"]))
    bl = max(120.0, float(d["booster_length_mm"]))
    nl = max(60.0, float(d["nose_length_mm"]))
    fins = max(3, min(6, int(d["fin_count"])))
    fspan = max(20.0, float(d["fin_span_mm"]))
    upper_d = bd * 0.72
    nozzle_h = max(36.0, bd * 0.65)
    throat_d = bd * 0.24
    exit_d = bd * 0.62
    payload_l = max(60.0, bl * 0.38)
    inter_h = max(26.0, bd * 0.45)
    exp = max(0.0, min(1.0, float(explode_factor)))

    d["aero_physics"] = compute_rocket_aerodynamics(
        body_dia_mm=bd,
        body_length_mm=bl + inter_h + payload_l,
        nose_length_mm=nl,
        fin_count=fins,
        fin_span_mm=fspan,
        fin_root_chord_mm=min(bl * 0.45, 95.0),
        chamber_pressure_bar=float(d.get("chamber_pressure_bar", 35.0)),
        throat_dia_mm=throat_d,
        exit_dia_mm=exit_d,
        velocity_ms=float(d.get("velocity_ms", 180.0)),
        altitude_m=float(d.get("altitude_m", 1000.0)),
    )

    z_noz = 0.0
    z_boost = nozzle_h + 0.5 + exp * 18.0
    z_inter = z_boost + bl + 0.5 + exp * 18.0
    z_pay = z_inter + inter_h + 0.5 + exp * 18.0
    z_nose = z_pay + payload_l + 0.5 + exp * 18.0

    parts = [
        PartSpec(
            part_id="01_bell_nozzle",
            name="De Laval Converging-Diverging Bell Nozzle",
            role="nozzle",
            shape_type="rocket_nozzle_bell",
            params={"throat_dia_mm": throat_d, "exit_dia_mm": exit_d, "height_mm": nozzle_h},
            origin_mm=[0.0, 0.0, z_noz],
            material="Copper C110",
            appearance=_mat("Copper C110")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("01_bell_nozzle", True),
        ),
        PartSpec(
            part_id="02_booster_stage",
            name=f"Main Propellant Booster Tank (Ø{bd:.0f}mm)",
            role="booster",
            shape_type="cylinder",
            params={"diameter_mm": bd, "length_mm": bl},
            origin_mm=[0.0, 0.0, z_boost],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[226, 232, 240],
            visible=vis.get("02_booster_stage", True),
        ),
        PartSpec(
            part_id="03_interstage_cone",
            name="Interstage Adapter Frustum",
            role="interstage",
            shape_type="cone_solid",
            params={"bottom_radius_mm": bd / 2.0, "top_radius_mm": upper_d / 2.0, "height_mm": inter_h},
            origin_mm=[0.0, 0.0, z_inter],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[100, 116, 139],
            visible=vis.get("03_interstage_cone", True),
        ),
        PartSpec(
            part_id="04_payload_fairing",
            name="Upper Payload Fairing Bay",
            role="fairing",
            shape_type="cylinder",
            params={"diameter_mm": upper_d, "length_mm": payload_l},
            origin_mm=[0.0, 0.0, z_pay],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("04_payload_fairing", True),
        ),
        PartSpec(
            part_id="05_nose_cone",
            name="Aerodynamic Nose Cone Fairing",
            role="nose",
            shape_type="cone_solid",
            params={"bottom_radius_mm": upper_d / 2.0, "top_radius_mm": 1.5, "height_mm": nl},
            origin_mm=[0.0, 0.0, z_nose],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("05_nose_cone", True),
        ),
        PartSpec(
            part_id="06_delta_fins",
            name=f"{fins}x Swept Delta Stabilizer Fins",
            role="fins",
            shape_type="delta_fin_array",
            params={
                "body_radius_mm": bd / 2.0 + 0.5,
                "fin_count": fins,
                "fin_span_mm": fspan,
                "fin_chord_mm": min(bl * 0.45, 95.0),
                "fin_thickness_mm": 4.0,
            },
            origin_mm=[0.0, 0.0, z_boost + 8.0],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[16, 185, 129],
            visible=vis.get("06_delta_fins", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_noz_boost", parent_part_id="02_booster_stage", child_part_id="01_bell_nozzle", joint_type="rigid"),
        JointSpec(joint_id="j_boost_fins", parent_part_id="02_booster_stage", child_part_id="06_delta_fins", joint_type="rigid"),
        JointSpec(joint_id="j_boost_inter", parent_part_id="02_booster_stage", child_part_id="03_interstage_cone", joint_type="rigid"),
        JointSpec(joint_id="j_inter_pay", parent_part_id="03_interstage_cone", child_part_id="04_payload_fairing", joint_type="rigid"),
        JointSpec(joint_id="j_pay_nose", parent_part_id="04_payload_fairing", child_part_id="05_nose_cone", joint_type="rigid"),
    ]
    driver_schema = [
        DriverField(key="body_diameter_mm", label="Airframe Ø", min=40, max=160, step=5, default=80, unit="mm"),
        DriverField(key="booster_length_mm", label="Booster Length", min=160, max=500, step=20, default=280, unit="mm"),
        DriverField(key="fin_count", label="Fin Count", min=3, max=6, step=1, default=4, unit="fins"),
        DriverField(key="fin_span_mm", label="Fin Span", min=25, max=100, step=5, default=52, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="aerospace_rocket",
        title=f"Two-Stage Sounding Rocket (Ø{bd:.0f}mm, {fins} Fins, De Laval Nozzle)",
        department="Aeronautical",
        description="Aerospace launch vehicle with De Laval bell nozzle, delta fins & Barrowman CP/CG stability solver.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_electric_motor(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d: Dict[str, Any] = {
        "frame_diameter_mm": 86.0,
        "stator_length_mm": 96.0,
        "shaft_diameter_mm": 14.0,
        "shaft_length_mm": 38.0,
        "bolt_count": 4,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    fd = max(42.0, float(d["frame_diameter_mm"]))
    sl = max(40.0, float(d["stator_length_mm"]))
    sd = max(5.0, min(fd * 0.35, float(d["shaft_diameter_mm"])))
    sh_l = max(18.0, float(d["shaft_length_mm"]))
    bc = max(2, min(8, int(d["bolt_count"])))
    fin_h = 4.5
    rear_h = 14.0
    front_h = 10.0
    exp = max(0.0, min(1.0, float(explode_factor)))

    z_rear = 0.0
    z_stator = rear_h + 0.5 + exp * 16.0
    z_front = z_stator + sl + 0.5 + exp * 16.0
    z_shaft = z_front + front_h + 0.5 + exp * 22.0

    parts = [
        PartSpec(
            part_id="01_rear_endbell",
            name="Rear Bearing End-Bell Cap",
            role="endbell",
            shape_type="cylinder",
            params={"diameter_mm": fd, "length_mm": rear_h},
            origin_mm=[0.0, 0.0, z_rear],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[71, 85, 105],
            visible=vis.get("01_rear_endbell", True),
        ),
        PartSpec(
            part_id="02_stator_housing",
            name=f"Finned Aluminum Stator Frame (Ø{fd:.0f}mm)",
            role="stator",
            shape_type="finned_motor_housing",
            params={"diameter_mm": fd, "length_mm": sl, "fin_count": 16, "fin_height_mm": fin_h},
            origin_mm=[0.0, 0.0, z_stator],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("02_stator_housing", True),
        ),
        PartSpec(
            part_id="03_front_mounting_flange",
            name=f"Front {bc}-Bolt Faceplate Flange",
            role="flange",
            shape_type="circular_flange",
            params={
                "width_mm": fd + 18.0,
                "length_mm": fd + 18.0,
                "depth_mm": front_h,
                "center_bore": sd + 2.0,
                "bolt_count": bc,
                "bolt_hole_mm": 5.5,
                "pcd_mm": fd + 4.0,
            },
            origin_mm=[0.0, 0.0, z_front],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[148, 163, 184],
            visible=vis.get("03_front_mounting_flange", True),
        ),
        PartSpec(
            part_id="04_rotor_shaft",
            name=f"Hardened Rotor Drive Shaft (Ø{sd:.0f}mm)",
            role="shaft",
            shape_type="cylinder",
            params={"diameter_mm": sd, "length_mm": sh_l},
            origin_mm=[0.0, 0.0, z_shaft],
            rotation_deg=[0.0, 0.0, drive_angle_deg],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("04_rotor_shaft", True),
        ),
        PartSpec(
            part_id="05_terminal_box",
            name="Power & Encoder Terminal Box",
            role="terminal",
            shape_type="box_solid",
            params={"width_mm": 30.0, "length_mm": 34.0, "depth_mm": 16.0},
            origin_mm=[0.0, fd / 2.0 + fin_h + 18.0, z_stator + sl * 0.45],
            material="Matte Rubber",
            appearance=_mat("Matte Rubber")["fusion_appearance"],
            color_rgb=[38, 42, 50],
            visible=vis.get("05_terminal_box", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_rear_stator", parent_part_id="01_rear_endbell", child_part_id="02_stator_housing", joint_type="rigid"),
        JointSpec(joint_id="j_stator_front", parent_part_id="02_stator_housing", child_part_id="03_front_mounting_flange", joint_type="rigid"),
        JointSpec(joint_id="j_stator_term", parent_part_id="02_stator_housing", child_part_id="05_terminal_box", joint_type="rigid"),
        JointSpec(joint_id="j_front_shaft", parent_part_id="03_front_mounting_flange", child_part_id="04_rotor_shaft", joint_type="revolute", axis=[0.0, 0.0, 1.0], drive_angle_deg=drive_angle_deg),
    ]
    driver_schema = [
        DriverField(key="frame_diameter_mm", label="Frame Ø", min=42, max=160, step=2, default=86, unit="mm"),
        DriverField(key="stator_length_mm", label="Stator Length", min=40, max=200, step=4, default=96, unit="mm"),
        DriverField(key="shaft_diameter_mm", label="Shaft Ø", min=5, max=32, step=1, default=14, unit="mm"),
        DriverField(key="bolt_count", label="Mount Bolts", min=2, max=8, step=1, default=4, unit="bolts"),
    ]
    return AssemblySpec(
        assembly_id="electric_motor",
        title=f"Industrial BLDC / Stepper Motor (Frame Ø{fd:.0f}mm, Ø{sd:.0f}mm Shaft)",
        department="Mechanical",
        description="Finned electric motor with end-bells, bolted mounting faceplate, terminal box & rotating shaft.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_parametric_screw(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d: Dict[str, Any] = {
        "nominal_size_mm": 8.0,
        "screw_length_mm": 40.0,
        "include_nut": True,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    nom = float(d["nominal_size_mm"])
    inc_nut = bool(d.get("include_nut", True))
    min_len = max(12.0, nom * 2.2) if inc_nut else 12.0
    slen = max(min_len, min(120.0, float(d["screw_length_mm"])))
    exp = max(0.0, min(1.0, float(explode_factor)))

    iso_map = {
        4: ("M4-0.7", 4.0, 9.0, 1.0),
        5: ("M5-0.8", 5.0, 10.0, 1.0),
        6: ("M6-1", 6.0, 12.0, 1.6),
        8: ("M8-1.25", 8.0, 16.0, 1.6),
        10: ("M10-1.5", 10.0, 20.0, 2.0),
        12: ("M12-1.75", 12.0, 24.0, 2.5),
        16: ("M16-2", 16.0, 30.0, 3.0),
    }
    closest = min(iso_map.keys(), key=lambda k: abs(k - nom))
    size_str, nom_d, wash_od, wash_h = iso_map[closest]

    parts = [
        PartSpec(
            part_id="01_iso_screw",
            name=f"ISO 4762 {size_str} × {slen:.0f}mm Socket Cap Screw",
            role="fastener_array",
            shape_type="iso_screw_single",
            params={"nominal_mm": nom_d, "length_mm": slen},
            origin_mm=[0.0, 0.0, 0.0],
            material="Structural Steel A36",
            appearance=_mat("Structural Steel A36")["fusion_appearance"],
            color_rgb=[148, 163, 184],
            visible=vis.get("01_iso_screw", True),
            standard_part=StandardHardwareSpec(family="SocketHeadCapScrew", standard="iso4762", size=size_str, length_mm=slen),
        )
    ]
    joints: List[JointSpec] = []
    if inc_nut:
        parts.append(
            PartSpec(
                part_id="02_flat_washer",
                name=f"ISO 7089 M{closest} Flat Washer",
                role="washer",
                shape_type="hollow_ring",
                params={"od_mm": wash_od, "id_mm": nom_d + 0.8, "height_mm": wash_h},
                origin_mm=[0.0, 0.0, -slen * 0.34 - exp * 12.0],
                material="Copper C110",
                appearance=_mat("Copper C110")["fusion_appearance"],
                color_rgb=[245, 158, 11],
                visible=vis.get("02_flat_washer", True),
            )
        )
        parts.append(
            PartSpec(
                part_id="03_hex_nut",
                name=f"ISO 4032 {size_str} Hex Nut",
                role="nut_array",
                shape_type="iso_nut_single",
                params={"nominal_mm": nom_d},
                origin_mm=[0.0, 0.0, -slen + 1.5 - exp * 25.0],
                material="Structural Steel A36",
                appearance=_mat("Structural Steel A36")["fusion_appearance"],
                color_rgb=[56, 189, 248],
                visible=vis.get("03_hex_nut", True),
                standard_part=StandardHardwareSpec(family="HexNut", standard="iso4032", size=size_str, length_mm=nom_d * 0.8),
            )
        )
        joints.append(JointSpec(joint_id="j_screw_washer", parent_part_id="01_iso_screw", child_part_id="02_flat_washer", joint_type="rigid"))
        joints.append(JointSpec(joint_id="j_screw_nut", parent_part_id="01_iso_screw", child_part_id="03_hex_nut", joint_type="rigid"))

    driver_schema = [
        DriverField(key="nominal_size_mm", label="Thread Size (M)", min=4, max=16, step=2, default=8, unit="mm"),
        DriverField(key="screw_length_mm", label="Shank Length", min=16, max=100, step=5, default=40, unit="mm"),
    ]
    return AssemblySpec(
        assembly_id="parametric_screw",
        title=f"ISO Metric {size_str} × {slen:.0f}mm Fastener Assembly",
        department="Mechanical",
        description="Standardized ISO 4762 socket-head cap screw with matched flat washer & ISO 4032 hex nut.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_naca_wing_assembly(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d: Dict[str, Any] = {
        "naca_code": "2412",
        "wingspan_mm": 640.0,
        "root_chord_mm": 160.0,
        "tip_chord_mm": 96.0,
        "sweep_deg": 12.0,
        "airspeed_ms": 28.0,
        "aoa_deg": 5.0,
        "altitude_m": 500.0,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    naca = str(d.get("naca_code", "2412"))
    span = max(200.0, float(d["wingspan_mm"]))
    cr = max(60.0, float(d["root_chord_mm"]))
    ct = max(35.0, min(cr, float(d["tip_chord_mm"])))
    sweep = max(0.0, min(40.0, float(d["sweep_deg"])))
    semi_span = span / 2.0
    sweep_mm = semi_span * math.tan(math.radians(sweep))
    exp = max(0.0, min(1.0, float(explode_factor)))

    aero = compute_wing_aerodynamics(
        naca_code=naca,
        wingspan_mm=span,
        root_chord_mm=cr,
        tip_chord_mm=ct,
        sweep_deg=sweep,
        airspeed_ms=float(d.get("airspeed_ms", 28.0)),
        altitude_m=float(d.get("altitude_m", 500.0)),
        aoa_deg=float(d.get("aoa_deg", 5.0)),
    )
    d["aero_physics"] = aero
    spar_d = aero["recommended_spar_mm"]

    parts = [
        PartSpec(
            part_id="01_center_wing_carrythrough",
            name=f"Center Fuselage Carry-Through Spar Box (Ø{spar_d:.1f}mm)",
            role="spar_box",
            shape_type="box_solid",
            params={"width_mm": cr * 0.45, "length_mm": 22.0, "depth_mm": max(14.0, spar_d * 1.4)},
            origin_mm=[0.0, 0.0, -max(7.0, spar_d * 0.7)],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("01_center_wing_carrythrough", True),
        ),
        PartSpec(
            part_id="02_starboard_naca_wing",
            name=f"Starboard Lofted NACA {naca} Wing",
            role="wing",
            shape_type="naca_airfoil_wing",
            params={"naca_code": naca, "root_chord_mm": cr, "tip_chord_mm": ct, "semi_span_mm": semi_span, "sweep_mm": sweep_mm, "side": 1.0},
            origin_mm=[0.0, 12.0 + exp * 22.0, 0.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("02_starboard_naca_wing", True),
        ),
        PartSpec(
            part_id="03_port_naca_wing",
            name=f"Port Lofted NACA {naca} Wing",
            role="wing",
            shape_type="naca_airfoil_wing",
            params={"naca_code": naca, "root_chord_mm": cr, "tip_chord_mm": ct, "semi_span_mm": semi_span, "sweep_mm": sweep_mm, "side": -1.0},
            origin_mm=[0.0, -12.0 - exp * 22.0, 0.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("03_port_naca_wing", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_root_stbd", parent_part_id="01_center_wing_carrythrough", child_part_id="02_starboard_naca_wing", joint_type="rigid"),
        JointSpec(joint_id="j_root_port", parent_part_id="01_center_wing_carrythrough", child_part_id="03_port_naca_wing", joint_type="rigid"),
    ]
    driver_schema = [
        DriverField(key="wingspan_mm", label="Wingspan", min=260, max=1200, step=20, default=640, unit="mm"),
        DriverField(key="root_chord_mm", label="Root Chord", min=80, max=260, step=10, default=160, unit="mm"),
        DriverField(key="sweep_deg", label="LE Sweep", min=0, max=35, step=2, default=12, unit="°"),
        DriverField(key="aoa_deg", label="Angle of Attack", min=-2, max=14, step=1, default=5, unit="°"),
    ]
    return AssemblySpec(
        assembly_id="naca_wing_assembly",
        title=f"Swept NACA {naca} Tapered Wing (Span {span:.0f}mm, L/D {aero['lift_to_drag']})",
        department="Aeronautical",
        description="Lofted NACA 4-digit aerodynamic wing coupled with Prandtl lifting-line physics & spar sizing.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def build_fixed_wing_uav(
    drivers: Optional[Dict[str, Any]] = None,
    part_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    explode_factor: float = 0.0,
    drive_angle_deg: float = 0.0,
    visibility: Optional[Dict[str, bool]] = None,
) -> AssemblySpec:
    d: Dict[str, Any] = {
        "naca_code": "2412",
        "wingspan_mm": 720.0,
        "root_chord_mm": 135.0,
        "tip_chord_mm": 85.0,
        "fuselage_length_mm": 480.0,
        "sweep_deg": 8.0,
        "airspeed_ms": 26.0,
        "aoa_deg": 4.5,
    }
    if drivers:
        d.update(drivers)
    vis = visibility or {}

    naca = str(d.get("naca_code", "2412"))
    span = max(320.0, float(d["wingspan_mm"]))
    cr = max(70.0, float(d["root_chord_mm"]))
    ct = max(40.0, min(cr, float(d["tip_chord_mm"])))
    fl = max(260.0, float(d["fuselage_length_mm"]))
    sweep = max(0.0, min(30.0, float(d["sweep_deg"])))
    fuse_r = max(24.0, fl * 0.068)
    semi_span = max(80.0, span / 2.0 - fuse_r - 1.0)
    sweep_mm = semi_span * math.tan(math.radians(sweep))
    exp = max(0.0, min(1.0, float(explode_factor)))

    aero = compute_wing_aerodynamics(
        naca_code=naca,
        wingspan_mm=span,
        root_chord_mm=cr,
        tip_chord_mm=ct,
        sweep_deg=sweep,
        airspeed_ms=float(d.get("airspeed_ms", 26.0)),
        aoa_deg=float(d.get("aoa_deg", 4.5)),
    )
    d["aero_physics"] = aero

    parts = [
        PartSpec(
            part_id="01_uav_fuselage",
            name=f"Streamlined UAV Fuselage ({fl:.0f}mm)",
            role="fuselage",
            shape_type="uav_fuselage",
            params={"length_mm": fl, "radius_mm": fuse_r},
            origin_mm=[0.0, 0.0, 0.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[226, 232, 240],
            visible=vis.get("01_uav_fuselage", True),
        ),
        PartSpec(
            part_id="02_wing_starboard",
            name=f"Starboard NACA {naca} Main Wing",
            role="wing",
            shape_type="naca_airfoil_wing",
            params={"naca_code": naca, "root_chord_mm": cr, "tip_chord_mm": ct, "semi_span_mm": semi_span, "sweep_mm": sweep_mm, "side": 1.0},
            origin_mm=[-fl * 0.06, fuse_r + 1.0 + exp * 24.0, 2.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("02_wing_starboard", True),
        ),
        PartSpec(
            part_id="03_wing_port",
            name=f"Port NACA {naca} Main Wing",
            role="wing",
            shape_type="naca_airfoil_wing",
            params={"naca_code": naca, "root_chord_mm": cr, "tip_chord_mm": ct, "semi_span_mm": semi_span, "sweep_mm": sweep_mm, "side": -1.0},
            origin_mm=[-fl * 0.06, -(fuse_r + 1.0 + exp * 24.0), 2.0],
            material="Aluminum 6061-T6",
            appearance=_mat("Aluminum 6061-T6")["fusion_appearance"],
            color_rgb=[56, 189, 248],
            visible=vis.get("03_wing_port", True),
        ),
        PartSpec(
            part_id="04_h_tail",
            name="Horizontal NACA 0012 Tail Stabilizer",
            role="tail",
            shape_type="box_solid",
            params={"width_mm": cr * 0.55, "length_mm": span * 0.34, "depth_mm": 6.0},
            origin_mm=[fl * 0.42, 0.0, fuse_r * 0.65 + exp * 18.0],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[16, 185, 129],
            visible=vis.get("04_h_tail", True),
        ),
        PartSpec(
            part_id="05_v_tail",
            name="Vertical Tail Fin Stabilizer",
            role="v_tail",
            shape_type="box_solid",
            params={"width_mm": cr * 0.50, "length_mm": 6.0, "depth_mm": span * 0.14},
            origin_mm=[fl * 0.42, 0.0, fuse_r * 0.65 + 7.0 + exp * 28.0],
            material="Titanium Ti-6Al-4V",
            appearance=_mat("Titanium Ti-6Al-4V")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("05_v_tail", True),
        ),
        PartSpec(
            part_id="06_nose_propeller",
            name="2-Blade Nose Propeller",
            role="propeller",
            shape_type="fan_blade_array",
            params={"blade_count": 2, "hub_diameter_mm": 18.0, "rotor_diameter_mm": max(110.0, span * 0.22), "pitch_angle_deg": 22.0, "blade_chord_mm": 14.0, "blade_thickness_mm": 3.0},
            origin_mm=[-fl * 0.50 - 8.0 - exp * 25.0, 0.0, 0.0],
            rotation_deg=[drive_angle_deg, -90.0, 0.0],
            material="Copper C110",
            appearance=_mat("Copper C110")["fusion_appearance"],
            color_rgb=[245, 158, 11],
            visible=vis.get("06_nose_propeller", True),
        ),
    ]
    joints = [
        JointSpec(joint_id="j_fuse_stbd", parent_part_id="01_uav_fuselage", child_part_id="02_wing_starboard", joint_type="rigid"),
        JointSpec(joint_id="j_fuse_port", parent_part_id="01_uav_fuselage", child_part_id="03_wing_port", joint_type="rigid"),
        JointSpec(joint_id="j_fuse_htail", parent_part_id="01_uav_fuselage", child_part_id="04_h_tail", joint_type="rigid"),
        JointSpec(joint_id="j_fuse_vtail", parent_part_id="04_h_tail", child_part_id="05_v_tail", joint_type="rigid"),
        JointSpec(joint_id="j_fuse_prop", parent_part_id="01_uav_fuselage", child_part_id="06_nose_propeller", joint_type="revolute", axis=[1.0, 0.0, 0.0], drive_angle_deg=drive_angle_deg),
    ]
    driver_schema = [
        DriverField(key="wingspan_mm", label="Wingspan", min=360, max=1200, step=20, default=720, unit="mm"),
        DriverField(key="fuselage_length_mm", label="Fuselage Length", min=280, max=750, step=20, default=480, unit="mm"),
        DriverField(key="airspeed_ms", label="Cruise Speed", min=12, max=60, step=2, default=26, unit="m/s"),
        DriverField(key="aoa_deg", label="Angle of Attack", min=-2, max=14, step=1, default=4.5, unit="°"),
    ]
    return AssemblySpec(
        assembly_id="fixed_wing_uav",
        title=f"Fixed-Wing UAV (NACA {naca}, Span {span:.0f}mm, L/D {aero['lift_to_drag']})",
        department="Aeronautical",
        description="Complete fixed-wing UAV aircraft with lofted NACA wings, empennage, fuselage & nose prop.",
        master_drivers=d,
        driver_schema=driver_schema,
        explode_factor=exp,
        drive_angle_deg=drive_angle_deg,
        parts=parts,
        joints=joints,
    )


def _builder_stub_meta() -> Dict[str, Callable[..., AssemblySpec]]:
    return {
        "flanged_shaft_coupling": build_flanged_shaft_coupling,
        "planetary_gear_train": build_planetary_gear_train,
        "piston_crank_slider": build_piston_crank_slider,
        "warren_truss_bridge": build_warren_truss_bridge,
        "rcc_column_beam_frame": build_rcc_column_beam_frame,
        "ducted_fan_propulsor": build_ducted_fan_propulsor,
        "wing_rib_spar_box": build_wing_rib_spar_box,
        "robotic_arm_3dof": build_robotic_arm_3dof,
        "bearing_pillow_block": build_bearing_pillow_block,
        "skived_cpu_heatsink": build_skived_cpu_heatsink,
        "enclosure_pcb_chassis": build_enclosure_pcb_chassis,
        "orthopedic_bone_plate": build_orthopedic_bone_plate,
    }


CATALOG_BUILDERS: Dict[str, Callable[..., AssemblySpec]] = _builder_stub_meta()

EXTENDED_CATALOG_BUILDERS: Dict[str, Callable[..., AssemblySpec]] = {
    "planetary_rover": build_planetary_rover,
    "aerospace_rocket": build_aerospace_rocket,
    "electric_motor": build_electric_motor,
    "parametric_screw": build_parametric_screw,
    "naca_wing_assembly": build_naca_wing_assembly,
    "fixed_wing_uav": build_fixed_wing_uav,
}

ALL_CATALOG_BUILDERS: Dict[str, Callable[..., AssemblySpec]] = {
    **CATALOG_BUILDERS,
    **EXTENDED_CATALOG_BUILDERS,
}


def list_catalog_metadata(include_extended: bool = False) -> List[Dict[str, Any]]:
    """Return compact metadata + driver schemas for core 12 (or all extended) department assemblies."""
    items: List[Dict[str, Any]] = []
    source = ALL_CATALOG_BUILDERS if include_extended else CATALOG_BUILDERS
    for asm_id, fn in source.items():
        spec = fn()
        items.append({
            "assembly_id": spec.assembly_id,
            "title": spec.title,
            "department": spec.department,
            "description": spec.description,
            "part_count": len(spec.parts),
            "joint_count": len(spec.joints),
            "master_drivers": spec.master_drivers,
            "driver_schema": [f.model_dump() for f in spec.driver_schema],
        })
    return items
