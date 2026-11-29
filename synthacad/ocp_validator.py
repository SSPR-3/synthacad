"""Headless OpenCASCADE (build123d + bd_warehouse) 3D B-Rep Validator, Tessellator & STEP Exporter."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import build123d as b3d
from bd_warehouse.bearing import SingleRowDeepGrooveBallBearing
from bd_warehouse.fastener import HexNut, SocketHeadCapScrew
from bd_warehouse.gear import SpurGear

from .aero_physics import naca4_coordinates
from .assembly_schema import AssemblySpec, PartSpec
from .config import EXPORTS_DIR, MATERIAL_CATALOG


def _shift_to_z_min(shape: b3d.Shape, target_z_min: float = 0.0) -> b3d.Shape:
    bb = shape.bounding_box()
    dz = target_z_min - bb.min.Z
    return b3d.Pos(0.0, 0.0, dz) * shape


def _build_aligned_bolt(spec_size: str, length_mm: float, ftype: str) -> b3d.Shape:
    base_bolt = SocketHeadCapScrew(
        size=spec_size,
        length=length_mm,
        fastener_type=ftype,
        simple=True,
        rotation=(180.0, 0.0, 0.0),
    )
    bb = base_bolt.bounding_box()
    head_est = max(4.0, bb.max.Z - bb.min.Z - length_mm)
    return b3d.Pos(0.0, 0.0, -bb.min.Z - head_est) * base_bolt


def _tube_between(p1: Tuple[float, float, float], p2: Tuple[float, float, float], radius: float) -> b3d.Shape:
    """Create a watertight cylindrical strut capped with spheres between two 3D points."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dz = p2[2] - p1[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-3:
        return b3d.Pos(*p1) * b3d.Sphere(radius=radius)
    plane = b3d.Plane(origin=p1, z_dir=(dx, dy, dz))
    with b3d.BuildPart() as bp:
        with b3d.BuildSketch(plane):
            b3d.Circle(radius)
        b3d.extrude(amount=length)
        with b3d.Locations(p1, p2):
            b3d.Sphere(radius=radius)
    return bp.part


def _house_wall_openings(
    w: float,
    d: float,
    h: float,
    wt: float,
    front_door: bool,
    back_door: bool,
    wins: int,
) -> Dict[str, Any]:
    """Shared coordinates for house doors and window cutouts so glass/doors fit with zero overlap."""
    door_w = min(1050.0, max(750.0, w * 0.16))
    door_h = min(2150.0, max(1600.0, h * 0.72))
    win_w = min(1150.0, max(600.0, min(w, d) * 0.16))
    win_h = min(1250.0, max(700.0, h * 0.42))
    win_z = min(max(750.0, h * 0.30), max(400.0, h - win_h - 320.0))

    def _x_slots(has_door: bool) -> List[float]:
        if wins <= 0:
            return []
        usable_half = max(win_w * 0.7, w / 2.0 - wt - 350.0)
        if not has_door:
            if wins == 1:
                return [0.0]
            step = (2.0 * usable_half) / max(1, wins)
            return [-usable_half + step * (i + 0.5) for i in range(wins)]
        # Avoid central door zone [-door_w/2 - 220, +door_w/2 + 220]
        inner_bound = door_w / 2.0 + win_w / 2.0 + 260.0
        outer_bound = max(inner_bound + 50.0, w / 2.0 - wt - win_w / 2.0 - 220.0)
        mid = 0.5 * (inner_bound + outer_bound)
        if wins == 1:
            return [mid]
        if wins == 2:
            return [-mid, mid]
        # 3 or 4 windows split symmetrically across flanks
        per_side = max(1, wins // 2)
        slots: List[float] = []
        for s in (-1.0, 1.0):
            if per_side == 1:
                slots.append(s * mid)
            else:
                for j in range(per_side):
                    frac = j / max(1, per_side - 1)
                    slots.append(s * (inner_bound + frac * (outer_bound - inner_bound)))
        return slots[:wins]

    def _y_slots() -> List[float]:
        if wins <= 0:
            return []
        usable_half = max(win_w * 0.6, d / 2.0 - wt - win_w / 2.0 - 250.0)
        if wins == 1:
            return [0.0]
        count = min(wins, 3)
        step = (2.0 * usable_half) / max(1, count - 1)
        return [-usable_half + i * step for i in range(count)]

    return {
        "door_w": door_w,
        "door_h": door_h,
        "win_w": win_w,
        "win_h": win_h,
        "win_z": win_z,
        "front_x": _x_slots(front_door),
        "back_x": _x_slots(back_door),
        "side_y": _y_slots(),
    }


def build_part_solid(part: PartSpec) -> b3d.Shape:
    """Synthesize a real 3D OpenCASCADE B-Rep solid/compound for any catalog PartSpec in mm."""
    st = part.shape_type.lower()
    p = part.params

    if st == "cylinder":
        dia = float(p.get("diameter_mm", 30.0))
        length = float(p.get("length_mm", 100.0))
        if dia <= 0 or length <= 0:
            raise ValueError(f"Cylinder dimensions must be positive (dia={dia}, len={length}).")
        return b3d.Cylinder(
            radius=dia / 2.0,
            height=length,
            align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN),
        )

    if st == "hollow_ring":
        od = float(p.get("od_mm", 100.0))
        id_mm = float(p.get("id_mm", 80.0))
        h = float(p.get("height_mm", 20.0))
        if id_mm <= 0 or od <= id_mm or h <= 0:
            raise ValueError(f"Invalid hollow_ring dims (od={od}, id={id_mm}, h={h}).")
        with b3d.BuildPart() as bp:
            b3d.Cylinder(radius=od / 2.0, height=h, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            b3d.Cylinder(radius=id_mm / 2.0, height=h, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
        return bp.part

    if st == "box_solid":
        w = float(p.get("width_mm", 50.0))
        l = float(p.get("length_mm", 50.0))
        d = float(p.get("depth_mm", 20.0))
        if w <= 0 or l <= 0 or d <= 0:
            raise ValueError(f"box_solid dims must be positive ({w}x{l}x{d}).")
        return b3d.Box(w, l, d, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))

    if st == "grid_box_array":
        nx = max(1, int(p.get("nx", 2)))
        ny = max(1, int(p.get("ny", 2)))
        dx = float(p.get("dx_mm", 120.0))
        dy = float(p.get("dy_mm", 120.0))
        bw = float(p.get("box_w", 20.0))
        bl = float(p.get("box_l", 20.0))
        bh = float(p.get("box_h", 40.0))
        boxes = []
        for ix in range(nx):
            for iy in range(ny):
                cx = (ix - (nx - 1) / 2.0) * dx
                cy = (iy - (ny - 1) / 2.0) * dy
                boxes.append(b3d.Pos(cx, cy, 0.0) * b3d.Box(bw, bl, bh, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)))
        return b3d.Compound(children=boxes)

    if st == "enclosure_shell":
        w = float(p.get("width_mm", 120.0))
        l = float(p.get("length_mm", 85.0))
        h = float(p.get("height_mm", 36.0))
        wt = max(1.5, float(p.get("wall_mm", 3.0)))
        with b3d.BuildPart() as bp:
            b3d.Box(w, l, h, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            b3d.Pos(0.0, 0.0, wt) * b3d.Box(w - 2.0 * wt, l - 2.0 * wt, h, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
        return bp.part

    if st == "circular_flange":
        od = float(p.get("width_mm", 130.0))
        depth = float(p.get("depth_mm", 14.0))
        bore = float(p.get("center_bore", 30.2))
        bolt_count = max(2, int(p.get("bolt_count", 6)))
        pcd = float(p.get("pcd_mm", (od + bore) / 2.0))
        bolt_hole = float(p.get("bolt_hole_mm", 9.0))
        fillet_r = float(p.get("fillet_mm", 0.0))

        if bore + 4.0 > od:
            raise ValueError(f"Center bore ({bore}mm) violates 2.0mm safety wall on flange OD ({od}mm).")
        if (pcd + bolt_hole + 4.0) > od or (pcd - bolt_hole - 4.0) < bore:
            raise ValueError(f"Bolt pattern on PCD {pcd}mm violates 2.0mm clearance margin.")

        with b3d.BuildPart() as bp:
            b3d.Cylinder(radius=od / 2.0, height=depth, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            if bore > 0:
                b3d.Cylinder(radius=bore / 2.0, height=depth, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
            with b3d.Locations(*[
                (
                    (pcd / 2.0) * math.cos(2.0 * math.pi * i / bolt_count - math.pi / 2.0),
                    (pcd / 2.0) * math.sin(2.0 * math.pi * i / bolt_count - math.pi / 2.0),
                    0.0,
                )
                for i in range(bolt_count)
            ]):
                b3d.Cylinder(radius=bolt_hole / 2.0, height=depth, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
            if 0.0 < fillet_r < depth * 0.4:
                try:
                    outer_edges = bp.edges().filter_by(lambda e: abs(e.radius - od / 2.0) < 0.05)
                    if len(outer_edges) > 0:
                        b3d.fillet(outer_edges, radius=fillet_r)
                except Exception:
                    pass
        return bp.part

    if st == "rectangular_plate":
        w = float(p.get("width_mm", 100.0))
        l = float(p.get("length_mm", 120.0))
        d = float(p.get("depth_mm", 15.0))
        bore = float(p.get("center_bore", 0.0))
        fillet_r = float(p.get("fillet_mm", 0.0))
        if bore > 0 and bore + 4.0 > min(w, l):
            raise ValueError(f"Bore ({bore}mm) violates 2.0mm safety wall on {w}x{l}mm plate.")
        with b3d.BuildPart() as bp:
            b3d.Box(w, l, d, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            if fillet_r > 0 and 2.0 * fillet_r < min(w, l):
                vert_edges = bp.edges().filter_by(b3d.Axis.Z)
                if len(vert_edges) > 0:
                    b3d.fillet(vert_edges, radius=fillet_r)
            if bore > 0:
                b3d.Cylinder(radius=bore / 2.0, height=d, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
        return bp.part

    if st == "slotted_plate":
        w = float(p.get("width_mm", 120.0))
        l = float(p.get("length_mm", 80.0))
        d = float(p.get("depth_mm", 14.0))
        slot_w = max(6.0, min(float(p.get("center_bore", 12.0)) or 12.0, w * 0.25))
        slot_l = max(slot_w * 1.5, min(l * 0.5, l - 20.0))
        dx = w * 0.28
        with b3d.BuildPart() as bp:
            b3d.Box(w, l, d, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            with b3d.BuildSketch():
                with b3d.Locations((-dx, 0.0), (dx, 0.0)):
                    b3d.SlotOverall(height=slot_w, width=slot_l, rotation=90)
            b3d.extrude(amount=d, mode=b3d.Mode.SUBTRACT)
        return bp.part

    if st == "l_bracket":
        h = float(p.get("width_mm", 90.0))
        b = float(p.get("length_mm", 80.0))
        d = float(p.get("depth_mm", 12.0))
        t = max(2.5, min(d, min(h, b) * 0.35))
        pts = [(-b / 2, h / 2), (b / 2, h / 2), (b / 2, h / 2 - t), (-b / 2 + t, h / 2 - t), (-b / 2 + t, -h / 2), (-b / 2, -h / 2)]
        with b3d.BuildPart() as bp:
            with b3d.BuildSketch():
                with b3d.BuildLine():
                    b3d.Polyline(*pts, close=True)
                b3d.make_face()
            b3d.extrude(amount=d)
        return bp.part

    if st == "spur_gear":
        mod = float(p.get("module_mm", 2.0))
        teeth = int(p.get("tooth_count", 16))
        thk = float(p.get("thickness_mm", 12.0))
        bore = float(p.get("bore_mm", 8.0))
        gear = _shift_to_z_min(SpurGear(module=mod, tooth_count=teeth, pressure_angle=20.0, thickness=thk), 0.0)
        if bore > 0:
            hole = b3d.Cylinder(radius=bore / 2.0, height=thk + 2.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            gear = gear - (b3d.Pos(0.0, 0.0, -1.0) * hole)
        return gear

    if st == "warren_truss_wall":
        span = float(p.get("span_mm", 600.0))
        bays = max(3, int(p.get("bay_count", 6)))
        h = float(p.get("height_mm", 95.0))
        m_thk = float(p.get("member_mm", 8.0))
        bay_w = span / bays
        items = [
            b3d.Box(span, m_thk, m_thk, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)),
            b3d.Pos(0.0, 0.0, h - m_thk) * b3d.Box(span - bay_w * 0.5, m_thk, m_thk, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)),
        ]
        diag_len = math.hypot(bay_w / 2.0, h - m_thk)
        ang_deg = math.degrees(math.atan2(bay_w / 2.0, h - m_thk))
        for b_i in range(bays):
            x_left = -span / 2.0 + b_i * bay_w
            x_mid = x_left + bay_w / 2.0
            x_right = x_left + bay_w
            strut = b3d.Box(m_thk * 0.8, m_thk * 0.8, diag_len)
            items.append(b3d.Pos((x_left + x_mid) / 2.0, 0.0, h / 2.0) * b3d.Rot(0.0, ang_deg, 0.0) * strut)
            items.append(b3d.Pos((x_mid + x_right) / 2.0, 0.0, h / 2.0) * b3d.Rot(0.0, -ang_deg, 0.0) * strut)
        return b3d.Compound(children=items)

    if st == "fan_blade_array":
        cnt = max(2, int(p.get("blade_count", 5)))
        hub_d = float(p.get("hub_diameter_mm", 38.0))
        r_dia = float(p.get("rotor_diameter_mm", 160.0))
        pitch = float(p.get("pitch_angle_deg", 24.0))
        chord = float(p.get("blade_chord_mm", 18.0))
        b_thk = float(p.get("blade_thickness_mm", 3.0))
        blade_span = max(8.0, (r_dia - hub_d) / 2.0 - 0.5)
        naca_pts = naca4_coordinates("2412", chord_mm=chord, num_pts=14, center_chord=True)
        # Scale thickness slightly so small impeller blades stay robustly manifold
        scale_t = max(1.0, b_thk / (0.12 * chord))
        scaled_pts = [(x, y * scale_t) for x, y in naca_pts]
        with b3d.BuildPart() as bp_blade:
            with b3d.BuildSketch(b3d.Plane.YZ):
                with b3d.BuildLine():
                    b3d.Polyline(*scaled_pts, close=True)
                b3d.make_face()
            b3d.extrude(amount=blade_span / 2.0, both=True)
        blade_shape = bp_blade.part
        rotated = b3d.Pos((hub_d / 2.0) + blade_span / 2.0 + 0.25, 0.0, 0.0) * b3d.Rot(pitch, 0.0, 0.0) * blade_shape
        return b3d.Compound(children=[b3d.Rot(0.0, 0.0, 360.0 * i / cnt) * rotated for i in range(cnt)])

    if st == "wing_rib_array":
        span = float(p.get("wingspan_mm", 280.0))
        chord = float(p.get("chord_mm", 120.0))
        ribs = max(2, int(p.get("rib_count", 5)))
        rib_t = float(p.get("rib_thickness_mm", 5.0))
        naca_code = str(p.get("naca_code", "2412"))
        fx = float(p.get("front_spar_x", -chord * 0.22))
        rx = float(p.get("rear_spar_x", chord * 0.22))
        fb = float(p.get("front_bore_mm", 10.3))
        rb = float(p.get("rear_bore_mm", 8.3))
        airfoil_pts = naca4_coordinates(naca_code, chord_mm=chord, num_pts=20, center_chord=True)
        with b3d.BuildPart() as bp:
            with b3d.BuildSketch():
                with b3d.BuildLine():
                    b3d.Polyline(*airfoil_pts, close=True)
                b3d.make_face()
            b3d.extrude(amount=rib_t)
            with b3d.Locations((fx, 0.0, 0.0)):
                b3d.Cylinder(radius=fb / 2.0, height=rib_t, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
            with b3d.Locations((rx, 0.0, 0.0)):
                b3d.Cylinder(radius=rb / 2.0, height=rib_t, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
        single_rib = bp.part
        z_start = 10.0
        z_end = max(z_start + rib_t, span - 10.0 - rib_t)
        step = (z_end - z_start) / max(1, ribs - 1)
        return b3d.Compound(children=[b3d.Pos(0.0, 0.0, z_start + i * step) * single_rib for i in range(ribs)])

    if st == "heatsink_fin_array":
        w = float(p.get("width_mm", 86.0))
        l = float(p.get("length_mm", 86.0))
        fins = max(2, int(p.get("fin_count", 12)))
        fh = float(p.get("fin_height_mm", 32.0))
        ft = float(p.get("fin_thickness_mm", 2.0))
        pitch_x = (w - ft) / max(1, fins - 1)
        fin = b3d.Box(ft, l, fh, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        return b3d.Compound(children=[b3d.Pos(-w / 2.0 + ft / 2.0 + i * pitch_x, 0.0, 0.0) * fin for i in range(fins)])

    if st == "bone_plate":
        pl = float(p.get("length_mm", 110.0))
        pw = float(p.get("width_mm", 16.0))
        pt = float(p.get("thickness_mm", 4.5))
        holes = max(2, int(p.get("hole_count", 6)))
        hd = float(p.get("hole_dia_mm", 4.5))
        usable = max(20.0, pl - pw * 1.5)
        step = usable / max(1, holes - 1)
        with b3d.BuildPart() as bp:
            with b3d.BuildSketch():
                b3d.SlotOverall(width=pl, height=pw)
            b3d.extrude(amount=pt)
            with b3d.Locations(*[(-usable / 2.0 + i * step, 0.0, 0.0) for i in range(holes)]):
                b3d.Cylinder(radius=hd / 2.0, height=pt, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
        return bp.part

    if st == "screw_line_array":
        pl = float(p.get("length_mm", 110.0))
        pw = float(p.get("plate_width_mm", 16.0))
        holes = max(2, int(p.get("hole_count", 6)))
        spec = part.standard_part
        size_str = spec.size if spec else "M4-0.7"
        s_len = float(spec.length_mm if spec else p.get("screw_length_mm", 20.0))
        ftype = spec.standard if (spec and spec.standard in SocketHeadCapScrew.types()) else "iso4762"
        usable = max(20.0, pl - pw * 1.5)
        step = usable / max(1, holes - 1)
        # Default orientation: head in +Z (>=0), shank extending downward -Z through plate holes
        bolt = SocketHeadCapScrew(size=size_str, length=s_len, fastener_type=ftype, simple=True)
        return b3d.Compound(children=[b3d.Pos(-usable / 2.0 + i * step, 0.0, 0.0) * bolt for i in range(holes)])

    if st == "bearing_ring":
        id_mm = float(p.get("id_mm", 10.0))
        od_mm = float(p.get("od_mm", 30.0))
        w_mm = float(p.get("width_mm", 9.0))
        spec = part.standard_part
        if spec and spec.size in SingleRowDeepGrooveBallBearing.sizes("SKT"):
            return _shift_to_z_min(SingleRowDeepGrooveBallBearing(size=spec.size, bearing_type="SKT"), 0.0)
        with b3d.BuildPart() as bp:
            b3d.Cylinder(radius=od_mm / 2.0, height=w_mm, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            b3d.Cylinder(radius=id_mm / 2.0, height=w_mm, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
        return bp.part

    if st == "bolt_circle_array":
        bolt_count = max(2, int(p.get("bolt_count", 6)))
        pcd = float(p.get("pcd_mm", 80.0))
        spec = part.standard_part
        size_str = spec.size if spec else "M8-1.25"
        length_mm = float(spec.length_mm if spec else p.get("length_mm", 30.0))
        ftype = spec.standard if (spec and spec.standard in SocketHeadCapScrew.types()) else "iso4762"
        aligned_bolt = _build_aligned_bolt(size_str, length_mm, ftype)
        return b3d.Compound(children=[
            b3d.Pos((pcd / 2.0) * math.cos(2.0 * math.pi * i / bolt_count - math.pi / 2.0), (pcd / 2.0) * math.sin(2.0 * math.pi * i / bolt_count - math.pi / 2.0), 0.0) * aligned_bolt
            for i in range(bolt_count)
        ])

    if st == "nut_circle_array":
        bolt_count = max(2, int(p.get("bolt_count", 6)))
        pcd = float(p.get("pcd_mm", 80.0))
        spec = part.standard_part
        size_str = spec.size if spec else "M8-1.25"
        ftype = spec.standard if (spec and spec.standard in HexNut.types()) else "iso4032"
        base_nut = _shift_to_z_min(HexNut(size=size_str, fastener_type=ftype, simple=True), 0.0)
        return b3d.Compound(children=[
            b3d.Pos((pcd / 2.0) * math.cos(2.0 * math.pi * i / bolt_count - math.pi / 2.0), (pcd / 2.0) * math.sin(2.0 * math.pi * i / bolt_count - math.pi / 2.0), 0.0) * base_nut
            for i in range(bolt_count)
        ])

    if st == "cone_solid":
        r_bot = max(0.5, float(p.get("bottom_radius_mm", 20.0)))
        r_top = max(0.5, float(p.get("top_radius_mm", 5.0)))
        h = max(1.0, float(p.get("height_mm", 60.0)))
        return b3d.Cone(
            bottom_radius=r_bot,
            top_radius=r_top,
            height=h,
            align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN),
        )

    if st == "sphere_solid":
        rad = max(0.5, float(p.get("radius_mm", 25.0)))
        return b3d.Sphere(radius=rad)

    if st == "house_wall_shell":
        w = max(1200.0, float(p.get("width_mm", 8000.0)))
        d = max(1200.0, float(p.get("depth_mm", 6000.0)))
        h = max(1500.0, float(p.get("height_mm", 3000.0)))
        wt = max(120.0, float(p.get("wall_t_mm", 250.0)))
        eff_h = max(1200.0, h - 6.0)
        f_door = bool(p.get("front_door", True))
        b_door = bool(p.get("back_door", False))
        wins = max(0, min(4, int(p.get("windows_per_wall", 2))))
        op = _house_wall_openings(w, d, eff_h, wt, f_door, b_door, wins)
        with b3d.BuildPart() as bp:
            b3d.Box(w, d, eff_h, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            with b3d.Locations((0.0, 0.0, -10.0)):
                b3d.Box(w - 2.0 * wt, d - 2.0 * wt, eff_h + 20.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
            if f_door:
                with b3d.Locations((0.0, -d / 2.0 + wt / 2.0, -5.0)):
                    b3d.Box(op["door_w"], wt + 40.0, op["door_h"] + 5.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
            if b_door:
                with b3d.Locations((0.0, d / 2.0 - wt / 2.0, -5.0)):
                    b3d.Box(op["door_w"], wt + 40.0, op["door_h"] + 5.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
            front_locs = [(wx, -d / 2.0 + wt / 2.0, op["win_z"]) for wx in op["front_x"]]
            back_locs = [(wx, d / 2.0 - wt / 2.0, op["win_z"]) for wx in op["back_x"]]
            if front_locs or back_locs:
                with b3d.Locations(*(front_locs + back_locs)):
                    b3d.Box(op["win_w"], wt + 40.0, op["win_h"], align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
            side_locs = [(-w / 2.0 + wt / 2.0, wy, op["win_z"]) for wy in op["side_y"]] + [(w / 2.0 - wt / 2.0, wy, op["win_z"]) for wy in op["side_y"]]
            if side_locs:
                with b3d.Locations(*side_locs):
                    b3d.Box(wt + 40.0, op["win_w"], op["win_h"], align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
        return bp.part

    if st == "house_window_panes":
        w = max(1200.0, float(p.get("width_mm", 8000.0)))
        d = max(1200.0, float(p.get("depth_mm", 6000.0)))
        eff_h = max(1200.0, float(p.get("height_mm", 3000.0)) - 6.0)
        wt = max(120.0, float(p.get("wall_t_mm", 250.0)))
        wins = max(0, min(4, int(p.get("windows_per_wall", 2))))
        op = _house_wall_openings(w, d, eff_h, wt, bool(p.get("front_door", True)), bool(p.get("back_door", True)), wins)
        panes: List[b3d.Shape] = []
        pw = max(120.0, op["win_w"] - 20.0)
        ph = max(120.0, op["win_h"] - 20.0)
        pz = op["win_z"] + 10.0
        for wx in op["front_x"]:
            panes.append(b3d.Pos(wx, -d / 2.0 + wt / 2.0, pz) * b3d.Box(pw, 28.0, ph, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)))
        for wx in op["back_x"]:
            panes.append(b3d.Pos(wx, d / 2.0 - wt / 2.0, pz) * b3d.Box(pw, 28.0, ph, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)))
        for wy in op["side_y"]:
            panes.append(b3d.Pos(-w / 2.0 + wt / 2.0, wy, pz) * b3d.Box(28.0, pw, ph, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)))
            panes.append(b3d.Pos(w / 2.0 - wt / 2.0, wy, pz) * b3d.Box(28.0, pw, ph, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)))
        if not panes:
            panes.append(b3d.Box(40.0, 40.0, 40.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)))
        return b3d.Compound(children=panes)

    if st == "house_door_panels":
        w = max(1200.0, float(p.get("width_mm", 8000.0)))
        d = max(1200.0, float(p.get("depth_mm", 6000.0)))
        wt = max(120.0, float(p.get("wall_t_mm", 250.0)))
        f_door = bool(p.get("front_door", True))
        b_door = bool(p.get("back_door", False))
        op = _house_wall_openings(w, d, 2994.0, wt, f_door, b_door, 0)
        doors: List[b3d.Shape] = []
        dw = max(300.0, op["door_w"] - 20.0)
        dh = max(900.0, op["door_h"] - 14.0)
        if f_door:
            doors.append(b3d.Pos(0.0, -d / 2.0 + wt / 2.0, 4.0) * b3d.Box(dw, 44.0, dh, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)))
        if b_door:
            doors.append(b3d.Pos(0.0, d / 2.0 - wt / 2.0, 4.0) * b3d.Box(dw, 44.0, dh, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)))
        if not doors:
            doors.append(b3d.Box(40.0, 40.0, 40.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)))
        return b3d.Compound(children=doors)

    if st == "house_roof":
        w = max(1500.0, float(p.get("width_mm", 8900.0)))
        d = max(1500.0, float(p.get("depth_mm", 6900.0)))
        rstyle = str(p.get("roof_style", "gable")).lower()
        pitch_h = max(300.0, float(p.get("pitch_h_mm", 1800.0)))
        if rstyle == "flat":
            return b3d.Box(w, d, 240.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        if rstyle == "hip":
            with b3d.BuildPart() as bp:
                with b3d.BuildSketch(b3d.Plane.XY):
                    b3d.Rectangle(w, d)
                with b3d.BuildSketch(b3d.Plane.XY.offset(pitch_h)):
                    b3d.Rectangle(max(300.0, w - d * 0.72), 180.0)
                b3d.loft()
            return _shift_to_z_min(bp.part, 0.0)
        with b3d.BuildPart() as bp:
            with b3d.BuildSketch(b3d.Plane.YZ):
                with b3d.BuildLine():
                    b3d.Polyline((-d / 2.0, 0.0), (0.0, pitch_h), (d / 2.0, 0.0), close=True)
                b3d.make_face()
            b3d.extrude(amount=w / 2.0, both=True)
        return _shift_to_z_min(bp.part, 0.0)

    if st == "car_body_shell":
        l = max(2500.0, float(p.get("length_mm", 4200.0)))
        w = max(1200.0, float(p.get("width_mm", 1740.0)))
        h = max(380.0, float(p.get("height_mm", 560.0)))
        wb = max(1500.0, float(p.get("wheelbase_mm", 2700.0)))
        arch_r = max(220.0, float(p.get("arch_radius_mm", 365.0)))
        clr = float(p.get("clearance_mm", 160.0))
        wheel_z = float(p.get("wheel_z_mm", 330.0))
        z_cut = wheel_z - clr
        y_center = w / 2.0 - 105.0
        with b3d.BuildPart() as bp:
            with b3d.BuildSketch(b3d.Plane.XZ):
                with b3d.BuildLine():
                    b3d.Polyline(
                        (-l * 0.50, 0.0),
                        (l * 0.50, 0.0),
                        (l * 0.50, h * 0.44),
                        (l * 0.43, h * 0.72),
                        (l * 0.16, h * 0.96),
                        (-l * 0.44, h * 1.00),
                        (-l * 0.50, h * 0.78),
                        close=True,
                    )
                b3d.make_face()
            b3d.extrude(amount=w / 2.0, both=True)
            with b3d.Locations(
                (wb / 2.0, -y_center, z_cut),
                (wb / 2.0, y_center, z_cut),
                (-wb / 2.0, -y_center, z_cut),
                (-wb / 2.0, y_center, z_cut),
            ):
                b3d.Cylinder(radius=arch_r, height=240.0, rotation=(90.0, 0.0, 0.0), mode=b3d.Mode.SUBTRACT)
        return _shift_to_z_min(bp.part, 0.0)

    if st == "car_cabin_glass":
        l = max(800.0, float(p.get("length_mm", 2000.0)))
        w = max(800.0, float(p.get("width_mm", 1400.0)))
        h = max(250.0, float(p.get("height_mm", 420.0)))
        bstyle = str(p.get("body_style", "coupe")).lower()
        top_scale_x = 0.76 if bstyle == "suv" else 0.62
        with b3d.BuildPart() as bp:
            with b3d.BuildSketch(b3d.Plane.XY):
                b3d.Rectangle(l, w)
            with b3d.BuildSketch(b3d.Plane.XY.offset(h)):
                with b3d.Locations((-l * 0.08, 0.0)):
                    b3d.Rectangle(l * top_scale_x, w * 0.78)
            b3d.loft()
        return _shift_to_z_min(bp.part, 0.0)

    if st == "car_spoiler":
        span = max(600.0, float(p.get("wing_span_mm", 1600.0)))
        chord = max(100.0, float(p.get("chord_mm", 220.0)))
        pylon_h = max(60.0, float(p.get("pylon_h_mm", 130.0)))
        with b3d.BuildPart() as bp:
            with b3d.Locations((0.0, -span * 0.28, 0.0), (0.0, span * 0.28, 0.0)):
                b3d.Box(chord * 0.55, 28.0, pylon_h, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            with b3d.Locations((0.0, 0.0, pylon_h)):
                b3d.Box(chord, span, 26.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            with b3d.Locations((0.0, -span / 2.0 + 9.0, pylon_h - 15.0), (0.0, span / 2.0 - 9.0, pylon_h - 15.0)):
                b3d.Box(chord * 1.15, 18.0, 75.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        return _shift_to_z_min(bp.part, 0.0)

    if st == "spoked_wheel":
        od = max(200.0, float(p.get("outer_dia_mm", 660.0)))
        w = max(30.0, float(p.get("width_mm", 235.0)))
        spokes = max(3, min(12, int(p.get("spokes", 5))))
        r_outer = od / 2.0
        r_rim = r_outer * 0.65
        r_hub = r_outer * 0.24
        spoke_len = max(20.0, (r_rim - r_hub) + r_outer * 0.08)
        spoke_w = max(14.0, r_outer * 0.09)
        with b3d.BuildPart() as bp:
            b3d.Cylinder(radius=r_outer, height=w, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.CENTER))
            b3d.Cylinder(radius=r_rim, height=w + 4.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.CENTER), mode=b3d.Mode.SUBTRACT)
            b3d.Cylinder(radius=r_hub, height=w * 0.85, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.CENTER))
            with b3d.PolarLocations(radius=(r_hub + r_rim) / 2.0, count=spokes):
                b3d.Box(spoke_len, spoke_w, max(12.0, w * 0.36))
        return b3d.Rot(90.0, 0.0, 0.0) * bp.part

    if st == "bike_tubular_frame":
        wb = max(900.0, float(p.get("wheelbase_mm", 1440.0)))
        wr = max(200.0, float(p.get("wheel_r_mm", 320.0)))
        hx = float(p.get("head_x_mm", 430.0))
        hz = float(p.get("head_z_mm", 930.0))
        tube_r = max(12.0, float(p.get("tube_dia_mm", 38.0)) / 2.0)
        wx = wb / 2.0
        dx_f = wx - hx
        dz_f = wr - hz
        head_top = (hx + 0.085 * dx_f, 0.0, hz + 0.085 * dz_f)
        head_bot = (hx + 0.165 * dx_f, 0.0, hz + 0.165 * dz_f)
        seat_node = (-wb * 0.20, 0.0, wr + 220.0)
        bb_node = (-wb * 0.08, 0.0, max(165.0, wr - 105.0))
        eng_front = (hx * 0.42, 0.0, max(175.0, wr - 95.0))
        swing_y = max(125.0, wr * 0.40)
        rear_axle_l = (-wb / 2.0, -swing_y, wr)
        rear_axle_r = (-wb / 2.0, swing_y, wr)
        piv_l = (bb_node[0], -swing_y, wr + 20.0)
        piv_r = (bb_node[0], swing_y, wr + 20.0)
        struts = [
            _tube_between(head_bot, head_top, max(tube_r * 1.1, 22.0)),
            _tube_between(head_top, seat_node, tube_r),
            _tube_between(head_bot, eng_front, tube_r),
            _tube_between(eng_front, bb_node, tube_r),
            _tube_between(bb_node, seat_node, tube_r),
            _tube_between(bb_node, piv_l, tube_r * 0.8),
            _tube_between(bb_node, piv_r, tube_r * 0.8),
            _tube_between(piv_l, rear_axle_l, tube_r * 0.85),
            _tube_between(piv_r, rear_axle_r, tube_r * 0.85),
            _tube_between((seat_node[0], -swing_y * 0.75, seat_node[2]), rear_axle_l, tube_r * 0.65),
            _tube_between((seat_node[0], swing_y * 0.75, seat_node[2]), rear_axle_r, tube_r * 0.65),
        ]
        return b3d.Compound(children=struts)

    if st == "bike_fork_assembly":
        wx = float(p.get("wheel_x_mm", 720.0))
        wr = max(200.0, float(p.get("wheel_r_mm", 320.0)))
        flen = max(400.0, float(p.get("fork_len_mm", 680.0)))
        rake = float(p.get("rake_angle_deg", 25.0))
        hb_w = max(450.0, float(p.get("handlebar_w_mm", 740.0)))
        tire_w = max(30.0, float(p.get("tire_w_mm", 150.0)))
        hx = wx - flen * math.sin(math.radians(rake))
        hz = wr + flen * math.cos(math.radians(rake))
        y_fork = tire_w / 2.0 + 38.0
        t_low = 0.27
        lx = hx + t_low * (wx - hx)
        lz = hz + t_low * (wr - hz)
        parts_out: List[b3d.Shape] = [
            _tube_between((wx, -y_fork, wr), (hx, -y_fork, hz), 17.0),
            _tube_between((wx, y_fork, wr), (hx, y_fork, hz), 17.0),
            _tube_between((hx, -y_fork, hz), (hx, y_fork, hz), 16.0),
            _tube_between((lx, -y_fork, lz), (lx, y_fork, lz), 15.0),
            _tube_between((hx - 20.0, -hb_w / 2.0, hz + 18.0), (hx - 20.0, hb_w / 2.0, hz + 18.0), 12.0),
        ]
        return b3d.Compound(children=parts_out)

    if st == "naca_airfoil_wing":
        naca_code = str(p.get("naca_code", "2412"))
        cr = max(30.0, float(p.get("root_chord_mm", 160.0)))
        ct = max(20.0, float(p.get("tip_chord_mm", 96.0)))
        semi_span = max(30.0, float(p.get("semi_span_mm", 320.0)))
        sweep_mm = float(p.get("sweep_mm", 40.0))
        side = 1.0 if float(p.get("side", 1.0)) >= 0 else -1.0
        root_pts = naca4_coordinates(naca_code, chord_mm=cr, num_pts=20, center_chord=True)
        tip_pts = [(x + sweep_mm, z) for x, z in naca4_coordinates(naca_code, chord_mm=ct, num_pts=20, center_chord=True)]
        # Explicit planes guarantee local (X, Y) = (World +X, World +Z) while side=+1/+Y extends outward on starboard and side=-1/-Y on port
        p_root = b3d.Plane(origin=(0.0, 0.0, 0.0), x_dir=(1.0, 0.0, 0.0), z_dir=(0.0, -1.0, 0.0))
        p_tip = b3d.Plane(origin=(0.0, side * semi_span, 0.0), x_dir=(1.0, 0.0, 0.0), z_dir=(0.0, -1.0, 0.0))
        with b3d.BuildPart() as bp:
            with b3d.BuildSketch(p_root):
                with b3d.BuildLine():
                    b3d.Polyline(*root_pts, close=True)
                b3d.make_face()
            with b3d.BuildSketch(p_tip):
                with b3d.BuildLine():
                    b3d.Polyline(*tip_pts, close=True)
                b3d.make_face()
            b3d.loft()
        return bp.part

    if st == "uav_fuselage":
        length = max(160.0, float(p.get("length_mm", 480.0)))
        rad = max(14.0, float(p.get("radius_mm", 32.0)))
        stations = [
            (-0.50 * length, max(5.0, rad * 0.25)),
            (-0.28 * length, rad * 0.85),
            (-0.04 * length, rad),
            (0.22 * length, rad * 0.72),
            (0.50 * length, max(6.0, rad * 0.28)),
        ]
        with b3d.BuildPart() as bp:
            for x_pos, r_st in stations:
                with b3d.BuildSketch(b3d.Plane.YZ.offset(x_pos)):
                    b3d.Circle(r_st)
            b3d.loft()
        return bp.part

    if st == "rocket_nozzle_bell":
        r_th = max(4.0, float(p.get("throat_dia_mm", 19.0)) / 2.0)
        r_ex = max(r_th + 4.0, float(p.get("exit_dia_mm", 50.0)) / 2.0)
        h = max(18.0, float(p.get("height_mm", 52.0)))
        r_in = r_th * 1.45
        prof_pts = [
            (r_ex * 0.88, 0.0),
            (r_ex, 0.0),
            (r_th + (r_ex - r_th) * 0.45, h * 0.45),
            (r_th + 2.5, h * 0.78),
            (r_in + 2.5, h),
            (r_in, h),
            (r_th, h * 0.78),
            (r_th + (r_ex - r_th) * 0.35, h * 0.45),
        ]
        with b3d.BuildPart() as bp:
            with b3d.BuildSketch(b3d.Plane.XZ):
                with b3d.BuildLine():
                    b3d.Polyline(*prof_pts, close=True)
                b3d.make_face()
            b3d.revolve(axis=b3d.Axis.Z)
        return _shift_to_z_min(bp.part, 0.0)

    if st == "delta_fin_array":
        r_body = max(10.0, float(p.get("body_radius_mm", 40.5)))
        n_fins = max(3, min(6, int(p.get("fin_count", 4))))
        span = max(15.0, float(p.get("fin_span_mm", 52.0)))
        chord = max(25.0, float(p.get("fin_chord_mm", 95.0)))
        thk = max(2.0, float(p.get("fin_thickness_mm", 4.0)))
        fin_pts = [
            (r_body, 0.0),
            (r_body, chord),
            (r_body + span, chord * 0.40),
            (r_body + span, 0.0),
        ]
        with b3d.BuildPart() as bp_fin:
            with b3d.BuildSketch(b3d.Plane.XZ):
                with b3d.BuildLine():
                    b3d.Polyline(*fin_pts, close=True)
                b3d.make_face()
            b3d.extrude(amount=thk / 2.0, both=True)
        one_fin = bp_fin.part
        return b3d.Compound(children=[b3d.Rot(0.0, 0.0, 360.0 * i / n_fins) * one_fin for i in range(n_fins)])

    if st == "finned_motor_housing":
        dia = max(24.0, float(p.get("diameter_mm", 86.0)))
        length = max(20.0, float(p.get("length_mm", 96.0)))
        fins = max(6, min(24, int(p.get("fin_count", 16))))
        fin_h = max(2.0, float(p.get("fin_height_mm", 4.5)))
        r_outer = dia / 2.0
        with b3d.BuildPart() as bp:
            b3d.Cylinder(radius=r_outer, height=length, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            with b3d.PolarLocations(radius=r_outer + fin_h / 2.0 - 0.5, count=fins):
                b3d.Box(fin_h + 1.0, 2.5, length * 0.90, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        return bp.part

    if st == "rover_axle_array":
        cw = float(p.get("chassis_width_mm", 160.0))
        cl = float(p.get("chassis_length_mm", 240.0))
        wc = 4 if int(p.get("wheel_count", 6)) <= 4 else 6
        gap = float(p.get("arm_gap_mm", 18.0))
        axle_r = max(2.5, float(p.get("axle_radius_mm", 6.0)))
        ys = [cl * 0.38, 0.0, -cl * 0.38] if wc == 6 else [cl * 0.38, -cl * 0.38]
        ax_len = max(6.0, gap - 1.0)
        axles: List[b3d.Shape] = []
        for side in (-1.0, 1.0):
            ax_x = side * (cw / 2.0 + gap / 2.0)
            for yp in ys:
                bar = b3d.Rot(0.0, 90.0, 0.0) * b3d.Cylinder(
                    radius=axle_r, height=ax_len, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.CENTER)
                )
                axles.append(b3d.Pos(ax_x, yp, 0.0) * bar)
        return b3d.Compound(children=axles)

    if st == "rover_wheel_array":
        cw = float(p.get("chassis_width_mm", 160.0))
        cl = float(p.get("chassis_length_mm", 240.0))
        wc = 4 if int(p.get("wheel_count", 6)) <= 4 else 6
        wd = max(24.0, float(p.get("wheel_diameter_mm", 65.0)))
        ww = max(12.0, float(p.get("wheel_width_mm", 28.0)))
        gap = float(p.get("arm_gap_mm", 18.0))
        wr = wd / 2.0
        ys = [cl * 0.38, 0.0, -cl * 0.38] if wc == 6 else [cl * 0.38, -cl * 0.38]
        wheels: List[b3d.Shape] = []
        for side in (-1.0, 1.0):
            wx = side * (cw / 2.0 + gap + ww / 2.0)
            for yp in ys:
                with b3d.BuildPart() as bp_w:
                    b3d.Cylinder(radius=wr, height=ww, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.CENTER))
                    with b3d.Locations((0.0, 0.0, side * (ww / 2.0 + 1.5))):
                        b3d.Cylinder(
                            radius=wr * 0.46, height=3.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.CENTER)
                        )
                wheels.append(b3d.Pos(wx, yp, 0.0) * b3d.Rot(0.0, 90.0, 0.0) * bp_w.part)
        return b3d.Compound(children=wheels)

    if st == "iso_screw_single":
        spec = part.standard_part
        size_str = spec.size if spec else "M8-1.25"
        s_len = float(spec.length_mm if spec else p.get("length_mm", 40.0))
        ftype = spec.standard if (spec and spec.standard in SocketHeadCapScrew.types()) else "iso4762"
        avail = list(SocketHeadCapScrew.sizes(ftype))
        if size_str not in avail:
            prefix = size_str.split("-")[0] + "-"
            size_str = next((s for s in avail if s.startswith(prefix)), "M8-1.25")
        return SocketHeadCapScrew(size=size_str, length=s_len, fastener_type=ftype, simple=True)

    if st == "iso_nut_single":
        spec = part.standard_part
        size_str = spec.size if spec else "M8-1.25"
        ftype = spec.standard if (spec and spec.standard in HexNut.types()) else "iso4032"
        avail = list(HexNut.sizes(ftype))
        if size_str not in avail:
            prefix = size_str.split("-")[0] + "-"
            size_str = next((s for s in avail if s.startswith(prefix)), "M8-1.25")
        return _shift_to_z_min(HexNut(size=size_str, fastener_type=ftype, simple=True), 0.0)

    if st == "civil_floor_walls":
        w = max(2000.0, float(p.get("width_mm", 8000.0)))
        d = max(2000.0, float(p.get("depth_mm", 6000.0)))
        h = max(1500.0, float(p.get("height_mm", 3000.0)))
        wt = max(120.0, float(p.get("wall_t_mm", 200.0)))
        eff_h = max(1200.0, h - 6.0)
        f_door = bool(p.get("front_door", True))
        b_door = bool(p.get("back_door", False))
        wins = max(0, min(4, int(p.get("windows_per_wall", 2))))
        op = _house_wall_openings(w, d, eff_h, wt, f_door, b_door, wins)
        with b3d.BuildPart() as bp_shell:
            b3d.Box(w, d, eff_h, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            with b3d.Locations((0.0, 0.0, -10.0)):
                b3d.Box(w - 2.0 * wt, d - 2.0 * wt, eff_h + 20.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
            if f_door:
                with b3d.Locations((0.0, -d / 2.0 + wt / 2.0, -5.0)):
                    b3d.Box(op["door_w"], wt + 40.0, op["door_h"] + 5.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
            if b_door:
                with b3d.Locations((0.0, d / 2.0 - wt / 2.0, -5.0)):
                    b3d.Box(op["door_w"], wt + 40.0, op["door_h"] + 5.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
            front_locs = [(wx, -d / 2.0 + wt / 2.0, op["win_z"]) for wx in op["front_x"]]
            back_locs = [(wx, d / 2.0 - wt / 2.0, op["win_z"]) for wx in op["back_x"]]
            if front_locs or back_locs:
                with b3d.Locations(*(front_locs + back_locs)):
                    b3d.Box(op["win_w"], wt + 40.0, op["win_h"], align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
            side_locs = [(-w / 2.0 + wt / 2.0, wy, op["win_z"]) for wy in op["side_y"]] + [(w / 2.0 - wt / 2.0, wy, op["win_z"]) for wy in op["side_y"]]
            if side_locs:
                with b3d.Locations(*side_locs):
                    b3d.Box(wt + 40.0, op["win_w"], op["win_h"], align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
        solids: List[b3d.Shape] = [bp_shell.part]
        part_h = max(1000.0, eff_h * 0.92)
        for seg in p.get("partitions") or []:
            x1, y1, x2, y2 = float(seg["x1"]), float(seg["y1"]), float(seg["x2"]), float(seg["y2"])
            sw = abs(x2 - x1)
            sd = abs(y2 - y1)
            if sw > 20.0 and sd > 20.0:
                cx_s = 0.5 * (x1 + x2)
                cy_s = 0.5 * (y1 + y2)
                solids.append(b3d.Pos(cx_s, cy_s, 0.0) * b3d.Box(sw, sd, part_h, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)))
        return b3d.Compound(children=solids)

    raise ValueError(f"Unsupported shape_type '{part.shape_type}' for OpenCASCADE builder.")


def _solid_list_from_shape(shape: b3d.Shape) -> List[b3d.Solid]:
    return [shape] if isinstance(shape, b3d.Solid) else list(shape.solids())


def _tessellate_for_hud(built_shapes: List[Tuple[PartSpec, b3d.Shape]]) -> List[Dict[str, Any]]:
    """Produce lightweight triangulated 3D mesh buffers per visible part for browser WebGL/Canvas preview."""
    meshes: List[Dict[str, Any]] = []
    for part, shape in built_shapes:
        bb = shape.bounding_box()
        span = max(10.0, bb.max.X - bb.min.X, bb.max.Y - bb.min.Y, bb.max.Z - bb.min.Z)
        tol = max(1.2, span / 25.0) if part.role in {"bearing", "fastener_array", "nut_array"} else max(0.5, min(80.0, span / 45.0))
        try:
            verts, tris = shape.tessellate(tolerance=tol)
            meshes.append({
                "part_id": part.part_id,
                "name": part.name,
                "color_rgb": part.color_rgb,
                "vertices": [[round(float(v.X), 2), round(float(v.Y), 2), round(float(v.Z), 2)] for v in verts],
                "faces": [[int(t[0]), int(t[1]), int(t[2])] for t in tris],
            })
        except Exception:
            continue
    return meshes


def validate_and_export_assembly(
    spec: AssemblySpec,
    export_files: bool = True,
    check_clashes: bool = True,
    include_preview_mesh: bool = False,
) -> Dict[str, Any]:
    """
    Build every visible component in OpenCASCADE, verify manifold validity + pairwise 3D clashes,
    calculate exact physical mass properties, and export .STEP/.STL artifacts.
    """
    errors: List[str] = []
    warnings: List[str] = []
    built_shapes: List[Tuple[PartSpec, b3d.Shape]] = []
    part_metrics: List[Dict[str, Any]] = []

    export_dir = EXPORTS_DIR / spec.assembly_id
    if export_files:
        export_dir.mkdir(parents=True, exist_ok=True)

    total_mass_g = 0.0
    total_volume_cm3 = 0.0

    for part in spec.parts:
        if not part.visible:
            continue
        try:
            local_shape = build_part_solid(part)
            rx, ry, rz = part.rotation_deg
            rotated = b3d.Rot(rx, ry, rz) * local_shape if (rx or ry or rz) else local_shape
            world_shape = b3d.Pos(*part.origin_mm) * rotated
            is_valid = bool(world_shape.is_valid)
            vol_mm3 = float(world_shape.volume)
            if not is_valid:
                errors.append(f"Part '{part.part_id}' failed OpenCASCADE B-Rep validity check.")
            if vol_mm3 <= 0.0:
                errors.append(f"Part '{part.part_id}' produced non-positive volume ({vol_mm3}).")

            density = MATERIAL_CATALOG.get(part.material, {}).get("density_g_cm3", 2.70)
            vol_cm3 = vol_mm3 / 1000.0
            mass_g = vol_cm3 * density
            total_volume_cm3 += vol_cm3
            total_mass_g += mass_g

            bb = world_shape.bounding_box()
            step_file: Optional[str] = None
            if export_files and is_valid:
                step_path = export_dir / f"{part.part_id}.step"
                b3d.export_step(world_shape, step_path)
                step_file = str(step_path)
                part.step_path = step_file

            built_shapes.append((part, world_shape))
            part_metrics.append({
                "part_id": part.part_id,
                "name": part.name,
                "is_valid_brep": is_valid,
                "volume_cm3": round(vol_cm3, 3),
                "mass_g": round(mass_g, 2),
                "bbox_min_mm": [round(bb.min.X, 2), round(bb.min.Y, 2), round(bb.min.Z, 2)],
                "bbox_max_mm": [round(bb.max.X, 2), round(bb.max.Y, 2), round(bb.max.Z, 2)],
                "step_path": step_file,
            })
        except Exception as exc:
            errors.append(f"Part '{part.part_id}' build failed: {exc}")

    clashes: List[Dict[str, Any]] = []
    if check_clashes and not errors and spec.explode_factor == 0.0:
        for i in range(len(built_shapes)):
            p_a, s_a = built_shapes[i]
            for j in range(i + 1, len(built_shapes)):
                p_b, s_b = built_shapes[j]
                roles = {p_a.role, p_b.role}
                if roles == {"fastener_array", "nut_array"}:
                    continue
                bba, bbb = s_a.bounding_box(), s_b.bounding_box()
                if (
                    bba.max.X <= bbb.min.X + 0.05 or bbb.max.X <= bba.min.X + 0.05
                    or bba.max.Y <= bbb.min.Y + 0.05 or bbb.max.Y <= bba.min.Y + 0.05
                    or bba.max.Z <= bbb.min.Z + 0.05 or bbb.max.Z <= bba.min.Z + 0.05
                ):
                    continue
                try:
                    inter_vol = 0.0
                    for sol_a in _solid_list_from_shape(s_a):
                        for sol_b in _solid_list_from_shape(s_b):
                            inter = sol_a & sol_b
                            if inter is not None:
                                inter_vol += float(inter.volume)
                    if inter_vol > 5.0:
                        clashes.append({
                            "part_a": p_a.part_id,
                            "part_b": p_b.part_id,
                            "interference_mm3": round(inter_vol, 2),
                        })
                        errors.append(f"3D Clash: '{p_a.part_id}' intersects '{p_b.part_id}' by {inter_vol:.2f} mm³.")
                except Exception as exc:
                    warnings.append(f"Intersection probe warning ({p_a.part_id} vs {p_b.part_id}): {exc}")

    assembly_step_path: Optional[str] = None
    assembly_stl_path: Optional[str] = None
    if export_files and built_shapes and not errors:
        compound = b3d.Compound(children=[s for _, s in built_shapes])
        step_out = export_dir / f"{spec.assembly_id}_assembly.step"
        stl_out = export_dir / f"{spec.assembly_id}_assembly.stl"
        b3d.export_step(compound, step_out)
        b3d.export_stl(compound, stl_out)
        assembly_step_path = str(step_out)
        assembly_stl_path = str(stl_out)

    preview_mesh = _tessellate_for_hud(built_shapes) if (include_preview_mesh and not errors) else []

    return {
        "valid": len(errors) == 0,
        "kernel": "OpenCASCADE (build123d + bd_warehouse)",
        "errors": errors,
        "warnings": warnings,
        "clashes": clashes,
        "total_volume_cm3": round(total_volume_cm3, 3),
        "total_mass_g": round(total_mass_g, 2),
        "parts": part_metrics,
        "assembly_step_path": assembly_step_path,
        "assembly_stl_path": assembly_stl_path,
        "preview_mesh": preview_mesh,
    }
