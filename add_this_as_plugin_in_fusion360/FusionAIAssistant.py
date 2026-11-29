"""
SynthaCAD v4.5 Native Autodesk Fusion 360 AI Assistant & Viewport Theatre Add-In
Listens on 127.0.0.1:9876 and docks a Chromium AI Assistant Palette right inside Fusion 360.
Supports:
- Docked Right-Hand Sidebar Palette (ui.palettes.add -> PaletteDockStateRight) + SOLID Ribbon Button
- Multi-component AssemblyDAG (Occurrences, .STEP import, Appearances, UserParameters, AsBuiltJoints)
- CustomGraphicsMesh 3D Rainbow FEA Stress / Thermal Contours + FOS HUD badge
- CustomGraphicsLines 3D CNC/FDM G-code Toolpath Overlays
- Smooth Joint Kinematics Animation, Explode View, SectionAnalysis Cutaway & 360-deg Camera Turntable
- Bidirectional newline-framed JSON TCP protocol & 4-angle viewport capture
"""

import json
import math
import os
import socket
import threading
import time
import traceback
import uuid

import adsk.core
import adsk.fusion

app = None
ui = None
handlers = []
customEvent = None
assistant_palette = None
toggle_cmd_def = None
toggle_btn_ctrl = None

EVENT_ID = "SynthaCAD_Execute_DAG"
PALETTE_ID = "SynthaCAD_AI_Assistant"
CMD_ID = "SynthaCAD_Toggle_Sidebar"
SECTION_NAME = "SynthaCAD_Section"
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fusion_addin_status.log")


def _diag(msg: str):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except Exception:
        pass
    try:
        if app:
            app.log(f"[SynthaCAD] {msg}")
    except Exception:
        pass

stopFlag = threading.Event()
pending_lock = threading.Lock()
pending_requests = {}


def find_key(obj, keys):
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k] is not None:
                return obj[k]
        for v in obj.values():
            res = find_key(v, keys)
            if res is not None:
                return res
    return None


def _clear_custom_overlays(rootComp, design=None):
    try:
        for grp in list(rootComp.customGraphicsGroups):
            try:
                grp.deleteMe()
            except Exception:
                pass
    except Exception:
        pass
    if design:
        try:
            for sec in list(design.analysisManager.sectionAnalyses):
                if getattr(sec, "name", "") == SECTION_NAME:
                    sec.deleteMe()
        except Exception:
            pass


def _clear_root_design(rootComp, design=None):
    _clear_custom_overlays(rootComp, design)
    for jnt in list(rootComp.asBuiltJoints):
        try:
            jnt.deleteMe()
        except Exception:
            pass
    for jnt in list(rootComp.joints):
        try:
            jnt.deleteMe()
        except Exception:
            pass
    for occ in list(rootComp.occurrences):
        try:
            occ.deleteMe()
        except Exception:
            pass
    for body in list(rootComp.bRepBodies):
        try:
            body.deleteMe()
        except Exception:
            pass
    for sk in list(rootComp.sketches):
        try:
            sk.deleteMe()
        except Exception:
            pass


def _apply_appearance(comp, appearance_name: str):
    if not appearance_name or not app:
        return
    try:
        lib = app.materialLibraries.itemByName("Fusion 360 Appearance Library")
        if not lib:
            return
        app_obj = lib.appearances.itemByName(appearance_name)
        if not app_obj:
            return
        for body in comp.bRepBodies:
            body.appearance = app_obj
    except Exception:
        pass


def _sync_user_parameters(design, drivers: dict):
    """Push coupled master drivers into Fusion Modify -> Change Parameters (fx)."""
    if not design or not isinstance(drivers, dict):
        return 0
    synced = 0
    try:
        up = design.userParameters
        for key, raw_val in drivers.items():
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                continue
            pname = "scad_" + "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(key))
            if str(key).endswith("_mm"):
                expr = f"{float(raw_val):.3f} mm"
                unit = "mm"
            elif str(key).endswith("_m"):
                expr = f"{float(raw_val):.3f} m"
                unit = "m"
            elif str(key).endswith("_deg"):
                expr = f"{float(raw_val):.2f} deg"
                unit = "deg"
            else:
                expr = f"{float(raw_val):.4g}"
                unit = ""
            existing = up.itemByName(pname)
            try:
                if existing:
                    existing.expression = expr
                else:
                    up.add(pname, adsk.core.ValueInput.createByString(expr), unit, "SynthaCAD Coupled Driver")
                synced += 1
            except Exception:
                pass
    except Exception:
        pass
    return synced


def _build_native_part_in_comp(comp, shape_type: str, params: dict):
    w_mm = float(params.get("width_mm", params.get("width", 140.0)))
    l_mm = float(params.get("length_mm", params.get("length", 90.0)))
    d_mm = float(params.get("depth_mm", params.get("depth", 15.0)))
    bore_mm = float(params.get("hole_diameter_mm", params.get("center_bore", 0.0)))
    fillet_mm = float(params.get("fillet_mm", params.get("fillet", 0.0)))
    bolt_count = max(2, int(params.get("bolt_count", 4)))

    # Fusion 360 internal units are centimeters (mm / 10.0)
    w, h, depth = w_mm / 10.0, l_mm / 10.0, d_mm / 10.0
    hole_r = (bore_mm / 2.0) / 10.0
    fillet_r = fillet_mm / 10.0

    ox, oy, oz = [float(v) / 10.0 for v in params.get("_origin_mm", [0.0, 0.0, 0.0])]
    base_plane = comp.xYConstructionPlane
    if abs(oz) > 1e-4:
        planes = comp.constructionPlanes
        p_in = planes.createInput()
        p_in.setByOffset(comp.xYConstructionPlane, adsk.core.ValueInput.createByReal(oz))
        base_plane = planes.add(p_in)

    sketch = comp.sketches.add(base_plane)
    lines = sketch.sketchCurves.sketchLines
    circles = sketch.sketchCurves.sketchCircles
    st = shape_type.lower()

    if st == "cylinder":
        dia_mm = float(params.get("diameter_mm", w_mm))
        outer_r = (dia_mm / 2.0) / 10.0
        circles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), outer_r)
        depth = l_mm / 10.0
    elif "flange" in st or "circular" in st or "pulley" in st:
        outer_r = w / 2.0
        center = adsk.core.Point3D.create(0, 0, 0)
        circles.addByCenterRadius(center, outer_r)
        if 0 < hole_r < outer_r * 0.9:
            circles.addByCenterRadius(center, hole_r)
        pcd_mm = float(params.get("pcd_mm", (w_mm + bore_mm) / 2.0))
        pcd_r = (pcd_mm / 2.0) / 10.0
        bolt_hole_mm = float(params.get("bolt_hole_mm", max(4.0, min(14.0, (w_mm - bore_mm) / (bolt_count * 0.8 + 2.0)))))
        bolt_r = (bolt_hole_mm / 2.0) / 10.0
        for i in range(bolt_count):
            ang = 2.0 * math.pi * i / bolt_count - math.pi / 2.0
            circles.addByCenterRadius(adsk.core.Point3D.create(pcd_r * math.cos(ang), pcd_r * math.sin(ang), 0), bolt_r)
    elif "bracket" in st or "l_bracket" in st:
        t = max(0.25, min(depth, min(w, h) * 0.35))
        pts = [
            adsk.core.Point3D.create(-h / 2.0, -w / 2.0, 0),
            adsk.core.Point3D.create(h / 2.0, -w / 2.0, 0),
            adsk.core.Point3D.create(h / 2.0, -w / 2.0 + t, 0),
            adsk.core.Point3D.create(-h / 2.0 + t, -w / 2.0 + t, 0),
            adsk.core.Point3D.create(-h / 2.0 + t, w / 2.0, 0),
            adsk.core.Point3D.create(-h / 2.0, w / 2.0, 0),
        ]
        for i in range(len(pts)):
            lines.addByTwoPoints(pts[i], pts[(i + 1) % len(pts)])
    elif "slot" in st:
        lines.addTwoPointRectangle(adsk.core.Point3D.create(-w / 2.0, -h / 2.0, 0), adsk.core.Point3D.create(w / 2.0, h / 2.0, 0))
        slot_w = max(0.6, min((bore_mm / 10.0) if bore_mm > 0 else 1.2, w * 0.25))
        slot_l = max(slot_w * 1.5, min(h * 0.5, h - 2.0))
        dx = w * 0.28
        for sx in (-dx, dx):
            lines.addTwoPointRectangle(
                adsk.core.Point3D.create(sx - slot_w / 2.0, -slot_l / 2.0, 0),
                adsk.core.Point3D.create(sx + slot_w / 2.0, slot_l / 2.0, 0),
            )
    elif st == "box_solid":
        lines.addTwoPointRectangle(
            adsk.core.Point3D.create(ox - w / 2.0, oy - h / 2.0, 0),
            adsk.core.Point3D.create(ox + w / 2.0, oy + h / 2.0, 0),
        )
    elif st == "hollow_ring":
        od_r = float(params.get("od_mm", w_mm)) / 20.0
        id_r = float(params.get("id_mm", w_mm * 0.6)) / 20.0
        depth = float(params.get("height_mm", d_mm)) / 10.0
        circles.addByCenterRadius(adsk.core.Point3D.create(ox, oy, 0), od_r)
        if 0 < id_r < od_r:
            circles.addByCenterRadius(adsk.core.Point3D.create(ox, oy, 0), id_r)
    elif st == "civil_floor_walls":
        wt = max(1.2, float(params.get("wall_t_mm", 200.0)) / 10.0)
        d_cm = float(params.get("depth_mm", l_mm)) / 10.0
        depth = float(params.get("height_mm", 3000.0)) / 10.0
        lines.addTwoPointRectangle(
            adsk.core.Point3D.create(ox - w / 2.0, oy - d_cm / 2.0, 0),
            adsk.core.Point3D.create(ox + w / 2.0, oy + d_cm / 2.0, 0),
        )
        lines.addTwoPointRectangle(
            adsk.core.Point3D.create(ox - w / 2.0 + wt, oy - d_cm / 2.0 + wt, 0),
            adsk.core.Point3D.create(ox + w / 2.0 - wt, oy + d_cm / 2.0 - wt, 0),
        )
    else:
        lines.addTwoPointRectangle(adsk.core.Point3D.create(-w / 2.0, -h / 2.0, 0), adsk.core.Point3D.create(w / 2.0, h / 2.0, 0))
        if hole_r > 0:
            circles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), hole_r)

    ring_profs = [p for p in sketch.profiles if p.profileLoops.count >= 2]
    if st in {"hollow_ring", "civil_floor_walls"} and ring_profs:
        prof = ring_profs[0]
    else:
        prof = max(sketch.profiles, key=lambda p: p.areaProperties().area)
    extrudes = comp.features.extrudeFeatures
    extInput = extrudes.createInput(prof, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    extInput.setDistanceExtent(False, adsk.core.ValueInput.createByReal(depth))
    ext = extrudes.add(extInput)
    body = ext.bodies.item(0)

    if "rectangular" in st and fillet_r > 0:
        edgeCollection = adsk.core.ObjectCollection.create()
        for edge in body.edges:
            p1, p2 = edge.startVertex.geometry, edge.endVertex.geometry
            if abs(p1.x - p2.x) < 1e-4 and abs(p1.y - p2.y) < 1e-4 and abs(p1.z - p2.z) > 1e-4:
                edgeCollection.add(edge)
        if edgeCollection.count > 0:
            fillets = comp.features.filletFeatures
            filletInput = fillets.createInput()
            filletInput.addConstantRadiusEdgeSet(edgeCollection, adsk.core.ValueInput.createByReal(fillet_r), True)
            fillets.add(filletInput)
    return body


def _execute_assembly_dag(design, rootComp, payload: dict) -> dict:
    _clear_root_design(rootComp, design)
    occ_map = {}
    built_parts = []
    explode_factor = float(payload.get("explode_factor", 0.0))
    params_synced = _sync_user_parameters(design, payload.get("master_drivers") or {})

    for part in payload.get("parts", []):
        if not part.get("visible", True):
            continue
        part_id = str(part.get("part_id", f"part_{len(occ_map) + 1}"))
        step_path = part.get("step_path")
        origin = part.get("origin_mm", [0.0, 0.0, 0.0])

        use_step = bool(step_path and os.path.exists(str(step_path)))
        xform = adsk.core.Matrix3D.create()
        if not use_step:
            xform.translation = adsk.core.Vector3D.create(
                float(origin[0]) / 10.0,
                float(origin[1]) / 10.0,
                float(origin[2]) / 10.0,
            )

        try:
            occ = rootComp.occurrences.addNewComponent(xform)
            comp = occ.component
            comp.name = str(part.get("name", part_id))
        except Exception as occ_err:
            # Fusion 'Part Design' documents restrict sub-components; import/build onto rootComp directly
            _diag(f"addNewComponent fallback to rootComp ({occ_err})")
            occ = None
            comp = rootComp

        if use_step:
            imp_mgr = app.importManager
            step_opts = imp_mgr.createSTEPImportOptions(str(step_path))
            imp_mgr.importToTarget(step_opts, comp)
        else:
            native_params = dict(part.get("params", {}))
            if occ is None:
                native_params["_origin_mm"] = origin
            _build_native_part_in_comp(comp, str(part.get("shape_type", "rectangular_plate")), native_params)

        _apply_appearance(comp, str(part.get("appearance", "")))
        if occ is not None:
            occ_map[part_id] = occ
        built_parts.append({"part_id": part_id, "bodies": comp.bRepBodies.count})

    if built_parts and built_parts[0]["part_id"] in occ_map:
        try:
            occ_map[built_parts[0]["part_id"]].isGrounded = True
        except Exception:
            pass

    joints_created = 0
    if explode_factor == 0.0:
        for jnt in payload.get("joints", []):
            p_occ = occ_map.get(jnt.get("parent_part_id"))
            c_occ = occ_map.get(jnt.get("child_part_id"))
            if not p_occ or not c_occ:
                continue
            try:
                j_type = str(jnt.get("joint_type", "rigid")).lower()
                ab_input = rootComp.asBuiltJoints.createInput(c_occ, p_occ, None)
                if j_type == "revolute":
                    axis = jnt.get("axis", [0.0, 0.0, 1.0])
                    if abs(axis[0]) > 0.5:
                        ab_input.setAsRevoluteJointMotion(adsk.fusion.JointDirections.XAxisJointDirection)
                    elif abs(axis[1]) > 0.5:
                        ab_input.setAsRevoluteJointMotion(adsk.fusion.JointDirections.YAxisJointDirection)
                    else:
                        ab_input.setAsRevoluteJointMotion(adsk.fusion.JointDirections.ZAxisJointDirection)
                elif j_type == "slider":
                    axis = jnt.get("axis", [0.0, 0.0, 1.0])
                    if abs(axis[0]) > 0.5:
                        ab_input.setAsSliderJointMotion(adsk.fusion.JointDirections.XAxisJointDirection)
                    elif abs(axis[1]) > 0.5:
                        ab_input.setAsSliderJointMotion(adsk.fusion.JointDirections.YAxisJointDirection)
                    else:
                        ab_input.setAsSliderJointMotion(adsk.fusion.JointDirections.ZAxisJointDirection)
                else:
                    ab_input.setAsRigidJointMotion()
                created = rootComp.asBuiltJoints.add(ab_input)
                if jnt.get("joint_id"):
                    try:
                        created.name = str(jnt["joint_id"])
                    except Exception:
                        pass
                if j_type == "revolute":
                    ang_deg = float(jnt.get("drive_angle_deg", payload.get("drive_angle_deg", 0.0)))
                    if ang_deg != 0.0:
                        created.jointMotion.rotationValue = math.radians(ang_deg)
                joints_created += 1
            except Exception as j_err:
                app.log(f"[SynthaCAD] Joint warning ({jnt.get('joint_id')}): {j_err}")

    app.activeViewport.fit()
    phys = rootComp.physicalProperties
    return {
        "status": "ASSEMBLY_BUILT",
        "assembly_id": payload.get("assembly_id"),
        "occurrences": len(built_parts),
        "joints_created": joints_created,
        "user_parameters_synced": params_synced,
        "fusion_mass_g": round(phys.mass * 1000.0, 2) if phys else None,
        "fusion_volume_cm3": round(phys.volume, 3) if phys else None,
    }


def _execute_legacy_single_part(rootComp, raw_json: dict) -> dict:
    _clear_root_design(rootComp)
    shape_type = str(find_key(raw_json, ["shape_type", "topology", "feature_type"]) or "rectangular_plate").lower()
    params = {
        "width_mm": float(find_key(raw_json, ["width_mm", "width", "flange_od"]) or 140),
        "length_mm": float(find_key(raw_json, ["length_mm", "length"]) or 90),
        "depth_mm": float(find_key(raw_json, ["depth_mm", "depth", "thickness"]) or 15),
        "hole_diameter_mm": float(find_key(raw_json, ["hole_diameter_mm", "center_bore"]) or 0),
        "fillet_mm": float(find_key(raw_json, ["fillet_mm", "fillet"]) or 0),
        "bolt_count": int(find_key(raw_json, ["bolt_count"]) or 4),
    }
    _build_native_part_in_comp(rootComp, shape_type, params)
    app.activeViewport.fit()
    return {"status": "LEGACY_PART_BUILT", "shape_type": shape_type}


def _drive_joints(rootComp, payload: dict) -> dict:
    drive_deg = float(payload.get("drive_angle_deg", 0.0))
    joint_map = {j.get("joint_id"): j for j in payload.get("joints", []) if isinstance(j, dict)}
    updated = 0
    for jnt in rootComp.asBuiltJoints:
        try:
            motion = jnt.jointMotion
            if isinstance(motion, adsk.fusion.RevoluteJointMotion):
                ang_deg = float(joint_map[jnt.name].get("drive_angle_deg", drive_deg)) if jnt.name in joint_map else drive_deg
                motion.rotationValue = math.radians(ang_deg)
                updated += 1
            elif isinstance(motion, adsk.fusion.SliderJointMotion):
                if jnt.name in joint_map:
                    motion.slideValue = float(joint_map[jnt.name].get("drive_offset_mm", 0.0)) / 10.0
                    updated += 1
        except Exception:
            pass
    app.activeViewport.refresh()
    return {"status": "JOINTS_DRIVEN", "updated": updated, "drive_angle_deg": drive_deg}


def _play_kinematics(rootComp, payload: dict) -> dict:
    steps = max(6, min(60, int(payload.get("steps", 24))))
    total_deg = float(payload.get("sweep_deg", 360.0))
    updated = 0
    vp = app.activeViewport
    for step_i in range(steps + 1):
        cur_deg = (total_deg * step_i) / steps
        for jnt in rootComp.asBuiltJoints:
            try:
                motion = jnt.jointMotion
                if isinstance(motion, adsk.fusion.RevoluteJointMotion):
                    motion.rotationValue = math.radians(cur_deg)
                    updated += 1
                elif isinstance(motion, adsk.fusion.SliderJointMotion):
                    motion.slideValue = 1.8 * math.sin(math.radians(cur_deg))
                    updated += 1
            except Exception:
                pass
        vp.refresh()
        adsk.doEvents()
        time.sleep(0.02)
    return {"status": "KINEMATICS_PLAYED", "frames": steps + 1, "joint_updates": updated}


def _turntable_orbit(payload: dict) -> dict:
    steps = max(12, min(72, int(payload.get("steps", 36))))
    vp = app.activeViewport
    cam = vp.camera
    target = cam.target
    eye = cam.eye
    dx = eye.x - target.x
    dy = eye.y - target.y
    dz = eye.z - target.z
    for step_i in range(steps + 1):
        ang = (2.0 * math.pi * step_i) / steps
        ca, sa = math.cos(ang), math.sin(ang)
        new_eye = adsk.core.Point3D.create(
            target.x + (dx * ca - dy * sa),
            target.y + (dx * sa + dy * ca),
            target.z + dz,
        )
        cam.eye = new_eye
        vp.camera = cam
        vp.refresh()
        adsk.doEvents()
        time.sleep(0.025)
    return {"status": "TURNTABLE_ORBIT_DONE", "frames": steps + 1}


def _overlay_fea_heatmap(rootComp, payload: dict) -> dict:
    """Render verified Gmsh/SciPy Tet4 rainbow von Mises / Thermal mesh directly in Fusion's 3D viewport."""
    _clear_custom_overlays(rootComp)
    hm = payload.get("heatmap_mesh") or payload
    verts = hm.get("vertices") or []
    faces = hm.get("faces") or []
    node_cols = hm.get("node_colors") or []
    if not verts or not faces or len(node_cols) != len(verts):
        return {"status": "ERROR", "error": "Invalid heatmap_mesh vertex/color arrays"}

    # Scale mm -> Fusion internal cm and slightly offset along surface outward normal (~0.015 cm)
    cx = sum(v[0] for v in verts) / len(verts)
    cy = sum(v[1] for v in verts) / len(verts)
    cz = sum(v[2] for v in verts) / len(verts)

    coords_flat = []
    rgba_flat = []
    normals_acc = [[0.0, 0.0, 0.0] for _ in verts]
    for idx_v, v in enumerate(verts):
        vx, vy, vz = float(v[0]) - cx, float(v[1]) - cy, float(v[2]) - cz
        norm = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
        # 0.015 cm skin inflation prevents z-fighting directly over solid B-Rep faces
        coords_flat.extend([
            (float(v[0]) / 10.0) + 0.015 * (vx / norm),
            (float(v[1]) / 10.0) + 0.015 * (vy / norm),
            (float(v[2]) / 10.0) + 0.015 * (vz / norm),
        ])
        col = node_cols[idx_v]
        rgba_flat.extend([int(col[0]), int(col[1]), int(col[2]), 220])

    tri_indices = []
    for f in faces:
        i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
        tri_indices.extend([i0, i1, i2])
        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        for vi in (i0, i1, i2):
            normals_acc[vi][0] += nx
            normals_acc[vi][1] += ny
            normals_acc[vi][2] += nz

    norms_flat = []
    for nx, ny, nz in normals_acc:
        ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        norms_flat.extend([nx / ln, ny / ln, nz / ln])

    grp = rootComp.customGraphicsGroups.add()
    cg_coords = adsk.fusion.CustomGraphicsCoordinates.create(coords_flat)
    cg_coords.colors = rgba_flat
    cg_mesh = grp.addMesh(cg_coords, tri_indices, norms_flat, tri_indices)
    cg_mesh.color = adsk.fusion.CustomGraphicsVertexColorEffect.create()

    # Optional floating readout badge near top of part
    label = str(payload.get("label") or f"FEA {hm.get('scalar_range', [0, 0])[1]} {hm.get('scalar_unit', 'MPa')}")
    try:
        zmax_cm = max(v[2] for v in verts) / 10.0 + 1.5
        txt_mat = adsk.core.Matrix3D.create()
        txt_mat.translation = adsk.core.Vector3D.create(cx / 10.0, cy / 10.0, zmax_cm)
        grp.addText(label, "Arial", 0.9, txt_mat)
    except Exception:
        pass

    app.activeViewport.refresh()
    return {"status": "FEA_OVERLAY_APPLIED", "triangles": len(faces), "label": label}


def _overlay_cam_toolpath(rootComp, payload: dict) -> dict:
    """Render 3D CNC / FDM G-code segments inside Fusion viewport using CustomGraphicsLines."""
    _clear_custom_overlays(rootComp)
    rapid_pts = payload.get("rapid_points_mm") or []
    cut_pts = payload.get("cut_points_mm") or []
    grp = rootComp.customGraphicsGroups.add()

    def _draw_segments(seg_pairs, r, g, b, weight=1.5):
        if not seg_pairs:
            return 0
        flat = []
        for seg in seg_pairs:
            p0, p1 = seg[0], seg[1]
            flat.extend([float(p0[0]) / 10.0, float(p0[1]) / 10.0, float(p0[2]) / 10.0])
            flat.extend([float(p1[0]) / 10.0, float(p1[1]) / 10.0, float(p1[2]) / 10.0])
        cg_coords = adsk.fusion.CustomGraphicsCoordinates.create(flat)
        cg_lines = grp.addLines(cg_coords, [], False)
        cg_lines.weight = weight
        cg_lines.color = adsk.fusion.CustomGraphicsSolidColorEffect.create(adsk.core.Color.create(r, g, b, 255))
        return len(seg_pairs)

    n_rapid = _draw_segments(rapid_pts, 56, 189, 248, weight=1.2)
    n_cut = _draw_segments(cut_pts, 16, 185, 129, weight=2.2)
    app.activeViewport.refresh()
    return {"status": "CAM_TOOLPATH_OVERLAY_APPLIED", "rapid_segments": n_rapid, "cut_segments": n_cut}


def _toggle_section_cut(design, rootComp) -> dict:
    sec_mgr = design.analysisManager.sectionAnalyses
    for sec in list(sec_mgr):
        if getattr(sec, "name", "") == SECTION_NAME:
            sec.deleteMe()
            app.activeViewport.refresh()
            return {"status": "SECTION_CUT_OFF"}
    sec_inp = sec_mgr.createInput(rootComp.xZConstructionPlane, 0.0)
    new_sec = sec_mgr.add(sec_inp)
    new_sec.name = SECTION_NAME
    app.activeViewport.refresh()
    return {"status": "SECTION_CUT_ON"}


def _swap_lightweight(design, rootComp, payload: dict) -> dict:
    """Import SIMP lightweight .STEP directly into Fusion alongside or replacing baseline."""
    step_path = str(payload.get("lightweight_step_path") or "")
    if not step_path or not os.path.exists(step_path):
        return {"status": "ERROR", "error": f"Lightweight STEP not found: {step_path}"}
    # Hide first baseline component if requested so carved pockets pop immediately
    if payload.get("replace_visible", True) and rootComp.occurrences.count > 0:
        for occ in rootComp.occurrences:
            occ.isLightBulbOn = False
    xform = adsk.core.Matrix3D.create()
    occ = rootComp.occurrences.addNewComponent(xform)
    occ.component.name = str(payload.get("name", "SIMP Lightweight Optimized"))
    step_opts = app.importManager.createSTEPImportOptions(step_path)
    app.importManager.importToTarget(step_opts, occ.component)
    _apply_appearance(occ.component, "Aluminum - Anodized Glossy (Blue)")
    app.activeViewport.fit()
    return {"status": "LIGHTWEIGHT_SWAPPED", "step_path": step_path}


def _capture_screenshots(raw_json: dict) -> dict:
    out_dir = str(raw_json.get("output_dir") or ".")
    os.makedirs(out_dir, exist_ok=True)
    vp = app.activeViewport
    cam = vp.camera
    saved = []
    views = [
        ("iso", adsk.core.ViewOrientations.IsoTopRightViewOrientation),
        ("front", adsk.core.ViewOrientations.FrontViewOrientation),
        ("top", adsk.core.ViewOrientations.TopViewOrientation),
        ("back", adsk.core.ViewOrientations.BackViewOrientation),
    ]
    for label, orient in views:
        cam.viewOrientation = orient
        cam.isFitView = True
        vp.camera = cam
        vp.refresh()
        fpath = os.path.join(out_dir, f"view_{label}.png")
        vp.saveAsImageFile(fpath, 1024, 768)
        saved.append(fpath)
    return {"status": "SCREENSHOTS_SAVED", "files": saved}


class ThreadEventHandler(adsk.core.CustomEventHandler):
    def __init__(self):
        super().__init__()

    def notify(self, args):
        req_id = None
        response = {"status": "ERROR", "error": "Unknown execution error"}
        try:
            wrapper = json.loads(args.additionalInfo)
            req_id = wrapper.get("_req_id")
            raw_json = wrapper.get("payload", wrapper)
            action = str(raw_json.get("action", "")).lower()

            if action == "ping":
                response = {"status": "ONLINE", "version": "4.5.0", "sidebar_docked": bool(assistant_palette and assistant_palette.isVisible)}
            elif action == "capture_screenshots":
                response = _capture_screenshots(raw_json)
            else:
                design = adsk.fusion.Design.cast(app.activeProduct)
                rootComp = design.rootComponent
                if action == "drive_joint":
                    response = _drive_joints(rootComp, raw_json)
                elif action == "play_kinematics":
                    response = _play_kinematics(rootComp, raw_json)
                elif action == "turntable_orbit":
                    response = _turntable_orbit(raw_json)
                elif action == "overlay_fea_heatmap":
                    response = _overlay_fea_heatmap(rootComp, raw_json)
                elif action == "overlay_cam_toolpath":
                    response = _overlay_cam_toolpath(rootComp, raw_json)
                elif action == "clear_overlays":
                    _clear_custom_overlays(rootComp, design)
                    app.activeViewport.refresh()
                    response = {"status": "OVERLAYS_CLEARED"}
                elif action == "section_cut":
                    response = _toggle_section_cut(design, rootComp)
                elif action == "swap_lightweight":
                    response = _swap_lightweight(design, rootComp, raw_json)
                elif isinstance(raw_json.get("parts"), list) and len(raw_json["parts"]) > 0:
                    response = _execute_assembly_dag(design, rootComp, raw_json)
                else:
                    response = _execute_legacy_single_part(rootComp, raw_json)
        except Exception as exc:
            response = {"status": "ERROR", "error": str(exc), "traceback": traceback.format_exc()}
            app.log(f"[SynthaCAD] Execution Error: {exc}")
        finally:
            if req_id:
                with pending_lock:
                    entry = pending_requests.get(req_id)
                    if entry:
                        entry["result"] = response
                        entry["event"].set()


class ToggleSidebarExecuteHandler(adsk.core.CommandEventHandler):
    def notify(self, args):
        global assistant_palette
        try:
            if not assistant_palette:
                _create_assistant_palette()
            if assistant_palette:
                assistant_palette.isVisible = not assistant_palette.isVisible
        except Exception as exc:
            app.log(f"[SynthaCAD] Sidebar toggle warning: {exc}")


class ToggleSidebarCommandHandler(adsk.core.CommandCreatedEventHandler):
    def notify(self, args):
        try:
            on_exec = ToggleSidebarExecuteHandler()
            args.command.execute.add(on_exec)
            handlers.append(on_exec)
        except Exception as exc:
            app.log(f"[SynthaCAD] Sidebar cmd warning: {exc}")


def _create_assistant_palette():
    global assistant_palette
    from pathlib import Path as _Path
    html_url = _Path(__file__).resolve().with_name("sidebar.html").as_uri()
    existing = ui.palettes.itemById(PALETTE_ID)
    if existing:
        assistant_palette = existing
        try:
            cur_url = str(assistant_palette.htmlFileURL or "")
            if "127.0.0.1:8000" not in cur_url and "localhost:8000" not in cur_url:
                assistant_palette.htmlFileURL = html_url
        except Exception as exc:
            _diag(f"Existing palette URL check warning: {exc}")
        try:
            assistant_palette.dockingOption = adsk.core.PaletteDockingOptions.PaletteDockOptionsToVerticalAndHorizontal
        except Exception as exc:
            _diag(f"Existing palette dockingOption warning: {exc}")
        try:
            assistant_palette.dockingState = adsk.core.PaletteDockingStates.PaletteDockStateRight
        except Exception as exc:
            _diag(f"Existing palette dockingState warning: {exc}")
        try:
            assistant_palette.isVisible = True
        except Exception as exc:
            _diag(f"Existing palette visibility warning: {exc}")
        return
    assistant_palette = ui.palettes.add(
        PALETTE_ID,
        "SynthaCAD AI Assistant",
        html_url,
        True,
        True,
        True,
        420,
        860,
        True,
    )
    try:
        assistant_palette.dockingOption = adsk.core.PaletteDockingOptions.PaletteDockOptionsToVerticalAndHorizontal
    except Exception as exc:
        _diag(f"Palette dockingOption warning: {exc}")
    try:
        assistant_palette.dockingState = adsk.core.PaletteDockingStates.PaletteDockStateRight
    except Exception as exc:
        _diag(f"Palette dockingState warning: {exc}")


def _setup_sidebar_ui():
    global toggle_cmd_def, toggle_btn_ctrl
    try:
        _create_assistant_palette()
    except Exception as exc:
        _diag(f"_create_assistant_palette failed: {exc}")
    try:
        existing_cmd = ui.commandDefinitions.itemById(CMD_ID)
        if existing_cmd:
            existing_cmd.deleteMe()
        toggle_cmd_def = ui.commandDefinitions.addButtonDefinition(
            CMD_ID,
            "SynthaCAD AI",
            "Toggle docked SynthaCAD AI Assistant sidebar inside Fusion 360.",
        )
        on_cmd = ToggleSidebarCommandHandler()
        toggle_cmd_def.commandCreated.add(on_cmd)
        handlers.append(on_cmd)
        panel = ui.allToolbarPanels.itemById("SolidScriptsAddinsPanel")
        if panel:
            existing_ctrl = panel.controls.itemById(CMD_ID)
            if existing_ctrl:
                existing_ctrl.deleteMe()
            toggle_btn_ctrl = panel.controls.addCommand(toggle_cmd_def)
            try:
                toggle_btn_ctrl.isPromoted = True
            except Exception:
                pass
    except Exception as exc:
        _diag(f"_setup_sidebar_ui toolbar warning: {exc}")


def _teardown_sidebar_ui():
    global assistant_palette, toggle_cmd_def, toggle_btn_ctrl
    try:
        if toggle_btn_ctrl:
            toggle_btn_ctrl.deleteMe()
            toggle_btn_ctrl = None
        if toggle_cmd_def:
            toggle_cmd_def.deleteMe()
            toggle_cmd_def = None
        if assistant_palette:
            assistant_palette.deleteMe()
            assistant_palette = None
    except Exception:
        pass


def socket_listener():
    server = None
    try:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 9876))
        server.listen(8)
        server.settimeout(1.0)
        _diag("TCP 127.0.0.1:9876 listening READY")
    except Exception as exc:
        _diag(f"TCP 127.0.0.1:9876 bind failed: {exc}")
        return
    while not stopFlag.is_set():
        try:
            conn, _ = server.accept()
            conn.settimeout(3.0)
            chunks = []
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                if b"\n" in chunk:
                    break
            data = b"".join(chunks).decode("utf-8").strip()
            if data:
                req_id = str(uuid.uuid4())
                evt = threading.Event()
                with pending_lock:
                    pending_requests[req_id] = {"event": evt, "result": None}
                wrapped = json.dumps({"_req_id": req_id, "payload": json.loads(data)})
                app.fireCustomEvent(EVENT_ID, wrapped)
                if evt.wait(timeout=30.0):
                    with pending_lock:
                        res = pending_requests.pop(req_id, {}).get("result") or {"status": "OK"}
                else:
                    with pending_lock:
                        pending_requests.pop(req_id, None)
                    res = {"status": "TIMEOUT", "error": "Fusion 360 UI thread did not respond within 30s"}
                conn.sendall((json.dumps(res) + "\n").encode("utf-8"))
            conn.close()
        except socket.timeout:
            continue
        except Exception as exc:
            _diag(f"Socket accept/handler warning: {exc}")
            continue
    if server:
        server.close()
    _diag("TCP 127.0.0.1:9876 stopped")


def run(context):
    global app, ui, customEvent
    try:
        adsk.autoTerminate(False)
    except Exception:
        pass
    app = adsk.core.Application.get()
    ui = app.userInterface
    _diag("FusionAIAssistant v4.5.0 run() starting")
    try:
        if customEvent:
            app.unregisterCustomEvent(EVENT_ID)
    except Exception:
        pass
    try:
        customEvent = app.registerCustomEvent(EVENT_ID)
    except Exception:
        try:
            app.unregisterCustomEvent(EVENT_ID)
            customEvent = app.registerCustomEvent(EVENT_ID)
        except Exception as exc:
            _diag(f"registerCustomEvent warning: {exc}")
    if customEvent:
        onThreadEvent = ThreadEventHandler()
        customEvent.add(onThreadEvent)
        handlers.append(onThreadEvent)
    stopFlag.clear()
    threading.Thread(target=socket_listener, daemon=True).start()
    _setup_sidebar_ui()
    _diag("FusionAIAssistant v4.5.0 run() complete")


def stop(context):
    stopFlag.set()
    _teardown_sidebar_ui()
    try:
        if customEvent and app:
            app.unregisterCustomEvent(EVENT_ID)
    except Exception:
        pass
    _diag("FusionAIAssistant stopped")
