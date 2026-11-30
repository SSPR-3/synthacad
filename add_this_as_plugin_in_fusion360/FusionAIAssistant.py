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
import urllib.request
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
ui_exec_lock = threading.Lock()
sidebar_docked_ok = False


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
            for sec in list(design.analyses.sectionAnalyses):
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
    if not appearance_name or not app or not comp:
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
        for sub_occ in comp.occurrences:
            try:
                _apply_appearance(sub_occ.component, appearance_name)
            except Exception:
                pass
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
        circles.addByCenterRadius(adsk.core.Point3D.create(ox, oy, 0), outer_r)
        depth = l_mm / 10.0
    elif "flange" in st or "circular" in st or "pulley" in st:
        outer_r = w / 2.0
        center = adsk.core.Point3D.create(ox, oy, 0)
        circles.addByCenterRadius(center, outer_r)
        if 0 < hole_r < outer_r * 0.9:
            circles.addByCenterRadius(center, hole_r)
        pcd_mm = float(params.get("pcd_mm", (w_mm + bore_mm) / 2.0))
        pcd_r = (pcd_mm / 2.0) / 10.0
        bolt_hole_mm = float(params.get("bolt_hole_mm", max(4.0, min(14.0, (w_mm - bore_mm) / (bolt_count * 0.8 + 2.0)))))
        bolt_r = (bolt_hole_mm / 2.0) / 10.0
        for i in range(bolt_count):
            ang = 2.0 * math.pi * i / bolt_count - math.pi / 2.0
            circles.addByCenterRadius(adsk.core.Point3D.create(ox + pcd_r * math.cos(ang), oy + pcd_r * math.sin(ang), 0), bolt_r)
    elif "bracket" in st or "l_bracket" in st:
        t = max(0.25, min(depth, min(w, h) * 0.35))
        pts = [
            adsk.core.Point3D.create(ox - h / 2.0, oy - w / 2.0, 0),
            adsk.core.Point3D.create(ox + h / 2.0, oy - w / 2.0, 0),
            adsk.core.Point3D.create(ox + h / 2.0, oy - w / 2.0 + t, 0),
            adsk.core.Point3D.create(ox - h / 2.0 + t, oy - w / 2.0 + t, 0),
            adsk.core.Point3D.create(ox - h / 2.0 + t, oy + w / 2.0, 0),
            adsk.core.Point3D.create(ox - h / 2.0, oy + w / 2.0, 0),
        ]
        for i in range(len(pts)):
            lines.addByTwoPoints(pts[i], pts[(i + 1) % len(pts)])
    elif "slot" in st:
        lines.addTwoPointRectangle(adsk.core.Point3D.create(ox - w / 2.0, oy - h / 2.0, 0), adsk.core.Point3D.create(ox + w / 2.0, oy + h / 2.0, 0))
        slot_w = max(0.6, min((bore_mm / 10.0) if bore_mm > 0 else 1.2, w * 0.25))
        slot_l = max(slot_w * 1.5, min(h * 0.5, h - 2.0))
        dx = w * 0.28
        for sx in (-dx, dx):
            lines.addTwoPointRectangle(
                adsk.core.Point3D.create(ox + sx - slot_w / 2.0, oy - slot_l / 2.0, 0),
                adsk.core.Point3D.create(ox + sx + slot_w / 2.0, oy + slot_l / 2.0, 0),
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
        lines.addTwoPointRectangle(adsk.core.Point3D.create(ox - w / 2.0, oy - h / 2.0, 0), adsk.core.Point3D.create(ox + w / 2.0, oy + h / 2.0, 0))
        if hole_r > 0:
            circles.addByCenterRadius(adsk.core.Point3D.create(ox, oy, 0), hole_r)

    depth = max(0.05, abs(float(depth)))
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


def _ensure_hybrid_or_assembly_design(design):
    """Switch Part Design documents to HybridDesignIntentType so multi-part STEP import and occurrences succeed."""
    if not design or not hasattr(adsk.fusion, "DesignIntentTypes"):
        return
    try:
        cur = design.designIntent
        part_t = adsk.fusion.DesignIntentTypes.PartDesignIntentType
        hybrid_t = adsk.fusion.DesignIntentTypes.HybridDesignIntentType
        if cur == part_t:
            design.designIntent = hybrid_t
            _diag("Converted PartDesignIntentType -> HybridDesignIntentType")
    except Exception as exc:
        _diag(f"designIntent switch warning: {exc}")


def _execute_assembly_dag(design, rootComp, payload: dict) -> dict:
    _clear_root_design(rootComp, design)
    _ensure_hybrid_or_assembly_design(design)
    occ_map = {}
    built_parts = []
    explode_factor = float(payload.get("explode_factor", 0.0))
    params_synced = _sync_user_parameters(design, payload.get("master_drivers") or {})

    step_imported = 0
    native_fallbacks = 0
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

        before_bodies = comp.bRepBodies.count
        before_occs = comp.occurrences.count
        step_ok = False
        if use_step:
            try:
                imp_mgr = app.importManager
                step_opts = imp_mgr.createSTEPImportOptions(str(step_path))
                try:
                    step_opts.isViewFit = False
                except Exception:
                    pass
                imp_res = imp_mgr.importToTarget(step_opts, comp)
                after_bodies = comp.bRepBodies.count
                after_occs = comp.occurrences.count
                step_ok = bool(imp_res) and (after_bodies > before_bodies or after_occs > before_occs)
                if step_ok:
                    step_imported += 1
                else:
                    _diag(f"STEP import produced no new entities for {part_id}; using native builder")
            except Exception as step_err:
                _diag(f"STEP import fallback for {part_id}: {step_err}")

        if not step_ok:
            native_params = dict(part.get("params", {}))
            if occ is None:
                native_params["_origin_mm"] = origin
            _build_native_part_in_comp(comp, str(part.get("shape_type", "rectangular_plate")), native_params)
            native_fallbacks += 1

        _apply_appearance(comp, str(part.get("appearance", "")))
        if occ is not None:
            occ_map[part_id] = occ
        part_bodies = max(0, comp.bRepBodies.count - before_bodies) if occ is None else comp.bRepBodies.count
        built_parts.append({"part_id": part_id, "bodies": part_bodies})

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
                j_geom = None
                if j_type in ("revolute", "slider"):
                    try:
                        # Prefer circular edge center on child body; fallback to child component origin point
                        def _find_edge_geom(occ_node):
                            for b in occ_node.component.bRepBodies:
                                for e in b.edges:
                                    if isinstance(e.geometry, adsk.core.Circle3D):
                                        return adsk.fusion.JointGeometry.createByCurve(
                                            e.createForAssemblyContext(occ_node),
                                            adsk.fusion.JointKeyPointTypes.CenterKeyPoint,
                                        )
                            for ch in occ_node.childOccurrences:
                                g = _find_edge_geom(ch)
                                if g:
                                    return g
                            return None
                        j_geom = _find_edge_geom(c_occ)
                        if not j_geom:
                            j_geom = adsk.fusion.JointGeometry.createByPoint(
                                c_occ.component.originConstructionPoint.createForAssemblyContext(c_occ)
                            )
                    except Exception:
                        j_geom = None
                ab_input = rootComp.asBuiltJoints.createInput(c_occ, p_occ, j_geom)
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
                        rev = adsk.fusion.RevoluteJointMotion.cast(created.jointMotion)
                        if rev:
                            rev.rotationValue = math.radians(ang_deg)
                joints_created += 1
            except Exception as j_err:
                app.log(f"[SynthaCAD] Joint warning ({jnt.get('joint_id')}): {j_err}")

    try:
        app.activeViewport.fit()
        app.activeViewport.refresh()
    except Exception:
        pass
    phys = None
    try:
        phys = rootComp.physicalProperties
    except Exception:
        pass
    _diag(
        f"ASSEMBLY_BUILT id={payload.get('assembly_id')} parts={len(built_parts)} "
        f"step_imported={step_imported} native_fallbacks={native_fallbacks} joints={joints_created}"
    )
    return {
        "status": "ASSEMBLY_BUILT",
        "assembly_id": payload.get("assembly_id"),
        "occurrences": len(built_parts),
        "step_imported_parts": step_imported,
        "native_fallback_parts": native_fallbacks,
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
            raw_motion = jnt.jointMotion
            rev = adsk.fusion.RevoluteJointMotion.cast(raw_motion)
            sld = adsk.fusion.SliderJointMotion.cast(raw_motion)
            if rev:
                ang_deg = float(joint_map[jnt.name].get("drive_angle_deg", drive_deg)) if jnt.name in joint_map else drive_deg
                rev.rotationValue = math.radians(ang_deg)
                updated += 1
            elif sld:
                if jnt.name in joint_map:
                    sld.slideValue = float(joint_map[jnt.name].get("drive_offset_mm", 0.0)) / 10.0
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
    movable_occs = [occ for occ in rootComp.occurrences if not occ.isGrounded]
    base_transforms = {}
    if movable_occs:
        for occ in movable_occs:
            try:
                bb = occ.boundingBox
                cx = 0.5 * (bb.minPoint.x + bb.maxPoint.x)
                cy = 0.5 * (bb.minPoint.y + bb.maxPoint.y)
                cz = 0.5 * (bb.minPoint.z + bb.maxPoint.z)
                base_transforms[occ.name] = (occ, occ.transform2.copy(), adsk.core.Point3D.create(cx, cy, cz))
            except Exception:
                pass
    for step_i in range(steps + 1):
        cur_deg = (total_deg * step_i) / steps
        step_joints = 0
        for jnt in rootComp.asBuiltJoints:
            try:
                raw_motion = jnt.jointMotion
                rev = adsk.fusion.RevoluteJointMotion.cast(raw_motion)
                sld = adsk.fusion.SliderJointMotion.cast(raw_motion)
                if rev:
                    rev.rotationValue = math.radians(cur_deg)
                    updated += 1
                    step_joints += 1
                elif sld:
                    sld.slideValue = 1.8 * math.sin(math.radians(cur_deg))
                    updated += 1
                    step_joints += 1
            except Exception:
                pass
        if step_joints == 0 and base_transforms:
            for idx_o, (_, (occ, orig_xform, center_pt)) in enumerate(base_transforms.items()):
                try:
                    rot = adsk.core.Matrix3D.create()
                    direction = -1.0 if (idx_o % 2) else 1.0
                    rot.setToRotation(direction * math.radians(cur_deg), adsk.core.Vector3D.create(0, 0, 1), center_pt)
                    new_x = orig_xform.copy()
                    new_x.transformBy(rot)
                    occ.transform2 = new_x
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
    sec_mgr = design.analyses.sectionAnalyses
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
    _ensure_hybrid_or_assembly_design(design)
    step_path = str(payload.get("lightweight_step_path") or "")
    if not step_path or not os.path.exists(step_path):
        return {"status": "ERROR", "error": f"Lightweight STEP not found: {step_path}"}
    # Hide first baseline component if requested so carved pockets pop immediately
    if payload.get("replace_visible", True) and rootComp.occurrences.count > 0:
        for occ in rootComp.occurrences:
            occ.isLightBulbOn = False
    xform = adsk.core.Matrix3D.create()
    try:
        occ = rootComp.occurrences.addNewComponent(xform)
        target_comp = occ.component
        target_comp.name = str(payload.get("name", "SIMP Lightweight Optimized"))
    except Exception:
        target_comp = rootComp
    step_opts = app.importManager.createSTEPImportOptions(step_path)
    app.importManager.importToTarget(step_opts, target_comp)
    _apply_appearance(target_comp, "Aluminum - Anodized Glossy (Blue)")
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


def _execute_ui_payload(raw_json: dict, req_id=None, via: str = "custom_event") -> dict:
    """Execute one CAD, kinematics, viewport, or palette payload on Fusion's main UI thread."""
    if req_id:
        with pending_lock:
            entry = pending_requests.get(req_id)
            if not entry or entry.get("cancelled"):
                _diag(f"SKIP_STALE({via}) req={req_id}")
                return {"status": "CANCELLED_STALE"}
            if entry.get("started"):
                entry["started"].set()
    response = {"status": "ERROR", "error": "Unknown execution error"}
    action = str(raw_json.get("action", "")).lower()
    _diag(f"NOTIFY_ENTER({via}) action={action or raw_json.get('assembly_id', 'cad')} req={req_id}")
    try:
        if action == "ping":
            response = {"status": "ONLINE", "version": "4.5.0", "sidebar_docked": bool(sidebar_docked_ok or _safe_palette_visible())}
        elif action == "dock_sidebar":
            docked_ok = _apply_palette_docking(recreate_on_parea=True)
            response = {
                "status": "SIDEBAR_DOCKED" if docked_ok else "SIDEBAR_WAITING_WORKSPACE",
                "visible": _safe_palette_visible(),
            }
        elif action == "capture_screenshots":
            response = _capture_screenshots(raw_json)
        else:
            design = adsk.fusion.Design.cast(app.activeProduct)
            if not design:
                try:
                    app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
                    design = adsk.fusion.Design.cast(app.activeProduct)
                except Exception as doc_err:
                    _diag(f"Auto-create Fusion Design document failed: {doc_err}")
            if not design:
                raise RuntimeError("No active Autodesk Fusion 360 Design document.")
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
        _diag(f"NOTIFY_EXIT({via}) action={action or 'cad'} req={req_id} status={response.get('status')}")
        if req_id:
            with pending_lock:
                entry = pending_requests.get(req_id)
                if entry:
                    entry["result"] = response
                    entry["event"].set()
    return response


class ThreadEventHandler(adsk.core.CustomEventHandler):
    def __init__(self):
        super().__init__()

    def notify(self, args):
        try:
            wrapper = json.loads(args.additionalInfo)
            req_id = wrapper.get("_req_id")
            raw_json = wrapper.get("payload", wrapper)
        except Exception as exc:
            _diag(f"CustomEvent parse error: {exc}")
            return
        _execute_ui_payload(raw_json, req_id=req_id, via="custom_event")


def _post_bridge_result_async(job_id: str, result: dict):
    def _send():
        try:
            body = json.dumps({"job_id": job_id, "result": result}).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:8000/api/fusion/bridge-result",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5.0).read()
        except Exception as exc:
            _diag(f"bridge-result post warning: {exc}")

    threading.Thread(target=_send, daemon=True).start()


class PaletteIncomingHandler(adsk.core.HTMLEventHandler):
    def __init__(self):
        super().__init__()

    def notify(self, htmlArgs):
        try:
            if getattr(htmlArgs, "action", "") == "synthacad_job":
                data = json.loads(htmlArgs.data or "{}")
                job_id = str(data.get("job_id") or "")
                payload = data.get("payload") or {}
                res = _execute_ui_payload(payload, req_id=None, via="html_bridge")
                if job_id:
                    _post_bridge_result_async(job_id, res)
        except Exception as exc:
            _diag(f"HTMLEventHandler error: {exc}")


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


def _safe_palette_visible() -> bool:
    if not assistant_palette:
        return False
    try:
        return bool(assistant_palette.isVisible)
    except Exception:
        return False


def _attach_palette_incoming_handler():
    if not assistant_palette:
        return
    try:
        on_html = PaletteIncomingHandler()
        assistant_palette.incomingFromHTML.add(on_html)
        handlers.append(on_html)
    except Exception as exc:
        _diag(f"Palette incomingFromHTML hook warning: {exc}")


def _create_fresh_palette():
    global assistant_palette
    from pathlib import Path as _Path
    html_url = _Path(__file__).resolve().with_name("sidebar.html").as_uri()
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
    _attach_palette_incoming_handler()
    return assistant_palette


def _apply_palette_docking(recreate_on_parea: bool = False) -> bool:
    global assistant_palette, sidebar_docked_ok
    if not assistant_palette and ui:
        assistant_palette = ui.palettes.itemById(PALETTE_ID)
    if not assistant_palette:
        try:
            _create_fresh_palette()
        except Exception as exc:
            _diag(f"Palette create note: {exc}")
            return False

    try:
        cur_vis = bool(assistant_palette.isVisible)
        cur_state = assistant_palette.dockingState
        if cur_vis and cur_state == adsk.core.PaletteDockingStates.PaletteDockStateRight:
            sidebar_docked_ok = True
            return True
    except Exception as exc:
        if recreate_on_parea and "pArea" in str(exc):
            try:
                assistant_palette.deleteMe()
            except Exception:
                pass
            assistant_palette = None
            try:
                _create_fresh_palette()
            except Exception as rec_exc:
                _diag(f"Palette recreate note: {rec_exc}")
                return False
        else:
            return False

    dock_ok = True
    try:
        assistant_palette.dockingOption = adsk.core.PaletteDockingOptions.PaletteDockOptionsToVerticalAndHorizontal
    except Exception as exc:
        dock_ok = False
        _diag(f"Deferred dockingOption note: {exc}")
    try:
        assistant_palette.dockingState = adsk.core.PaletteDockingStates.PaletteDockStateRight
    except Exception as exc:
        dock_ok = False
        _diag(f"Deferred dockingState note: {exc}")
    try:
        assistant_palette.isVisible = True
    except Exception:
        dock_ok = False
    if dock_ok:
        sidebar_docked_ok = True
        _diag("Sidebar palette docked cleanly on right")
    return dock_ok


def _create_assistant_palette():
    global assistant_palette
    from pathlib import Path as _Path
    html_url = _Path(__file__).resolve().with_name("sidebar.html").as_uri()
    existing = ui.palettes.itemById(PALETTE_ID)
    if existing:
        assistant_palette = existing
        try:
            cur_url = str(assistant_palette.htmlFileURL or "")
            if "sidebar.html" not in cur_url:
                assistant_palette.htmlFileURL = html_url
        except Exception as exc:
            _diag(f"Existing palette URL check warning: {exc}")
        _attach_palette_incoming_handler()
        _apply_palette_docking(recreate_on_parea=False)
        return
    _create_fresh_palette()
    _apply_palette_docking(recreate_on_parea=False)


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


def _handle_socket_client(conn):
    try:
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
        if not data:
            return
        payload = json.loads(data)
        if str(payload.get("action", "")).lower() == "ping":
            res = {"status": "ONLINE", "version": "4.5.0", "sidebar_docked": bool(sidebar_docked_ok or _safe_palette_visible())}
            conn.sendall((json.dumps(res) + "\n").encode("utf-8"))
            return

        req_id = str(uuid.uuid4())
        evt = threading.Event()
        started_evt = threading.Event()
        act_label = str(payload.get("action") or payload.get("assembly_id") or "cad")
        with ui_exec_lock:
            with pending_lock:
                pending_requests[req_id] = {"event": evt, "started": started_evt, "cancelled": False, "result": None}
            wrapped = json.dumps({"_req_id": req_id, "payload": payload})
            _diag(f"FIRE_EVT action={act_label} req={req_id}")
            app.fireCustomEvent(EVENT_ID, wrapped)
            _diag(f"FIRED_EVT action={act_label} req={req_id}")
            if not started_evt.wait(timeout=8.0):
                with pending_lock:
                    entry = pending_requests.get(req_id)
                    if entry:
                        entry["cancelled"] = True
                _diag(f"CUSTOM_EVENT_STALLED action={act_label} req={req_id}")
                res = {"status": "CUSTOM_EVENT_STALLED", "error": "Fusion CustomEvent idle queue did not start within 8s"}
            elif evt.wait(timeout=60.0):
                with pending_lock:
                    res = pending_requests.pop(req_id, {}).get("result") or {"status": "OK"}
            else:
                with pending_lock:
                    pending_requests.pop(req_id, None)
                _diag(f"EVT_TIMEOUT action={act_label} req={req_id}")
                res = {"status": "TIMEOUT", "error": "Fusion 360 UI thread did not finish within 60s"}
        conn.sendall((json.dumps(res) + "\n").encode("utf-8"))
    except Exception as exc:
        _diag(f"Socket client warning: {exc}")
    finally:
        try:
            conn.close()
        except Exception:
            pass


def socket_listener():
    server = None
    try:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 9876))
        server.listen(32)
        server.settimeout(1.0)
        _diag("TCP 127.0.0.1:9876 listening READY")
    except Exception as exc:
        _diag(f"TCP 127.0.0.1:9876 bind failed: {exc}")
        return
    while not stopFlag.is_set():
        try:
            conn, _ = server.accept()
            threading.Thread(target=_handle_socket_client, args=(conn,), daemon=True).start()
        except socket.timeout:
            continue
        except Exception as exc:
            _diag(f"Socket accept warning: {exc}")
            continue
    if server:
        server.close()
    _diag("TCP 127.0.0.1:9876 stopped")


def run(context):
    global app, ui, customEvent, sidebar_docked_ok
    sidebar_docked_ok = False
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

    def _dock_retry_loop():
        for _ in range(15):
            if stopFlag.wait(6.0) or sidebar_docked_ok:
                break
            try:
                if app and customEvent:
                    app.fireCustomEvent(EVENT_ID, json.dumps({"payload": {"action": "dock_sidebar"}}))
            except Exception:
                pass

    threading.Thread(target=_dock_retry_loop, daemon=True).start()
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
