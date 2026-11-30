"""Closed-Loop Verifier-First CAD -> CAE -> CAM Autonomous Repair & Self-Critique Orchestrator."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .assembly_schema import resolve_coupled_assembly
from .bim_foundation import generate_bim_house_ifc, validate_bim_ifc
from .blender_studio import render_turntable_studio
from .civil_planner import build_civil_floorplan_assembly, parse_civil_prompt
from .export_bundle import build_industry_export_bundle
from .fea_engine import run_part_fea
from .macro_conversational import parse_macro_diff_deterministic
from .macro_objects import resolve_macro_object
from .ocp_validator import validate_and_export_assembly
from .primitive_composer import generate_arbitrary_assembly
from .simp_lightweight import simp_lightweight_part
from .vlm_critic import check_ollama_health, critique_viewport_images


def classify_design_intent(prompt: str, domain_hint: str = "auto") -> Dict[str, Any]:
    """Multi-domain prompt intent router across Mechanical, Civil (unstacked/stacked), and Aeronautical."""
    p = prompt.lower().strip()
    hint = (domain_hint or "auto").lower().strip()

    # Explicit Civil Floorplan (built-up area / rooms / separate unstacked floors)
    civil_room_kw = [
        "sqft", "sq.ft", "sq ft", "sqm", "m2", "bhk", "bedroom", "washroom",
        "bathroom", "kitchen", "living room", "dining", "unstacked", "not stacked",
        "separate floor", "side by side", "floor plan", "apartment"
    ]
    if hint == "civil" or any(k in p for k in civil_room_kw):
        return {"route": "civil_floorplan", "target_id": "civil_floorplan", "drivers": parse_civil_prompt(prompt)}

    # Aeronautical & Aerospace (physics-coupled) — check Rover before word-boundary 'plane' too
    if any(k in p for k in ["uav", "airplane", "aircraft", "fixed wing", "fixed-wing", "glider"]) or re.search(r"\bplane\b", p):
        drivers_uav: Dict[str, Any] = {}
        m_naca = re.search(r"naca\s*(\d{4})", p)
        m_spd = re.search(r"(\d+(?:\.\d+)?)\s*(?:m/s|ms)\b", p)
        m_aoa = re.search(r"(\d+(?:\.\d+)?)\s*(?:deg|°)?\s*(?:aoa|angle of attack)", p)
        if m_naca:
            drivers_uav["naca_code"] = m_naca.group(1)
        if m_spd:
            drivers_uav["airspeed_ms"] = float(m_spd.group(1))
        if m_aoa:
            drivers_uav["aoa_deg"] = float(m_aoa.group(1))
        return {"route": "catalog", "target_id": "fixed_wing_uav", "drivers": drivers_uav}

    if any(k in p for k in ["rocket", "missile", "launch vehicle", "sounding rocket", "spacecraft"]):
        drivers_rkt: Dict[str, Any] = {}
        m_fins = re.search(r"(\d+)\s*[- ]?fins?", p)
        m_dia = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*(?:dia|diameter|body)", p)
        if m_fins:
            drivers_rkt["fin_count"] = max(3, min(6, int(m_fins.group(1))))
        if m_dia:
            drivers_rkt["body_diameter_mm"] = float(m_dia.group(1))
        return {"route": "catalog", "target_id": "aerospace_rocket", "drivers": drivers_rkt}

    if any(k in p for k in ["wing", "airfoil", "naca"]) and not any(k in p for k in ["car", "spoiler"]):
        if "rib" in p or "spar" in p:
            return {"route": "catalog", "target_id": "wing_rib_spar_box", "drivers": {}}
        drivers_wing: Dict[str, Any] = {}
        m_naca = re.search(r"naca\s*(\d{4})", p)
        m_span = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*(?:span|wingspan)", p)
        m_aoa = re.search(r"(\d+(?:\.\d+)?)\s*(?:deg|°)?\s*(?:aoa|angle of attack)", p)
        if m_naca:
            drivers_wing["naca_code"] = m_naca.group(1)
        if m_span:
            drivers_wing["wingspan_mm"] = float(m_span.group(1))
        if m_aoa:
            drivers_wing["aoa_deg"] = float(m_aoa.group(1))
        return {"route": "catalog", "target_id": "naca_wing_assembly", "drivers": drivers_wing}

    # Mechanical Rover, Motor, Screw
    if any(k in p for k in ["rover", "mars rover", "ugv", "rocker bogie", "rocker-bogie", "6wd", "4wd"]):
        drivers_rov: Dict[str, Any] = {}
        if "4wd" in p or "4-wheel" in p or "4 wheel" in p:
            drivers_rov["wheel_count"] = 4
        elif "6wd" in p or "6-wheel" in p or "6 wheel" in p:
            drivers_rov["wheel_count"] = 6
        m_wd = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*wheel", p)
        if m_wd:
            drivers_rov["wheel_diameter_mm"] = float(m_wd.group(1))
        if "no mast" in p or "without mast" in p:
            drivers_rov["has_mast"] = False
        return {"route": "catalog", "target_id": "planetary_rover", "drivers": drivers_rov}

    if (
        any(k in p for k in ["bldc", "stepper", "servo", "stator"]) or re.search(r"\bmotor\b", p)
    ) and not any(b in p for b in ["motorcycle", "motorbike", "bike", "sport moto"]):
        drivers_mot: Dict[str, Any] = {}
        m_fd = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*(?:frame|od|diameter)", p)
        m_sd = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*shaft", p)
        if m_fd:
            drivers_mot["frame_diameter_mm"] = float(m_fd.group(1))
        if m_sd:
            drivers_mot["shaft_diameter_mm"] = float(m_sd.group(1))
        return {"route": "catalog", "target_id": "electric_motor", "drivers": drivers_mot}

    if any(k in p for k in ["screw", "hex bolt", "socket cap", "fastener", "m4", "m5", "m6", "m8", "m10", "m12", "m16"]) and not any(k in p for k in ["flange", "coupling", "bone"]):
        drivers_scr: Dict[str, Any] = {}
        m_sz = re.search(r"\bm(\d+)\b", p)
        m_len = re.search(r"x\s*(\d+(?:\.\d+)?)", p)
        if m_sz:
            drivers_scr["nominal_size_mm"] = float(m_sz.group(1))
        if m_len:
            drivers_scr["screw_length_mm"] = float(m_len.group(1))
        return {"route": "catalog", "target_id": "parametric_screw", "drivers": drivers_scr}

    # Existing Macro-Objects (House/Car/Bike conversational morphing)
    if any(k in p for k in ["house", "home", "building", "villa", "story", "storey", "gable", "car", "coupe", "sedan", "suv", "bike", "motorcycle"]):
        parsed = parse_macro_diff_deterministic(prompt)
        return {"route": "macro", "target_id": parsed["macro_id"], "drivers": parsed["driver_patches"]}

    catalog_rules = [
        (["planetary", "epicyclic", "sun gear", "gearbox"], "planetary_gear_train"),
        (["piston", "crank", "slider", "engine cylinder"], "piston_crank_slider"),
        (["truss", "bridge", "warren"], "warren_truss_bridge"),
        (["rcc", "column", "beam", "footing"], "rcc_column_beam_frame"),
        (["ducted", "fan", "propulsor", "rotor", "turbofan", "propeller", "drone"], "ducted_fan_propulsor"),
        (["wing", "airfoil", "spar", "rib"], "wing_rib_spar_box"),
        (["robot", "robotic arm", "3-dof", "6-dof", "manipulator"], "robotic_arm_3dof"),
        (["pillow", "bearing block"], "bearing_pillow_block"),
        (["heatsink", "heat sink", "thermal", "cooling fin", "skived"], "skived_cpu_heatsink"),
        (["enclosure", "pcb", "electronics box"], "enclosure_pcb_chassis"),
        (["bone plate", "orthopedic", "cortical", "implant"], "orthopedic_bone_plate"),
        (["flange", "coupling", "shaft", "bore"], "flanged_shaft_coupling"),
    ]
    for keywords, asm_id in catalog_rules:
        if any(kw in p for kw in keywords):
            drivers: Dict[str, Any] = {}
            if asm_id == "flanged_shaft_coupling":
                m_bore = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*(?:center\s*)?bore", p)
                m_od = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*(?:flange|od)", p)
                m_shaft = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*shaft", p)
                m_bolts = re.search(r"(\d+)\s*bolts?", p)
                if m_bore:
                    drivers["shaft_diameter_mm"] = float(m_bore.group(1))
                if m_shaft:
                    drivers["shaft_diameter_mm"] = float(m_shaft.group(1))
                if m_od:
                    drivers["flange_od_mm"] = float(m_od.group(1))
                if m_bolts:
                    drivers["bolt_count"] = max(2, min(16, int(m_bolts.group(1))))
            return {"route": "catalog", "target_id": asm_id, "drivers": drivers}

    if hint == "aeronautical":
        return {"route": "catalog", "target_id": "fixed_wing_uav", "drivers": {}}

    return {"route": "arbitrary", "target_id": "arbitrary_composer", "drivers": {}}


async def run_closed_loop_pipeline(
    prompt: str,
    run_fea: bool = True,
    force_n: float = 1200.0,
    auto_lightweight: bool = False,
    run_cam: bool = True,
    run_vlm: bool = False,
    max_repairs: int = 3,
) -> Dict[str, Any]:
    """Execute full closed-loop pipeline: Prompt -> CAD -> OCP Repair -> VLM/Studio -> FEA/FOS Repair -> CAM Bundle."""
    t0 = time.perf_counter()
    intent = classify_design_intent(prompt)
    route = intent["route"]
    target_id = intent["target_id"]
    drivers = dict(intent.get("drivers") or {})
    iteration_log: List[Dict[str, Any]] = []

    async def _build_once(cur_drivers: Dict[str, Any]):
        if route == "civil_floorplan":
            spec_obj = build_civil_floorplan_assembly(drivers=cur_drivers)
        elif route == "macro":
            spec_obj = resolve_macro_object(target_id, drivers=cur_drivers)
        elif route == "catalog":
            spec_obj = resolve_coupled_assembly(target_id, drivers=cur_drivers)
        else:
            spec_obj = await generate_arbitrary_assembly(prompt, use_llm=False)
        report = validate_and_export_assembly(spec_obj, export_files=True, check_clashes=True, include_preview_mesh=True)
        return spec_obj, report

    # Stage 1: CAD Synthesis + Autonomous Crash-Shield Repair
    spec, ocp = await _build_once(drivers)
    iteration_log.append({
        "stage": "cad_initial",
        "valid": ocp["valid"],
        "errors": list(ocp.get("errors") or []),
        "drivers": dict(spec.master_drivers),
    })

    repairs = 0
    while not ocp["valid"] and repairs < max_repairs:
        repairs += 1
        if route == "catalog" and target_id == "flanged_shaft_coupling":
            shaft_d = float(drivers.get("shaft_diameter_mm", spec.master_drivers.get("shaft_diameter_mm", 30.0)))
            flange_od = float(drivers.get("flange_od_mm", spec.master_drivers.get("flange_od_mm", 130.0)))
            safe_od = max(flange_od, round(shaft_d * 2.2 + 28.0, 1))
            drivers["flange_od_mm"] = safe_od
            drivers["shaft_diameter_mm"] = min(shaft_d, 65.0)
            drivers["bolt_count"] = min(8, int(drivers.get("bolt_count", 6)))
        else:
            drivers = {}
        spec, ocp = await _build_once(drivers)
        iteration_log.append({
            "stage": f"cad_repair_{repairs}",
            "valid": ocp["valid"],
            "errors": list(ocp.get("errors") or []),
            "drivers": dict(spec.master_drivers),
        })

    if not ocp["valid"]:
        return {
            "success": False,
            "intent": intent,
            "iteration_log": iteration_log,
            "ocp_validation": ocp,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Pick primary structural .STEP part for CAE / CAM
    parts_meta = ocp.get("parts") or []
    preferred = next((pm for pm in parts_meta if pm.get("part_id", "").startswith("02_") and "flange" in pm["part_id"]), None)
    primary_part = preferred or (parts_meta[0] if parts_meta else None)
    primary_step = Path(primary_part["step_path"]) if (primary_part and primary_part.get("step_path")) else Path(ocp["assembly_step_path"])
    primary_mat = spec.parts[0].material if spec.parts else "Aluminum 6061-T6"

    bim_info = None
    if spec.assembly_id in {"macro_house", "civil_floorplan"}:
        gen_bim = generate_bim_house_ifc(
            stories=int(spec.master_drivers.get("floors", spec.master_drivers.get("stories", 2))),
            width_m=float(spec.master_drivers.get("width_m", 8.0)),
            depth_m=float(spec.master_drivers.get("depth_m", 6.0)),
            floor_height_m=float(spec.master_drivers.get("floor_height_m", 3.0)),
            front_door=bool(spec.master_drivers.get("front_door", True)),
            back_door=bool(spec.master_drivers.get("back_door", True)),
            rooms=spec.master_drivers.get("room_schedule"),
            stacked=bool(spec.master_drivers.get("stacked", spec.assembly_id == "macro_house")),
        )
        bim_info = {"bim": gen_bim, "validation": validate_bim_ifc(Path(gen_bim["ifc_path"]))}

    # Stage 2: 360 Studio Render + Optional VLM Visual Critique
    studio = render_turntable_studio(
        assembly_id=spec.assembly_id,
        title=spec.title,
        meshes=ocp.get("preview_mesh") or [],
        stl_path=Path(ocp["assembly_stl_path"]) if ocp.get("assembly_stl_path") else None,
        material_name=primary_mat,
        frames=12,
    )
    vlm_report = None
    if run_vlm:
        health = await check_ollama_health()
        if health.get("status") == "ONLINE" and health.get("vlm_ready"):
            vlm_report = await critique_viewport_images(prompt, [Path(studio["studio_sheet_path"])])
        else:
            vlm_report = {"success": False, "status": "OFFLINE", "detail": health}

    # Stage 3: CAE 3D Tet4 FEA + Closed-Loop Reinforcement / SIMP Lightweighting
    fea_res = None
    lw_res = None
    active_step = primary_step
    active_stl = Path(ocp["assembly_stl_path"]) if ocp.get("assembly_stl_path") else None
    active_mass_g = float(ocp.get("total_mass_g", 0.0))
    active_fos = None

    if run_fea and spec.assembly_id not in {"macro_house", "civil_floorplan"} and primary_step.exists():
        mode = "thermal" if target_id == "skived_cpu_heatsink" else "structural"
        load_case = "compression_z" if target_id == "flanged_shaft_coupling" else "cantilever_z"
        aero_phys = spec.master_drivers.get("aero_physics") if isinstance(spec.master_drivers, dict) else None
        effective_force = float(aero_phys.get("fea_coupled_force_n", force_n)) if isinstance(aero_phys, dict) else force_n
        fea_raw = run_part_fea(
            primary_step,
            material_name=primary_mat,
            mode=mode,
            load_case=load_case,
            force_n=effective_force,
            mesh_density="coarse",
            export_inp=True,
        )
        fea_res = {k: v for k, v in fea_raw.items() if k != "_raw_solution"}
        if mode == "structural":
            active_fos = float(fea_res["safety_factor_fos"])
            iteration_log.append({
                "stage": "fea_initial",
                "max_von_mises_mpa": fea_res["max_von_mises_mpa"],
                "fos": active_fos,
                "fos_passed": fea_res["fos_passed"],
            })
            # Auto-reinforce thickness if FOS < 1.5 on structural parts
            if not fea_res["fos_passed"] and route == "catalog" and target_id == "flanged_shaft_coupling":
                drivers["flange_thickness_mm"] = round(float(spec.master_drivers.get("flange_thickness_mm", 14.0)) * 1.5, 1)
                spec, ocp = await _build_once(drivers)
                parts_meta = ocp.get("parts") or []
                primary_part = next((pm for pm in parts_meta if "flange" in pm["part_id"]), parts_meta[0])
                active_step = Path(primary_part["step_path"])
                fea_raw = run_part_fea(active_step, material_name=primary_mat, mode="structural", load_case=load_case, force_n=force_n, mesh_density="coarse")
                fea_res = {k: v for k, v in fea_raw.items() if k != "_raw_solution"}
                active_fos = float(fea_res["safety_factor_fos"])
                iteration_log.append({"stage": "fea_auto_reinforced", "fos": active_fos, "fos_passed": fea_res["fos_passed"]})

            if auto_lightweight and fea_res.get("fos_passed"):
                lw_res = simp_lightweight_part(
                    active_step,
                    material_name=primary_mat,
                    load_case=load_case,
                    force_n=force_n,
                    target_reduction_pct=25.0,
                    min_fos=1.5,
                )
                active_step = Path(lw_res["lightweight_step_path"])
                active_stl = Path(lw_res["lightweight_stl_path"])
                active_fos = float(lw_res["post_fos"])
                active_mass_g = float(lw_res["lightweight_mass_g"])
                iteration_log.append({
                    "stage": "simp_lightweight",
                    "mass_reduction_pct": lw_res["mass_reduction_pct"],
                    "post_fos": active_fos,
                })

    # Stage 4: Closed-Loop CAM & Certified Manufacturing Bundle (.STEP, .STL, .3MF, .NC, .GCODE, .PDF, .ZIP)
    bundle = None
    if run_cam and active_step.exists():
        ifc_p = Path(bim_info["bim"]["ifc_path"]) if bim_info else None
        bundle = build_industry_export_bundle(
            assembly_id=spec.assembly_id,
            title=spec.title,
            step_path=active_step,
            stl_path=active_stl,
            meshes=(lw_res["preview_mesh"] if lw_res else ocp.get("preview_mesh") or []),
            material=primary_mat,
            mass_g=active_mass_g,
            fos=active_fos,
            ifc_path=ifc_p,
        )

    return {
        "success": True,
        "intent": intent,
        "assembly": spec.model_dump(),
        "ocp_validation": ocp,
        "bim": bim_info,
        "fea": fea_res,
        "lightweight": lw_res,
        "studio": studio,
        "vlm_critique": vlm_report,
        "bundle": bundle,
        "iteration_log": iteration_log,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
