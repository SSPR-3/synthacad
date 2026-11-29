"""Multi-domain Prompt-to-CAD tests: Mechanical, Civil (Z=0 separate vs stacked toggle), and Aeronautical physics."""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Group 1: Pure-Python Physics, Civil Planner & Parametric Catalog Schema
# ---------------------------------------------------------------------------

def test_aero_naca4_airfoil_geometry_closure():
    from synthacad.aero_physics import naca4_coordinates, parse_naca4

    m, p, t, code = parse_naca4("2412")
    assert code == "2412"
    assert abs(m - 0.02) < 1e-6
    assert abs(p - 0.40) < 1e-6
    assert abs(t - 0.12) < 1e-6

    pts = naca4_coordinates("4415", chord_mm=100.0, num_pts=28, center_chord=False)
    assert len(pts) > 40
    xs = [pt[0] for pt in pts]
    ys = [pt[1] for pt in pts]
    assert min(xs) >= -1e-4 and max(xs) <= 100.0 + 1e-4
    assert max(ys) > 5.0 and min(ys) < -2.0
    # Contour walks TE -> LE (upper) -> TE-step (lower), closing back to TE within a few mm
    assert abs(pts[0][0] - pts[-1][0]) < 2.0
    assert abs(pts[0][1] - pts[-1][1]) < 2.0
    # Zero coincident consecutive points that could degenerate OpenCASCADE Polyline/loft
    import math
    assert all(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) > 1e-3 for i in range(len(pts)))


def test_aero_wing_propulsor_and_rocket_physics():
    from synthacad.aero_physics import (
        compute_propulsor_physics,
        compute_rocket_aerodynamics,
        compute_wing_aerodynamics,
    )

    wing = compute_wing_aerodynamics(
        naca_code="2412",
        wingspan_mm=1800.0,
        root_chord_mm=240.0,
        tip_chord_mm=130.0,
        sweep_deg=12.0,
        airspeed_ms=26.0,
        aoa_deg=4.5,
        aircraft_mass_kg=3.2,
    )
    assert wing["cl"] > 0.35
    assert wing["cd"] > 0.01
    assert wing["lift_to_drag"] > 8.0
    assert wing["reynolds_number"] > 1.0e5
    assert wing["stall_speed_ms"] > 5.0
    assert wing["lift_n"] > 0.0 and wing["drag_n"] > 0.0
    assert wing["recommended_spar_mm"] >= 6.0
    assert wing["fea_coupled_force_n"] >= 120.0

    fan = compute_propulsor_physics(rotor_diameter_mm=160.0, blade_count=5, rpm=9500.0)
    assert fan["thrust_n"] > 0.0
    assert fan["mass_flow_kg_s"] > 0.0
    assert fan["shaft_power_w"] > fan["thrust_n"]

    rkt = compute_rocket_aerodynamics(
        body_dia_mm=80.0,
        body_length_mm=520.0,
        nose_length_mm=160.0,
        fin_count=4,
        fin_span_mm=65.0,
        fin_root_chord_mm=110.0,
        chamber_pressure_bar=35.0,
        throat_dia_mm=18.0,
        exit_dia_mm=42.0,
        velocity_ms=180.0,
    )
    assert rkt["stability_margin_calibers"] >= 1.0
    assert rkt["statically_stable"] is True
    assert rkt["thrust_n"] > 500.0
    assert rkt["thrust_to_weight_ratio"] > 5.0


def test_civil_prompt_parser_sqft_rooms_and_unstacked_default():
    from synthacad.civil_planner import parse_civil_prompt

    d = parse_civil_prompt(
        "Design a 3-floor 2400 sq ft house with 3 bedrooms, 3 attached washrooms, living, dining, kitchen, balcony"
    )
    assert d["floors"] == 3
    assert abs(d["total_built_up_area_sqft"] - 2400.0) < 1e-3
    assert d["bedrooms"] == 3
    assert d["washrooms"] == 3
    assert d["balcony"] is True
    assert d["stacked"] is False

    d_stacked = parse_civil_prompt("2-floor 1600 sqft 2bhk house stacked")
    assert d_stacked["floors"] == 2
    assert d_stacked["stacked"] is True

    d_sep = parse_civil_prompt("2-floor 1600 sqft 2bhk house with separate floor not stacked")
    assert d_sep["stacked"] is False

    d_comma = parse_civil_prompt("2-floor 1,800 sq ft house with 2 bedrooms")
    assert abs(d_comma["total_built_up_area_sqft"] - 1800.0) < 1e-3


def test_civil_floorplan_separate_z0_vs_stacked_toggle():
    from synthacad.civil_planner import build_civil_floorplan_assembly

    unstacked_spec = build_civil_floorplan_assembly({
        "floors": 3,
        "total_built_up_area_sqft": 2400.0,
        "bedrooms": 3,
        "washrooms": 2,
        "stacked": False,
    })
    assert unstacked_spec.assembly_id == "civil_floorplan"
    assert unstacked_spec.master_drivers["stacked"] is False

    slabs = [p for p in unstacked_spec.parts if p.role == "slab"]
    walls = [p for p in unstacked_spec.parts if p.role == "walls"]
    roofs = [p for p in unstacked_spec.parts if p.role == "roof"]
    assert len(slabs) == 3 and len(walls) == 3
    assert len(roofs) == 0  # separate floorplan view omits roof so interior rooms stay visible

    # All floor slabs rest on Z = 0 and spread along distinct X coordinates without overlapping
    assert all(abs(s.origin_mm[2]) < 1e-6 for s in slabs)
    assert all(abs(w.origin_mm[2] - 182.0) < 1e-6 for w in walls)
    slab_xs = [s.origin_mm[0] for s in slabs]
    assert slab_xs[1] - slab_xs[0] > slabs[0].params["width_mm"]
    assert slab_xs[2] - slab_xs[1] > slabs[1].params["width_mm"]

    stacked_spec = build_civil_floorplan_assembly({
        "floors": 3,
        "total_built_up_area_sqft": 2400.0,
        "bedrooms": 3,
        "washrooms": 2,
        "stacked": True,
    })
    assert stacked_spec.master_drivers["stacked"] is True
    s_slabs = [p for p in stacked_spec.parts if p.role == "slab"]
    s_roofs = [p for p in stacked_spec.parts if p.role == "roof"]
    assert len(s_slabs) == 3
    assert len(s_roofs) == 1
    assert all(abs(s.origin_mm[0]) < 1e-6 for s in s_slabs)
    assert s_slabs[0].origin_mm[2] < s_slabs[1].origin_mm[2] < s_slabs[2].origin_mm[2]


def test_extended_catalog_builders_and_backward_compatible_12_default():
    from synthacad.assembly_schema import resolve_coupled_assembly
    from synthacad.catalog import list_catalog_metadata

    core = list_catalog_metadata(include_extended=False)
    assert len(core) == 12

    extended = list_catalog_metadata(include_extended=True)
    assert len(extended) == 18

    for asm_id in [
        "planetary_rover",
        "aerospace_rocket",
        "electric_motor",
        "parametric_screw",
        "naca_wing_assembly",
        "fixed_wing_uav",
    ]:
        spec = resolve_coupled_assembly(asm_id)
        assert spec.assembly_id == asm_id
        assert len(spec.parts) >= 2

    # All 4 aeronautical domain assemblies (+ wing box) include physics telemetry
    for aero_id in [
        "naca_wing_assembly",
        "fixed_wing_uav",
        "ducted_fan_propulsor",
        "aerospace_rocket",
        "wing_rib_spar_box",
    ]:
        spec = resolve_coupled_assembly(aero_id)
        assert "aero_physics" in spec.master_drivers
        assert spec.master_drivers["aero_physics"]["fea_coupled_force_n"] > 0.0

    # Verify M16 minimum-length screw still separates washer and nut safely
    m16_spec = resolve_coupled_assembly("parametric_screw", drivers={"nominal_size_mm": 16, "screw_length_mm": 16})
    p_wash = next(p for p in m16_spec.parts if p.part_id == "02_flat_washer")
    p_nut = next(p for p in m16_spec.parts if p.part_id == "03_hex_nut")
    assert p_wash.origin_mm[2] - p_nut.origin_mm[2] >= 18.0


# ---------------------------------------------------------------------------
# Group 2: Full-Stack CAD/BIM/API Integration (runs in teammate .venv)
# ---------------------------------------------------------------------------

def test_intent_classification_mechanical_civil_aero():
    pytest.importorskip("build123d")
    pytest.importorskip("ifcopenshell")
    from synthacad.agent_orchestrator import classify_design_intent

    assert classify_design_intent("6-wheel Mars planetary rover with camera mast")["target_id"] == "planetary_rover"
    assert classify_design_intent("Aerodynamic rocket with 4 delta fins")["target_id"] == "aerospace_rocket"
    assert classify_design_intent("3-phase electric induction motor 80mm diameter")["target_id"] == "electric_motor"
    assert classify_design_intent("M12 x 60mm hex bolt screw")["target_id"] == "parametric_screw"
    assert classify_design_intent("Swept NACA 4412 wing 1400mm span")["target_id"] == "naca_wing_assembly"
    assert classify_design_intent("Fixed-wing UAV aircraft NACA 2412")["target_id"] == "fixed_wing_uav"

    civil_intent = classify_design_intent("2-floor 1800 sqft 3bhk house with separate floors")
    assert civil_intent["route"] == "civil_floorplan"
    assert civil_intent["drivers"]["floors"] == 2
    assert civil_intent["drivers"]["bedrooms"] == 3
    assert civil_intent["drivers"]["stacked"] is False


def test_ocp_zero_clash_all_new_assemblies_and_civil_modes():
    pytest.importorskip("build123d")
    from synthacad.assembly_schema import resolve_coupled_assembly
    from synthacad.civil_planner import build_civil_floorplan_assembly
    from synthacad.ocp_validator import validate_and_export_assembly

    for asm_id in [
        "planetary_rover",
        "aerospace_rocket",
        "electric_motor",
        "parametric_screw",
        "naca_wing_assembly",
        "fixed_wing_uav",
    ]:
        spec = resolve_coupled_assembly(asm_id)
        report = validate_and_export_assembly(spec, export_files=True, check_clashes=True, include_preview_mesh=False)
        assert report["valid"] is True, f"{asm_id} failed: {report.get('errors')}"
        assert len(report["clashes"]) == 0, f"{asm_id} had clashes: {report.get('clashes')}"
        assert report["assembly_step_path"] is not None

    for stacked_mode in (False, True):
        c_spec = build_civil_floorplan_assembly({"floors": 2, "total_built_up_area_sqft": 1600.0, "stacked": stacked_mode})
        c_rep = validate_and_export_assembly(c_spec, export_files=True, check_clashes=True, include_preview_mesh=False)
        assert c_rep["valid"] is True, f"civil stacked={stacked_mode} errors: {c_rep.get('errors')}"
        assert len(c_rep["clashes"]) == 0, f"civil stacked={stacked_mode} clashes: {c_rep.get('clashes')}"


def test_fastapi_prompt_to_cad_civil_toggle_and_aero_endpoints():
    pytest.importorskip("build123d")
    pytest.importorskip("ifcopenshell")
    from fastapi.testclient import TestClient
    from app import app

    client = TestClient(app)

    cat_core = client.get("/api/assembly/catalog")
    assert cat_core.status_code == 200 and cat_core.json()["count"] == 12

    cat_ext = client.get("/api/assembly/catalog?include_extended=true")
    assert cat_ext.status_code == 200 and cat_ext.json()["count"] == 18

    # Civil Z=0 separate floors
    civ0 = client.post(
        "/api/civil/build",
        json={
            "prompt": "2-floor 1800 sq ft 3BHK house with 2 washrooms, kitchen, dining, balcony",
            "stacked": False,
            "send_socket": False,
            "export_files": True,
            "include_preview_mesh": False,
        },
    ).json()
    assert civ0["success"] is True
    assert civ0["stacked"] is False
    slabs0 = [p for p in civ0["assembly"]["parts"] if p["role"] == "slab"]
    assert len(slabs0) == 2 and all(s["origin_mm"][2] == 0.0 for s in slabs0)
    assert slabs0[0]["origin_mm"][0] != slabs0[1]["origin_mm"][0]
    assert civ0["bim_validation"]["valid"] is True
    assert civ0["bim"]["elements"]["spaces"] > 0

    # Civil stacked toggle
    civ1 = client.post(
        "/api/civil/build",
        json={
            "prompt": "2-floor 1800 sq ft 3BHK house",
            "stacked": True,
            "send_socket": False,
            "export_files": False,
            "include_preview_mesh": False,
        },
    ).json()
    assert civ1["success"] is True and civ1["stacked"] is True
    slabs1 = [p for p in civ1["assembly"]["parts"] if p["role"] == "slab"]
    assert slabs1[1]["origin_mm"][2] > slabs1[0]["origin_mm"][2]

    # Unified prompt-to-cad for Mechanical & Aeronautical
    for prompt, expected_id in [
        ("6-wheel Mars planetary rover with camera mast", "planetary_rover"),
        ("M12 x 60mm ISO hex bolt and nut", "parametric_screw"),
        ("TEFC electric motor", "electric_motor"),
        ("Fixed-wing UAV aircraft NACA 2412", "fixed_wing_uav"),
        ("Swept NACA 4412 wing", "naca_wing_assembly"),
        ("Aerodynamic rocket with 4 fins", "aerospace_rocket"),
    ]:
        res = client.post(
            "/api/prompt-to-cad",
            json={"prompt": prompt, "send_socket": False, "export_files": False, "include_preview_mesh": False},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert data["assembly_id"] == expected_id

    for aero_model in ["fixed_wing_uav", "naca_wing_assembly", "ducted_fan_propulsor", "aerospace_rocket"]:
        ares = client.post(
            "/api/aero/analyze",
            json={"model_id": aero_model, "run_fea": False, "send_socket": False, "export_files": False, "include_preview_mesh": False},
        )
        assert ares.status_code == 200
        adata = ares.json()
        assert adata["success"] is True
        assert adata["model_id"] == aero_model
        assert adata["aero_physics"] is not None
