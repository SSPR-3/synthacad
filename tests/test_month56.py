"""Empirical Months 5-6 verification suite: CAM G-code/FDM Slicer, .3MF, Orthographic Blueprint PDF, Closed-Loop Repair, 214-Case Benchmark, Patent/Manuscript & 7-Act Showcase."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import build123d as b3d
from fastapi.testclient import TestClient

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import app as synth_app
from synthacad.cam_engine import generate_cam_toolpaths
from synthacad.export_bundle import export_3mf_archive, generate_orthographic_blueprint_pdf

client = TestClient(synth_app.app)


def test_cam_engine_cnc_nc_and_fdm_gcode_slice(tmp_path):
    part = b3d.Box(90.0, 60.0, 14.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    step_p = tmp_path / "cam_bracket.step"
    b3d.export_step(part, step_p)

    cam = generate_cam_toolpaths(step_p, material_name="Aluminum 6061-T6", tool_dia_mm=6.0, layer_height_mm=0.25, out_dir=tmp_path)
    assert cam["success"] is True
    nc_txt = Path(cam["cnc_nc_path"]).read_text(encoding="utf-8")
    gc_txt = Path(cam["fdm_gcode_path"]).read_text(encoding="utf-8")
    assert "G21" in nc_txt and "M30" in nc_txt
    assert ";LAYER:" in gc_txt and "G1 X" in gc_txt
    assert cam["cnc_metrics"]["estimated_time_min"] > 0
    assert cam["fdm_metrics"]["filament_grams"] > 0 and cam["fdm_metrics"]["layer_count"] >= 50


def test_3mf_orthographic_blueprint_pdf_and_cam_bundle(tmp_path):
    box_s = b3d.Box(110.0, 70.0, 16.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    step_p = tmp_path / "bp_part.step"
    b3d.export_step(box_s, step_p)

    bp = generate_orthographic_blueprint_pdf(
        step_path=step_p,
        out_pdf_path=tmp_path / "bp_part_blueprint.pdf",
        title="Certified Test Bracket",
        material="Aluminum 6061-T6",
        mass_g=332.6,
        fos=3.45,
    )
    assert bp["projected_edges"] > 0
    assert Path(bp["blueprint_pdf_path"]).read_bytes()[:4] == b"%PDF"
    assert Path(bp["blueprint_png_path"]).read_bytes()[:4] == b"\x89PNG"

    # Full FastAPI /api/cam/bundle endpoint check including .3MF + .ZIP
    r = client.post(
        "/api/cam/bundle",
        json={
            "assembly_id": "flanged_shaft_coupling",
            "title": "Certified Flange Coupling",
            "material": "Aluminum 6061-T6",
            "mass_g": 442.0,
            "fos": 12.5,
        },
    )
    assert r.status_code == 200
    b = r.json()
    assert b["success"] is True
    with zipfile.ZipFile(b["threemf_path"], "r") as z3:
        assert "3D/3dmodel.model" in z3.namelist()
    with zipfile.ZipFile(b["bundle_zip_path"], "r") as zpack:
        names = set(zpack.namelist())
        assert {"flanged_shaft_coupling.3mf", "flanged_shaft_coupling_blueprint.pdf"} <= names
        assert any(n.endswith("_cnc.nc") for n in names)
        assert any(n.endswith("_fdm.gcode") for n in names)


def test_closed_loop_orchestrator_crash_repair_and_cae_cam():
    r = client.post(
        "/api/pipeline/autoloop",
        json={
            "prompt": "Create a flange with 85mm center bore inside 80mm flange od and 6 bolts",
            "run_fea": True,
            "force_n": 1200.0,
            "auto_lightweight": True,
            "run_cam": True,
            "run_vlm": False,
        },
    )
    assert r.status_code == 200
    d = r.json()
    assert d["success"] is True
    stages = [item["stage"] for item in d["iteration_log"]]
    assert "cad_initial" in stages and "cad_repair_1" in stages
    assert d["iteration_log"][0]["valid"] is False
    assert d["iteration_log"][1]["valid"] is True
    assert d["fea"]["fos_passed"] is True
    assert Path(d["bundle"]["bundle_zip_path"]).exists()


def test_month5_214_case_benchmark_and_lora_sft_corpus():
    r = client.post("/api/benchmark/run")
    assert r.status_code == 200
    bm = r.json()
    assert bm["total_cases_executed"] == 214
    m = bm["empirical_metrics"]
    assert m["topological_validity_rate_tvr_pct"] == 100.0
    assert m["zero_clash_rate_pct"] == 100.0
    assert m["crash_shield_interception_rate_pct"] == 100.0
    assert m["mean_symmetric_chamfer_error_mm"] <= 5.0
    jsonl_p = Path(bm["lora_sft_corpus"]["jsonl_path"])
    assert jsonl_p.exists()
    lines = jsonl_p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 204
    sample = json.loads(lines[0])
    assert {"instruction", "input", "output"} <= set(sample.keys())


def test_month6_ip_deliverables_and_7_act_demo_sequence():
    r_ip = client.get("/api/deliverables/month6")
    assert r_ip.status_code == 200
    ip = r_ip.json()
    assert ip["success"] is True
    assert "Claims" in Path(ip["patent_draft_path"]).read_text(encoding="utf-8")
    assert "SynthaCAD v4" in Path(ip["manuscript_path"]).read_text(encoding="utf-8")

    r_demo = client.post("/api/demo/sequence")
    assert r_demo.status_code == 200
    demo = r_demo.json()
    assert demo["success"] is True
    assert demo["acts_completed"] == 7
    assert all(act["success"] is True for act in demo["acts"])
