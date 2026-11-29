"""Empirical Month 4 verification suite: Gmsh C3D4 FEA, Analytical Elasticity, Thermal FEM, SIMP Lightweighting & 360 Studio."""

from __future__ import annotations

import json
import socket
import sys
import threading
from pathlib import Path

import build123d as b3d
from fastapi.testclient import TestClient

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import app as synth_app
from synthacad.blender_studio import detect_blender_and_mcp, render_turntable_studio
from synthacad.catalog import CATALOG_BUILDERS
from synthacad.fea_engine import run_part_fea
from synthacad.ocp_validator import validate_and_export_assembly
from synthacad.simp_lightweight import simp_lightweight_part

client = TestClient(synth_app.app)


def test_gmsh_step_tet4_and_analytical_tensile_accuracy(tmp_path):
    # Canonical 100 x 20 x 10 mm Aluminum 6061-T6 bar under 10,000 N uniaxial tension -> exact sigma = 50.0 MPa
    bar = b3d.Box(100.0, 20.0, 10.0, align=(b3d.Align.MIN, b3d.Align.CENTER, b3d.Align.CENTER))
    bar_step = tmp_path / "bar.step"
    b3d.export_step(bar, bar_step)

    res = run_part_fea(
        step_path=bar_step,
        material_name="Aluminum 6061-T6",
        mode="structural",
        load_case="tensile_x",
        force_n=10000.0,
        mesh_density="medium",
        export_inp=True,
    )
    assert res["tet_count"] >= 100
    assert 45.0 <= res["mean_von_mises_mpa"] <= 55.0
    assert 0.06 <= res["max_displacement_mm"] <= 0.09
    assert res["fos_passed"] is True
    inp_path = Path(res["calculix_inp_path"])
    assert inp_path.exists()
    inp_text = inp_path.read_text(encoding="utf-8")
    assert "*NODE" in inp_text and "*ELEMENT, TYPE=C3D4" in inp_text
    hm = res["preview_heatmap_mesh"]
    assert len(hm["faces"]) > 0 and len(hm["face_colors"]) == len(hm["faces"])


def test_thermal_tet4_robin_conduction_on_heatsink():
    hs = CATALOG_BUILDERS["skived_cpu_heatsink"]()
    ocp = validate_and_export_assembly(hs, export_files=True, check_clashes=False)
    base_step = Path(ocp["parts"][0]["step_path"])

    therm = run_part_fea(
        step_path=base_step,
        material_name="Copper C110",
        mode="thermal",
        heat_watts=65.0,
        mesh_density="medium",
        export_inp=False,
    )
    assert therm["mode"] == "thermal"
    assert therm["tet_count"] >= 100
    assert therm["max_temp_c"] > therm["min_temp_c"] > 25.0
    assert therm["preview_heatmap_mesh"]["scalar_unit"] == "°C"


def test_simp_lightweight_reduces_mass_and_passes_post_fea(tmp_path):
    plate = b3d.Box(160.0, 100.0, 14.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    plate_step = tmp_path / "cantilever_plate.step"
    b3d.export_step(plate, plate_step)

    lw = simp_lightweight_part(
        step_path=plate_step,
        material_name="Aluminum 6061-T6",
        load_case="cantilever_z",
        force_n=800.0,
        target_reduction_pct=30.0,
        min_fos=1.5,
        out_dir=tmp_path,
    )
    assert lw["success"] is True
    assert lw["pockets_carved"] >= 6
    assert lw["mass_reduction_pct"] >= 18.0
    assert lw["lightweight_mass_g"] < lw["original_mass_g"]
    assert lw["post_fos"] >= 1.5 and lw["fos_passed"] is True

    reloaded = b3d.import_step(Path(lw["lightweight_step_path"]))
    assert reloaded.is_valid
    assert Path(lw["lightweight_stl_path"]).exists()


def test_blender_studio_probe_and_offline_turntable_gif(tmp_path):
    # Verify honest offline detection plus live MCP TCP probe on ephemeral socket
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    def _mcp_echo():
        conn, _ = srv.accept()
        with conn:
            conn.recv(4096)
            conn.sendall(json.dumps({"status": "success", "result": {"objects": []}}).encode("utf-8"))

    t = threading.Thread(target=_mcp_echo, daemon=True)
    t.start()
    probe = detect_blender_and_mcp(host="127.0.0.1", port=port)
    t.join(timeout=3.0)
    srv.close()
    assert probe["blender_mcp_online"] is True

    plate = b3d.Box(100.0, 60.0, 14.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    step_p = tmp_path / "studio_part.step"
    stl_p = tmp_path / "studio_part.stl"
    b3d.export_step(plate, step_p)
    b3d.export_stl(plate, stl_p)
    fea = run_part_fea(step_p, material_name="Aluminum 6061-T6", mode="structural", load_case="cantilever_z", force_n=500.0)

    studio = render_turntable_studio(
        assembly_id="test_studio_part",
        title="Test FEA Studio",
        meshes=[fea["preview_heatmap_mesh"]],
        stl_path=stl_p,
        material_name="Aluminum 6061-T6",
        frames=10,
        out_dir=tmp_path,
    )
    assert studio["success"] is True
    gif_bytes = Path(studio["turntable_gif_path"]).read_bytes()
    png_bytes = Path(studio["studio_sheet_path"]).read_bytes()
    py_script = Path(studio["blender_cycles_script"]).read_text(encoding="utf-8")
    assert gif_bytes[:3] == b"GIF"
    assert png_bytes[:4] == b"\x89PNG"
    assert "bpy.ops.wm.stl_import" in py_script and "bpy.ops.render.render(animation=True)" in py_script


def test_month4_fastapi_endpoints_end_to_end():
    st = client.get("/api/studio/status")
    assert st.status_code == 200
    assert "calculix" in st.json() and "blender" in st.json()

    r_fea = client.post(
        "/api/fea/analyze",
        json={
            "assembly_id": "flanged_shaft_coupling",
            "part_index": 1,
            "material": "Aluminum 6061-T6",
            "mode": "structural",
            "load_case": "compression_z",
            "force_n": 2500.0,
        },
    )
    assert r_fea.status_code == 200
    fea_data = r_fea.json()["fea"]
    assert fea_data["tet_count"] >= 100
    assert fea_data["fos_passed"] is True

    r_lw = client.post(
        "/api/fea/lightweight",
        json={
            "assembly_id": "flanged_shaft_coupling",
            "part_index": 1,
            "material": "Aluminum 6061-T6",
            "load_case": "compression_z",
            "force_n": 2500.0,
            "target_reduction_pct": 18.0,
        },
    )
    assert r_lw.status_code == 200
    lw_data = r_lw.json()["lightweight"]
    assert lw_data["pockets_carved"] >= 4
    assert lw_data["lightweight_mass_g"] < lw_data["original_mass_g"]
    assert lw_data["fos_passed"] is True

    r_turntable = client.post(
        "/api/studio/turntable",
        json={
            "assembly_id": "flanged_shaft_coupling",
            "title": "Flanged Coupling Studio",
            "meshes": lw_data["preview_mesh"],
            "stl_path": lw_data["lightweight_stl_path"],
            "frames": 8,
        },
    )
    assert r_turntable.status_code == 200
    st_res = r_turntable.json()
    assert st_res["success"] is True
    assert st_res["turntable_gif_data_uri"].startswith("data:image/gif;base64,")
