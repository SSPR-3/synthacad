"""Empirical Month 2 verification suite: 12-department catalog, kinematics, overrides, 3D mesh, drive_joint."""

from __future__ import annotations

import json
import socket
import sys
import threading
from pathlib import Path

from fastapi.testclient import TestClient

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import app as synth_app
from synthacad.assembly_schema import resolve_coupled_assembly
from synthacad.catalog import CATALOG_BUILDERS
from synthacad.ocp_validator import validate_and_export_assembly


def test_catalog_12_departments_via_api():
    client = TestClient(synth_app.app)
    res = client.get("/api/assembly/catalog")
    assert res.status_code == 200
    data = res.json()
    assert data["count"] == 12
    assert set(data["departments"]) == {
        "Aeronautical",
        "Biomedical",
        "Civil",
        "Mechanical",
        "Robotics",
        "Thermal",
    }
    for item in data["assemblies"]:
        assert len(item["driver_schema"]) >= 3


def test_all_12_assemblies_ocp_zero_clashes_step_and_preview():
    for asm_id in CATALOG_BUILDERS:
        spec = resolve_coupled_assembly(asm_id)
        rep = validate_and_export_assembly(
            spec, export_files=True, check_clashes=True, include_preview_mesh=True
        )
        assert rep["valid"] is True, f"{asm_id} failed: {rep['errors']}"
        assert rep["clashes"] == [], f"{asm_id} clashed: {rep['clashes']}"
        assert Path(rep["assembly_step_path"]).exists()
        assert len(rep["preview_mesh"]) == len(spec.parts)


def test_per_part_override_visibility_and_explode():
    base = resolve_coupled_assembly("flanged_shaft_coupling", explode_factor=0.0)
    exploded = resolve_coupled_assembly(
        "flanged_shaft_coupling",
        part_overrides={"02_flange_left": {"depth_mm": 22.0}},
        visibility={"05_hex_nuts": False},
        explode_factor=1.0,
    )
    left_base = next(p for p in base.parts if p.part_id == "02_flange_left")
    left_mod = next(p for p in exploded.parts if p.part_id == "02_flange_left")
    assert left_mod.params["depth_mm"] == 22.0
    assert left_mod.origin_mm[2] < left_base.origin_mm[2]

    rep = validate_and_export_assembly(exploded, export_files=False, check_clashes=False, include_preview_mesh=True)
    assert rep["valid"] is True
    assert len(rep["parts"]) == 4  # 05_hex_nuts hidden


def test_piston_and_planetary_kinematics_zero_clash():
    p0 = resolve_coupled_assembly("piston_crank_slider", drive_angle_deg=0.0)
    p90 = resolve_coupled_assembly("piston_crank_slider", drive_angle_deg=90.0)
    z0 = next(p for p in p0.parts if p.part_id == "02_piston_head").origin_mm[2]
    z90 = next(p for p in p90.parts if p.part_id == "02_piston_head").origin_mm[2]
    assert z90 < z0  # Piston travels down from TDC at 90 deg crank rotation
    assert validate_and_export_assembly(p90, export_files=False, check_clashes=True)["valid"] is True

    g45 = resolve_coupled_assembly("planetary_gear_train", drive_angle_deg=45.0)
    g_rep = validate_and_export_assembly(g45, export_files=False, check_clashes=True)
    assert g_rep["valid"] is True, f"Planetary rotated clash: {g_rep['errors']}"


def test_drive_joint_endpoint_and_loopback():
    client = TestClient(synth_app.app)
    r = client.post(
        "/api/assembly/drive",
        json={"assembly_id": "ducted_fan_propulsor", "drive_angle_deg": 90.0, "send_socket": False},
    )
    assert r.status_code == 200
    assert r.json()["drive_angle_deg"] == 90.0

    # Verify drive_joint framing directly against loopback TCP socket
    received = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _accept_once():
        conn, _ = srv.accept()
        raw = conn.recv(65536).decode("utf-8")
        received.append(json.loads(raw))
        conn.sendall(b'{"status": "JOINTS_DRIVEN", "updated": 2}\n')
        conn.close()
        srv.close()

    t = threading.Thread(target=_accept_once, daemon=True)
    t.start()
    sock_res = synth_app.transmit_json_to_fusion_socket(
        {"action": "drive_joint", "drive_angle_deg": 90.0, "joints": r.json()["joints"]},
        host="127.0.0.1",
        port=port,
        timeout=2.0,
    )
    t.join(timeout=2.0)
    assert sock_res["success"] is True
    assert sock_res["fusion_reply"]["status"] == "JOINTS_DRIVEN"
    assert received[0]["action"] == "drive_joint"
