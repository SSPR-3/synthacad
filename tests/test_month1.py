"""Empirical Month 1 verification suite for SynthaCAD v3 (real OCP, bd_warehouse, IFC4, FastAPI)."""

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
from synthacad.bim_foundation import generate_bim_house_ifc, validate_bim_ifc
from synthacad.ocp_validator import validate_and_export_assembly


def test_coupled_flange_assembly_ocp_and_step(tmp_path):
    asm = resolve_coupled_assembly(
        "flanged_shaft_coupling",
        drivers={"shaft_diameter_mm": 32.0, "flange_od_mm": 140.0, "bolt_count": 8},
        explode_factor=0.0,
    )
    assert len(asm.parts) == 5
    # Verify master-slave bore coupling propagated shaft_diameter_mm + clearance_mm
    left_flange = next(p for p in asm.parts if p.part_id == "02_flange_left")
    assert left_flange.params["center_bore"] == 32.2
    assert left_flange.params["bolt_count"] == 8

    report = validate_and_export_assembly(asm, export_files=True, check_clashes=True)
    assert report["valid"] is True, f"Errors: {report['errors']}"
    assert report["clashes"] == []
    assert report["total_mass_g"] > 0
    step_path = Path(report["assembly_step_path"])
    assert step_path.exists() and step_path.stat().st_size > 1000


def test_coupled_bearing_pillow_block_skt_and_ocp():
    asm = resolve_coupled_assembly(
        "bearing_pillow_block",
        drivers={"shaft_diameter_mm": 10.0, "bearing_od_mm": 30.0, "bearing_width_mm": 9.0},
    )
    report = validate_and_export_assembly(asm, export_files=True, check_clashes=True)
    assert report["valid"] is True, f"Errors: {report['errors']}"
    assert report["clashes"] == []
    assert Path(report["assembly_stl_path"]).exists()


def test_ocp_blocks_invalid_bore_margin():
    asm = resolve_coupled_assembly(
        "flanged_shaft_coupling",
        drivers={"shaft_diameter_mm": 128.0, "flange_od_mm": 130.0, "bolt_count": 4},
    )
    report = validate_and_export_assembly(asm, export_files=False, check_clashes=False)
    assert report["valid"] is False
    assert any("safety wall" in err or "clearance" in err for err in report["errors"])


def test_bim_house_ifc4_and_ids_pass_and_fail(tmp_path):
    ok_ifc = tmp_path / "house_ok.ifc"
    gen_ok = generate_bim_house_ifc(
        stories=2, front_door=True, back_door=True, door_width_mm=950.0, out_path=ok_ifc
    )
    assert ok_ifc.exists() and gen_ok["elements"]["doors"] == 2
    val_ok = validate_bim_ifc(ok_ifc, min_door_width_mm=900.0)
    assert val_ok["valid"] is True
    assert val_ok["ids_passed"] is True

    narrow_ifc = tmp_path / "house_narrow.ifc"
    generate_bim_house_ifc(
        stories=1, front_door=True, back_door=False, door_width_mm=700.0, out_path=narrow_ifc
    )
    val_fail = validate_bim_ifc(narrow_ifc, min_door_width_mm=900.0)
    assert val_fail["valid"] is False
    assert val_fail["ids_passed"] is False


def test_fastapi_endpoints_and_loopback_bridge():
    client = TestClient(synth_app.app)

    r_ollama = client.get("/api/ollama-status")
    assert r_ollama.status_code == 200
    assert r_ollama.json()["status"] in {"ONLINE", "OFFLINE", "ERROR"}

    r_asm = client.post(
        "/api/assembly/build",
        json={
            "assembly_id": "flanged_shaft_coupling",
            "drivers": {"shaft_diameter_mm": 28.0, "bolt_count": 6},
            "send_socket": False,
        },
    )
    assert r_asm.status_code == 200
    body = r_asm.json()
    assert body["success"] is True
    assert body["ocp_validation"]["valid"] is True

    r_bim = client.post(
        "/api/bim/house",
        json={"stories": 2, "front_door": True, "back_door": True, "door_width_mm": 950.0},
    )
    assert r_bim.status_code == 200
    assert r_bim.json()["validation"]["valid"] is True

    # Verify TCP socket serialization against a real loopback listener
    received = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _accept_once():
        conn, _ = srv.accept()
        raw = conn.recv(65536).decode("utf-8")
        received.append(json.loads(raw))
        conn.sendall(b'{"status": "ASSEMBLY_BUILT", "occurrences": 5}\n')
        conn.close()
        srv.close()

    t = threading.Thread(target=_accept_once, daemon=True)
    t.start()
    sock_res = synth_app.transmit_json_to_fusion_socket(
        body["assembly"], host="127.0.0.1", port=port, timeout=2.0
    )
    t.join(timeout=2.0)
    assert sock_res["success"] is True
    assert sock_res["fusion_reply"]["status"] == "ASSEMBLY_BUILT"
    assert received[0]["assembly_id"] == "flanged_shaft_coupling"
