"""Empirical Month 3 verification suite: Macro Objects (House/Car/Bike), Conversational Diff, IFC4/IDS & Primitive Composer."""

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
from synthacad.primitive_composer import compile_primitives_to_assembly


client = TestClient(synth_app.app)


def test_macro_catalog_lists_house_car_bike():
    resp = client.get("/api/macro/catalog")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 3
    ids = {m["macro_id"] for m in data["macros"]}
    assert ids == {"macro_house", "macro_car", "macro_bike"}


def test_macro_house_conversational_morph_ocp_and_bim_ids():
    # Step 1: 1-story baseline house
    r1 = client.post(
        "/api/macro/build",
        json={
            "macro_id": "macro_house",
            "drivers": {"stories": 1, "roof_style": "flat", "front_door": True, "back_door": False, "balcony": False},
            "export_files": True,
            "check_clashes": True,
            "include_preview_mesh": True,
            "send_socket": False,
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["success"] is True, f"Baseline errors: {d1['ocp_validation']['errors']}"
    assert d1["ocp_validation"]["clashes"] == []
    assert d1["bim_validation"]["valid"] is True

    # Step 2: Conversational morph into 2-story gable-roof house with back door + balcony
    r2 = client.post(
        "/api/macro/chat",
        json={
            "prompt": "Make it 2-story house with front and back door, gable roof, and balcony",
            "current_macro_id": "macro_house",
            "current_drivers": d1["assembly"]["master_drivers"],
            "use_llm": False,
            "export_files": True,
            "check_clashes": True,
            "include_preview_mesh": True,
            "send_socket": False,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["success"] is True, f"Morph errors: {d2['ocp_validation']['errors']}"
    drivers = d2["assembly"]["master_drivers"]
    assert int(drivers["stories"]) == 2
    assert drivers["roof_style"] == "gable"
    assert drivers["back_door"] is True
    assert drivers["balcony"] is True
    part_ids = {p["part_id"] for p in d2["assembly"]["parts"]}
    assert {"03_walls_L1", "03_walls_L2", "05_entry_doors", "06_upper_balcony", "08_roof_structure"} <= part_ids
    assert d2["ocp_validation"]["clashes"] == []
    assert len(d2["ocp_validation"]["preview_mesh"]) >= 8
    assert Path(d2["ocp_validation"]["assembly_step_path"]).exists()
    assert d2["bim_validation"]["valid"] is True
    assert d2["bim_validation"]["ids_passed"] is True


def test_macro_car_ocp_wheel_spin_and_tcp_bridge():
    resp = client.post(
        "/api/macro/build",
        json={
            "macro_id": "macro_car",
            "drivers": {"body_style": "coupe", "wheelbase_mm": 2750.0, "spoke_count": 7, "rear_spoiler": True},
            "drive_angle_deg": 45.0,
            "export_files": True,
            "check_clashes": True,
            "include_preview_mesh": True,
            "send_socket": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True, f"Car errors: {body['ocp_validation']['errors']}"
    assert body["ocp_validation"]["clashes"] == []
    assert len(body["ocp_validation"]["preview_mesh"]) == 7
    assert all(j["drive_angle_deg"] == 45.0 for j in body["assembly"]["joints"])
    assert Path(body["ocp_validation"]["assembly_step_path"]).exists()

    received = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    def _accept_once():
        conn, _ = srv.accept()
        with conn:
            data = conn.recv(65536)
            received.append(json.loads(data.decode("utf-8").strip()))
            conn.sendall(json.dumps({"status": "SUCCESS", "action": "macro_car"}).encode("utf-8") + b"\n")

    t = threading.Thread(target=_accept_once, daemon=True)
    t.start()
    sock_res = synth_app.transmit_json_to_fusion_socket(
        body["assembly"], host="127.0.0.1", port=port, timeout=3.0
    )
    t.join(timeout=3.0)
    srv.close()

    assert sock_res["success"] is True
    assert sock_res["fusion_reply"]["status"] == "SUCCESS"
    assert len(received) == 1 and received[0]["assembly_id"] == "macro_car"


def test_macro_bike_ocp_zero_clash():
    resp = client.post(
        "/api/macro/build",
        json={
            "macro_id": "macro_bike",
            "drivers": {"bike_type": "sport_moto", "wheelbase_mm": 1460.0, "rake_angle_deg": 26.0},
            "drive_angle_deg": 30.0,
            "export_files": True,
            "check_clashes": True,
            "include_preview_mesh": True,
            "send_socket": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True, f"Bike errors: {data['ocp_validation']['errors']}"
    assert data["ocp_validation"]["clashes"] == []
    assert len(data["ocp_validation"]["preview_mesh"]) == 5
    assert Path(data["ocp_validation"]["assembly_stl_path"]).exists()


def test_arbitrary_primitive_composer_api_and_sandbox():
    for prompt_txt in ["two-stage aerospace rocket with fins", "articulated studio desk lamp"]:
        resp = client.post(
            "/api/macro/arbitrary",
            json={
                "prompt": prompt_txt,
                "use_llm": False,
                "export_files": True,
                "check_clashes": True,
                "include_preview_mesh": True,
                "send_socket": False,
            },
        )
        assert resp.status_code == 200
        d = resp.json()
        assert d["success"] is True, f"{prompt_txt} failed: {d['ocp_validation']['errors']}"
        assert d["ocp_validation"]["clashes"] == []
        assert len(d["ocp_validation"]["preview_mesh"]) >= 4
        assert Path(d["ocp_validation"]["assembly_step_path"]).exists()

    # Verify primitive whitelist drops unsafe/unknown types and compiles valid hollow_ring + sphere
    custom = compile_primitives_to_assembly(
        "orb pedestal",
        {
            "title": "Pedestal Sphere",
            "primitives": [
                {"name": "Unsafe", "type": "exec_python_eval", "params": {}},
                {"name": "Ring Collar", "type": "hollow_ring", "params": {"od_mm": 60, "id_mm": 32, "height_mm": 14}, "origin_mm": [0, 0, 0]},
                {"name": "Crown Sphere", "type": "sphere", "params": {"radius_mm": 18}, "origin_mm": [0, 0, 36]},
            ],
        },
    )
    assert [p.part_id for p in custom.parts] == ["02_ring_collar", "03_crown_sphere"]
    from synthacad.ocp_validator import validate_and_export_assembly
    rep = validate_and_export_assembly(custom, export_files=False, check_clashes=True, include_preview_mesh=True)
    assert rep["valid"] is True
    assert rep["clashes"] == []
