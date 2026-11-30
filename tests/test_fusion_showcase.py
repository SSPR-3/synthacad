"""Verification suite for SynthaCAD v4.5 Native Fusion 360 AI Assistant Sidebar & Viewport Overlays."""

from __future__ import annotations

import json
import py_compile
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
from synthacad.cam_engine import extract_gcode_toolpath_segments, generate_cam_toolpaths

client = TestClient(synth_app.app)


def test_fusion_addin_v45_syntax_and_sidebar_assets():
    plugin_dir = REPO_DIR / "add_this_as_plugin_in_fusion360"
    addin_py = plugin_dir / "FusionAIAssistant.py"
    sidebar_html = plugin_dir / "sidebar.html"

    py_compile.compile(str(addin_py), doraise=True)
    src = addin_py.read_text(encoding="utf-8")
    for required_sym in [
        "PaletteDockStateRight",
        "_sync_user_parameters",
        "_overlay_fea_heatmap",
        "_overlay_cam_toolpath",
        "_play_kinematics",
        "_turntable_orbit",
        "_toggle_section_cut",
        "_swap_lightweight",
        "CustomGraphicsVertexColorEffect",
        "sectionAnalyses",
    ]:
        assert required_sym in src, f"Missing symbol in FusionAIAssistant.py: {required_sym}"

    assert sidebar_html.exists()
    html = sidebar_html.read_text(encoding="utf-8")
    assert "http://127.0.0.1:8000/?ui=fusion" in html


def test_gcode_toolpath_segment_extraction(tmp_path):
    box_s = b3d.Box(80.0, 60.0, 12.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    step_p = tmp_path / "tp_part.step"
    b3d.export_step(box_s, step_p)
    cam = generate_cam_toolpaths(step_p, material_name="Aluminum 6061-T6", out_dir=tmp_path)
    segs = extract_gcode_toolpath_segments(Path(cam["cnc_nc_path"]))
    assert segs["action"] == "overlay_cam_toolpath"
    assert len(segs["rapid_points_mm"]) >= 2
    assert len(segs["cut_points_mm"]) >= 10


def test_fusion_sidebar_hud_and_tcp_overlay_dispatch(monkeypatch):
    r_ui = client.get("/?ui=fusion")
    assert r_ui.status_code == 200
    assert "fusion-sidebar" in r_ui.text
    assert "v4.5 // FUSION 360 NATIVE AI ASSISTANT" in r_ui.text
    assert "runFusionAction('play_kinematics'" in r_ui.text

    # Capture real TCP packets dispatched to Fusion 360 over 127.0.0.1:<ephemeral>
    captured = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(8)

    stop_srv = threading.Event()

    def _serve():
        srv.settimeout(0.3)
        while not stop_srv.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                chunks = []
                while True:
                    c = conn.recv(65536)
                    if not c:
                        break
                    chunks.append(c)
                    if b"\n" in c:
                        break
                if chunks:
                    pkt = json.loads(b"".join(chunks).decode("utf-8").strip())
                    captured.append(pkt)
                    conn.sendall((json.dumps({"status": f"MOCK_{pkt.get('action', 'OK').upper()}"}) + "\n").encode("utf-8"))

    t = threading.Thread(target=_serve, daemon=True)
    t.start()

    real_tx = synth_app.transmit_json_to_fusion_socket
    monkeypatch.setattr(synth_app, "transmit_json_to_fusion_socket", lambda payload, host="127.0.0.1", port=port, timeout=3.0: real_tx(payload, host="127.0.0.1", port=port, timeout=timeout))

    try:
        r_act = client.post("/api/fusion/action", json={"action": "play_kinematics", "params": {"steps": 12}})
        assert r_act.status_code == 200 and r_act.json()["success"] is True

        r_fea = client.post("/api/fea/analyze", json={"assembly_id": "flanged_shaft_coupling", "part_index": 1, "load_case": "compression_z", "force_n": 2500.0, "send_socket": True})
        assert r_fea.status_code == 200 and r_fea.json()["socket_status"]["success"] is True

        r_cam = client.post("/api/cam/bundle", json={"assembly_id": "flanged_shaft_coupling", "title": "Overlay Test", "send_socket": True})
        assert r_cam.status_code == 200 and r_cam.json()["socket_status"]["success"] is True
    finally:
        stop_srv.set()
        t.join(timeout=3.0)
        srv.close()

    actions = [p.get("action") for p in captured]
    assert actions == ["play_kinematics", "overlay_fea_heatmap", "overlay_cam_toolpath"]
    assert len(captured[1]["heatmap_mesh"]["vertices"]) > 50
    assert len(captured[2]["cut_points_mm"]) >= 10


def test_multipage_static_assets_and_fusion_setup_info():
    r_home = client.get("/")
    assert r_home.status_code == 200
    for marker in ['id="page-home"', 'id="page-kits"', 'id="page-fusion"', '/static/app.js', '/static/styles.css']:
        assert marker in r_home.text

    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    r_info = client.get("/api/fusion/setup-info")
    assert r_info.status_code == 200
    info = r_info.json()
    for key in ["state", "connected", "launcher_path", "plugin_folder", "friendly_message"]:
        assert key in info


def test_studio_latest_sync_and_safe_file_download(monkeypatch, tmp_path):
    # 1. Build without active Fusion socket -> queued in LATEST_STUDIO_STATE
    r_build = client.post(
        "/api/assembly/build",
        json={"assembly_id": "flanged_shaft_coupling", "send_socket": False, "include_preview_mesh": False},
    )
    assert r_build.status_code == 200 and r_build.json()["success"] is True

    r_latest = client.get("/api/studio/latest")
    assert r_latest.status_code == 200
    st = r_latest.json()
    assert st["has_model"] is True
    assert st["pending_fusion_sync"] is True
    assert st["assembly_id"] == "flanged_shaft_coupling"

    # 2. Sync queued model over ephemeral TCP listener
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(4)
    stop_srv = threading.Event()
    received = []

    def _serve():
        srv.settimeout(0.3)
        while not stop_srv.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                chunks = []
                while True:
                    c = conn.recv(65536)
                    if not c:
                        break
                    chunks.append(c)
                    if b"\n" in c:
                        break
                if chunks:
                    received.append(json.loads(b"".join(chunks).decode("utf-8").strip()))
                    conn.sendall(b'{"status":"SYNCED_OK"}\n')

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    real_tx = synth_app.transmit_json_to_fusion_socket
    monkeypatch.setattr(synth_app, "transmit_json_to_fusion_socket", lambda payload, host="127.0.0.1", port=port, timeout=3.0: real_tx(payload, host="127.0.0.1", port=port, timeout=timeout))

    try:
        r_sync = client.post("/api/fusion/sync-latest")
        assert r_sync.status_code == 200 and r_sync.json()["success"] is True
        assert client.get("/api/studio/latest").json()["pending_fusion_sync"] is False
        assert len(received) == 1 and received[0]["assembly_id"] == "flanged_shaft_coupling"
    finally:
        stop_srv.set()
        t.join(timeout=3.0)
        srv.close()

    # 3. Verify download containment rejects files outside exports/ and docs/
    r_bad = client.get("/api/files/download", params={"path": str(REPO_DIR / "app.py")})
    assert r_bad.status_code == 404

    step_file = r_build.json()["ocp_validation"]["assembly_step_path"]
    r_ok = client.get("/api/files/download", params={"path": step_file})
    assert r_ok.status_code == 200 and len(r_ok.content) > 100
