"""Safe Discovery, Launch, and Setup Diagnostics for Autodesk Fusion 360 on Windows."""

from __future__ import annotations

import json
import os
import socket
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import FUSION_DEFAULT_HOST, FUSION_DEFAULT_PORT, REPO_DIR

CREATE_NO_WINDOW = 0x08000000


def _is_fusion_process_running() -> Dict[str, Any]:
    """Check whether Fusion360.exe is currently active without spawning visible console windows."""
    if os.name != "nt":
        return {"running": False, "pids": []}
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq Fusion360.exe", "/FO", "CSV", "/NH"],
            creationflags=CREATE_NO_WINDOW,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=4.0,
        )
        pids: List[int] = []
        for line in out.splitlines():
            line = line.strip()
            if "Fusion360.exe" in line:
                parts = [p.strip('"') for p in line.split(",")]
                if len(parts) >= 2 and parts[1].isdigit():
                    pids.append(int(parts[1]))
        return {"running": len(pids) > 0, "pids": pids}
    except Exception as exc:
        return {"running": False, "pids": [], "probe_error": str(exc)}


def _is_tcp_bridge_ready(host: str = FUSION_DEFAULT_HOST, port: int = FUSION_DEFAULT_PORT) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.35):
            return True
    except Exception:
        return False


def find_fusion_launcher() -> Optional[Path]:
    """Locate the working Fusion 360 launcher (Start Menu .lnk or FusionLauncher.exe paired with .ini)."""
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    roaming_app = Path(os.environ.get("APPDATA", ""))
    prog_data = Path(os.environ.get("ProgramData", ""))

    # 1. Preferred: Windows Start Menu shortcut (points to FusionLauncher.exe paired with FusionLauncher.exe.ini)
    for base in (roaming_app, prog_data):
        if not str(base):
            continue
        start_menu = base / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Autodesk"
        if start_menu.exists():
            links = sorted(start_menu.glob("*Fusion*.lnk"), key=lambda p: p.stat().st_mtime, reverse=True)
            if links:
                return links[0]

    # 2. webdeploy FusionLauncher.exe ONLY when FusionLauncher.exe.ini is alongside it
    prod_dir = local_app / "Autodesk" / "webdeploy" / "production"
    if prod_dir.exists():
        ini_launchers = [
            p for p in sorted(prod_dir.glob("*/FusionLauncher.exe"), key=lambda x: x.stat().st_mtime, reverse=True)
            if (p.parent / "FusionLauncher.exe.ini").exists()
        ]
        if ini_launchers:
            return ini_launchers[0]

        # 3. Direct Fusion360.exe fallback
        exes = sorted(prod_dir.glob("*/Fusion360.exe"), key=lambda p: p.stat().st_mtime, reverse=True)
        if exes:
            return exes[0]

        # 4. Bare FusionLauncher.exe last resort
        launchers = sorted(prod_dir.glob("*/FusionLauncher.exe"), key=lambda p: p.stat().st_mtime, reverse=True)
        if launchers:
            return launchers[0]

    return None


def get_fusion_setup_info() -> Dict[str, Any]:
    """Gather plain-English diagnostics for the Fusion 360 connection & widget add-in."""
    proc = _is_fusion_process_running()
    tcp_ready = _is_tcp_bridge_ready()
    launcher = find_fusion_launcher()
    plugin_dir = REPO_DIR / "add_this_as_plugin_in_fusion360"
    status_log = plugin_dir / "fusion_addin_status.log"

    recent_logs: List[str] = []
    if status_log.exists():
        try:
            recent_logs = status_log.read_text(encoding="utf-8", errors="ignore").splitlines()[-10:]
        except Exception:
            pass

    # Check whether Fusion has registered our add-in in JSLoadedScriptsinfo or Roaming AddIns
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    roaming_app = Path(os.environ.get("APPDATA", ""))
    registered = False
    reg_details = ""

    js_infos = list((roaming_app / "Autodesk" / "Autodesk Fusion 360").glob("*/JSLoadedScriptsinfo")) + list(
        (local_app / "Autodesk" / "Autodesk Fusion 360").glob("*/JSLoadedScriptsinfo")
    )
    for info_file in js_infos:
        try:
            txt = info_file.read_text(encoding="utf-8", errors="ignore")
            if "FusionAIAssistant" in txt:
                data = json.loads(txt)
                for item in data.get("loadedScripts", []):
                    if item.get("name") == "FusionAIAssistant" and not item.get("isRemoved", False):
                        registered = True
                        reg_details = f"Registered cleanly ({item.get('path')})"
                        break
        except Exception:
            pass

    roaming_copy = roaming_app / "Autodesk" / "Autodesk Fusion 360" / "API" / "AddIns" / "FusionAIAssistant" / "FusionAIAssistant.py"
    if not registered and roaming_copy.exists():
        registered = True
        reg_details = f"Installed in Roaming AddIns ({roaming_copy})"

    if tcp_ready:
        state_code = "CONNECTED"
        friendly = "Fusion 360 is open and connected. Ready to create models."
    elif proc["running"]:
        state_code = "STARTING_OR_ADDIN_OFF"
        friendly = (
            "Fusion 360 is open, waiting for the SynthaCAD widget to start. "
            "If it doesn't connect in 30 seconds, press Shift+S in Fusion and click Run next to FusionAIAssistant."
        )
    elif launcher:
        state_code = "CLOSED"
        friendly = "Fusion 360 is closed. Click 'Open Fusion 360' above to start it automatically."
    else:
        state_code = "NOT_FOUND"
        friendly = "Autodesk Fusion 360 was not found on this computer."

    return {
        "state": state_code,
        "connected": tcp_ready,
        "fusion_running": proc["running"],
        "pids": proc["pids"],
        "launcher_path": str(launcher) if launcher else None,
        "plugin_folder": str(plugin_dir),
        "addin_registered": registered,
        "registration_detail": reg_details or "Not yet registered in Fusion Scripts & Add-Ins.",
        "friendly_message": friendly,
        "recent_addin_logs": recent_logs,
    }


def launch_fusion360() -> Dict[str, Any]:
    """Open Autodesk Fusion 360 cleanly using FusionLauncher.exe if not already running."""
    if _is_tcp_bridge_ready():
        return {
            "success": True,
            "status": "ALREADY_CONNECTED",
            "message": "Autodesk Fusion 360 is already open and connected.",
        }

    proc = _is_fusion_process_running()
    if proc["running"]:
        return {
            "success": True,
            "status": "ALREADY_RUNNING",
            "pids": proc["pids"],
            "message": "Fusion 360 is already open and finishing startup. Wait a moment or enable FusionAIAssistant in Shift+S -> Add-Ins.",
        }

    launcher = find_fusion_launcher()
    if not launcher or not launcher.exists():
        return {
            "success": False,
            "status": "NOT_FOUND",
            "message": "Could not locate FusionLauncher.exe or Fusion360.exe on this PC.",
        }

    try:
        if os.name == "nt":
            # Delegate to interactive Desktop Explorer so Fusion 360 runs outside headless console/job-object trees.
            subprocess.Popen(["explorer.exe", str(launcher)], creationflags=CREATE_NO_WINDOW)
        else:
            subprocess.Popen([str(launcher)], start_new_session=True)
        return {
            "success": True,
            "status": "LAUNCHED",
            "launcher_path": str(launcher),
            "message": "Opening Autodesk Fusion 360 now. It usually takes 30 to 50 seconds to finish loading.",
        }
    except Exception as exc:
        return {
            "success": False,
            "status": "LAUNCH_FAILED",
            "launcher_path": str(launcher),
            "message": f"Failed to launch Fusion 360: {exc}",
        }
