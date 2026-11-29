# SynthaCAD v4.5 — Complete Step-by-Step Run Guide

This guide walks through setting up, starting, and using **SynthaCAD** (Prompt-to-CAD for Mechanical, Civil, and Aeronautical engineering) with local Ollama models and **Autodesk Fusion 360** over TCP `127.0.0.1:9876`.

---

## Step 1: Prerequisites & Software Installation

1. **OS**: Windows 10 or Windows 11 (64-bit) with **Autodesk Fusion 360** installed.
2. **Python**: Install **Python 3.10, 3.11, or 3.12** (64-bit) — Python `3.10–3.12` is recommended for pre-built wheels across OpenCASCADE (`build123d`), `ifcopenshell`, `gmsh`, and `scipy`.
3. **Ollama** (for local AI prompt decomposition and VLM critique):
   - Install Ollama from [ollama.com](https://ollama.com).
   - Pull the three target models configured in `synthacad/config.py`:
     ```powershell
     ollama pull qwen2.5:7b
     ollama pull qwen2.5vl:7b
     ollama pull qwen2.5-coder:7b
     ```

---

## Step 2: Create Virtual Environment & Install Dependencies

Open PowerShell inside the repository folder (`synthacad`):

```powershell
cd path\to\synthacad

# Create virtual environment
python -m venv .venv

# Activate it
.\.venv\Scripts\Activate.ps1

# Upgrade pip and install all project dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Verify Environment & Packages

Run the test suite to verify pure-Python logic, OpenCASCADE B-Rep kernels, IFC4 BIM generation, FEA solvers, and FastAPI endpoints:

```powershell
# Run the new multi-domain Prompt-to-CAD tests
pytest -v tests/test_prompt_to_cad_domains.py

# Or run the full suite (Month 1-6 + Fusion Showcase + Multi-Domain)
pytest -v
```

> Note: If OpenCASCADE (`build123d`) or `ifcopenshell` are missing, `pytest` skips CAD/BIM integration tests via `pytest.importorskip` while pure-Python physics, civil floorplan layout math, and catalog schema checks still run.

---

## Step 3: Start Local Ollama Server

SynthaCAD probes `OLLAMA_HOST` first, then falls back to `http://127.0.0.1:11435` and `http://127.0.0.1:11434` (`resolve_ollama_base_url()` in `synthacad/config.py`).

In Terminal 1:

```powershell
# Standard port (11434):
ollama serve

# Or custom port (e.g., 11435 if you prefer isolated instance):
$env:OLLAMA_HOST = "127.0.0.1:11435"
ollama serve
```

> Note: Even if Ollama is temporarily offline, deterministic prompt classification and parametric/physics/civil builders still synthesize 3D CAD geometry and export `.STEP`/`.STL`/`.IFC` files.

---

## Step 4: Start the SynthaCAD Backend (`127.0.0.1:8000`)

In Terminal 2 (with `.venv` activated):

```powershell
cd path\to\synthacad
.\.venv\Scripts\Activate.ps1
python app.py
```

Wait until you see:
- `SYNTHACAD v4.5 // FUSION 360 NATIVE AI ASSISTANT & CAD-CAE-CAM ENGINE`
- `Serving Web UI at: http://127.0.0.1:8000`
- `Autodesk Fusion 360 Bridge: 127.0.0.1:9876`

Leave Terminal 2 running while using the web UI or Fusion 360.

---

## Step 5: Install & Start the Autodesk Fusion 360 Add-In

You can load the Add-In either **directly from the repo folder** or by **copying it into Fusion's Add-Ins directory** (if Fusion caches add-ins elsewhere):

### Option A — Add Directly from the Repository
1. Open **Autodesk Fusion 360**.
2. Go to **Utilities** -> **Scripts and Add-Ins** (or press `Shift + S`).
3. Click the **Add-Ins** tab -> click **`+`** next to *My Add-Ins*.
4. Select the folder `add_this_as_plugin_in_fusion360\` inside this repo (containing `FusionAIAssistant.py`, `FusionAIAssistant.manifest`, and `sidebar.html`).
5. Select `FusionAIAssistant`, check **Run on Startup**, and click **Run**.

### Option B — Copy to Fusion 360's Roaming AddIns Folder (After Updating Code)
1. Copy `add_this_as_plugin_in_fusion360\FusionAIAssistant.py`, `FusionAIAssistant.manifest`, and `sidebar.html` into:
   ```text
   %APPDATA%\Autodesk\Autodesk Fusion 360\API\AddIns\FusionAIAssistant\
   ```
2. Open **Utilities -> Scripts and Add-Ins (`Shift + S`) -> Add-Ins**, select `FusionAIAssistant`, and click **Stop** -> **Run** to reload updated plugin code.

Once running:
- The **SynthaCAD AI Assistant** palette docks on the right side of Fusion 360 (`http://127.0.0.1:8000/?ui=fusion`).
- The plugin starts a background TCP listener on **`127.0.0.1:9876`** that builds `.STEP` imports, native components, `AsBuiltJoints`, synced `UserParameters` (`fx`), FEA heatmaps, and CAM toolpath overlays.

---

## Step 6: Using Prompt-to-CAD Across All 3 Domains

Open **`http://127.0.0.1:8000`** in Chrome/Edge (or use the docked Fusion 360 sidebar). Verify the top header badges:
- **`Ollama VLM`** dot is green (or ready if using deterministic mode).
- **`Fusion 360 (TCP 9876)`** shows **Online / Active** or **Connected (127.0.0.1:9876)**.

### 1. Mechanical Parts (Rover, Motor, Screw, Gears, Flanges, etc.)
- Either type a prompt in the main input box or click a preset under **`⚡ Prompt Presets`**:
  - `🛸 6-Wheel Rover` (`6-wheel planetary Mars rover with camera mast`)
  - `⚡ Electric Motor` (`TEFC 3-phase electric induction motor with cooling fins`)
  - `🔩 ISO Screw & Nut` (`M12 x 60mm ISO hex bolt screw and matching hex nut`)
  - `⚙️ 4-Bolt Pipe Flange`, `⚙️ 9-Bolt Flange`, `📐 NEMA-17 L-Bracket`, `🎚️ Slotted Plate`, `🛡️ Heavy Plate`
- Click **`🚀 Prompt → 3D CAD (OpenCASCADE + Fusion)`** (or use the **`🧩 Multi-Domain 3D Assembly Kernel`** panel dropdown to customize sliders and click **`⚙️ Build + STEP`**).
- Validated `.STEP`/`.STL` parts appear in the 3D preview canvas and automatically stream into Autodesk Fusion 360 (as long as the Fusion socket auto-send toggle is checked).

### 2. Civil Structures (Separate Floors at `Z = 0` by Default + Stack Toggle)
- Select **`🏢 Civil (Z=0 / Stacked)`** (or click preset **`🏢 1800 sqft 2-Floor House (Z=0)`**).
- Enter a custom civil prompt specifying floors, built-up area, and rooms, for example:
  > `2-floor 1800 sq ft residential house with 3 bedrooms, living room, dining hall, kitchen, 2 washrooms, balcony`
- Click **`🚀 Prompt → 3D CAD (OpenCASCADE + Fusion)`**:
  - **By default (`stacked = false`)**, each floor slab and interior room partition layout is built **side-by-side at `Z = 0`** so every room on every floor can be inspected individually without overlap.
  - The **`🏢 CIVIL SPACE PLAN & BIM SCHEDULE`** HUD displays built-up area (`sq.ft` / `m²`), dimensions (`m`), estimated concrete/steel, room schedule, and generates an **IFC4 + buildingSMART IDS** compliant BIM file.
- **Toggle Stacked View**: Click **`📐 Civil Mode: Separate Floors (Z=0)`** (or **`📐 Civil Z=0 / Stack`** in the assembly panel) to switch live between **Separate Floors (`Z=0`)** and **Stacked Floors (`+Roof`)** — the 3D viewport and Fusion 360 rebuild immediately.

### 3. Aeronautical Models (4 Models with Aerodynamics & Physics)
- Select **`✈️ Aeronautical & Physics`** or click any of the 4 aeronautical presets:
  - **`🛩️ Fixed-Wing UAV`** (`fixed_wing_uav`)
  - **`🌬️ NACA Swept Wing`** (`naca_wing_assembly`)
  - **`🌀 Ducted Turbofan`** (`ducted_fan_propulsor`)
  - **`🚀 Orbital Rocket`** (`aerospace_rocket`)
- Or select `wing_rib_spar_box` / any aero assembly from the **`Aeronautical`** department filter in the Assembly Kernel panel.
- Click **`🚀 Prompt → 3D CAD (OpenCASCADE + Fusion)`** (or **`⚙️ Build + STEP`**):
  - **`✈️ AERODYNAMICS & FLIGHT PHYSICS TELEMETRY`** displays computed parameters such as $C_L$, $C_D$, $L/D$, $Re$, Mach, $V_{\text{stall}}$, Lift, Drag, Thrust, Thrust-to-Weight Ratio (TWR), Barrowman static stability calibers, and recommended spar diameter.
  - Running **`🔥 3D Stress FEA`** automatically couples the computed aerodynamic/propulsive force (`fea_coupled_force_n`) into the Gmsh/SciPy structural FEA solver and overlays the stress heatmap inside Fusion 360.

---

## Step 7: Output Directories & API Endpoints Reference

- **Generated Artifacts**:
  - `.STEP`, `.STL`, `.3MF`, `.NC`/`.GCODE`, `.PDF`/`.ZIP`, `.INP`, `.IFC` files are saved under `exports/`.
  - Fusion 360 viewport screenshots and turntable renders are saved under `screenshots/`.
- **Key REST API Endpoints** (also browsable at `http://127.0.0.1:8000/docs`):
  - `GET /api/assembly/catalog?include_extended=true` — Lists all 18 multi-domain assemblies (`12` core by default when `include_extended=false`).
  - `POST /api/prompt-to-cad` — Unified Prompt-to-CAD endpoint across Mechanical, Civil, and Aeronautical routes.
  - `POST /api/civil/build` — Dedicated Civil builder supporting `stacked: false` (`Z = 0`) and `stacked: true`.
  - `POST /api/aero/analyze` — Builds any of the aeronautical models with physics telemetry and optional `run_fea: true`.
  - `POST /api/bim/house`, `POST /api/cae/fea`, `POST /api/cam/bundle`, `POST /api/pipeline/autoloop` — BIM IFC4 audit, Gmsh/SciPy FEA, CAM/Blueprint ZIP export, and self-healing autonomous loop.

---

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| **`Fusion 360 (TCP 9876)` stays Standby / Offline** | Make sure Fusion 360 is open and `FusionAIAssistant` is **Running** in `Shift + S` -> *Add-Ins*. Check that Windows Firewall isn't blocking local `127.0.0.1:9876`. |
| **`Ollama` badge shows Offline / Models Missing** | Run `ollama serve` (ensure port `11434` or `11435` matches `OLLAMA_HOST`) and confirm `ollama list` shows `qwen2.5:7b` and `qwen2.5vl:7b`. |
| **Fusion Add-In doesn't show recent UI or geometry changes** | Copy updated files from `add_this_as_plugin_in_fusion360/` into Fusion's `AddIns\FusionAIAssistant\` folder and **Stop -> Run** the Add-In. |
| **Fusion Add-In fails calling OpenCASCADE / imports** | Keep heavy CAD/BIM Python libraries (`build123d`, `ifcopenshell`, `gmsh`, `scipy`) in the project `.venv` running `app.py`; `FusionAIAssistant.py` inside Fusion uses only Fusion's built-in Python + standard library. |
