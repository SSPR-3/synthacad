# SynthaCAD v4.5 — Agentic CAD, CAE/FEA, CAM & Native Fusion 360 AI Assistant

SynthaCAD v4.5 is a local-first, deterministic CAD/CAE/CAM engineering engine with a native **Autodesk Fusion 360 docked Chromium AI Assistant sidebar** and **TCP 9876 Viewport Theatre** bridge.

## Core Capabilities

1. **Pre-Flight Geometry Guard & Self-Healing VLM Loop**
   - Natural-language & sketch prompt parsing via local Ollama (`qwen2.5:7b` / `qwen2.5vl:7b`).
   - Deterministic Shapely + OpenCASCADE pre-flight validation preventing impossible geometry (e.g., center bore >= flange OD, self-intersections, zero-thickness ribs) before streaming to Fusion 360.
2. **Coupled 12-Department Assembly Kernel (`synthacad/catalog.py`, `synthacad/assembly_schema.py`, `synthacad/ocp_validator.py`)**
   - Parametric master drivers (`Master Shaft Ø`, `Flange OD`, `Bolt Count`, etc.) that propagate across multi-part assemblies, ISO `bd_warehouse` fasteners/bearings/gears, zero-clash checks, `.STEP`/`.STL` export, and live Fusion 360 `UserParameters` (`fx`) + `AsBuiltJoints`.
3. **Macro-Object Studio & Conversational CAD Morphing (`synthacad/macro_objects.py`, `synthacad/macro_conversational.py`, `synthacad/primitive_composer.py`)**
   - Structured multi-domain presets (`macro_house`, `macro_car`, `macro_bike`), natural-language morphing (`💬 Morph`), and a sandboxed primitive composer (`🚀 Compose 3D`).
4. **3D Gmsh Tet4 FEA, Thermal Analysis & SIMP Lightweighting (`synthacad/fea_engine.py`, `synthacad/simp_lightweight.py`)**
   - Meshes `.STEP` B-Reps into tetrahedral (`C3D4`) meshes via Gmsh + SciPy sparse solvers for structural von Mises stress and steady-state thermal contours, plus SIMP-inspired pocket carving for mass reduction.
   - Streams rainbow FEA heatmaps (`CustomGraphicsMesh`), CNC/FDM G-code toolpaths (`CustomGraphicsLines`), section cutaways, joint kinematics (`▶ Play Motion`), and 360° camera turntables directly into the Fusion 360 viewport.
5. **CAM, Technical Drawings, BIM IFC4 & IP Suite (`synthacad/cam_engine.py`, `synthacad/export_bundle.py`, `synthacad/bim_foundation.py`, `synthacad/blender_studio.py`, `synthacad/benchmark_suite.py`)**
   - Generates CNC/FDM G-code + SVG engineering blueprints + downloadable ZIP bundles, buildingSMART IDS-audited IFC4 BIM models, 360° studio turntables, and a 214-case OpenCASCADE benchmark + LoRA SFT corpus.

## Repository Layout

- `app.py` — FastAPI server (`127.0.0.1:8000`) serving the main workbench, `?ui=fusion` compact sidebar mode, REST APIs, and Fusion TCP client.
- `synthacad/` — Modular CAD/CAE/CAM/BIM/VLM Python engines (`config.py`, `catalog.py`, `assembly_schema.py`, `ocp_validator.py`, `aero_physics.py`, `civil_planner.py`, `fea_engine.py`, `simp_lightweight.py`, `cam_engine.py`, `export_bundle.py`, `bim_foundation.py`, `macro_objects.py`, `macro_conversational.py`, `primitive_composer.py`, `blender_studio.py`, `agent_orchestrator.py`, `vlm_critic.py`, `benchmark_suite.py`, `ip_publication.py`).
- `add_this_as_plugin_in_fusion360/` — Native Autodesk Fusion 360 Add-In (`FusionAIAssistant.py`, `FusionAIAssistant.manifest`, `sidebar.html`) providing the right-docked Chromium sidebar and `127.0.0.1:9876` TCP listener.
- `tests/` — Automated verification suite (`test_month1.py` through `test_month56.py`, `test_fusion_showcase.py`, `test_prompt_to_cad_domains.py`).
- `HOW_TO_RUN.md` / `CHANGES_REPORT.md` / `FINAL_REVIEW_REPORT.md` — Step-by-step setup guide, change log, and engineering review audit.

## Quickstart

### 1. Start Local Ollama (Text + VLM)
```powershell
$env:OLLAMA_HOST = "127.0.0.1:11435"
ollama serve
```

### 2. Start SynthaCAD Backend (`127.0.0.1:8000`)
```powershell
.\.venv\Scripts\python.exe app.py
```

### 3. Install & Run the Autodesk Fusion 360 Add-In
1. Open **Autodesk Fusion 360** -> **Utilities** -> **Scripts and Add-Ins** (`Shift+S`).
2. Switch to the **Add-Ins** tab -> click **`+`** -> select the `add_this_as_plugin_in_fusion360` folder.
3. Enable **Run on Startup** and click **Run**.
4. The **SynthaCAD AI Assistant** sidebar docks on the right (`http://127.0.0.1:8000/?ui=fusion`) and listens on `127.0.0.1:9876`.

> See [FUSION360_SHOWCASE_GUIDE.md](./FUSION360_SHOWCASE_GUIDE.md) for the complete 7-Act live evaluation runbook.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
