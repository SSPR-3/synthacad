# SynthaCAD v4.5 — Teammate Pre-Flight Prompts (`Initial_Step.md`)

Use these **6 copy-paste prompts in order** with your **Gemini AI assistant** inside the `synthacad` repository on the workstation that has `.venv` (`build123d`, `bd_warehouse`, `ifcopenshell`, `ifctester`, `gmsh`, `scipy`), local **Ollama** (`qwen2.5:7b`, `qwen2.5vl:7b`, `qwen2.5-coder:7b`), and **Autodesk Fusion 360** installed.

> **Why this file exists**: Core code, math physics, civil floorplan logic, UI controls, FastAPI routes, and static checks were verified on a separate dev machine without OpenCASCADE/BIM/Fusion binaries. Running these prompts on your full workstation ensures every binary kernel, LLM call, and Fusion 360 Add-In interaction works with **zero runtime errors** before final demo/production use.

---

## Prompt 1 — Verify Workstation Environment, `.venv`, & Dependencies

Copy and send this to Gemini first:

```text
Inspect my local SynthaCAD workspace (`README.md`, `HOW_TO_RUN.md`, `FINAL_REVIEW_REPORT.md`, and `requirements.txt`).

1. Check which Python version and virtual environment (`.venv`) exist here, and install/sync `requirements.txt` inside `.venv` without breaking existing working versions.
2. Verify imports and versions of all critical packages inside `.venv`: `fastapi`, `uvicorn`, `pydantic`, `httpx`, `shapely`, `build123d`, `bd_warehouse`, `ifcopenshell`, `ifctester`, `gmsh`, `numpy`, `scipy`, `PIL`, `pytest`.
3. Check if Ollama is running on `127.0.0.1:11434` or `127.0.0.1:11435` (`OLLAMA_HOST`) and confirm `qwen2.5:7b`, `qwen2.5vl:7b`, and `qwen2.5-coder:7b` are pulled (`ollama list`). If any model or package is missing or throws an import/wheel conflict, fix it and report the exact versions installed.
```

---

## Prompt 2 — Run Full Test Suite & Real OpenCASCADE B-Rep / Clash Verification

After Prompt 1 succeeds, send this to Gemini:

```text
Activate `.venv` and run the full existing and new test suite (`pytest -v`) across all test files:
- `tests/test_month1.py` through `tests/test_month56.py`
- `tests/test_fusion_showcase.py`
- `tests/test_prompt_to_cad_domains.py`

In addition, write/run a real OpenCASCADE verification script using `.venv` that builds EVERY one of these assemblies with `check_clashes=True` and `export_files=True`, checking `valid == True`, `len(clashes) == 0`, valid non-zero volume, and valid `.STEP`/`.STL` output:
1. All 18 assemblies in `ALL_CATALOG_BUILDERS` (`planetary_rover` 4WD & 6WD, `electric_motor`, `parametric_screw` across M4/M8/M12/M16, `naca_wing_assembly` with NACA 2412/4412, `fixed_wing_uav`, `ducted_fan_propulsor`, `aerospace_rocket`, plus the 12 core assemblies).
2. `civil_floorplan` across `1`, `2`, and `3` floors in BOTH modes: `stacked=False` (all floor slabs at `Z = 0.0`, side-by-side) and `stacked=True` (stacked vertically with pitched gable roof).

If ANY OpenCASCADE boolean, loft, revolve, `bd_warehouse` size string, or clash check fails or throws a warning/error, fix the root cause in `synthacad/ocp_validator.py` or `synthacad/catalog.py` or `synthacad/civil_planner.py`, and re-run `pytest -v` until 100% of tests pass with zero failures and zero skips.
```

---

## Prompt 3 — Verify All FastAPI Routes, BIM IFC4/IDS & Aero-to-FEA Coupling

After Prompt 2 passes 100%, send this to Gemini:

```text
Using FastAPI `TestClient(app)` inside `.venv` (no mocks, real kernels only):
1. Verify backward-compatible catalog endpoints:
   - `GET /api/assembly/catalog` returns `count == 12`
   - `GET /api/assembly/catalog?include_extended=true` returns `count == 18`
2. Verify `POST /api/civil/build` end-to-end with `export_ifc=True`:
   - Build a 2-floor 1800 sq ft 3BHK house with 2 washrooms, kitchen, dining, balcony (`stacked=False`): confirm all floor slabs rest on `Z = 0` at distinct X coordinates, interior partitions export cleanly, `IfcSpace` entities > 0, and `bim_validation["valid"] == True` with `0` schema errors.
   - Toggle to `stacked=True`: confirm floors stack along `+Z`, roof is included, and IFC4 + IDS validation still passes.
3. Verify `POST /api/prompt-to-cad` across Mechanical (`rover`, `motor`, `screw`), Civil (`Z=0` default), and Aeronautical (`fixed_wing_uav`, `naca_wing_assembly`, `aerospace_rocket`, `ducted_fan_propulsor`) prompts.
4. Verify `POST /api/aero/analyze` on all 4 aeronautical models AND verify `POST /api/fea/analyze` (or `run_fea=True`) executes Gmsh tetrahedral meshing + SciPy stress FEA without crashing on exported aeronautical and mechanical `.STEP` parts (check valid von Mises stress, FOS, and JSON serializability with no `_raw_solution` leaks).

Fix any endpoint errors, Gmsh meshing failures (e.g., tolerance/degenerate edge on lofted airfoils or bells), or JSON serialization issues you encounter, and add regression assertions into `tests/test_prompt_to_cad_domains.py` if any fix was needed.
```

---

## Prompt 4 — Verify Local Ollama Integration & Fallback Handling

Once backend CAD/BIM/FEA routes pass cleanly, send this to Gemini:

```text
Start `ollama serve` (ensure `:11434` or `:11435` matches `resolve_ollama_base_url()` in `synthacad/config.py`) and start `python app.py` inside `.venv`.
1. Hit `GET /api/ollama-status` and confirm `status == "ONLINE"`, `vlm_ready == True`, and `text_ready == True`.
2. Test `POST /api/parse-prompt` with several natural-language prompts (`"4-bolt pipe flange"`, `"M12 bolt screw"`, `"NEMA 17 stepper bracket"`) and inspect actual `qwen2.5:7b` JSON parsing, response times, and BOM output.
3. Test `POST /api/pipeline/autoloop` on:
   - `"Create a flange with 85mm center bore inside 80mm flange od and 6 bolts"` (confirm crash-shield blocks and repairs automatically)
   - `"Swept NACA 4412 wing 1400mm span"` (confirm aero-coupled FEA load runs cleanly)
4. Verify graceful offline fallback works cleanly (zero 500 errors) if Ollama is temporarily stopped.
Fix any timeout, malformed JSON parsing, or exception handling bug found.
```

---

## Prompt 5 — Sync & End-to-End Test Autodesk Fusion 360 Add-In (`127.0.0.1:9876`)

Now install/sync the updated Fusion plugin and test live in Autodesk Fusion 360:

```text
Help me deploy and verify the Fusion 360 Add-In end-to-end:
1. Check my Fusion 360 Add-Ins folder (`%APPDATA%\Autodesk\Autodesk Fusion 360\API\AddIns\FusionAIAssistant\`) and compare it against `add_this_as_plugin_in_fusion360/` (`FusionAIAssistant.py`, `FusionAIAssistant.manifest`, `sidebar.html`). Sync any newer files cleanly so Fusion 360 runs the latest code.
2. Guide me to restart `FusionAIAssistant` inside Fusion 360 (`Shift + S` -> Add-Ins -> Stop -> Run), verify the right-docked `SynthaCAD AI Assistant` sidebar loads `http://127.0.0.1:8000/?ui=fusion` cleanly, and check `GET /api/fusion-ping` + `fusion_addin_status.log` for zero errors.
3. With both `python app.py` and Fusion 360 running, send live TCP `127.0.0.1:9876` build tests (or let me trigger them in the sidebar) for:
   - **Mechanical**: `planetary_rover` (6-wheel), `electric_motor`, `parametric_screw` (confirm components, appearances, `AsBuiltJoints`, `scad_*` parameters in `fx`, and `▶ Play Motion` / joint drive)
   - **Civil**: `2-floor 1800 sq ft 3BHK house` at `Z = 0` separate floors -> click **`📐 Civil Mode: Separate Floors (Z=0)`** toggle to switch to stacked view and verify Fusion 360 updates live with zero script/B-Rep errors
   - **Aeronautical**: `fixed_wing_uav`, `naca_wing_assembly`, `ducted_fan_propulsor`, `aerospace_rocket` + trigger **`🔥 3D Stress FEA`** overlay and **`✂️ Section Cutaway`** inside Fusion 360.
4. Check `fusion_addin_status.log` and Fusion's Text Commands log for any traceback, joint warning, or appearance/STEP import error, and fix them immediately.
```

---

## Prompt 6 — Production-Readiness Polish, Clean Git State & Final Sign-Off

Run this final prompt before committing/demoing:

```text
Perform a final production-readiness sweep on `synthacad`:
1. Confirm browser DevTools (`http://127.0.0.1:8000` and `http://127.0.0.1:8000/?ui=fusion`) shows zero console errors, zero uncaught promise rejections, and clean responsive layout in both desktop browser and docked Fusion sidebar mode.
2. Clean up temporary generated artifacts inside `exports/` and `screenshots/` if needed (ensure `.gitignore` ignores generated `.step`, `.stl`, `.ifc`, `.zip`, `.png`, `__pycache__/`, `.pytest_cache/`, and logs so the git working tree stays clean).
3. Re-run `pytest -v` one last time after all fixes and confirm 100% pass rate (`0 failed`, `0 errors`).
4. Summarize exact verified status across Mechanical, Civil (`Z = 0` + stacked toggle), Aeronautical (all 4 models + physics + FEA), Ollama VLM, and Fusion 360 live bridge.
```
