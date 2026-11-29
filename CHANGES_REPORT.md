# SynthaCAD Prompt-to-CAD Upgrade — Changes Report

## 1. Executive Summary

This upgrade extends **SynthaCAD v4.5** into a three-domain **Prompt-to-CAD + Physics/BIM + Fusion 360 Bridge** system aligned with the project requirements:

1. **Mechanical Domain**: Added multi-part OpenCASCADE assemblies for **Planetary Rover** (`4` or `6` wheels with axles and dual-lens camera mast), **TEFC Electric Motor**, and **Parametric ISO Screw & Nut**, alongside existing flanges, brackets, plates, gears, bearings, piston-crank, and robotic arm builders.
2. **Civil Structures Domain**: Added a prompt-driven built-up area & room-partition planner (`civil_planner.py`) that extracts area (`sq.ft` / `m²`), floor count, bedrooms, washrooms, kitchen, living room, dining hall, and balcony, and builds **each floor separately side-by-side at `Z = 0` by default**, with a one-click **Separate (`Z = 0`) ↔ Stacked (`+Z` + Roof)** toggle button and matching IFC4 (`IfcSpace`) BIM + buildingSMART IDS validation.
3. **Aeronautical Domain (4 Models + Flight Physics)**: Implemented aerodynamic and propulsion physics solvers (`aero_physics.py`) using US Standard Atmosphere 1976, exact NACA 4-digit camber/thickness curves, Prandtl lifting-line finite-wing $C_L / C_D / L/D / V_{stall}$, actuator-disk propulsor thrust, Barrowman static stability calibers, and De Laval bell nozzle thrust across 4 aeronautical models (**NACA Airfoil Swept Wing**, **Fixed-Wing UAV**, **Ducted Fan Propulsor**, and **Aerospace Rocket**), plus Aero-to-FEA load coupling.
4. **Fusion 360 Bridge & Reproducibility**: Added `requirements.txt`, removed hardcoded local machine paths in the Fusion 360 Add-In sidebar, and improved native Fusion 360 fallback plane/primitive generation.

---

## 2. Files Added & Modified

### New Files Created

| File | Purpose |
| :--- | :--- |
| `requirements.txt` | Clean pinned minimum dependency manifest for FastAPI web server, OpenCASCADE (`build123d`, `bd-warehouse`), BIM (`ifcopenshell`, `ifctester`), CAE (`gmsh`, `numpy`, `scipy`), studio rendering (`pillow`), and `pytest`. |
| `synthacad/aero_physics.py` | Pure-Python physics and geometry math module: `isa_atmosphere`, `parse_naca4`, `naca4_coordinates`, `compute_wing_aerodynamics`, `compute_propulsor_physics`, and `compute_rocket_aerodynamics`. |
| `synthacad/civil_planner.py` | Civil prompt parser & floorplan assembly builder: `parse_civil_prompt`, `_plan_floor_rooms`, and `build_civil_floorplan_assembly` (defaults to separate floors on `Z = 0`, supports `stacked=True` vertical stacking + pitched roof + concrete/steel estimation). |
| `tests/test_prompt_to_cad_domains.py` | 8 tests covering pure-Python physics/civil/catalog logic (runs without CAD binary kernels) and full-stack OpenCASCADE/IFC4/FastAPI integration tests (guarded with `pytest.importorskip`). |
| `CHANGES_REPORT.md` | This change report documenting all updates and teammate verification steps. |

### Existing Files Modified

| File | Summary of Changes |
| :--- | :--- |
| `synthacad/catalog.py` | Integrated `aero_physics` telemetry into `build_ducted_fan_propulsor` and `build_wing_rib_spar_box`; added 6 extended catalog builders (`build_planetary_rover`, `build_aerospace_rocket`, `build_electric_motor`, `build_parametric_screw`, `build_naca_wing_assembly`, `build_fixed_wing_uav`); kept `CATALOG_BUILDERS` (12 core) unchanged for backward compatibility and added `EXTENDED_CATALOG_BUILDERS`, `ALL_CATALOG_BUILDERS`, and `list_catalog_metadata(include_extended: bool = False)`. |
| `synthacad/assembly_schema.py` | Updated `resolve_coupled_assembly` to dispatch `"civil_floorplan"` to `build_civil_floorplan_assembly` and resolve all 18 entries via `ALL_CATALOG_BUILDERS`. |
| `synthacad/ocp_validator.py` | Upgraded `fan_blade_array` and `wing_rib_array` to use `naca4_coordinates`; added 3D solid builders for `naca_airfoil_wing`, `uav_fuselage`, `rocket_nozzle_bell`, `delta_fin_array`, `finned_motor_housing`, `rover_axle_array`, `rover_wheel_array`, `iso_screw_single`, `iso_nut_single`, and `civil_floor_walls`. |
| `synthacad/bim_foundation.py` | Extended `generate_bim_house_ifc` with optional `rooms` (`IfcSpace` generation per `IfcBuildingStorey`) and `stacked: bool = True` metadata while keeping existing Month 3 signatures compatible. |
| `synthacad/agent_orchestrator.py` | Expanded `classify_design_intent(prompt, domain_hint="auto")` across Mechanical (`planetary_rover`, `electric_motor`, `parametric_screw`), Civil (`civil_floorplan`), and Aeronautical (`fixed_wing_uav`, `naca_wing_assembly`, `aerospace_rocket`, `ducted_fan_propulsor`, `wing_rib_spar_box`); updated `run_closed_loop_pipeline` to handle `civil_floorplan` IFC4 export and couple `aero_physics["fea_coupled_force_n"]` into `run_part_fea`. |
| `app.py` | Added Pydantic models (`PromptToCadRequest`, `CivilBuildRequest`, `AeroAnalyzeRequest`), routes (`POST /api/prompt-to-cad`, `POST /api/civil/build`, `POST /api/aero/analyze`), optional query param `include_extended: bool = False` on `GET /api/assembly/catalog`, shared helpers (`_execute_civil_build`, `_execute_assembly_pipeline`), plus UI Domain Switcher, 1-click Domain Presets, Civil `Z=0` / Stacked toggle buttons, and the Aero Physics / Civil Schedule HUD. |
| `add_this_as_plugin_in_fusion360/FusionAIAssistant.py` | Enhanced `_build_native_part_in_comp` and fallback native builder path with Z-offset construction plane support via `_origin_mm` and native fallback shapes for `box_solid`, `hollow_ring`, and `civil_floor_walls`. |
| `add_this_as_plugin_in_fusion360/sidebar.html` | Replaced machine-specific `C:\Users\jaswa\...` startup hint with `python app.py`. |

---

## 3. API & UI Additions (`app.py`)

### Backend Endpoints

- `GET /api/assembly/catalog?include_extended=false` — Returns 12 core assemblies by default (preserving existing Month 2 API test contract), or 18 multi-domain assemblies when `include_extended=true`.
- `POST /api/prompt-to-cad` — Unified Prompt-to-CAD endpoint. Classifies prompt + optional `domain` hint across Mechanical, Civil, Macro (`macro_house`/`car`/`bike`), and Aeronautical routes, builds validated 3D OpenCASCADE geometry, exports `.STEP`/`.STL`/IFC4 as applicable, optionally runs FEA, and streams the design JSON over TCP `127.0.0.1:9876` to Fusion 360.
- `POST /api/civil/build` — Builds parametric multi-floor civil layouts from natural language and/or structured fields (`built_up_sqft`, `floors`, `bedrooms`, `washrooms`, `balcony`, `wall_height_mm`, `stacked`). Defaults to `stacked=False` (all floors laid out side-by-side at `Z = 0`); setting `stacked=True` stacks floors along `+Z` with a pitched roof and exports IFC4 + IDS audit results.
- `POST /api/aero/analyze` — Builds aeronautical assemblies (`fixed_wing_uav`, `naca_wing_assembly`, `wing_rib_spar_box`, `ducted_fan_propulsor`, `aerospace_rocket`), returns computed `aero_physics` metrics, and supports aero-load-coupled FEA (`run_fea=True`).

### Web & Fusion 360 Sidebar UI

- **Target Domain Switcher (`#domain-switcher-bar`)**: `Auto-Detect`, `Mechanical`, `Civil (Z=0 / Stacked)`, and `Aeronautical & Physics`.
- **Civil Mode Toggle (`#btn-civil-stack-toggle` & `#btn-studio-civil-toggle`)**: Switches live between **Separate Floors (`Z=0`)** and **Stacked Floors (`+Roof`)** via `/api/civil/build` and updates the Fusion 360 scene over TCP.
- **Physics & Civil Telemetry HUD (`#domain-telemetry-hud`)**: Displays $C_L$, $C_D$, $L/D$, $Re$, Mach, $V_{stall}$, Lift/Drag/Thrust, Static Stability Margin (calibers), Recommended Spar Diameter, or Built-Up Area (`sq.ft`/`m²`), Footprint, Concrete/Steel estimates, and Room Schedule.

---

## 4. Verification Status

### Checks Run Locally (Standard System Python `3.13.17`)

- **Strict Bytecode Compilation (`python -W error -m py_compile ...`)**: **Passed (0 errors, 0 warnings)** on:
  - `app.py`
  - `add_this_as_plugin_in_fusion360\FusionAIAssistant.py`
  - `synthacad\aero_physics.py`
  - `synthacad\civil_planner.py`
  - `synthacad\assembly_schema.py`
  - `synthacad\catalog.py`
  - `synthacad\ocp_validator.py`
  - `synthacad\bim_foundation.py`
  - `synthacad\agent_orchestrator.py`
  - `tests\test_prompt_to_cad_domains.py`
- **Unit Test Suite (`python -m pytest -v tests/test_prompt_to_cad_domains.py`)**: **5 passed, 3 skipped**:
  - `test_aero_naca4_airfoil_geometry_closure` — **PASSED**
  - `test_aero_wing_propulsor_and_rocket_physics` — **PASSED**
  - `test_civil_prompt_parser_sqft_rooms_and_unstacked_default` — **PASSED**
  - `test_civil_floorplan_separate_z0_vs_stacked_toggle` — **PASSED**
  - `test_extended_catalog_builders_and_backward_compatible_12_default` — **PASSED**
  - `test_intent_classification_mechanical_civil_aero` — **SKIPPED** (requires `build123d` / `ifcopenshell`)
  - `test_ocp_zero_clash_all_new_assemblies_and_civil_modes` — **SKIPPED** (requires `build123d`)
  - `test_fastapi_prompt_to_cad_civil_toggle_and_aero_endpoints` — **SKIPPED** (requires `build123d` / `ifcopenshell`)

### Not Executed Locally (Teammate Laptop Required)

Full OpenCASCADE B-Rep `.STEP`/`.STL` geometry compilation, IfcOpenShell/IfcTester BIM validation, Gmsh/SciPy FEA solves, Ollama (`qwen2.5:7b` / `qwen2.5vl:7b`) inference, and live Autodesk Fusion 360 TCP `127.0.0.1:9876` Add-In execution could not run on this machine because `build123d`, `bd_warehouse`, `ifcopenshell`, `ifctester`, `gmsh`, `scipy`, Ollama models, and Fusion 360 are installed on the teammate's workstation.

---

## 5. Teammate Startup & Verification Guide

1. Activate the project virtual environment and install/sync dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Run the full automated test suite (legacy Month 1–6 + Fusion Showcase + new multi-domain tests):
   ```powershell
   pytest -v
   ```
3. Start Ollama (`qwen2.5:7b` and `qwen2.5vl:7b` pulled) and launch the backend:
   ```powershell
   python app.py
   ```
4. Copy `add_this_as_plugin_in_fusion360\FusionAIAssistant.py` and `add_this_as_plugin_in_fusion360\sidebar.html` into your Fusion 360 Add-Ins folder (`%APPDATA%\Autodesk\Autodesk Fusion 360\API\AddIns\FusionAIAssistant\`), restart the Add-In in Fusion 360, and open `http://127.0.0.1:8000` (or use the docked Fusion 360 sidebar).
