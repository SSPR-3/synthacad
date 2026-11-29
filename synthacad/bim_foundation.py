"""IfcOpenShell BIM House Generator & buildingSMART IDS Compliance Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import ifcopenshell
import ifcopenshell.api
import ifcopenshell.validate
import ifctester.ids as ids

from .config import EXPORTS_DIR


def _create_box_shape(ifc_file, context, width_m: float, depth_m: float, height_m: float):
    """Build a valid IFC4 ExtrudedAreaSolid rectangular prism representation."""
    return ifcopenshell.api.run(
        "geometry.add_wall_representation",
        ifc_file,
        context=context,
        length=width_m,
        height=height_m,
        thickness=depth_m,
    )


def generate_bim_house_ifc(
    stories: int = 1,
    width_m: float = 8.0,
    depth_m: float = 6.0,
    floor_height_m: float = 3.0,
    front_door: bool = True,
    back_door: bool = False,
    windows_per_side: int = 2,
    door_width_mm: float = 950.0,
    out_path: Optional[Path] = None,
    rooms: Optional[List[Dict[str, Any]]] = None,
    stacked: bool = True,
) -> Dict[str, Any]:
    """
    Generate an IFC4 architectural building with floor slabs, perimeter walls,
    interior room spaces (`IfcSpace`), door elements, and Pset metadata validated by buildingSMART IDS.
    """
    stories = max(1, min(8, int(stories)))
    f = ifcopenshell.api.run("project.create_file", version="IFC4")
    project = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcProject", name="SynthaCAD_BIM_House")
    ifcopenshell.api.run("unit.assign_unit", f, length={"is_metric": True, "raw": "METERS"})
    ctx = ifcopenshell.api.run("context.add_context", f, context_type="Model")
    body = ifcopenshell.api.run(
        "context.add_context", f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=ctx
    )

    site = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSite", name="Site")
    building = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuilding", name="Parametric_House")
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=project, products=[site])
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=site, products=[building])

    wall_t = 0.25
    elements_created = {"storeys": 0, "slabs": 0, "walls": 0, "doors": 0, "windows": 0, "roofs": 0, "spaces": 0}

    for s_idx in range(stories):
        storey = ifcopenshell.api.run(
            "root.create_entity", f, ifc_class="IfcBuildingStorey", name=f"Level_{s_idx + 1}"
        )
        ifcopenshell.api.run("aggregate.assign_object", f, relating_object=building, products=[storey])
        elements_created["storeys"] += 1

        # Floor slab
        slab = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSlab", name=f"Floor_Slab_{s_idx + 1}")
        ifcopenshell.api.run("spatial.assign_container", f, relating_structure=storey, products=[slab])
        slab_rep = _create_box_shape(f, body, width_m, depth_m, 0.20)
        ifcopenshell.api.run("geometry.assign_representation", f, product=slab, representation=slab_rep)
        elements_created["slabs"] += 1

        # Four perimeter load-bearing walls
        wall_specs = [
            (f"Front_Wall_L{s_idx + 1}", width_m, wall_t),
            (f"Back_Wall_L{s_idx + 1}", width_m, wall_t),
            (f"Left_Wall_L{s_idx + 1}", depth_m, wall_t),
            (f"Right_Wall_L{s_idx + 1}", depth_m, wall_t),
        ]
        for w_name, w_len, w_thk in wall_specs:
            wall = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcWall", name=w_name)
            ifcopenshell.api.run("spatial.assign_container", f, relating_structure=storey, products=[wall])
            w_rep = _create_box_shape(f, body, w_len, w_thk, floor_height_m)
            ifcopenshell.api.run("geometry.assign_representation", f, product=wall, representation=w_rep)
            pset_w = ifcopenshell.api.run("pset.add_pset", f, product=wall, name="Pset_WallCommon")
            ifcopenshell.api.run("pset.edit_pset", f, pset=pset_w, properties={"IsExternal": True, "LoadBearing": True})
            elements_created["walls"] += 1

        # Ground floor doors
        if s_idx == 0:
            door_specs = []
            if front_door:
                door_specs.append("Front_Door")
            if back_door:
                door_specs.append("Back_Door")
            for d_name in door_specs:
                door = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcDoor", name=d_name)
                door.OverallWidth = round(door_width_mm / 1000.0, 3)
                door.OverallHeight = 2.10
                ifcopenshell.api.run("spatial.assign_container", f, relating_structure=storey, products=[door])
                pset_d = ifcopenshell.api.run("pset.add_pset", f, product=door, name="Pset_DoorCommon")
                ifcopenshell.api.run(
                    "pset.edit_pset",
                    f,
                    pset=pset_d,
                    properties={"IsExternal": True, "ClearWidthMM": float(door_width_mm)},
                )
                elements_created["doors"] += 1

        # Windows per level
        for w_i in range(max(0, int(windows_per_side)) * 2):
            win = ifcopenshell.api.run(
                "root.create_entity", f, ifc_class="IfcWindow", name=f"Window_L{s_idx + 1}_{w_i + 1}"
            )
            win.OverallWidth = 1.2
            win.OverallHeight = 1.2
            ifcopenshell.api.run("spatial.assign_container", f, relating_structure=storey, products=[win])
            elements_created["windows"] += 1

        if rooms:
            floor_rooms = [r for r in rooms if int(r.get("floor", 1)) == (s_idx + 1)]
            for rm in floor_rooms:
                sp = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSpace", name=str(rm.get("room", "Room")))
                ifcopenshell.api.run("aggregate.assign_object", f, relating_object=storey, products=[sp])
                elements_created["spaces"] += 1

    # Roof entity
    roof = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcRoof", name="Main_Roof")
    ifcopenshell.api.run("spatial.assign_container", f, relating_structure=building, products=[roof])
    elements_created["roofs"] += 1

    target_dir = EXPORTS_DIR / "bim"
    target_dir.mkdir(parents=True, exist_ok=True)
    ifc_path = out_path or (target_dir / f"house_{stories}story.ifc")
    f.write(str(ifc_path))

    return {
        "ifc_path": str(ifc_path),
        "schema": f.schema,
        "stories": stories,
        "width_m": width_m,
        "depth_m": depth_m,
        "stacked": stacked,
        "elements": elements_created,
    }


def validate_bim_ifc(ifc_path: Path, min_door_width_mm: float = 900.0) -> Dict[str, Any]:
    """Validate an IFC4 file against both IFC schema rules and buildingSMART IDS specs."""
    ifc_file = ifcopenshell.open(str(ifc_path))

    # 1. Schema validation
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(ifc_file, logger)
    schema_errors = list(logger.statements)

    # 2. buildingSMART IDS compliance checks
    spec_doc = ids.Ids(title="SynthaCAD Architectural Compliance IDS")
    wall_spec = ids.Specification(name="External Walls Load-Bearing Metadata", ifcVersion=["IFC4"])
    wall_spec.applicability.append(ids.Entity(name="IFCWALL"))
    wall_spec.requirements.append(
        ids.Property(propertySet="Pset_WallCommon", baseName="IsExternal", value="TRUE", dataType="IFCBOOLEAN")
    )
    wall_spec.requirements.append(
        ids.Property(propertySet="Pset_WallCommon", baseName="LoadBearing", value="TRUE", dataType="IFCBOOLEAN")
    )

    door_spec = ids.Specification(name=f"External Door Clear Width >= {min_door_width_mm}mm", ifcVersion=["IFC4"])
    door_spec.applicability.append(ids.Entity(name="IFCDOOR"))
    door_spec.requirements.append(
        ids.Property(
            propertySet="Pset_DoorCommon",
            baseName="ClearWidthMM",
            value=ids.Restriction(base="decimal", options={"minInclusive": float(min_door_width_mm)}),
            dataType="IFCREAL",
        )
    )

    spec_doc.specifications.extend([wall_spec, door_spec])
    spec_doc.validate(ifc_file)

    spec_reports: List[Dict[str, Any]] = []
    all_ids_passed = True
    for s in spec_doc.specifications:
        passed = bool(s.status)
        if not passed:
            all_ids_passed = False
        spec_reports.append({
            "name": s.name,
            "passed": passed,
            "applicable_count": len(s.applicable_entities),
            "passed_count": len(s.passed_entities),
            "failed_count": len(s.failed_entities),
        })

    return {
        "valid": (len(schema_errors) == 0) and all_ids_passed,
        "schema_error_count": len(schema_errors),
        "schema_errors": schema_errors[:10],
        "ids_passed": all_ids_passed,
        "ids_specifications": spec_reports,
    }
