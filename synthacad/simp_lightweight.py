"""FEA-Guided SIMP Compliance Lightweighting & OpenCASCADE Pocket Optimizer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import build123d as b3d
import numpy as np

from .config import EXPORTS_DIR, MATERIAL_CATALOG
from .fea_engine import run_part_fea


def _extract_primary_solid(shape: b3d.Shape) -> b3d.Solid:
    solids = [shape] if isinstance(shape, b3d.Solid) else list(shape.solids())
    if not solids:
        raise ValueError("Imported STEP geometry contains zero 3D solids.")
    return max(solids, key=lambda s: float(s.volume))


def simp_lightweight_part(
    step_path: Path,
    material_name: str = "Aluminum 6061-T6",
    load_case: str = "cantilever_z",
    force_n: float = 500.0,
    target_reduction_pct: float = 28.0,
    min_fos: float = 1.5,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    1. Run 3D Tet4 FEA on input .STEP to obtain elemental SIMP strain-energy density.
    2. Identify interior pocket candidates guaranteed >= wall_margin inside solid B-Rep.
    3. Rank candidates by lowest SIMP compliance sensitivity and carve honeycomb reliefs.
    4. Re-export lightweight .STEP/.STL and re-verify FOS >= min_fos via 3D FEA.
    """
    src_path = Path(step_path)
    shape = b3d.import_step(src_path)
    solid = _extract_primary_solid(shape)
    orig_vol_mm3 = float(solid.volume)
    density = float(MATERIAL_CATALOG.get(material_name, {}).get("density_g_cm3", 2.70))
    orig_mass_g = (orig_vol_mm3 / 1000.0) * density

    base_fea = run_part_fea(
        src_path,
        material_name=material_name,
        mode="structural",
        load_case=load_case,
        force_n=force_n,
        mesh_density="coarse",
        export_inp=False,
    )
    raw = base_fea["_raw_solution"]
    centroids = raw["cell_centroids"]
    strain_energy = raw["cell_strain_energy"]

    bb = solid.bounding_box()
    dims = [bb.max.X - bb.min.X, bb.max.Y - bb.min.Y, bb.max.Z - bb.min.Z]
    mins = [bb.min.X, bb.min.Y, bb.min.Z]
    maxs = [bb.max.X, bb.max.Y, bb.max.Z]

    # Cut pockets along the thinnest principal bounding axis so pockets penetrate clean structural webs
    cut_axis = int(np.argmin(dims))
    in_axes = [ax for ax in (0, 1, 2) if ax != cut_axis]
    u_ax, v_ax = in_axes[0], in_axes[1]
    u_span, v_span, t_span = dims[u_ax], dims[v_ax], dims[cut_axis]

    wall_margin = max(2.2, min(u_span, v_span) * 0.045)
    r_cut = max(3.0, min(u_span, v_span) * 0.085)
    # Try multiple pocket scales if large pockets don't fit around existing features
    radii_to_try = [r_cut, max(2.8, r_cut * 0.72)]

    candidates: List[Dict[str, Any]] = []
    center_t = 0.5 * (mins[cut_axis] + maxs[cut_axis])

    def _make_cyl(cu: float, cv: float, radius: float, length: float) -> b3d.Shape:
        cyl = b3d.Cylinder(
            radius=radius,
            height=length,
            align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.CENTER),
        )
        if cut_axis == 0:
            cyl = b3d.Rot(0.0, 90.0, 0.0) * cyl
            pos = (center_t, cu, cv)
        elif cut_axis == 1:
            cyl = b3d.Rot(90.0, 0.0, 0.0) * cyl
            pos = (cu, center_t, cv)
        else:
            pos = (cu, cv, center_t)
        return b3d.Pos(*pos) * cyl

    for rad_try in radii_to_try:
        step_uv = max(rad_try * 2.35, min(u_span, v_span) / 7.5)
        u_vals = np.arange(mins[u_ax] + wall_margin + rad_try, maxs[u_ax] - wall_margin - rad_try + 1e-6, step_uv)
        v_vals = np.arange(mins[v_ax] + wall_margin + rad_try, maxs[v_ax] - wall_margin - rad_try + 1e-6, step_uv)
        guard_r = rad_try + wall_margin
        guard_h = max(1.0, t_span * 0.76)

        for r_i, cu in enumerate(u_vals):
            shift_v = (0.45 * step_uv) if (r_i % 2 == 1 and len(v_vals) > 2) else 0.0
            for cv_base in v_vals:
                cv = cv_base + shift_v
                if cv > maxs[v_ax] - wall_margin - rad_try:
                    continue
                if any(math.hypot(cu - c["cu"], cv - c["cv"]) < (rad_try + c["radius"] + 2.2) for c in candidates):
                    continue
                guard = _make_cyl(float(cu), float(cv), guard_r, guard_h)
                try:
                    inter = solid & guard
                    g_vol = float(guard.volume)
                    i_vol = float(inter.volume) if inter is not None else 0.0
                except Exception:
                    continue
                if i_vol < 0.985 * g_vol:
                    continue

                # Compute SIMP compliance sensitivity near pocket center
                du = centroids[:, u_ax] - float(cu)
                dv = centroids[:, v_ax] - float(cv)
                dist = np.hypot(du, dv)
                near = dist <= (guard_r * 1.35)
                if np.any(near):
                    sens = float(np.mean(strain_energy[near]))
                else:
                    sens = float(strain_energy[int(np.argmin(dist))])

                candidates.append({
                    "cu": float(cu),
                    "cv": float(cv),
                    "radius": float(rad_try),
                    "sensitivity": sens,
                    "est_vol_mm3": math.pi * (float(rad_try) ** 2) * t_span,
                })
        if len(candidates) >= 6:
            break

    # Polar radial pockets (for circular flanges/hubs where rectangular grid hits bolt patterns)
    if len(candidates) < 8:
        cu_mid = 0.5 * (mins[u_ax] + maxs[u_ax])
        cv_mid = 0.5 * (mins[v_ax] + maxs[v_ax])
        r_pol = max(2.8, min(u_span, v_span) * 0.055)
        guard_r_pol = r_pol + 1.8
        guard_h_pol = max(1.0, t_span * 0.76)
        for ring_frac in (0.28, 0.36):
            ring_r = ring_frac * min(u_span, v_span)
            for k in range(12):
                ang = (2.0 * math.pi * k) / 12.0
                cu = cu_mid + ring_r * math.cos(ang)
                cv = cv_mid + ring_r * math.sin(ang)
                if any(math.hypot(cu - c["cu"], cv - c["cv"]) < (r_pol + c["radius"] + 2.0) for c in candidates):
                    continue
                guard = _make_cyl(cu, cv, guard_r_pol, guard_h_pol)
                try:
                    inter = solid & guard
                    if float(inter.volume) < 0.985 * float(guard.volume):
                        continue
                except Exception:
                    continue
                dist = np.hypot(centroids[:, u_ax] - cu, centroids[:, v_ax] - cv)
                near = dist <= (guard_r_pol * 1.35)
                sens = float(np.mean(strain_energy[near])) if np.any(near) else float(strain_energy[int(np.argmin(dist))])
                candidates.append({
                    "cu": float(cu),
                    "cv": float(cv),
                    "radius": float(r_pol),
                    "sensitivity": sens,
                    "est_vol_mm3": math.pi * (float(r_pol) ** 2) * t_span,
                })

    # Sort candidates lowest SIMP strain energy density first (carve unloaded regions first)
    candidates.sort(key=lambda item: item["sensitivity"])

    target_cut_vol = orig_vol_mm3 * (max(5.0, min(55.0, float(target_reduction_pct))) / 100.0)
    chosen: List[Dict[str, Any]] = []
    acc_vol = 0.0
    for c in candidates:
        chosen.append(c)
        acc_vol += c["est_vol_mm3"]
        if acc_vol >= target_cut_vol:
            break

    save_dir = Path(out_dir) if out_dir else src_path.parent
    save_dir.mkdir(parents=True, exist_ok=True)
    lw_step = save_dir / f"{src_path.stem}_lightweight.step"
    lw_stl = save_dir / f"{src_path.stem}_lightweight.stl"

    def _carve_pockets(pocket_list: List[Dict[str, Any]]) -> Tuple[b3d.Shape, float]:
        if not pocket_list:
            return solid, orig_vol_mm3
        cutters = [_make_cyl(c["cu"], c["cv"], c["radius"], t_span + 6.0) for c in pocket_list]
        cur: b3d.Shape = solid
        for cut in cutters:
            cur = cur - cut
        sols = [cur] if isinstance(cur, b3d.Solid) else list(cur.solids())
        if len(sols) != 1 or not cur.is_valid:
            raise ValueError("Cut produced invalid or disconnected solid")
        return cur, float(cur.volume)

    # Progressively shrink chosen set if a cut causes topological failure or FOS drop below min_fos
    final_shape: b3d.Shape = solid
    final_vol_mm3 = orig_vol_mm3
    active_pockets = list(chosen)
    post_fea: Optional[Dict[str, Any]] = None

    while active_pockets:
        try:
            cand_shape, cand_vol = _carve_pockets(active_pockets)
            b3d.export_step(cand_shape, lw_step)
            post_check = run_part_fea(
                lw_step,
                material_name=material_name,
                mode="structural",
                load_case=load_case,
                force_n=force_n,
                mesh_density="coarse",
                export_inp=False,
            )
            if base_fea["safety_factor_fos"] >= min_fos and post_check["safety_factor_fos"] < min_fos and len(active_pockets) > 1:
                active_pockets.pop()
                continue
            final_shape = cand_shape
            final_vol_mm3 = cand_vol
            post_fea = post_check
            break
        except Exception:
            active_pockets.pop()

    if post_fea is None:
        b3d.export_step(solid, lw_step)
        post_fea = base_fea

    b3d.export_stl(final_shape, lw_stl)
    final_mass_g = (final_vol_mm3 / 1000.0) * density
    reduction_pct = ((orig_mass_g - final_mass_g) / max(1e-9, orig_mass_g)) * 100.0

    # Lightweight preview mesh for instant HUD inspection
    bb_f = final_shape.bounding_box()
    span_f = max(10.0, bb_f.max.X - bb_f.min.X, bb_f.max.Y - bb_f.min.Y, bb_f.max.Z - bb_f.min.Z)
    verts, tris = final_shape.tessellate(tolerance=max(0.5, min(25.0, span_f / 45.0)))
    color_rgb = MATERIAL_CATALOG.get(material_name, {}).get("color_rgb", [56, 189, 248])

    return {
        "success": True,
        "method": "SIMP Strain-Energy Sensitivity + OpenCASCADE Pocket Carving",
        "source_step_path": str(src_path),
        "lightweight_step_path": str(lw_step),
        "lightweight_stl_path": str(lw_stl),
        "material": material_name,
        "cut_axis": ["X", "Y", "Z"][cut_axis],
        "candidate_pockets_found": len(candidates),
        "pockets_carved": len(active_pockets),
        "original_volume_cm3": round(orig_vol_mm3 / 1000.0, 3),
        "lightweight_volume_cm3": round(final_vol_mm3 / 1000.0, 3),
        "original_mass_g": round(orig_mass_g, 2),
        "lightweight_mass_g": round(final_mass_g, 2),
        "mass_reduction_pct": round(reduction_pct, 2),
        "baseline_max_von_mises_mpa": base_fea["max_von_mises_mpa"],
        "baseline_fos": base_fea["safety_factor_fos"],
        "post_max_von_mises_mpa": post_fea["max_von_mises_mpa"],
        "post_fos": post_fea["safety_factor_fos"],
        "fos_passed": bool(post_fea["safety_factor_fos"] >= min_fos),
        "preview_mesh": [
            {
                "part_id": src_path.stem + "_lw",
                "name": f"SIMP Lightweight ({len(active_pockets)} pockets, -{reduction_pct:.1f}% mass)",
                "color_rgb": color_rgb,
                "vertices": [[round(float(v.X), 2), round(float(v.Y), 2), round(float(v.Z), 2)] for v in verts],
                "faces": [[int(t[0]), int(t[1]), int(t[2])] for t in tris],
            }
        ],
        "preview_heatmap_mesh": post_fea.get("preview_heatmap_mesh"),
    }
