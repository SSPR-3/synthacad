"""Real 3D Finite Element Analysis: Gmsh C3D4 Meshing, SciPy Tet4 Structural/Thermal FEM & CalculiX Bridge."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from .config import EXPORTS_DIR, MATERIAL_CATALOG

_GMSH_LOCK = threading.Lock()
CREATE_NO_WINDOW = 0x08000000

MATERIAL_PHYSICS: Dict[str, Dict[str, float]] = {
    "Aluminum 6061-T6": {"youngs_mpa": 68900.0, "poisson": 0.33, "yield_mpa": 276.0, "k_w_mk": 167.0},
    "Structural Steel A36": {"youngs_mpa": 200000.0, "poisson": 0.26, "yield_mpa": 250.0, "k_w_mk": 49.8},
    "Titanium Ti-6Al-4V": {"youngs_mpa": 113800.0, "poisson": 0.34, "yield_mpa": 880.0, "k_w_mk": 6.7},
    "Copper C110": {"youngs_mpa": 117000.0, "poisson": 0.34, "yield_mpa": 210.0, "k_w_mk": 398.0},
    "Architectural Concrete": {"youngs_mpa": 30000.0, "poisson": 0.20, "yield_mpa": 35.0, "k_w_mk": 1.7},
    "Architectural Glass": {"youngs_mpa": 70000.0, "poisson": 0.22, "yield_mpa": 50.0, "k_w_mk": 1.05},
    "Matte Rubber": {"youngs_mpa": 50.0, "poisson": 0.45, "yield_mpa": 15.0, "k_w_mk": 0.16},
}


def get_material_physics(material_name: str) -> Dict[str, float]:
    if material_name in MATERIAL_PHYSICS:
        return MATERIAL_PHYSICS[material_name]
    cat = MATERIAL_CATALOG.get(material_name, MATERIAL_CATALOG["Aluminum 6061-T6"])
    return {
        "youngs_mpa": float(cat.get("youngs_gpa", 68.9)) * 1000.0,
        "poisson": 0.33,
        "yield_mpa": float(cat.get("yield_mpa", 276.0)),
        "k_w_mk": 100.0,
    }


def detect_calculix_binary() -> Dict[str, Any]:
    """Probe external CalculiX (ccx) solver binary strictly without faking availability."""
    candidates = [
        os.environ.get("SYNTHACAD_CCX_PATH", "").strip(),
        shutil.which("ccx") or "",
        shutil.which("ccx_static") or "",
        r"C:\Program Files\CalculiX\ccx.exe",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return {"available": True, "path": str(Path(cand)), "status": "ONLINE"}
    return {"available": False, "path": None, "status": "OFFLINE: ccx executable not installed"}


def _scalar_to_rainbow_rgb(val: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map normalized scalar array to perceptual blue->cyan->green->yellow->red RGB [0..255]."""
    span = max(1e-9, vmax - vmin)
    t = np.clip((val - vmin) / span, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=1) * 255.0).astype(np.uint8)


def mesh_step_to_tet4(step_path: Path, mesh_density: str = "medium") -> Dict[str, Any]:
    """Mesh an OpenCASCADE .STEP solid into real C3D4 linear tetrahedra + boundary triangles using Gmsh."""
    import gmsh

    step_file = Path(step_path)
    if not step_file.exists():
        raise FileNotFoundError(f"STEP file not found: {step_file}")

    div_map = {"coarse": 7.0, "medium": 11.0, "fine": 16.0}
    div = div_map.get(mesh_density, 11.0)

    with _GMSH_LOCK:
        gmsh.initialize(["-noenv"], readConfigFiles=False, interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("Mesh.Algorithm", 6)
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)
            gmsh.model.add("synthacad_fea")
            gmsh.model.occ.importShapes(str(step_file))
            gmsh.model.occ.synchronize()

            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
            diag = float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]))
            if diag <= 1e-6:
                raise ValueError("Imported STEP shape has zero bounding box.")

            max_sz = max(1.0, diag / div)
            min_sz = max(0.35, max_sz * 0.35)
            gmsh.option.setNumber("Mesh.MeshSizeMin", min_sz)
            gmsh.option.setNumber("Mesh.MeshSizeMax", max_sz)
            gmsh.model.mesh.generate(3)

            node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
            if len(node_tags) == 0:
                raise RuntimeError("Gmsh generated 0 nodes.")
            tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}
            nodes = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)

            tet_types, _, tet_nodes = gmsh.model.mesh.getElements(dim=3)
            tets_list: List[np.ndarray] = []
            for etype, enodes in zip(tet_types, tet_nodes):
                if etype == 4:  # 4-node tetrahedron
                    remapped = np.array([tag_to_idx[int(t)] for t in enodes], dtype=np.int64).reshape(-1, 4)
                    tets_list.append(remapped)

            if not tets_list:
                # Refine once and retry for thin-walled geometry
                gmsh.model.mesh.clear()
                gmsh.option.setNumber("Mesh.MeshSizeMax", max_sz * 0.55)
                gmsh.option.setNumber("Mesh.MeshSizeMin", min_sz * 0.5)
                gmsh.model.mesh.generate(3)
                node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
                tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}
                nodes = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
                tet_types, _, tet_nodes = gmsh.model.mesh.getElements(dim=3)
                for etype, enodes in zip(tet_types, tet_nodes):
                    if etype == 4:
                        tets_list.append(np.array([tag_to_idx[int(t)] for t in enodes], dtype=np.int64).reshape(-1, 4))

            if not tets_list:
                raise RuntimeError("Gmsh 3D volume mesher returned 0 tetrahedra.")

            tets = np.vstack(tets_list)

            tri_types, _, tri_nodes = gmsh.model.mesh.getElements(dim=2)
            tris_list: List[np.ndarray] = []
            for etype, tnodes in zip(tri_types, tri_nodes):
                if etype == 2:
                    tris_list.append(np.array([tag_to_idx[int(t)] for t in tnodes], dtype=np.int64).reshape(-1, 3))
            surface_tris = np.vstack(tris_list) if tris_list else np.zeros((0, 3), dtype=np.int64)
        finally:
            gmsh.finalize()

    # Keep only largest connected tetrahedral component so disconnected bodies never yield singular K
    n_nodes = len(nodes)
    edges_r = np.concatenate([tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 0], tets[:, 1], tets[:, 2]])
    edges_c = np.concatenate([tets[:, 1], tets[:, 2], tets[:, 0], tets[:, 3], tets[:, 3], tets[:, 3]])
    adj = sparse.csr_matrix((np.ones(len(edges_r)), (edges_r, edges_c)), shape=(n_nodes, n_nodes))
    adj = adj + adj.T
    n_comp, labels = connected_components(adj, directed=False)
    active_tets = tets
    active_tris = surface_tris
    if n_comp > 1:
        tet_labels = labels[tets[:, 0]]
        vals, counts = np.unique(tet_labels, return_counts=True)
        main_comp = vals[np.argmax(counts)]
        active_tets = tets[tet_labels == main_comp]
        if len(surface_tris) > 0:
            active_tris = surface_tris[labels[surface_tris[:, 0]] == main_comp]

    # Compact unused nodes
    used_nodes = np.unique(active_tets.ravel())
    remap = np.full(n_nodes, -1, dtype=np.int64)
    remap[used_nodes] = np.arange(len(used_nodes), dtype=np.int64)
    nodes_clean = nodes[used_nodes]
    tets_clean = remap[active_tets]
    if len(active_tris) > 0:
        valid_tri = np.all(remap[active_tris] >= 0, axis=1)
        tris_clean = remap[active_tris[valid_tri]]
    else:
        tris_clean = np.zeros((0, 3), dtype=np.int64)

    return {
        "nodes": nodes_clean,
        "tets": tets_clean,
        "surface_tris": tris_clean,
        "component_count": int(n_comp),
        "gmsh_version": getattr(gmsh, "__version__", "4.x") if "gmsh" in locals() else "4.x",
    }


def _tet_geometry_and_gradients(nodes: np.ndarray, tets: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute positive tet volumes and shape function gradients dN/dx (E, 4, 3)."""
    p0 = nodes[tets[:, 0]]
    p1 = nodes[tets[:, 1]]
    p2 = nodes[tets[:, 2]]
    p3 = nodes[tets[:, 3]]

    j_mat = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=2)  # columns are edge vectors
    det_j = np.linalg.det(j_mat)

    # Flip orientation if negatively oriented
    neg = det_j < 0.0
    tets_fixed = tets.copy()
    if np.any(neg):
        tets_fixed[neg, 2], tets_fixed[neg, 3] = tets[neg, 3], tets[neg, 2]
        p2 = nodes[tets_fixed[:, 2]]
        p3 = nodes[tets_fixed[:, 3]]
        j_mat = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=2)
        det_j = np.linalg.det(j_mat)

    keep = det_j > 1e-8
    if not np.all(keep):
        tets_fixed = tets_fixed[keep]
        j_mat = j_mat[keep]
        det_j = det_j[keep]

    volumes = det_j / 6.0
    inv_jt = np.linalg.inv(j_mat)  # row a-1 gives dN_a / dx for a in {1,2,3}
    grad_n0 = -np.sum(inv_jt, axis=1, keepdims=True)
    grad_n = np.concatenate([grad_n0, inv_jt], axis=1)  # (E, 4, 3)
    centroids = 0.25 * (nodes[tets_fixed[:, 0]] + nodes[tets_fixed[:, 1]] + nodes[tets_fixed[:, 2]] + nodes[tets_fixed[:, 3]])
    return tets_fixed, volumes, grad_n, centroids


def _select_bc_and_load_nodes(
    nodes: np.ndarray,
    load_case: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pick Dirichlet fixed nodes and loaded Neumann nodes + unit force direction."""
    mins = nodes.min(axis=0)
    maxs = nodes.max(axis=0)
    spans = np.maximum(1.0, maxs - mins)
    lc = load_case.lower()

    if lc in {"cantilever_z", "bending_z"}:
        axis, load_dir = 0, np.array([0.0, 0.0, -1.0])
    elif lc in {"tensile_x", "axial_x"}:
        axis, load_dir = 0, np.array([1.0, 0.0, 0.0])
    else:  # compression_z / bearing_z
        axis, load_dir = 2, np.array([0.0, 0.0, -1.0])

    tol = max(0.35, 0.04 * spans[axis])
    fixed_idx = np.where(nodes[:, axis] <= mins[axis] + tol)[0]
    if len(fixed_idx) < 4:
        fixed_idx = np.where(nodes[:, axis] <= mins[axis] + 0.12 * spans[axis])[0]

    load_idx = np.where(nodes[:, axis] >= maxs[axis] - tol)[0]
    if len(load_idx) < 3:
        load_idx = np.where(nodes[:, axis] >= maxs[axis] - 0.12 * spans[axis])[0]

    # Ensure disjoint sets
    fixed_set = set(fixed_idx.tolist())
    load_idx = np.array([i for i in load_idx if i not in fixed_set], dtype=np.int64)
    if len(load_idx) == 0:
        load_idx = np.array([int(np.argmax(nodes[:, axis]))], dtype=np.int64)
    return fixed_idx, load_idx, load_dir


def solve_tet4_elasticity(
    nodes: np.ndarray,
    tets: np.ndarray,
    material_name: str = "Aluminum 6061-T6",
    load_case: str = "cantilever_z",
    force_n: float = 500.0,
) -> Dict[str, Any]:
    """Assemble and solve 3D CST tetrahedral elasticity K u = f via SciPy sparse direct solver."""
    t0 = time.perf_counter()
    phys = get_material_physics(material_name)
    E_mod = phys["youngs_mpa"]
    nu = phys["poisson"]
    yield_mpa = phys["yield_mpa"]

    tets_c, vols, grad_n, centroids = _tet_geometry_and_gradients(nodes, tets)
    E_cnt = len(tets_c)
    N_cnt = len(nodes)
    if E_cnt == 0:
        raise ValueError("Zero valid non-degenerate tetrahedra remain after orientation cleanup.")

    # Isotropic constitutive matrix D (6x6, MPa)
    c0 = E_mod / ((1.0 + nu) * (1.0 - 2.0 * nu))
    D = c0 * np.array([
        [1.0 - nu, nu, nu, 0.0, 0.0, 0.0],
        [nu, 1.0 - nu, nu, 0.0, 0.0, 0.0],
        [nu, nu, 1.0 - nu, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.5 * (1.0 - 2.0 * nu), 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.5 * (1.0 - 2.0 * nu), 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)],
    ], dtype=np.float64)

    # Strain-displacement matrix B (E, 6, 12)
    B = np.zeros((E_cnt, 6, 12), dtype=np.float64)
    for a in range(4):
        nx = grad_n[:, a, 0]
        ny = grad_n[:, a, 1]
        nz = grad_n[:, a, 2]
        c = 3 * a
        B[:, 0, c] = nx
        B[:, 1, c + 1] = ny
        B[:, 2, c + 2] = nz
        B[:, 3, c] = ny
        B[:, 3, c + 1] = nx
        B[:, 4, c + 1] = nz
        B[:, 4, c + 2] = ny
        B[:, 5, c] = nz
        B[:, 5, c + 2] = nx

    # Element stiffness Ke = V * B^T * D * B -> (E, 12, 12)
    DB = np.einsum("ij,ejk->eik", D, B)
    Ke = np.einsum("eji,ejk->eik", B, DB) * vols[:, None, None]

    edofs = np.empty((E_cnt, 12), dtype=np.int64)
    for a in range(4):
        edofs[:, 3 * a] = 3 * tets_c[:, a]
        edofs[:, 3 * a + 1] = 3 * tets_c[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * tets_c[:, a] + 2

    ii = np.repeat(edofs, 12, axis=1).ravel()
    jj = np.tile(edofs, (1, 12)).ravel()
    K = sparse.coo_matrix((Ke.ravel(), (ii, jj)), shape=(3 * N_cnt, 3 * N_cnt)).tocsc()

    fixed_idx, load_idx, load_dir = _select_bc_and_load_nodes(nodes, load_case)
    f = np.zeros(3 * N_cnt, dtype=np.float64)
    per_node_f = (float(force_n) / max(1, len(load_idx))) * load_dir
    for ni in load_idx:
        f[3 * ni : 3 * ni + 3] = per_node_f

    fixed_dofs = np.concatenate([3 * fixed_idx, 3 * fixed_idx + 1, 3 * fixed_idx + 2])
    free_mask = np.ones(3 * N_cnt, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.where(free_mask)[0]

    u = np.zeros(3 * N_cnt, dtype=np.float64)
    u[free_dofs] = spsolve(K[free_dofs][:, free_dofs], f[free_dofs])
    u_vec = u.reshape(N_cnt, 3)
    disp_mag = np.linalg.norm(u_vec, axis=1)

    # Elemental Cauchy stress sigma = D * (B * u_e) -> (E, 6)
    u_e = u[edofs]
    sigma = np.einsum("eij,ej->ei", DB, u_e)
    sx, sy, sz, txy, tyz, tzx = sigma.T
    vm_elem = np.sqrt(
        np.maximum(0.0, 0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2 + 6.0 * (txy ** 2 + tyz ** 2 + tzx ** 2)))
    )
    # Strain energy density per tet (N/mm^2 * mm^3 / 2) for SIMP compliance sensitivity
    eps_e = np.einsum("eij,ej->ei", B, u_e)
    strain_energy_density = 0.5 * np.sum(sigma * eps_e, axis=1)

    # Volume-weighted nodal von Mises smoothing
    nodal_vm = np.zeros(N_cnt, dtype=np.float64)
    nodal_w = np.zeros(N_cnt, dtype=np.float64)
    for a in range(4):
        np.add.at(nodal_vm, tets_c[:, a], vm_elem * vols)
        np.add.at(nodal_w, tets_c[:, a], vols)
    nodal_vm = nodal_vm / np.maximum(1e-12, nodal_w)

    max_vm = float(np.max(vm_elem))
    mean_vm = float(np.sum(vm_elem * vols) / np.sum(vols))
    max_disp = float(np.max(disp_mag))
    fos = float(yield_mpa / max(1e-6, max_vm))
    total_vol_cm3 = float(np.sum(vols) / 1000.0)

    return {
        "mode": "structural",
        "solver_backend": "scipy_cst_tet4",
        "calculix_status": detect_calculix_binary(),
        "element_type": "C3D4 (4-node linear tetrahedron)",
        "material": material_name,
        "load_case": load_case,
        "applied_force_n": float(force_n),
        "node_count": int(N_cnt),
        "tet_count": int(E_cnt),
        "fixed_node_count": int(len(fixed_idx)),
        "loaded_node_count": int(len(load_idx)),
        "mesh_volume_cm3": round(total_vol_cm3, 3),
        "max_von_mises_mpa": round(max_vm, 3),
        "mean_von_mises_mpa": round(mean_vm, 3),
        "max_displacement_mm": round(max_disp, 5),
        "yield_strength_mpa": float(yield_mpa),
        "safety_factor_fos": round(min(999.0, fos), 2),
        "fos_passed": bool(fos >= 1.5),
        "solve_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "nodal_scalar": nodal_vm,
        "nodal_disp": u_vec,
        "elem_scalar": vm_elem,
        "cell_strain_energy": strain_energy_density,
        "cell_centroids": centroids,
        "tets": tets_c,
    }


def solve_tet4_thermal(
    nodes: np.ndarray,
    tets: np.ndarray,
    surface_tris: np.ndarray,
    material_name: str = "Aluminum 6061-T6",
    heat_watts: float = 45.0,
    ambient_c: float = 25.0,
    h_conv_w_m2k: float = 25.0,
) -> Dict[str, Any]:
    """Solve 3D steady-state heat conduction with Robin convective cooling on outer skin."""
    t0 = time.perf_counter()
    phys = get_material_physics(material_name)
    k_w_mmk = phys["k_w_mk"] / 1000.0
    h_w_mm2k = h_conv_w_m2k / 1e6

    tets_c, vols, grad_n, centroids = _tet_geometry_and_gradients(nodes, tets)
    N_cnt = len(nodes)
    E_cnt = len(tets_c)

    # Conductance Ke = k * V * (gradN @ gradN^T) -> (E, 4, 4)
    Ke = k_w_mmk * vols[:, None, None] * np.einsum("eik,ejk->eij", grad_n, grad_n)
    ii = np.repeat(tets_c, 4, axis=1).ravel()
    jj = np.tile(tets_c, (1, 4)).ravel()
    K = sparse.coo_matrix((Ke.ravel(), (ii, jj)), shape=(N_cnt, N_cnt)).tocsc()

    q = np.zeros(N_cnt, dtype=np.float64)
    diag_conv = np.zeros(N_cnt, dtype=np.float64)

    # Surface Robin convection (adds H_conv to K diagonal and H_conv * T_amb to RHS)
    if len(surface_tris) > 0:
        v0 = nodes[surface_tris[:, 0]]
        v1 = nodes[surface_tris[:, 1]]
        v2 = nodes[surface_tris[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        h_tri = (h_w_mm2k * areas) / 3.0
        for a in range(3):
            idx = surface_tris[:, a]
            np.add.at(diag_conv, idx, h_tri)
            np.add.at(q, idx, h_tri * ambient_c)
    else:
        top_idx = np.where(nodes[:, 2] >= nodes[:, 2].max() - 1.0)[0]
        diag_conv[top_idx] += 1.0
        q[top_idx] += ambient_c

    K = K + sparse.diags(diag_conv, format="csc")

    # Heat flux input on base z_min face
    zmin = nodes[:, 2].min()
    zspan = max(1.0, nodes[:, 2].max() - zmin)
    hot_idx = np.where(nodes[:, 2] <= zmin + max(0.35, 0.04 * zspan))[0]
    if len(hot_idx) == 0:
        hot_idx = np.array([int(np.argmin(nodes[:, 2]))], dtype=np.int64)
    q[hot_idx] += float(heat_watts) / len(hot_idx)

    T = spsolve(K, q)
    t_min = float(np.min(T))
    t_max = float(np.max(T))

    return {
        "mode": "thermal",
        "solver_backend": "scipy_cst_tet4",
        "calculix_status": detect_calculix_binary(),
        "material": material_name,
        "heat_input_watts": float(heat_watts),
        "ambient_temp_c": float(ambient_c),
        "h_conv_w_m2k": float(h_conv_w_m2k),
        "thermal_k_w_mk": phys["k_w_mk"],
        "node_count": int(N_cnt),
        "tet_count": int(E_cnt),
        "max_temp_c": round(t_max, 2),
        "min_temp_c": round(t_min, 2),
        "delta_t_c": round(t_max - t_min, 2),
        "solve_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "nodal_scalar": T,
        "cell_centroids": centroids,
        "tets": tets_c,
    }


def export_calculix_inp(
    nodes: np.ndarray,
    tets: np.ndarray,
    material_name: str,
    load_case: str,
    force_n: float,
    out_inp_path: Path,
) -> Path:
    """Export an industry-standard CalculiX (.inp) C3D4 input deck ready for external ccx."""
    phys = get_material_physics(material_name)
    fixed_idx, load_idx, load_dir = _select_bc_and_load_nodes(nodes, load_case)
    per_node_f = (float(force_n) / max(1, len(load_idx))) * load_dir

    lines: List[str] = ["*HEADING", f"SynthaCAD C3D4 FEA Deck ({material_name}, {load_case})", "*NODE"]
    for idx, (x, y, z) in enumerate(nodes, start=1):
        lines.append(f"{idx}, {x:.4f}, {y:.4f}, {z:.4f}")
    lines.append("*ELEMENT, TYPE=C3D4, ELSET=EALL")
    for eidx, (n0, n1, n2, n3) in enumerate(tets, start=1):
        lines.append(f"{eidx}, {n0+1}, {n1+1}, {n2+1}, {n3+1}")
    lines.append(f"*MATERIAL, NAME={material_name.replace(' ', '_')}")
    lines.append("*ELASTIC")
    lines.append(f"{phys['youngs_mpa']:.1f}, {phys['poisson']:.3f}")
    lines.append(f"*SOLID SECTION, ELSET=EALL, MATERIAL={material_name.replace(' ', '_')}")
    lines.append("*BOUNDARY")
    for ni in fixed_idx:
        lines.append(f"{ni+1}, 1, 3, 0.0")
    lines.extend(["*STEP", "*STATIC", "*CLOAD"])
    for ni in load_idx:
        for dof_i, val in enumerate(per_node_f, start=1):
            if abs(val) > 1e-9:
                lines.append(f"{ni+1}, {dof_i}, {val:.4f}")
    lines.extend(["*NODE FILE", "U, S", "*END STEP", ""])

    out_inp_path.parent.mkdir(parents=True, exist_ok=True)
    out_inp_path.write_text("\n".join(lines), encoding="utf-8")
    return out_inp_path


def run_part_fea(
    step_path: Path,
    material_name: str = "Aluminum 6061-T6",
    mode: str = "structural",
    load_case: str = "cantilever_z",
    force_n: float = 500.0,
    heat_watts: float = 45.0,
    mesh_density: str = "medium",
    export_inp: bool = True,
) -> Dict[str, Any]:
    """End-to-end Gmsh Tet4 meshing + FEA solve + HUD rainbow surface colormap export."""
    mesh = mesh_step_to_tet4(step_path, mesh_density=mesh_density)
    nodes = mesh["nodes"]
    tets = mesh["tets"]
    tris = mesh["surface_tris"]

    if mode == "thermal":
        sol = solve_tet4_thermal(nodes, tets, tris, material_name=material_name, heat_watts=heat_watts)
        vmin = sol["min_temp_c"]
        vmax = max(vmin + 0.1, sol["max_temp_c"])
    else:
        sol = solve_tet4_elasticity(nodes, tets, material_name=material_name, load_case=load_case, force_n=force_n)
        vmin = 0.0
        vmax = max(1e-3, sol["max_von_mises_mpa"])

    nodal_scalar = sol["nodal_scalar"]
    node_rgb = _scalar_to_rainbow_rgb(nodal_scalar, vmin, vmax)

    inp_path: Optional[str] = None
    if export_inp and mode != "thermal":
        inp_file = Path(step_path).with_suffix(".inp")
        export_calculix_inp(nodes, tets, material_name, load_case, force_n, inp_file)
        inp_path = str(inp_file)

    # Compact triangle surface mesh + vertex RGB colors for real 3D HUD stress heatmap rendering
    tri_colors: List[List[int]] = []
    if len(tris) > 0:
        tri_scalar = np.mean(nodal_scalar[tris], axis=1)
        tri_rgb = _scalar_to_rainbow_rgb(tri_scalar, vmin, vmax)
        tri_colors = tri_rgb.tolist()

    preview_heatmap_mesh = {
        "part_id": Path(step_path).stem,
        "name": f"FEA {mode.title()} Field",
        "vertices": [[round(float(x), 2), round(float(y), 2), round(float(z), 2)] for x, y, z in nodes],
        "faces": tris.tolist(),
        "face_colors": tri_colors,
        "node_colors": node_rgb.tolist(),
        "scalar_range": [round(float(vmin), 3), round(float(vmax), 3)],
        "scalar_unit": "°C" if mode == "thermal" else "MPa",
    }

    summary = {k: v for k, v in sol.items() if not isinstance(v, np.ndarray)}
    summary["step_path"] = str(step_path)
    summary["calculix_inp_path"] = inp_path
    summary["component_count"] = mesh["component_count"]
    summary["preview_heatmap_mesh"] = preview_heatmap_mesh
    summary["_raw_solution"] = sol
    return summary
