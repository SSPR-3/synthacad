"""Aerodynamics, NACA 4-Digit Airfoil Geometry & Propulsion Physics Solver."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple


def isa_atmosphere(altitude_m: float = 0.0) -> Dict[str, float]:
    """Compute US Standard Atmosphere 1976 properties up to 11,000 m."""
    h = max(0.0, min(11000.0, float(altitude_m)))
    t0 = 288.15
    p0 = 101325.0
    lapse = 0.0065
    g = 9.80665
    r_gas = 287.058

    temp_k = t0 - lapse * h
    pressure_pa = p0 * ((temp_k / t0) ** (g / (r_gas * lapse)))
    rho = pressure_pa / (r_gas * temp_k)
    # Sutherland dynamic viscosity (Pa*s)
    mu = 1.458e-6 * (temp_k ** 1.5) / (temp_k + 110.4)
    speed_of_sound = math.sqrt(1.4 * r_gas * temp_k)
    return {
        "altitude_m": round(h, 1),
        "temperature_k": round(temp_k, 2),
        "pressure_pa": round(pressure_pa, 1),
        "density_kg_m3": round(rho, 4),
        "viscosity_pa_s": mu,
        "speed_of_sound_ms": round(speed_of_sound, 2),
    }


def parse_naca4(naca_code: str = "2412") -> Tuple[float, float, float, str]:
    """Parse a 4-digit NACA airfoil designation into (m, p, t, clean_code)."""
    digits = "".join(ch for ch in str(naca_code) if ch.isdigit())
    if len(digits) != 4:
        digits = "2412"
    m = int(digits[0]) / 100.0
    p = int(digits[1]) / 10.0
    t = max(0.04, min(0.30, int(digits[2:]) / 100.0))
    return m, p, t, digits


def naca4_coordinates(
    naca_code: str = "2412",
    chord_mm: float = 120.0,
    num_pts: int = 28,
    center_chord: bool = True,
) -> List[Tuple[float, float]]:
    """
    Generate closed (x, y) airfoil contour coordinates in mm using exact NACA 4-digit equations
    with cosine clustering at leading and trailing edges.
    """
    m, p, t, _ = parse_naca4(naca_code)
    n = max(12, int(num_pts))
    upper: List[Tuple[float, float]] = []
    lower: List[Tuple[float, float]] = []
    x_shift = -0.5 * chord_mm if center_chord else 0.0

    for i in range(n + 1):
        beta = math.pi * i / n
        xc = 0.5 * (1.0 - math.cos(beta))

        # Standard closed trailing-edge NACA thickness polynomial (-0.1036 keeps TE watertight)
        yt = 5.0 * t * (
            0.2969 * math.sqrt(max(0.0, xc))
            - 0.1260 * xc
            - 0.3516 * (xc ** 2)
            + 0.2843 * (xc ** 3)
            - 0.1036 * (xc ** 4)
        )

        if m > 0.0 and 0.0 < p < 1.0:
            if xc < p:
                yc = (m / (p ** 2)) * (2.0 * p * xc - xc ** 2)
                dyc = (2.0 * m / (p ** 2)) * (p - xc)
            else:
                yc = (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc ** 2)
                dyc = (2.0 * m / ((1.0 - p) ** 2)) * (p - xc)
            theta = math.atan(dyc)
        else:
            yc = 0.0
            theta = 0.0

        xu = (xc - yt * math.sin(theta)) * chord_mm + x_shift
        yu = (yc + yt * math.cos(theta)) * chord_mm
        xl = (xc + yt * math.sin(theta)) * chord_mm + x_shift
        yl = (yc - yt * math.cos(theta)) * chord_mm

        upper.append((round(xu, 4), round(yu, 4)))
        lower.append((round(xl, 4), round(yl, 4)))

    # Walk from TE -> LE along upper, then LE -> TE along lower (avoiding duplicate endpoints)
    contour = list(reversed(upper)) + lower[1:-1]
    return contour


def compute_wing_aerodynamics(
    naca_code: str = "2412",
    wingspan_mm: float = 1200.0,
    root_chord_mm: float = 220.0,
    tip_chord_mm: float = 130.0,
    sweep_deg: float = 10.0,
    airspeed_ms: float = 26.0,
    altitude_m: float = 500.0,
    aoa_deg: float = 5.0,
    aircraft_mass_kg: float = 4.5,
) -> Dict[str, Any]:
    """
    Prandtl lifting-line finite-wing aerodynamics & structural bending moment solver.
    Returns aerodynamic coefficients (CL, CD, L/D), forces, Re, stall speed, CP, and spar sizing.
    """
    m, p, t, clean_naca = parse_naca4(naca_code)
    atm = isa_atmosphere(altitude_m)
    rho = atm["density_kg_m3"]
    mu = atm["viscosity_pa_s"]
    a_sound = atm["speed_of_sound_ms"]

    b_m = max(0.15, float(wingspan_mm) / 1000.0)
    cr_m = max(0.04, float(root_chord_mm) / 1000.0)
    ct_m = max(0.02, min(cr_m, float(tip_chord_mm) / 1000.0))
    lam = ct_m / cr_m
    area_m2 = 0.5 * (cr_m + ct_m) * b_m
    ar = (b_m ** 2) / area_m2
    mac_m = (2.0 / 3.0) * cr_m * ((1.0 + lam + lam ** 2) / (1.0 + lam))

    v_ms = max(2.0, float(airspeed_ms))
    mach = v_ms / a_sound
    re = (rho * v_ms * mac_m) / max(1e-9, mu)

    # Zero-lift AoA (camber approximation: ~ -110 deg * camber)
    alpha_l0_deg = -110.0 * m * (0.85 if p > 0 else 0.0)
    alpha_eff_rad = math.radians(float(aoa_deg) - alpha_l0_deg)

    # Oswald efficiency (Raymer empirical straight/moderately swept wing)
    sweep_rad = math.radians(max(0.0, min(55.0, float(sweep_deg))))
    e_oswald = max(0.62, min(0.92, (1.78 * (1.0 - 0.045 * (ar ** 0.68)) - 0.64) * math.cos(sweep_rad * 0.5)))

    # Prandtl 3D lift slope with Prandtl-Glauert compressibility & sweep cosine correction
    beta_pg = math.sqrt(max(0.15, 1.0 - min(0.85, mach) ** 2))
    a0_2d = (2.0 * math.pi * math.cos(sweep_rad)) / beta_pg
    a_3d = a0_2d / (1.0 + a0_2d / (math.pi * ar * e_oswald))

    cl_max = 1.28 + 1.6 * m + 0.4 * (t - 0.12)
    cl = max(-1.2, min(cl_max, a_3d * alpha_eff_rad))

    # Parasitic drag (turbulent flat-plate Cf + thickness form factor + interference)
    cf = 0.074 / (max(1e4, re) ** 0.2)
    ff = 1.0 + 2.0 * t + 60.0 * (t ** 4)
    cd0 = 2.0 * cf * ff * 1.12  # both upper & lower surfaces + wing-body interference
    cdi = (cl ** 2) / (math.pi * ar * e_oswald)
    cd = cd0 + cdi
    ld_ratio = cl / max(1e-5, cd)

    q_pa = 0.5 * rho * (v_ms ** 2)
    lift_n = q_pa * area_m2 * cl
    drag_n = q_pa * area_m2 * cd

    weight_n = max(0.5, float(aircraft_mass_kg)) * 9.80665
    v_stall_ms = math.sqrt((2.0 * weight_n) / (rho * area_m2 * max(0.5, cl_max)))
    wing_loading_n_m2 = weight_n / area_m2

    # Quarter-chord aerodynamic center + camber CP shift
    x_cp_frac = 0.25 + (0.04 * m / max(0.1, abs(cl))) if abs(cl) > 0.1 else 0.25
    x_cp_frac = max(0.22, min(0.45, x_cp_frac))

    # Root bending moment (elliptical lift centroid ~ 0.424 * half-span) & Aluminum 6061 tubular spar sizing
    half_span_m = b_m / 2.0
    root_bending_nm = (0.5 * abs(lift_n)) * (0.424 * half_span_m)
    allowable_stress_pa = (276.0e6) / 2.0  # FOS >= 2.0 for Al 6061-T6
    req_section_mod_m3 = root_bending_nm / allowable_stress_pa
    # Approximate solid/thick tube d ~ (32 * S / pi)^(1/3)
    rec_spar_mm = max(6.0, min(28.0, ((32.0 * req_section_mod_m3 / math.pi) ** (1.0 / 3.0)) * 1000.0 * 1.35))

    return {
        "naca_code": clean_naca,
        "atmosphere": atm,
        "wing_area_m2": round(area_m2, 4),
        "aspect_ratio": round(ar, 2),
        "taper_ratio": round(lam, 3),
        "mac_mm": round(mac_m * 1000.0, 2),
        "reynolds_number": round(re, 0),
        "mach_number": round(mach, 4),
        "oswald_efficiency": round(e_oswald, 3),
        "cl": round(cl, 4),
        "cl_max": round(cl_max, 3),
        "cd0": round(cd0, 5),
        "cdi": round(cdi, 5),
        "cd": round(cd, 5),
        "lift_to_drag": round(ld_ratio, 2),
        "dynamic_pressure_pa": round(q_pa, 2),
        "lift_n": round(lift_n, 2),
        "drag_n": round(drag_n, 2),
        "stall_speed_ms": round(v_stall_ms, 2),
        "wing_loading_n_m2": round(wing_loading_n_m2, 2),
        "center_of_pressure_chord_frac": round(x_cp_frac, 3),
        "root_bending_moment_nm": round(root_bending_nm, 2),
        "recommended_spar_mm": round(rec_spar_mm, 1),
        "fea_coupled_force_n": round(max(120.0, abs(lift_n)), 1),
    }


def compute_propulsor_physics(
    rotor_diameter_mm: float = 160.0,
    hub_diameter_mm: float = 38.0,
    blade_count: int = 5,
    pitch_angle_deg: float = 24.0,
    rpm: float = 9500.0,
    altitude_m: float = 0.0,
    flight_speed_ms: float = 18.0,
) -> Dict[str, Any]:
    """Momentum + blade-element physics estimator for a ducted fan / propeller propulsor."""
    atm = isa_atmosphere(altitude_m)
    rho = atm["density_kg_m3"]
    r_outer_m = max(0.03, float(rotor_diameter_mm) / 2000.0)
    r_hub_m = min(r_outer_m * 0.5, float(hub_diameter_mm) / 2000.0)
    disk_area_m2 = math.pi * (r_outer_m ** 2 - r_hub_m ** 2)

    omega = (2.0 * math.pi * max(500.0, float(rpm))) / 60.0
    v_tip_ms = omega * r_outer_m
    mach_tip = v_tip_ms / atm["speed_of_sound_ms"]

    # Effective pitch velocity & induced thrust via actuator disk momentum theory
    pitch_rad = math.radians(max(8.0, min(50.0, float(pitch_angle_deg))))
    r_eff = 0.75 * r_outer_m
    v_pitch = omega * r_eff * math.tan(pitch_rad)
    v0 = max(0.0, float(flight_speed_ms))
    v_exit = max(v0 + 2.0, v_pitch * 0.72)
    mass_flow_kg_s = rho * disk_area_m2 * (0.5 * (v0 + v_exit))
    thrust_n = mass_flow_kg_s * (v_exit - v0)
    delta_p_pa = thrust_n / max(1e-5, disk_area_m2)
    ideal_power_w = 0.5 * mass_flow_kg_s * (v_exit ** 2 - v0 ** 2)
    shaft_power_w = ideal_power_w / 0.78
    prop_eff = (thrust_n * max(1.0, v0)) / max(1.0, shaft_power_w) if v0 > 0 else 0.0

    return {
        "atmosphere": atm,
        "disk_area_cm2": round(disk_area_m2 * 1e4, 2),
        "rpm": round(float(rpm), 0),
        "tip_speed_ms": round(v_tip_ms, 2),
        "tip_mach": round(mach_tip, 3),
        "mass_flow_kg_s": round(mass_flow_kg_s, 3),
        "thrust_n": round(thrust_n, 2),
        "static_pressure_rise_pa": round(delta_p_pa, 1),
        "shaft_power_w": round(shaft_power_w, 1),
        "propulsive_efficiency": round(min(0.88, prop_eff), 3),
        "fea_coupled_force_n": round(max(150.0, thrust_n * max(2, int(blade_count))), 1),
    }


def compute_rocket_aerodynamics(
    body_dia_mm: float = 80.0,
    body_length_mm: float = 520.0,
    nose_length_mm: float = 160.0,
    fin_count: int = 4,
    fin_span_mm: float = 65.0,
    fin_root_chord_mm: float = 110.0,
    chamber_pressure_bar: float = 35.0,
    throat_dia_mm: float = 18.0,
    exit_dia_mm: float = 42.0,
    velocity_ms: float = 180.0,
    altitude_m: float = 1000.0,
    total_mass_kg: float = 4.2,
) -> Dict[str, Any]:
    """Barrowman static stability (CP/CG calibers), aerodynamic drag, and De Laval nozzle thrust."""
    atm = isa_atmosphere(altitude_m)
    rho = atm["density_kg_m3"]
    d = max(20.0, float(body_dia_mm))
    l_n = max(20.0, float(nose_length_mm))
    l_b = max(80.0, float(body_length_mm))
    n_f = max(3, min(6, int(fin_count)))
    s_f = max(15.0, float(fin_span_mm))
    c_r = max(30.0, float(fin_root_chord_mm))
    c_t = c_r * 0.45

    # Barrowman CP measured from nose tip (mm)
    cn_nose = 2.0
    x_cp_nose = 0.466 * l_n  # ogive nose

    r_body = d / 2.0
    k_fb = 1.0 + r_body / (s_f + r_body)
    mid_chord_len = math.hypot(s_f, 0.25 * (c_r - c_t))
    cn_fins = k_fb * (4.0 * n_f * ((s_f / d) ** 2)) / (1.0 + math.sqrt(1.0 + ((2.0 * mid_chord_len) / (c_r + c_t)) ** 2))
    x_f = l_n + l_b - c_r
    sweep_tip = c_r - c_t
    x_cp_fins = x_f + (sweep_tip / 3.0) * ((c_r + 2.0 * c_t) / (c_r + c_t)) + (1.0 / 6.0) * (c_r + c_t - (c_r * c_t) / (c_r + c_t))

    cn_total = cn_nose + cn_fins
    x_cp_mm = (cn_nose * x_cp_nose + cn_fins * x_cp_fins) / max(1e-6, cn_total)
    # Estimate CG around 52% of vehicle length from nose tip
    x_cg_mm = 0.52 * (l_n + l_b)
    stability_calibers = (x_cp_mm - x_cg_mm) / d

    # Aerodynamic drag
    ref_area_m2 = math.pi * ((d / 2000.0) ** 2)
    fineness = (l_n + l_b) / d
    cd_base = 0.22 + 0.04 * n_f + max(0.0, (6.0 - fineness) * 0.025)
    q_pa = 0.5 * rho * (float(velocity_ms) ** 2)
    drag_n = q_pa * ref_area_m2 * cd_base

    # De Laval nozzle thrust estimate (Cf ~ 1.45 - 1.65)
    a_throat_m2 = math.pi * ((float(throat_dia_mm) / 2000.0) ** 2)
    expansion_ratio = (float(exit_dia_mm) / max(1.0, float(throat_dia_mm))) ** 2
    p_ch_pa = float(chamber_pressure_bar) * 1e5
    cf_nozzle = min(1.75, 1.32 + 0.08 * math.log(max(1.5, expansion_ratio)))
    thrust_n = cf_nozzle * p_ch_pa * a_throat_m2
    twr = thrust_n / (max(0.5, float(total_mass_kg)) * 9.80665)

    return {
        "atmosphere": atm,
        "mach_number": round(float(velocity_ms) / atm["speed_of_sound_ms"], 3),
        "x_cp_from_nose_mm": round(x_cp_mm, 1),
        "x_cg_from_nose_mm": round(x_cg_mm, 1),
        "stability_margin_calibers": round(stability_calibers, 2),
        "statically_stable": stability_calibers >= 1.0,
        "cd": round(cd_base, 3),
        "drag_n": round(drag_n, 2),
        "nozzle_expansion_ratio": round(expansion_ratio, 2),
        "thrust_n": round(thrust_n, 1),
        "thrust_to_weight_ratio": round(twr, 2),
        "fea_coupled_force_n": round(max(200.0, thrust_n), 1),
    }
