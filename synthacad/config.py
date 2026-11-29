"""Runtime configuration and endpoint discovery for SynthaCAD v3."""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import List, Tuple

REPO_DIR: Path = Path(__file__).resolve().parent.parent
EXPORTS_DIR: Path = REPO_DIR / "exports"
SCREENSHOTS_DIR: Path = REPO_DIR / "screenshots"

# Ensure local output folders exist inside workspace
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

AL_6061_DENSITY_G_CM3: float = 2.70
STEEL_A36_DENSITY_G_CM3: float = 7.85
TI_6AL4V_DENSITY_G_CM3: float = 4.43

MATERIAL_CATALOG = {
    "Aluminum 6061-T6": {
        "density_g_cm3": 2.70,
        "youngs_gpa": 68.9,
        "yield_mpa": 276.0,
        "fusion_appearance": "Aluminum - Anodized Glossy (Blue)",
        "color_rgb": [180, 200, 220],
    },
    "Structural Steel A36": {
        "density_g_cm3": 7.85,
        "youngs_gpa": 200.0,
        "yield_mpa": 250.0,
        "fusion_appearance": "Steel - Satin",
        "color_rgb": [140, 145, 152],
    },
    "Titanium Ti-6Al-4V": {
        "density_g_cm3": 4.43,
        "youngs_gpa": 113.8,
        "yield_mpa": 880.0,
        "fusion_appearance": "Titanium - Polished",
        "color_rgb": [195, 192, 185],
    },
    "Copper C110": {
        "density_g_cm3": 8.96,
        "youngs_gpa": 117.0,
        "yield_mpa": 210.0,
        "fusion_appearance": "Copper - Polished",
        "color_rgb": [205, 127, 90],
    },
    "Architectural Concrete": {
        "density_g_cm3": 2.40,
        "youngs_gpa": 30.0,
        "yield_mpa": 35.0,
        "fusion_appearance": "Concrete - Cast-In-Place",
        "color_rgb": [185, 185, 180],
    },
    "Architectural Glass": {
        "density_g_cm3": 2.50,
        "youngs_gpa": 70.0,
        "yield_mpa": 50.0,
        "fusion_appearance": "Glass - Light Color (Blue)",
        "color_rgb": [130, 195, 235],
    },
    "Matte Rubber": {
        "density_g_cm3": 1.15,
        "youngs_gpa": 0.05,
        "yield_mpa": 15.0,
        "fusion_appearance": "Rubber - Soft",
        "color_rgb": [38, 40, 44],
    },
}

FUSION_DEFAULT_HOST: str = os.environ.get("SYNTHACAD_FUSION_HOST", "127.0.0.1")
FUSION_DEFAULT_PORT: int = int(os.environ.get("SYNTHACAD_FUSION_PORT", "9876"))

DEFAULT_VLM_MODEL: str = os.environ.get("SYNTHACAD_VLM_MODEL", "qwen2.5vl:7b")
DEFAULT_TEXT_MODEL: str = os.environ.get("SYNTHACAD_TEXT_MODEL", "qwen2.5:7b")
DEFAULT_CODER_MODEL: str = os.environ.get("SYNTHACAD_CODER_MODEL", "qwen2.5-coder:7b")


def resolve_ollama_base_url() -> str:
    """Resolve active Ollama HTTP base URL from OLLAMA_HOST or live port probe (:11435, :11434)."""
    env_host = os.environ.get("OLLAMA_HOST", "").strip()
    candidates: List[Tuple[str, int]] = []
    if env_host:
        cleaned = env_host.replace("http://", "").replace("https://", "").split("/")[0]
        if ":" in cleaned:
            h, p_str = cleaned.rsplit(":", 1)
            try:
                candidates.append((h or "127.0.0.1", int(p_str)))
            except ValueError:
                pass
        else:
            candidates.append((cleaned, 11434))

    for fallback in [("127.0.0.1", 11435), ("127.0.0.1", 11434)]:
        if fallback not in candidates:
            candidates.append(fallback)

    for host, port in candidates:
        try:
            with socket.create_connection((host, port), timeout=0.35):
                return f"http://{host}:{port}"
        except OSError:
            continue

    first_h, first_p = candidates[0]
    return f"http://{first_h}:{first_p}"
