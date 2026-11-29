"""Conversational Macro-Object Intent & Diff Parser (Ollama qwen2.5:7b + Deterministic Fallback)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

import httpx

from .config import DEFAULT_TEXT_MODEL, resolve_ollama_base_url


def parse_macro_diff_deterministic(prompt: str, current_macro_id: Optional[str] = None, current_drivers: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Fast, zero-timeout deterministic parser for macro-object prompts and conversational edits."""
    p = prompt.lower().strip()
    drivers = dict(current_drivers or {})

    # 1. Detect macro_id
    macro_id = current_macro_id or "macro_house"
    if any(k in p for k in ["house", "home", "building", "villa", "floor", "story", "storey", "roof", "door", "balcony"]):
        macro_id = "macro_house"
    elif any(k in p for k in ["car", "sedan", "coupe", "suv", "vehicle", "spoiler", "wheelbase", "automobile"]):
        macro_id = "macro_car"
    elif any(k in p for k in ["bike", "motorcycle", "motorbike", "bicycle", "cruiser", "fork", "rake", "handlebar"]):
        macro_id = "macro_bike"

    # 2. Extract domain-specific deltas
    if macro_id == "macro_house":
        m_st = re.search(r"\b(\d+)\s*[- ]?(?:story|stories|storey|storeys|floor|floors)\b", p)
        if m_st:
            drivers["stories"] = max(1, min(4, int(m_st.group(1))))
        elif "two story" in p or "two-story" in p or "double story" in p:
            drivers["stories"] = 2
        elif "three story" in p or "three-story" in p:
            drivers["stories"] = 3
        elif "single story" in p or "one story" in p:
            drivers["stories"] = 1

        if "back door" in p or "rear door" in p or "front and back door" in p:
            drivers["back_door"] = not ("no back door" in p or "remove back door" in p)
        if "front door" in p:
            drivers["front_door"] = not ("no front door" in p)
        if "gable" in p or "pitched" in p or "sloped" in p:
            drivers["roof_style"] = "gable"
        elif "hip" in p or "pyramid" in p:
            drivers["roof_style"] = "hip"
        elif "flat roof" in p or "parapet" in p:
            drivers["roof_style"] = "flat"
        if "balcony" in p:
            drivers["balcony"] = not ("no balcony" in p or "remove balcony" in p)
        if "pillar" in p or "porch" in p:
            drivers["porch_pillars"] = not ("no porch" in p or "no pillars" in p)
        m_w = re.search(r"\b(\d+(?:\.\d+)?)\s*m\s*wide\b", p)
        if m_w:
            drivers["width_m"] = max(6.0, min(16.0, float(m_w.group(1))))
        m_win = re.search(r"\b(\d+)\s*windows?\b", p)
        if m_win:
            drivers["windows_per_wall"] = max(0, min(4, int(m_win.group(1))))

    elif macro_id == "macro_car":
        if "coupe" in p:
            drivers["body_style"] = "coupe"
        elif "suv" in p or "truck" in p:
            drivers["body_style"] = "suv"
        elif "sedan" in p:
            drivers["body_style"] = "sedan"
        if "spoiler" in p or "wing" in p:
            drivers["rear_spoiler"] = not ("no spoiler" in p or "remove spoiler" in p)
        m_sp = re.search(r"\b(\d+)\s*[- ]?spoke\b", p)
        if m_sp:
            drivers["spoke_count"] = max(3, min(10, int(m_sp.group(1))))
        m_wb = re.search(r"\b(\d{4})\s*mm\s*wheelbase\b", p)
        if m_wb:
            drivers["wheelbase_mm"] = max(2200.0, min(3200.0, float(m_wb.group(1))))

    elif macro_id == "macro_bike":
        if "cruiser" in p:
            drivers["bike_type"] = "cruiser"
        elif "bicycle" in p or "road bike" in p:
            drivers["bike_type"] = "road_bicycle"
        elif "sport" in p:
            drivers["bike_type"] = "sport_moto"
        m_rk = re.search(r"\b(\d+)\s*(?:deg|°)?\s*rake\b", p)
        if m_rk:
            drivers["rake_angle_deg"] = max(18.0, min(38.0, float(m_rk.group(1))))

    return {
        "macro_id": macro_id,
        "driver_patches": drivers,
        "source": "Deterministic Macro Parser",
    }


MACRO_DIFF_PROMPT = """Convert the user's CAD edit request into a compact JSON diff.
Choose macro_id: "macro_house", "macro_car", or "macro_bike".
Return ONLY raw JSON:
{"macro_id": "...", "driver_patches": { ... }}
House keys: stories (1-4), width_m (6-16), depth_m (5-12), roof_style ("gable"|"hip"|"flat"), front_door (bool), back_door (bool), windows_per_wall (0-4), balcony (bool), porch_pillars (bool).
Car keys: body_style ("sedan"|"coupe"|"suv"), wheelbase_mm (2200-3200), ground_clearance_mm (110-260), spoke_count (3-10), rear_spoiler (bool).
Bike keys: bike_type ("sport_moto"|"cruiser"|"road_bicycle"), wheelbase_mm (1100-1750), rake_angle_deg (18-38)."""


async def parse_macro_conversation(
    prompt: str,
    current_macro_id: Optional[str] = None,
    current_drivers: Optional[Dict[str, Any]] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Merge local Ollama qwen2.5:7b conversational delta with deterministic safety parsing."""
    det = parse_macro_diff_deterministic(prompt, current_macro_id=current_macro_id, current_drivers=current_drivers)
    if not use_llm:
        return det

    base_url = resolve_ollama_base_url()
    payload = {
        "model": DEFAULT_TEXT_MODEL,
        "messages": [
            {"role": "system", "content": MACRO_DIFF_PROMPT},
            {"role": "user", "content": f"Current macro={current_macro_id}, state={json.dumps(current_drivers or {})}. Request: {prompt}"},
        ],
        "format": "json",
        "stream": False,
        "options": {"num_predict": 140, "temperature": 0.1},
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=3.0)) as client:
            resp = await client.post(f"{base_url}/api/chat", json=payload)
            if resp.status_code == 200:
                parsed = json.loads(resp.json().get("message", {}).get("content", "{}"))
                mid = parsed.get("macro_id", det["macro_id"])
                if mid not in {"macro_house", "macro_car", "macro_bike"}:
                    mid = det["macro_id"]
                merged = dict(current_drivers or {})
                if isinstance(parsed.get("driver_patches"), dict):
                    merged.update(parsed["driver_patches"])
                merged.update(det["driver_patches"])
                return {
                    "macro_id": mid,
                    "driver_patches": merged,
                    "source": f"Local Ollama ({DEFAULT_TEXT_MODEL}) + Guardrails",
                }
    except Exception:
        pass
    return det
