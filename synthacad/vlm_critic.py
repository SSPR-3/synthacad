"""Local Ollama VLM/LLM intent parser and 4-angle screenshot self-critic."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from .config import DEFAULT_CODER_MODEL, DEFAULT_TEXT_MODEL, DEFAULT_VLM_MODEL, resolve_ollama_base_url


async def check_ollama_health(timeout: float = 2.5) -> Dict[str, Any]:
    """Probe live Ollama daemon and report available models without masking failures."""
    base_url = resolve_ollama_base_url()
    tags_url = f"{base_url}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(tags_url)
            if resp.status_code == 200:
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                return {
                    "status": "ONLINE",
                    "base_url": base_url,
                    "vlm_model": DEFAULT_VLM_MODEL,
                    "text_model": DEFAULT_TEXT_MODEL,
                    "coder_model": DEFAULT_CODER_MODEL,
                    "vlm_ready": any(DEFAULT_VLM_MODEL in m for m in models),
                    "text_ready": any(DEFAULT_TEXT_MODEL in m for m in models),
                    "coder_ready": any(DEFAULT_CODER_MODEL in m for m in models),
                    "models": models,
                }
            return {
                "status": "ERROR",
                "base_url": base_url,
                "http_status": resp.status_code,
                "error": resp.text[:300],
            }
    except Exception as exc:
        return {
            "status": "OFFLINE",
            "base_url": base_url,
            "error": f"{type(exc).__name__}: {exc}",
        }


CRITIC_SYSTEM_PROMPT = """You are a senior mechanical CAD quality inspector.
Given the user's design specification and 1 to 4 rendered views of the generated 3D CAD assembly,
verify geometric fidelity (missing parts, floating geometry, blocked holes, wrong story/door count, wrong bolt count).
Respond ONLY with valid raw JSON:
{
  "passed": true or false,
  "confidence": 0.0 to 1.0,
  "summary": "short 1-sentence visual verdict",
  "defects": ["list of specific visual/geometric defects if any"],
  "suggested_param_patches": {"param_name": numeric_or_bool_value}
}"""


async def critique_viewport_images(
    design_prompt: str,
    image_paths: List[Path],
    model: Optional[str] = None,
    timeout_s: float = 90.0,
) -> Dict[str, Any]:
    """Run local qwen2.5vl:7b visual inspection over 1-4 viewport PNG screenshots."""
    encoded_images: List[str] = []
    valid_paths: List[str] = []
    try:
        from PIL import Image
        import io as _io
    except Exception:
        Image = None
        _io = None
    for p in image_paths[:4]:
        if p.exists() and p.is_file():
            if Image is not None and _io is not None:
                try:
                    with Image.open(p) as im:
                        im_copy = im.convert("RGB")
                        im_copy.thumbnail((512, 384))
                        buf = _io.BytesIO()
                        im_copy.save(buf, format="JPEG", quality=82)
                        encoded_images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
                        valid_paths.append(str(p))
                        continue
                except Exception:
                    pass
            encoded_images.append(base64.b64encode(p.read_bytes()).decode("ascii"))
            valid_paths.append(str(p))

    if not encoded_images:
        return {
            "success": False,
            "error": "No valid screenshot files provided for VLM visual inspection.",
            "checked_files": [],
        }

    base_url = resolve_ollama_base_url()
    target_model = model or DEFAULT_VLM_MODEL
    payload = {
        "model": target_model,
        "messages": [
            {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Design specification: {design_prompt}\nInspect these {len(encoded_images)} view(s).",
                "images": encoded_images,
            },
        ],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 350, "num_ctx": 8192},
    }

    try:
        timeout_cfg = httpx.Timeout(timeout_s, connect=5.0)
        async with httpx.AsyncClient(timeout=timeout_cfg) as client:
            resp = await client.post(f"{base_url}/api/chat", json=payload)
            if resp.status_code != 200:
                return {
                    "success": False,
                    "base_url": base_url,
                    "model": target_model,
                    "error": f"HTTP {resp.status_code}: {resp.text[:300]}",
                }
            content = resp.json().get("message", {}).get("content", "{}")
            parsed = json.loads(content)
            return {
                "success": True,
                "base_url": base_url,
                "model": target_model,
                "checked_files": valid_paths,
                "verdict": parsed,
            }
    except Exception as exc:
        return {
            "success": False,
            "base_url": base_url,
            "model": target_model,
            "error": f"{type(exc).__name__}: {exc}",
        }
