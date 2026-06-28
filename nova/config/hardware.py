"""
Hardware Profile Detection
Auto-detects GPU availability and selects the appropriate model config.
Falls back gracefully: GPU → Ollama CPU → Demo Cache.
"""

from __future__ import annotations
import subprocess
import os


def detect_hardware() -> str:
    """
    Returns: 'full' | 'medium' | 'lightweight' | 'demo'
    """
    env_mode = os.environ.get("NOVA_MODE", "").strip().lower()
    if env_mode in ("full", "medium", "lightweight", "demo"):
        return env_mode

    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            if vram_gb >= 20:
                return "full"
            elif vram_gb >= 10:
                return "medium"
            else:
                return "lightweight"
    except ImportError:
        pass

    if _ollama_available():
        return "lightweight"

    return "demo"


def _ollama_available() -> bool:
    try:
        r = subprocess.run(["ollama", "list"], capture_output=True, timeout=3)
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


HARDWARE_CONFIGS: dict[str, dict] = {

    "full": {
        "vlm_url":    "http://localhost:8100/v1",
        "vlm_model":  "qwen2-vl-7b",
        "llm_url":    "http://localhost:8101/v1",
        "llm_model":  "qwen25-7b",
        "yolo_det":   "yolo11x.pt",
        "yolo_pose":  "yolo11x-pose.pt",
        "use_screener": True,
        "description": "Full GPU — RTX 3090 / 4090 / A100",
    },

    "medium": {
        "vlm_url":    "http://localhost:8100/v1",
        "vlm_model":  "qwen2-vl-7b-awq",
        "llm_url":    "http://localhost:8101/v1",
        "llm_model":  "qwen25-7b-awq",
        "yolo_det":   "yolo11l.pt",
        "yolo_pose":  "yolo11l-pose.pt",
        "use_screener": True,
        "description": "Medium GPU (10-16GB) — AWQ quantized",
    },

    "lightweight": {
        "vlm_url":    "http://localhost:11434/v1",
        "vlm_model":  "llava:7b",
        "llm_url":    "http://localhost:11434/v1",
        "llm_model":  "qwen2.5:7b",
        "yolo_det":   "yolo11m.pt",
        "yolo_pose":  "yolo11m-pose.pt",
        "use_screener": False,
        "description": "CPU + Ollama — laptop, no GPU",
    },

    "demo": {
        "vlm_url":    None,
        "vlm_model":  None,
        "llm_url":    None,
        "llm_model":  None,
        "yolo_det":   "yolo11n.pt",
        "yolo_pose":  None,
        "use_screener": False,
        "description": "Demo cache mode — zero inference",
    },
}


def get_config(mode: str | None = None) -> dict:
    if mode is None:
        mode = detect_hardware()
    cfg = HARDWARE_CONFIGS.get(mode, HARDWARE_CONFIGS["demo"])
    print(f"[Hardware] Mode: {mode} — {cfg['description']}")
    return {**cfg, "mode": mode}
