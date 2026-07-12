"""
Hardware Profile Detection
Auto-detects GPU availability and selects the appropriate model config.
Falls back gracefully: GPU → Ollama CPU → Demo Cache.
"""

from __future__ import annotations
import copy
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


def apply_hardware_profile(config: dict, mode: str | None = None) -> dict:
    """
    Merge an auto-detected (or explicitly requested) hardware profile into
    a config/default.yaml-shaped dict, overriding only the keys the
    hardware tier controls (models.qwen_vl, models.qwen25, models.yolo,
    models.yolo_pose, vllm.qwen_vl_url, vllm.qwen25_url,
    perception.use_screener). Everything else — sampling fps, safety
    thresholds, causal-chain windows, RARI paths, agent parameters,
    timeout_seconds — is left exactly as default.yaml specifies.

    This is what lets `python main.py --video x.mp4` pick the right
    backend automatically whether it's run on an A100 via SLURM, a
    laptop with Ollama installed, or a bare CPU box with neither.

    "demo" (hardware.py's tier meaning "cache-replay, zero inference")
    is not a valid target for a *live* pipeline: its URLs are None,
    and passing None as an OpenAI client base_url makes the SDK fall
    back to the real api.openai.com — not what anyone testing locally
    wants. For live runs, "demo" hardware detection is treated as
    "lightweight" instead: point at Ollama's default port, and let the
    graceful-degradation fixes in ReActAgent / SlowTrack / OutputGenerator
    / SelfReflector fall back to the deterministic pipeline if nothing
    is actually listening there.
    """
    hw = get_config(mode)
    resolved_mode = hw["mode"]

    if resolved_mode == "demo":
        hw = {**HARDWARE_CONFIGS["lightweight"], "mode": "demo→lightweight"}
        print("[Hardware] 'demo' tier has no live model endpoints (that tier is "
              "for DemoCacheRunner replay only). Using lightweight/Ollama URLs "
              "for this live run instead — if Ollama isn't running, NOVA will "
              "still complete via the deterministic pipeline + rule-based "
              "templates rather than hang or error out.")

    merged = copy.deepcopy(config)
    merged.setdefault("models", {})
    merged.setdefault("vllm", {})
    merged.setdefault("perception", {})

    merged["models"]["qwen_vl"] = hw["vlm_model"]
    merged["models"]["qwen25"]  = hw["llm_model"]
    merged["models"]["yolo"]    = hw["yolo_det"]
    if hw.get("yolo_pose"):
        merged["models"]["yolo_pose"] = hw["yolo_pose"]
    merged["vllm"]["qwen_vl_url"] = hw["vlm_url"]
    merged["vllm"]["qwen25_url"]  = hw["llm_url"]
    merged["perception"]["use_screener"] = hw["use_screener"]

    print(f"[Hardware] Applied '{resolved_mode}' profile — "
          f"VLM: {hw['vlm_model']} @ {hw['vlm_url']} | "
          f"LLM: {hw['llm_model']} @ {hw['llm_url']} | "
          f"screener: {'on' if hw['use_screener'] else 'off'}")
    return merged