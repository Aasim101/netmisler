"""
Demo Cache Runner
Pre-computed JSON replay with realistic progress simulation.
Zero inference at demo time — runs on any laptop, any hardware.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Callable, Optional


PIPELINE_STAGES = [
    ("Uyarlanabilir temporal örnekleme...",    0.10, 0.7),
    ("Hızlı yol algılama (YOLOv11)...",        0.25, 1.0),
    ("Yavaş yol VLM analizi (Qwen2-VL)...",   0.50, 2.2),
    ("Zamansal sahne grafı oluşturuluyor...",  0.65, 0.6),
    ("Nedensel olay zinciri çıkarılıyor...",   0.75, 0.5),
    ("ReAct ajan akıl yürütüyor...",           0.90, 1.6),
    ("Öz-yansıtmalı doğrulama...",             0.97, 0.7),
    ("Türkçe yapılandırılmış çıktı üretiliyor...", 1.00, 0.4),
]


class DemoCacheRunner:
    """Replays pre-computed NOVA results with realistic stage timing."""

    def __init__(self, cache_dir: str = "cache/"):
        self.cache_dir = Path(cache_dir)
        self._registry = self._load_registry()

    def get_available_demos(self) -> list[dict]:
        return [
            {
                "video_id":     vid,
                "description":  meta["description"],
                "scenario_type": meta.get("scenario_type", "?"),
                "risk_level":   meta.get("risk_level", "?"),
                "duration":     meta.get("duration_seconds", 0),
                "n_events":     meta.get("n_events", 0),
            }
            for vid, meta in self._registry.items()
        ]

    def run(
        self,
        video_id: str,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        fast: bool = False,
    ) -> dict:
        """
        Load cached result and stream with realistic timing.
        progress_callback(stage_name, progress_0_to_1) called at each stage.
        fast=True skips delays (useful for tests).
        """
        result_path = self.cache_dir / f"{video_id}.json"
        if not result_path.exists():
            raise FileNotFoundError(
                f"No cached result for '{video_id}'. "
                f"Run scripts/precompute_demo.py first."
            )

        with open(result_path, encoding="utf-8") as f:
            result = json.load(f)

        for stage_name, progress, delay in PIPELINE_STAGES:
            if progress_callback:
                progress_callback(stage_name, progress)
            if not fast:
                time.sleep(delay)

        return result

    # ── Internal ─────────────────────────────────────────────────────

    def _load_registry(self) -> dict:
        path = self.cache_dir / "registry.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return {}


class DemoCacheBuilder:
    """
    Run on GPU. Saves full NOVA outputs for demo mode.
    Usage: python scripts/precompute_demo.py
    """

    def __init__(self, pipeline, cache_dir: str = "cache/"):
        self.pipeline  = pipeline
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._registry: dict = {}
        self._load_existing_registry()

    def precompute(
        self,
        video_path: str,
        video_id: str,
        description: str,
    ) -> dict:
        print(f"[CacheBuilder] Processing: {video_id}")
        t0     = time.time()
        result = self.pipeline.process(video_path, video_id)
        elapsed = time.time() - t0

        # Save result
        out_path = self.cache_dir / f"{video_id}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        # Update registry
        self._registry[video_id] = {
            "description":        description,
            "scenario_type":      result.get("meta", {}).get("scenario_type", "?"),
            "risk_level":         result.get("risk", {}).get("level", "?"),
            "duration_seconds":   result.get("meta", {}).get("duration_seconds", 0),
            "n_events":           len(result.get("events", [])),
            "processing_time_s":  round(elapsed, 1),
            "cached_at":          time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._save_registry()

        print(
            f"[CacheBuilder] ✓ {video_id}: "
            f"{result.get('risk',{}).get('level','?')} risk, "
            f"{len(result.get('events',[]))} events, "
            f"{elapsed:.1f}s"
        )
        return result

    def _load_existing_registry(self):
        path = self.cache_dir / "registry.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                self._registry = json.load(f)

    def _save_registry(self):
        path = self.cache_dir / "registry.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._registry, f, ensure_ascii=False, indent=2)
