#!/usr/bin/env python3
"""
Pre-compute NOVA outputs for demo mode.
Run on GPU machine before the panel presentation.
"""
import sys, yaml
sys.path.insert(0, ".")

from nova.pipeline import NOVAPipeline
from nova.demo.cache_runner import DemoCacheBuilder

# ── Configure your demo scenarios here ────────────────────────────────
DEMO_SCENARIOS = [
    {
        "video_id":   "senaryo_01_atolye_kazasi",
        "video_path": "demo_videos/atolye_forklift.mp4",
        "description": "Atölye alanında forklift-yaya çarpışması",
    },
    {
        "video_id":   "senaryo_02_guvenlik_ihlali",
        "video_path": "demo_videos/guvenlik_ihlali.mp4",
        "description": "Kısıtlı bölgeye yetkisiz personel girişi",
    },
    {
        "video_id":   "senaryo_03_normal_operasyon",
        "video_path": "demo_videos/normal_operasyon.mp4",
        "description": "Normal iş operasyonu — düşük risk kontrolü",
    },
]


def main():
    with open("config/default.yaml") as f:
        config = yaml.safe_load(f)

    pipeline = NOVAPipeline(config)
    builder  = DemoCacheBuilder(pipeline, cache_dir="cache/")

    for s in DEMO_SCENARIOS:
        try:
            result = builder.precompute(
                video_path=s["video_path"],
                video_id=s["video_id"],
                description=s["description"],
            )
            print(f"  ✓ {s['video_id']}: {result['risk']['level']} risk, "
                  f"{len(result['events'])} events")
        except Exception as exc:
            print(f"  ✗ {s['video_id']}: {exc}")

    print("\n[✓] Demo cache ready at cache/")
    print("[→] Copy cache/ to your panel laptop and run:")
    print("    NOVA_MODE=demo python ui/dashboard.py")


if __name__ == "__main__":
    main()
