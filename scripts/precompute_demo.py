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
        "video_id":   "1",
        "video_path": "demo_videos/Test1.mp4",
        "description": "",
    },
    {
        "video_id":   "2",
        "video_path": "demo_videos/Test2.mp4",
        "description": "",
    },
    {
        "video_id":   "3",
        "video_path": "demo_videos/Test1.mp4",
        "description": "",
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
