#!/usr/bin/env python3
"""
Pre-compute NOVA outputs for demo mode.

Two ways to use this:

  1. No arguments — processes the fixed DEMO_SCENARIOS batch below.
     This is the original GPU/HPC workflow, unchanged:
         python scripts/precompute_demo.py

  2. --video — process a single custom video (this is what was missing:
     previously the only way to run this script was the hardcoded batch,
     with no way to point it at your own file):
         python scripts/precompute_demo.py --video footage/mytest.mp4 --id mytest

Works on GPU (vLLM, auto-detected) or CPU (Ollama if installed, otherwise
the deterministic pipeline + rule-based templates — see main.py --help
for details on what degrades and what doesn't). Pass --mode to force a
specific hardware tier instead of auto-detecting.
"""
import argparse
import sys
import yaml
sys.path.insert(0, ".")

from nova.pipeline import NOVAPipeline
from nova.demo.cache_runner import DemoCacheBuilder
from nova.config.hardware import apply_hardware_profile

# ── Configure your fixed demo-day scenarios here ──────────────────────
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
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", help="Process a single video instead of the fixed batch below")
    parser.add_argument("--id", help="Video ID for --video (default: filename stem)")
    parser.add_argument("--description", default="", help="Description for --video")
    parser.add_argument("--mode", choices=["full", "medium", "lightweight"],
                         help="Force a hardware tier instead of auto-detecting")
    args = parser.parse_args()

    if args.video:
        from pathlib import Path
        scenarios = [{
            "video_id": args.id or Path(args.video).stem,
            "video_path": args.video,
            "description": args.description,
        }]
    else:
        scenarios = DEMO_SCENARIOS

    with open("config/default.yaml") as f:
        config = yaml.safe_load(f)
    config = apply_hardware_profile(config, mode=args.mode)

    pipeline = NOVAPipeline(config)
    builder  = DemoCacheBuilder(pipeline, cache_dir="cache/")

    succeeded, failed = [], []
    for s in scenarios:
        try:
            result = builder.precompute(
                video_path=s["video_path"],
                video_id=s["video_id"],
                description=s["description"],
            )
            print(f"  ✓ {s['video_id']}: {result['risk']['level']} risk, "
                  f"{len(result['events'])} events")
            succeeded.append(s["video_id"])
        except Exception as exc:
            print(f"  ✗ {s['video_id']}: {exc}")
            failed.append(s["video_id"])

    print()
    if succeeded:
        print(f"[✓] Demo cache ready at cache/ for: {', '.join(succeeded)}")
        print("[→] Copy cache/ to your panel laptop and run:")
        print("    NOVA_MODE=demo python ui/dashboard.py")
    if failed:
        print(f"[✗] Failed, NOT written to cache/: {', '.join(failed)}")
        print("    Fix the errors above and re-run before relying on demo mode for these IDs.")
    if not succeeded and not failed:
        print("[!] No scenarios to process.")


if __name__ == "__main__":
    main()