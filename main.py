#!/usr/bin/env python3
"""
NOVA CLI entry point.
Usage:
  python main.py --video path/to/video.mp4
  python main.py --video path/to/video.mp4 --output result.json
  NOVA_MODE=demo python main.py --demo senaryo_01_atolye_kazasi
"""
import argparse
import json
import os
import sys
from pathlib import Path


def run_analysis(video_path: str, output_path: str | None, video_id: str | None):
    import yaml
    from nova.pipeline import NOVAPipeline

    with open("config/default.yaml") as f:
        config = yaml.safe_load(f)

    pipeline = NOVAPipeline(config)
    vid_id   = video_id or Path(video_path).stem
    result   = pipeline.process(video_path, vid_id)

    out = json.dumps(result, ensure_ascii=False, indent=2)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(out)
        print(f"\n[✓] Result saved: {output_path}")
    else:
        print(out)

    return result


def run_demo(video_id: str, cache_dir: str = "cache/"):
    from nova.demo.cache_runner import DemoCacheRunner
    runner  = DemoCacheRunner(cache_dir)
    result  = runner.run(video_id, progress_callback=lambda s, p: print(f"  [{p:.0%}] {s}"))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(
        description="NOVA — Neuro-Operational Video Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a video (requires vLLM running)
  python main.py --video footage/factory.mp4

  # Save result to JSON
  python main.py --video footage/factory.mp4 --output results/factory.json

  # Replay cached demo result (no GPU needed)
  NOVA_MODE=demo python main.py --demo senaryo_01_atolye_kazasi

  # Launch dashboard
  python ui/dashboard.py
        """,
    )
    parser.add_argument("--video",    help="Path to input video file")
    parser.add_argument("--output",   help="Path to save JSON output")
    parser.add_argument("--id",       help="Custom video ID (default: filename stem)")
    parser.add_argument("--demo",     help="Replay a cached demo by video_id")
    parser.add_argument("--list-demos", action="store_true",
                        help="List available cached demos")
    args = parser.parse_args()

    if args.list_demos:
        from nova.demo.cache_runner import DemoCacheRunner
        runner = DemoCacheRunner("cache/")
        demos  = runner.get_available_demos()
        if not demos:
            print("No cached demos found. Run: python scripts/precompute_demo.py")
        else:
            print("Available demos:")
            for d in demos:
                print(f"  {d['video_id']:40s} {d['risk_level']:10s} {d['description']}")
        sys.exit(0)

    if args.demo:
        run_demo(args.demo)
    elif args.video:
        if not Path(args.video).exists():
            print(f"Video not found: {args.video}")
            sys.exit(1)
        run_analysis(args.video, args.output, args.id)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
