#!/usr/bin/env python3
"""Collect VLM teacher labels for screener distillation training."""
import sys, json, yaml, argparse
from pathlib import Path
sys.path.insert(0, ".")
from nova.distillation.screener import TeacherLabelCollector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir",    default="data/training_videos/")
    parser.add_argument("--output-jsonl", default="data/teacher_labels.jsonl")
    parser.add_argument("--sample-fps",   type=float, default=2.0)
    parser.add_argument("--vllm-url",     default="http://localhost:8100/v1")
    parser.add_argument("--model-id",     default="qwen2-vl-7b")
    args = parser.parse_args()

    collector = TeacherLabelCollector(args.vllm_url, args.model_id)
    all_labels = []

    for vf in sorted(Path(args.video_dir).glob("*.mp4")):
        labels = collector.label_video(str(vf), sample_fps=args.sample_fps)
        all_labels.extend(labels)

    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        for item in all_labels:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    total  = len(all_labels)
    anomal = sum(1 for l in all_labels if l["label_int"] == 1)
    print(f"\n[Dataset] {total} frames | {anomal} anomalous ({100*anomal/max(total,1):.1f}%)")
    print(f"[Dataset] Saved: {args.output_jsonl}")


if __name__ == "__main__":
    main()
