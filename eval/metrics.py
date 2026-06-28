"""
NOVA Evaluation Framework
KPI computation and benchmark runner.
"""

from __future__ import annotations
import json
import time
import argparse
from pathlib import Path
from typing import Optional
import numpy as np


# ── KPI Functions ────────────────────────────────────────────────────

def compute_cer(prediction: dict, ground_truth: dict) -> float:
    """Critical Event Recall — fraction of YÜKSEK/KRİTİK GT events detected."""
    gt_critical = [
        e for e in ground_truth.get("events", [])
        if e.get("severity") in ("YÜKSEK", "KRİTİK")
    ]
    if not gt_critical:
        return 1.0

    pred_events = prediction.get("events", [])
    matched = 0
    for gt_e in gt_critical:
        gt_t    = gt_e["timestamp_seconds"]
        gt_type = gt_e["event_type"]
        for p in pred_events:
            if (p.get("event_type") == gt_type
                    and abs(p.get("timestamp_seconds", -999) - gt_t) <= 5.0):
                matched += 1
                break
    return matched / len(gt_critical)


def compute_tsa(prediction: dict, ground_truth: dict) -> float:
    """Timestamp Accuracy — normalized closeness of matched event timestamps."""
    duration = prediction.get("meta", {}).get("duration_seconds", 1.0)
    if duration <= 0:
        return 0.0
    gt_events   = ground_truth.get("events", [])
    pred_events = prediction.get("events", [])
    if not gt_events or not pred_events:
        return 0.0
    scores = []
    for gt_e in gt_events:
        gt_t    = gt_e["timestamp_seconds"]
        gt_type = gt_e["event_type"]
        same_type = [p for p in pred_events if p.get("event_type") == gt_type]
        if not same_type:
            continue
        best = min(same_type, key=lambda p: abs(p.get("timestamp_seconds", 9999) - gt_t))
        delta = abs(best.get("timestamp_seconds", 9999) - gt_t)
        scores.append(max(0.0, 1.0 - delta / duration))
    return float(np.mean(scores)) if scores else 0.0


def compute_ccf1(prediction: dict, ground_truth: dict) -> float:
    """Causal Chain F1 — precision/recall on causal chain steps."""
    pred_chain = set(prediction.get("causal_chain", {}).get("chain", []))
    gt_chain   = set(ground_truth.get("causal_chain", {}).get("chain", []))
    if not gt_chain:
        return 1.0 if not pred_chain else 0.0

    def fuzzy_match(a: str, b: str) -> bool:
        return a[:30].lower() in b.lower() or b[:30].lower() in a.lower()

    tp = sum(1 for g in gt_chain if any(fuzzy_match(g, p) for p in pred_chain))
    precision = tp / len(pred_chain) if pred_chain else 0.0
    recall    = tp / len(gt_chain)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_rce(prediction: dict, ground_truth: dict) -> float:
    """Risk Calibration Error — |predicted_score - actual_score|."""
    risk_map = {"DÜŞÜK": 0.2, "ORTA": 0.4, "YÜKSEK": 0.7, "KRİTİK": 0.9}
    pred_score = risk_map.get(prediction.get("risk", {}).get("level", "ORTA"), 0.5)
    gt_score   = risk_map.get(ground_truth.get("risk", {}).get("level", "ORTA"), 0.5)
    return abs(pred_score - gt_score)


def compute_arr(
    prediction: dict,
    ground_truth: dict,
    ratings: Optional[list[float]] = None,
) -> float:
    """Action Relevance Rate — human ratings or keyword overlap."""
    if ratings:
        return float(np.mean(ratings))
    pred_actions = [a.get("action_tr", "") for a in prediction.get("actions", [])]
    gt_actions   = [a.get("action_tr", "") for a in ground_truth.get("actions", [])]
    if not pred_actions:
        return 0.0
    if not gt_actions:
        return 0.5
    relevant = 0
    for pred_a in pred_actions:
        pred_words = set(pred_a.lower().split())
        for gt_a in gt_actions:
            gt_words = set(gt_a.lower().split())
            if len(pred_words & gt_words) / max(len(gt_words), 1) > 0.4:
                relevant += 1
                break
    return relevant / len(pred_actions)


def aggregate(results: list[dict]) -> dict:
    metrics = ["CER", "TSA", "CCF1", "RCE", "ARR", "PL"]
    agg = {}
    for m in metrics:
        vals = [r[m] for r in results if m in r and r[m] is not None]
        if vals:
            agg[f"mean_{m}"] = round(float(np.mean(vals)), 4)
            agg[f"std_{m}"]  = round(float(np.std(vals)), 4)
    return agg


# ── Benchmark runner ──────────────────────────────────────────────────

def run_benchmark(
    pipeline,
    dataset_dir: str,
    output_dir: str,
    n_videos: Optional[int] = None,
) -> dict:
    ds_path  = Path(dataset_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    gt_path = ds_path / "ground_truth.jsonl"
    if not gt_path.exists():
        print(f"[Eval] Ground truth not found: {gt_path}")
        return {}

    with open(gt_path, encoding="utf-8") as f:
        ground_truths = {
            item["video_id"]: item
            for item in (json.loads(line) for line in f if line.strip())
        }

    video_files = sorted((ds_path / "videos").glob("*.mp4"))
    if n_videos:
        video_files = video_files[:n_videos]

    results = []
    for vf in video_files:
        vid_id = vf.stem
        gt     = ground_truths.get(vid_id)
        if not gt:
            print(f"[Eval] No GT for {vid_id}, skipping")
            continue

        print(f"\n[Eval] Processing {vid_id}...")
        t0 = time.time()
        try:
            pred = pipeline.process(str(vf), vid_id)
        except Exception as exc:
            print(f"[Eval] Error: {exc}")
            continue
        elapsed = time.time() - t0

        duration_min = pred.get("meta", {}).get("duration_seconds", 60) / 60.0

        r = {
            "video_id": vid_id,
            "CER":  compute_cer(pred, gt),
            "TSA":  compute_tsa(pred, gt),
            "CCF1": compute_ccf1(pred, gt),
            "RCE":  compute_rce(pred, gt),
            "ARR":  compute_arr(pred, gt),
            "PL":   elapsed / max(duration_min, 0.1),
        }
        results.append(r)

        # Save individual result
        with open(out_path / f"{vid_id}_pred.json", "w", encoding="utf-8") as f:
            json.dump(pred, f, ensure_ascii=False, indent=2)

        print(
            f"  CER={r['CER']:.3f} TSA={r['TSA']:.3f} "
            f"CCF1={r['CCF1']:.3f} RCE={r['RCE']:.3f} "
            f"ARR={r['ARR']:.3f} PL={r['PL']:.1f}s/min"
        )

    agg = aggregate(results)

    # Save aggregate
    final = {"aggregate": agg, "per_video": results}
    with open(out_path / "aggregate.json", "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)

    print("\n" + "="*50)
    print(" BENCHMARK RESULTS")
    print("="*50)
    for k, v in agg.items():
        print(f"  {k}: {v}")
    print("="*50)

    return final


# ── CLI entry point ───────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NOVA Benchmark")
    parser.add_argument("--dataset",  default="eval/dataset/",
                        help="Directory with videos/ and ground_truth.jsonl")
    parser.add_argument("--output",   default="eval/results/",
                        help="Output directory for results")
    parser.add_argument("--n-videos", type=int, default=None,
                        help="Limit number of videos")
    args = parser.parse_args()

    import yaml
    from nova.pipeline import NOVAPipeline
    with open("config/default.yaml") as f:
        config = yaml.safe_load(f)
    pipeline = NOVAPipeline(config)

    run_benchmark(pipeline, args.dataset, args.output, args.n_videos)
