#!/usr/bin/env python3
"""Train the distilled ViT-Small screener model."""
import sys, json, random, argparse
from pathlib import Path
sys.path.insert(0, ".")


def split_dataset(input_jsonl, train_jsonl, val_jsonl, val_ratio=0.15):
    with open(input_jsonl) as f:
        items = [json.loads(l) for l in f if l.strip()]
    random.shuffle(items)
    split = int(len(items) * (1 - val_ratio))
    train, val = items[:split], items[split:]
    for path, data in [(train_jsonl, train), (val_jsonl, val)]:
        with open(path, "w") as f:
            for i in data: f.write(json.dumps(i) + "\n")
    print(f"[Split] Train: {len(train)}, Val: {len(val)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-jsonl", default="data/teacher_labels.jsonl")
    parser.add_argument("--output-dir",   default="nova/distillation/weights/")
    parser.add_argument("--epochs",       type=int, default=20)
    parser.add_argument("--batch-size",   type=int, default=32)
    parser.add_argument("--lr",           type=float, default=3e-4)
    args = parser.parse_args()

    train_jsonl = "data/train.jsonl"
    val_jsonl   = "data/val.jsonl"
    Path("data").mkdir(exist_ok=True)
    split_dataset(args.labels_jsonl, train_jsonl, val_jsonl)

    from nova.distillation.screener import train_screener
    train_screener(
        train_jsonl = train_jsonl,
        val_jsonl   = val_jsonl,
        output_dir  = args.output_dir,
        epochs      = args.epochs,
        batch_size  = args.batch_size,
        lr          = args.lr,
    )


if __name__ == "__main__":
    main()
