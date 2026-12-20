#!/usr/bin/env python3
"""
Per-attribute training and evaluation orchestrator.

Loops over each attribute subdirectory under --base-dir, runs train_local.py
and eval_to_csv.py for each, then prints a summary table.

Usage:
    python run_per_attr.py \
        --base-dir local_run/per_attr \
        --num-epochs 5 --batch-size 2 --learning-rate 3e-4 \
        --max-span-len 16 --dropout 0.3 \
        --finetune-backbone --backbone-lr 2e-5 --freeze-backbone-epochs 1
"""
import argparse
import json
import os
import subprocess
import sys
import time


def discover_attrs(base_dir):
    """Return sorted list of attribute subdirectories that contain meta.json."""
    attrs = []
    for name in sorted(os.listdir(base_dir)):
        d = os.path.join(base_dir, name)
        if os.path.isdir(d) and os.path.isfile(os.path.join(d, 'meta.json')):
            attrs.append(name)
    return attrs


def run_cmd(cmd, label):
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*70}\n")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=os.getcwd())
    elapsed = time.time() - t0
    status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
    print(f"\n  [{status}] {label}  ({elapsed:.0f}s)")
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Per-attribute train + eval orchestrator")
    parser.add_argument("--base-dir", required=True, help="Directory containing per-attr subdirectories")
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-span-len", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--finetune-backbone", action="store_true")
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--skip-train", action="store_true", help="Skip training, only run eval")
    parser.add_argument("--attrs", nargs="*", help="Only run these attributes (default: all)")
    args = parser.parse_args()

    python = sys.executable
    all_attrs = discover_attrs(args.base_dir)

    if args.attrs:
        attrs = [a for a in args.attrs if a in all_attrs]
        skipped = [a for a in args.attrs if a not in all_attrs]
        if skipped:
            print(f"WARNING: Skipping unknown attrs: {skipped}")
    else:
        attrs = all_attrs

    if not attrs:
        print(f"No attribute directories found in {args.base_dir}")
        sys.exit(1)

    print(f"Found {len(attrs)} attributes: {attrs}")
    results = {}
    t_start = time.time()

    for attr in attrs:
        attr_dir = os.path.join(args.base_dir, attr)
        ckpt_dir = os.path.join(attr_dir, "checkpoints")
        ckpt_path = os.path.join(ckpt_dir, "best_checkpoint.pt")
        eval_dir = os.path.join(attr_dir, "eval_results")

        if not args.skip_train:
            train_cmd = [
                python, "train_local.py",
                "--data-dir", attr_dir,
                "--output-dir", ckpt_dir,
                "--num-epochs", str(args.num_epochs),
                "--batch-size", str(args.batch_size),
                "--learning-rate", str(args.learning_rate),
                "--max-span-len", str(args.max_span_len),
                "--dropout", str(args.dropout),
                "--max-length", str(args.max_length),
            ]
            if args.finetune_backbone:
                train_cmd += [
                    "--finetune-backbone",
                    "--backbone-lr", str(args.backbone_lr),
                    "--freeze-backbone-epochs", str(args.freeze_backbone_epochs),
                ]
            ok = run_cmd(train_cmd, f"TRAIN: {attr}")
            if not ok:
                results[attr] = {"status": "TRAIN_FAILED"}
                continue

        if not os.path.isfile(ckpt_path):
            print(f"  Checkpoint not found: {ckpt_path}, skipping eval")
            results[attr] = {"status": "NO_CHECKPOINT"}
            continue

        eval_cmd = [
            python, "eval_to_csv.py",
            "--data-dir", attr_dir,
            "--checkpoint", ckpt_path,
            "--output-dir", eval_dir,
            "--max-length", str(args.max_length),
            "--batch-size", "4",
        ]
        ok = run_cmd(eval_cmd, f"EVAL: {attr}")
        if not ok:
            results[attr] = {"status": "EVAL_FAILED"}
            continue

        meta = json.load(open(os.path.join(attr_dir, "meta.json"), encoding="utf-8"))
        results[attr] = {
            "status": "OK",
            "n_train": meta.get("n_train", 0),
            "n_val": meta.get("n_val", 0),
        }

    total_time = time.time() - t_start

    print(f"\n\n{'='*70}")
    print("  PER-ATTRIBUTE SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Attribute':<20s} {'Status':<15s} {'Train':>6s} {'Val':>6s}")
    print(f"  {'-'*55}")
    for attr in attrs:
        r = results.get(attr, {"status": "SKIPPED"})
        nt = r.get("n_train", "")
        nv = r.get("n_val", "")
        print(f"  {attr:<20s} {r['status']:<15s} {str(nt):>6s} {str(nv):>6s}")
    print(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"  Output: {args.base_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
