#!/usr/bin/env python3
"""
Run evaluation on val.jsonl and write per-attribute CSVs with predictions.

Each CSV contains: uid, sku, title, description, attribute_name, ground_truth, prediction, match.

Usage:
    python eval_to_csv.py \
        --data-dir ./local_run \
        --checkpoint ./local_run/checkpoints/best_checkpoint.pt \
        --output-dir ./local_run/eval_results
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from train_local import (
    V82JointSpanMatcher, SpanDataset, collate_fn,
    setup_tokenizer, extend_position_embeddings, ENT_TOKEN,
    normalize_value, fuzzy_match,
)


def load_val_records(val_path):
    """Load raw val.jsonl records to retrieve input fields."""
    records = {}
    with open(val_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[rec["uid"]] = rec
    return records


def load_val_csv(data_dir):
    """Load val.csv to get all original input columns keyed by uid."""
    val_csv = os.path.join(data_dir, "val.csv")
    if not os.path.isfile(val_csv):
        return {}, []
    with open(val_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        records = {}
        for row in reader:
            records[row.get("uid", "")] = row
    return records, columns




FIELD_TO_CSV = {"sku": "sku_info", "title": "title", "desc": "pc_caption"}


def identify_source_field(tokenizer, raw_rec, pred_s, pred_e, t_off, pred_text, csv_rec):
    """Determine which input field the predicted span was extracted from.

    Uses token-position boundaries when the JSONL `fields` dict is available;
    falls back to substring matching against the CSV columns otherwise.
    """
    fields = raw_rec.get("fields", {})
    if fields:
        field_order = []
        for key in ("sku", "title", "desc"):
            val = fields.get(key, "")
            if val:
                field_order.append((key, val))

        if field_order:
            boundaries = []
            cursor = t_off
            for key, val in field_order:
                toks = tokenizer.encode(val, add_special_tokens=False)
                start = cursor
                end = cursor + len(toks) - 1
                boundaries.append((key, start, end))
                cursor += len(toks) + 1  # +1 for the \n separator token

            for key, f_start, f_end in boundaries:
                if pred_s >= f_start and pred_s <= f_end:
                    return FIELD_TO_CSV.get(key, key)

    for field_key, csv_col in FIELD_TO_CSV.items():
        text = csv_rec.get(csv_col, "") or fields.get(field_key, "")
        if text and pred_text and pred_text in text:
            return csv_col

    return "unknown"


def main():
    parser = argparse.ArgumentParser(description="Evaluate and export per-attribute CSVs")
    parser.add_argument("--data-dir", default="./local_run")
    parser.add_argument("--checkpoint", default="./local_run/checkpoints/best_checkpoint.pt")
    parser.add_argument("--model-id", default="tohoku-nlp/bert-base-japanese")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", default="./local_run/eval_results")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    meta_path = os.path.join(args.data_dir, "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    attr_names = meta["attribute_names"]
    n_attrs = len(attr_names)
    print(f"Attributes ({n_attrs}): {attr_names}")

    val_path = os.path.join(args.data_dir, "val.jsonl")
    raw_records = load_val_records(val_path)
    print(f"Loaded {len(raw_records)} raw val records")

    val_csv_records, val_csv_columns = load_val_csv(args.data_dir)
    if val_csv_records:
        print(f"Loaded {len(val_csv_records)} val.csv records ({len(val_csv_columns)} columns)")

    print(f"Loading backbone: {args.model_id} ...")
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    backbone = AutoModel.from_pretrained(args.model_id, torch_dtype=torch.float32).to(device)
    backbone.eval()

    ent_token_id = setup_tokenizer(tokenizer, backbone)

    if args.max_length > 512:
        extend_position_embeddings(backbone, args.max_length)

    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    if "backbone_state_dict" in ckpt:
        print("  Restoring fine-tuned backbone weights")
        backbone.load_state_dict(ckpt["backbone_state_dict"])

    ckpt_args = ckpt.get("args", {})
    d_model = ckpt_args.get("d_model", 128)
    max_span_len = ckpt_args.get("max_span_len", 12)
    dropout = ckpt_args.get("dropout", 0.4)

    model = V82JointSpanMatcher(
        hidden_dim=768, d_model=d_model,
        max_span_len=max_span_len, dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    saved_macro = ckpt.get("macro_acc", 0)
    saved_micro = ckpt.get("micro_acc", 0)
    saved_epoch = ckpt.get("epoch", "?")
    print(f"  Checkpoint epoch {saved_epoch} (macro={saved_macro:.1f}%, micro={saved_micro:.1f}%)")

    val_ds = SpanDataset(
        val_path, tokenizer, ent_token_id, attr_names,
        max_length=args.max_length, shuffle_attrs=False,
        attr_dropout=0.0, hard_negatives=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=lambda b: collate_fn(b, args.max_length),
        num_workers=0,
    )
    print(f"  Val items: {len(val_ds)}")

    print("\nRunning inference...")
    per_attr_rows = defaultdict(list)
    per_attr_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    per_attr_genre_stats = defaultdict(lambda: defaultdict(lambda: {"correct": 0, "total": 0}))

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            ent_positions = batch["ent_positions"].to(device)
            text_offset_t = batch["text_offset"].to(device)
            text_mask = batch["text_mask"].to(device)

            outputs = backbone(input_ids=input_ids, attention_mask=attention_mask,
                               output_hidden_states=True)
            hidden = outputs.last_hidden_state.float()

            logits, span_starts, span_ends, span_mask = model(
                hidden, ent_positions, text_offset_t, text_mask
            )

            B = input_ids.shape[0]
            for b in range(B):
                uid = batch["uids"][b]
                gt_spans = batch["spans"][b]
                t_off = text_offset_t[b].item()
                selected = batch["selected_attrs"][b]

                raw_rec = raw_records.get(uid, {})
                csv_rec = val_csv_records.get(uid, {})
                genre = csv_rec.get("gn1", "") or raw_rec.get("genre", "")

                for span in gt_spans:
                    gt_s, gt_e, local_attr = span[0], span[1], span[2]
                    gt_s_local = gt_s - t_off
                    gt_e_local = gt_e - t_off

                    if gt_s_local < 0 or gt_e_local < 0:
                        continue

                    if local_attr < len(selected):
                        global_attr = selected[local_attr]
                        attr_name = attr_names[global_attr] if global_attr < n_attrs else "unknown"
                    else:
                        attr_name = "unknown"

                    per_attr_stats[attr_name]["total"] += 1

                    attr_logits = logits[b, :, local_attr]
                    if span_mask is not None:
                        attr_logits = attr_logits.masked_fill(span_mask[b] == 0, -1e9)

                    probs = torch.sigmoid(attr_logits)
                    top3_vals, top3_idxs = probs.topk(min(3, probs.size(0)))
                    best_idx = top3_idxs[0].item()

                    pred_s = span_starts[best_idx].item() + t_off
                    pred_e = span_ends[best_idx].item() + t_off

                    tokens_b = input_ids[b].tolist()
                    pred_text = tokenizer.decode(tokens_b[pred_s:pred_e + 1], skip_special_tokens=True)
                    gt_text = tokenizer.decode(tokens_b[gt_s:gt_e + 1], skip_special_tokens=True)

                    top3_candidates = []
                    for rank in range(top3_vals.size(0)):
                        idx = top3_idxs[rank].item()
                        s = span_starts[idx].item() + t_off
                        e = span_ends[idx].item() + t_off
                        cand_text = tokenizer.decode(tokens_b[s:e + 1], skip_special_tokens=True)
                        conf = round(top3_vals[rank].item() * 100, 1)
                        top3_candidates.append((cand_text, conf))

                    matched = fuzzy_match(pred_text, gt_text)
                    if matched:
                        per_attr_stats[attr_name]["correct"] += 1

                    per_attr_genre_stats[attr_name][genre]["total"] += 1
                    if matched:
                        per_attr_genre_stats[attr_name][genre]["correct"] += 1

                    pred_source = identify_source_field(
                        tokenizer, raw_rec, pred_s, pred_e, t_off, pred_text, csv_rec
                    )

                    eval_row = {
                        "ground_truth": gt_text,
                        "prediction": pred_text,
                        "match": "TRUE" if matched else "FALSE",
                        "pred_source_field": pred_source,
                        "candidate_1": top3_candidates[0][0] if len(top3_candidates) > 0 else "",
                        "confidence_1": top3_candidates[0][1] if len(top3_candidates) > 0 else "",
                        "candidate_2": top3_candidates[1][0] if len(top3_candidates) > 1 else "",
                        "confidence_2": top3_candidates[1][1] if len(top3_candidates) > 1 else "",
                        "candidate_3": top3_candidates[2][0] if len(top3_candidates) > 2 else "",
                        "confidence_3": top3_candidates[2][1] if len(top3_candidates) > 2 else "",
                    }
                    for col in val_csv_columns:
                        if col not in ("uid", "ground_truth"):
                            eval_row[col] = csv_rec.get(col, "")
                    per_attr_rows[attr_name].append(eval_row)

    os.makedirs(args.output_dir, exist_ok=True)

    skip_cols = {"uid", "ground_truth"}
    extra_cols = [c for c in val_csv_columns if c not in skip_cols]
    csv_columns = [
        "ground_truth", "prediction", "match", "pred_source_field",
        "candidate_1", "confidence_1",
        "candidate_2", "confidence_2",
        "candidate_3", "confidence_3",
    ] + extra_cols

    print(f"\nWriting per-attribute CSVs to: {args.output_dir}")
    print(f"{'Attribute':<20s} {'Accuracy':>10s} {'Correct':>8s} {'Total':>8s}  File")
    print("-" * 80)

    for attr_name in attr_names:
        rows = per_attr_rows.get(attr_name, [])
        stats = per_attr_stats[attr_name]
        if stats["total"] == 0:
            continue

        acc = stats["correct"] / stats["total"] * 100
        safe_name = attr_name.replace("/", "_").replace("（", "(").replace("）", ")")
        filename = f"eval_{safe_name}.csv"
        filepath = os.path.join(args.output_dir, filename)

        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_columns)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

        print(f"{attr_name:<20s} {acc:>9.1f}% {stats['correct']:>8d} {stats['total']:>8d}  {filename}")

    total_correct = sum(s["correct"] for s in per_attr_stats.values())
    total_count = sum(s["total"] for s in per_attr_stats.values())
    macro = sum(
        s["correct"] / s["total"] * 100
        for s in per_attr_stats.values() if s["total"] > 0
    ) / max(1, sum(1 for s in per_attr_stats.values() if s["total"] > 0))
    micro = total_correct / max(1, total_count) * 100

    print(f"\n{'='*60}")
    print(f"  Macro accuracy: {macro:.1f}%")
    print(f"  Micro accuracy: {micro:.1f}%")
    print(f"  Total: {total_correct}/{total_count}")
    print(f"  Output: {args.output_dir}")
    print(f"{'='*60}")

    print(f"\nPer-genre breakdown by attribute:")
    print(f"{'Attribute':<20s} {'Genre':<30s} {'Accuracy':>10s} {'Correct':>8s} {'Total':>8s}")
    print("-" * 80)
    for attr_name in attr_names:
        genre_dict = per_attr_genre_stats.get(attr_name, {})
        if not genre_dict:
            continue
        for g in sorted(genre_dict.keys()):
            gs = genre_dict[g]
            if gs["total"] == 0:
                continue
            g_acc = gs["correct"] / gs["total"] * 100
            g_label = g if g else "(empty)"
            print(f"{attr_name:<20s} {g_label:<30s} {g_acc:>9.1f}% {gs['correct']:>8d} {gs['total']:>8d}")


if __name__ == "__main__":
    main()
