#!/usr/bin/env python3
"""
Local Mac M2 training — V90 span extraction with exclusivity loss.

Forked from train_v90.py with DDP/NCCL/CUDA removed. Uses MPS (Apple Silicon)
or CPU. Same architecture (V82JointSpanMatcher), same V90 loss (span CE +
exclusivity CE), same hard negative mining via confusion groups.

Usage:
    python train_local.py \
        --data-dir ./local_run/data \
        --output-dir ./local_run/checkpoints \
        --model-id tohoku-nlp/bert-base-japanese \
        --num-epochs 5 \
        --batch-size 4
"""
import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFUSION GROUPS (hard negative mining)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CONFUSION_GROUPS = {
    "カラー":           {"代表カラー"},
    "代表カラー":        {"カラー"},
    "ブランド名":        {"シリーズ名", "メーカー型番"},
    "シリーズ名":        {"ブランド名", "メーカー型番"},
    "メーカー型番":      {"ブランド名", "シリーズ名"},
    "サイズ（S/M/L）":   {"靴のサイズ（JP）"},
    "靴のサイズ（JP）":   {"サイズ（S/M/L）"},
    "素材（生地・毛糸）":  {"スマホ・タブレットケースの素材"},
    "スマホ・タブレットケースの素材": {"素材（生地・毛糸）"},
    "対象":             {"対象年齢", "対象学齢", "対象(性別/子供)"},
    "対象年齢":          {"対象", "対象学齢", "成長段階(犬)", "成長段階(猫)"},
    "対象学齢":          {"対象", "対象年齢"},
    "対象(性別/子供)":    {"対象"},
    "適正犬種":          {"大きさ(犬)"},
    "大きさ(犬)":        {"適正犬種"},
    "成長段階(犬)":       {"対象年齢", "成長段階(猫)"},
    "成長段階(猫)":       {"対象年齢", "成長段階(犬)"},
    "猫砂の素材":         {"素材（生地・毛糸）"},
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODEL
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ENT_TOKEN = "[ENT]"


class V82JointSpanMatcher(nn.Module):
    """Joint Encoding Span Extraction head (GLiNER-style).

    Attribute names and product text are encoded in a SINGLE forward pass.
    Attribute embeddings come from [ENT] token hidden states (context-dependent).
    Spans enumerated ONLY over the text portion after the prefix.
    """

    def __init__(self, hidden_dim=768, d_model=128, max_span_len=12, dropout=0.4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.d_model = d_model
        self.max_span_len = max_span_len

        self.width_embedding = nn.Embedding(max_span_len, hidden_dim)

        self.span_ffn = nn.Sequential(
            nn.Linear(hidden_dim * 3, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

        self.attr_ffn = nn.Sequential(
            nn.Linear(hidden_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.span_norm = nn.LayerNorm(d_model)
        self.attr_norm = nn.LayerNorm(d_model)
        self.logit_scale = nn.Parameter(torch.tensor(20.0))

    def enumerate_spans(self, seq_len, device):
        starts, ends = [], []
        for length in range(1, min(self.max_span_len + 1, seq_len + 1)):
            s = torch.arange(seq_len - length + 1, device=device)
            starts.append(s)
            ends.append(s + length - 1)
        return torch.cat(starts), torch.cat(ends)

    def forward(self, hidden_states, ent_positions, text_offset, text_mask):
        B, S, H = hidden_states.shape
        device = hidden_states.device
        T = text_mask.shape[1]
        M = ent_positions.shape[1]

        offsets = text_offset.unsqueeze(1)
        text_indices = offsets + torch.arange(T, device=device).unsqueeze(0)
        text_indices = text_indices.clamp(max=S - 1)
        text_hidden = torch.gather(
            hidden_states, 1,
            text_indices.unsqueeze(-1).expand(B, T, H)
        )

        span_starts, span_ends = self.enumerate_spans(T, device)
        n_spans = span_starts.shape[0]

        h_s = text_hidden[:, span_starts, :]
        h_e = text_hidden[:, span_ends, :]
        widths = (span_ends - span_starts).clamp(max=self.max_span_len - 1)
        w_emb = self.width_embedding(widths).unsqueeze(0).expand(B, -1, -1)

        span_reps = torch.cat([h_s, h_e, w_emb], dim=-1)
        span_embeds = F.normalize(self.span_norm(self.span_ffn(span_reps)), dim=-1)

        ent_mask = (ent_positions >= 0)
        safe_positions = ent_positions.clamp(min=0)
        attr_hidden = torch.gather(
            hidden_states, 1,
            safe_positions.unsqueeze(-1).expand(B, M, H)
        )
        attr_proj = F.normalize(self.attr_norm(self.attr_ffn(attr_hidden)), dim=-1)

        logits = torch.einsum("bsd,bmd->bsm", span_embeds, attr_proj)
        logits = logits * self.logit_scale

        mask_s = text_mask[:, span_starts]
        mask_e = text_mask[:, span_ends]
        span_mask = mask_s * mask_e
        logits = logits.masked_fill(~ent_mask.unsqueeze(1), -1e9)

        return logits, span_starts, span_ends, span_mask


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TOKENIZER SETUP
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def extend_position_embeddings(backbone, new_max_length):
    """Extend BERT position embeddings via repetition for longer sequences."""
    if not hasattr(backbone, 'embeddings') or not hasattr(backbone.embeddings, 'position_embeddings'):
        print("  No position embeddings found (causal model?), skipping extension")
        return

    pos_emb = backbone.embeddings.position_embeddings
    old_max = pos_emb.weight.shape[0]
    emb_dim = pos_emb.weight.shape[1]

    if new_max_length <= old_max:
        print("  Position embeddings already sufficient (%d >= %d)" % (old_max, new_max_length))
        return

    print("  Extending position embeddings: %d -> %d" % (old_max, new_max_length))

    new_emb = nn.Embedding(new_max_length, emb_dim)
    with torch.no_grad():
        new_emb.weight[:old_max] = pos_emb.weight.clone()
        for i in range(old_max, new_max_length):
            new_emb.weight[i] = pos_emb.weight[i % old_max]

    new_emb = new_emb.to(pos_emb.weight.device, dtype=pos_emb.weight.dtype)
    backbone.embeddings.position_embeddings = new_emb
    device = pos_emb.weight.device
    backbone.embeddings.register_buffer(
        "position_ids", torch.arange(new_max_length, device=device).unsqueeze(0)
    )
    if hasattr(backbone.embeddings, "token_type_ids"):
        backbone.embeddings.register_buffer(
            "token_type_ids",
            torch.zeros(1, new_max_length, dtype=torch.long, device=device),
            persistent=False)
    backbone.config.max_position_embeddings = new_max_length
    print("  Position embeddings extended successfully")


def setup_tokenizer(tokenizer, backbone):
    n_before = len(tokenizer)
    tokenizer.add_special_tokens({"additional_special_tokens": [ENT_TOKEN]})
    ent_token_id = tokenizer.convert_tokens_to_ids(ENT_TOKEN)
    n_after = len(tokenizer)

    if n_after > n_before:
        backbone.resize_token_embeddings(n_after)
        with torch.no_grad():
            if hasattr(backbone, 'embeddings'):
                emb = backbone.embeddings.word_embeddings.weight
            else:
                emb = None
            if emb is not None:
                mean_emb = emb[:n_before].mean(dim=0)
                emb[ent_token_id] = mean_emb

    print("  [ENT] token ID: %d (vocab %d -> %d)" % (ent_token_id, n_before, n_after))
    return ent_token_id


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATASET
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class SpanDataset(Dataset):
    def __init__(self, path, tokenizer, ent_token_id, attr_names, max_length=512,
                 neg_ratio=0.5, shuffle_attrs=False, attr_dropout=0.0,
                 max_attrs_per_sample=30, hard_negatives=True):
        self.tokenizer = tokenizer
        self.ent_token_id = ent_token_id
        self.attr_names = attr_names
        self.n_attrs = len(attr_names)
        self.max_length = max_length
        self.neg_ratio = neg_ratio
        self.shuffle_attrs = shuffle_attrs
        self.attr_dropout = attr_dropout
        self.max_attrs_per_sample = max_attrs_per_sample
        self.hard_negatives = hard_negatives

        self.attr_token_ids = []
        for name in attr_names:
            ids = tokenizer.encode(name, add_special_tokens=False)
            self.attr_token_ids.append(ids)

        self.attr_name_to_idx = {name: i for i, name in enumerate(attr_names)}

        self.confusion_idx = {}
        if hard_negatives:
            for attr_name, peers in CONFUSION_GROUPS.items():
                if attr_name in self.attr_name_to_idx:
                    attr_idx = self.attr_name_to_idx[attr_name]
                    peer_indices = set()
                    for peer_name in peers:
                        if peer_name in self.attr_name_to_idx:
                            peer_indices.add(self.attr_name_to_idx[peer_name])
                    if peer_indices:
                        self.confusion_idx[attr_idx] = peer_indices

        self.rows = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        rec = self.rows[idx]
        text_input_ids = rec["input_ids"]
        spans = rec["spans"]

        annotated = set(s[2] for s in spans)

        if self.attr_dropout > 0 and len(annotated) > 1:
            dropped = {a for a in annotated if random.random() < self.attr_dropout}
            if len(dropped) < len(annotated):
                annotated = annotated - dropped

        forced_negatives = set()
        if self.hard_negatives:
            for a in annotated:
                if a in self.confusion_idx:
                    for peer_idx in self.confusion_idx[a]:
                        if peer_idx not in annotated:
                            forced_negatives.add(peer_idx)

        available_neg = list(set(range(self.n_attrs)) - annotated - forced_negatives)
        n_neg_total = max(1, int(len(annotated) * self.neg_ratio))
        remaining_budget = max(0, n_neg_total - len(forced_negatives))
        remaining_budget = min(remaining_budget, len(available_neg))
        random_negatives = set(random.sample(available_neg, remaining_budget)) if remaining_budget > 0 else set()

        negatives = forced_negatives | random_negatives
        selected = sorted(annotated | negatives)

        if len(selected) > self.max_attrs_per_sample:
            must_keep = sorted(annotated | forced_negatives)
            remaining = [a for a in selected if a not in annotated and a not in forced_negatives]
            random.shuffle(remaining)
            selected = sorted(must_keep[:self.max_attrs_per_sample] +
                              remaining[:max(0, self.max_attrs_per_sample - len(must_keep))])

        if self.shuffle_attrs:
            random.shuffle(selected)

        prefix_tokens = []
        ent_positions = []
        selected_to_local = {}

        for local_idx, global_idx in enumerate(selected):
            attr_toks = self.attr_token_ids[global_idx]
            prefix_tokens.extend(attr_toks)
            prefix_tokens.append(self.ent_token_id)
            ent_positions.append(len(prefix_tokens) - 1)
            selected_to_local[global_idx] = local_idx

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id

        text_body = text_input_ids
        span_base_offset = 0
        if text_input_ids and text_input_ids[0] == cls_id:
            text_body = text_input_ids[1:]
            span_base_offset = 1

        combined = [cls_id] + prefix_tokens + [sep_id] + text_body
        if combined[-1] != sep_id:
            combined.append(sep_id)

        ent_positions = [p + 1 for p in ent_positions]
        text_offset = 1 + len(prefix_tokens) + 1

        shift = text_offset - span_base_offset
        shifted_spans = []
        for s_start, s_end, s_attr in spans:
            if s_attr not in selected_to_local:
                continue
            shifted_spans.append([s_start + shift, s_end + shift, selected_to_local[s_attr]])

        if len(combined) > self.max_length:
            combined = combined[:self.max_length]

        valid_spans = [s for s in shifted_spans if s[1] < len(combined)]
        ent_positions = [p for p in ent_positions if p < len(combined)]

        return {
            "input_ids": torch.tensor(combined, dtype=torch.long),
            "ent_positions": ent_positions,
            "text_offset": text_offset,
            "spans": valid_spans,
            "n_selected_attrs": len(selected),
            "selected_attrs": selected,
            "uid": rec.get("uid", ""),
        }


def collate_fn(batch, max_length=512):
    batch_size = len(batch)
    max_len = min(max(len(b["input_ids"]) for b in batch), max_length)
    max_n_attrs = max(len(b["ent_positions"]) for b in batch)

    input_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_len, dtype=torch.long)
    ent_positions = torch.full((batch_size, max_n_attrs), -1, dtype=torch.long)
    text_offset = torch.zeros(batch_size, dtype=torch.long)

    max_text_len = 0
    for b in batch:
        t_off = b["text_offset"]
        seq_len = min(len(b["input_ids"]), max_len)
        text_len = seq_len - t_off
        if text_len > max_text_len:
            max_text_len = text_len
    max_text_len = max(max_text_len, 1)

    text_mask = torch.zeros(batch_size, max_text_len, dtype=torch.long)
    all_spans = []
    all_selected_attrs = []
    uids = []

    for i, b in enumerate(batch):
        seq_len = min(len(b["input_ids"]), max_len)
        input_ids[i, :seq_len] = b["input_ids"][:seq_len]
        attention_mask[i, :seq_len] = 1

        for j, pos in enumerate(b["ent_positions"]):
            if pos < seq_len:
                ent_positions[i, j] = pos

        t_off = b["text_offset"]
        text_offset[i] = t_off
        text_len = seq_len - t_off
        if text_len > 0:
            text_mask[i, :text_len] = 1

        all_spans.append(b["spans"])
        all_selected_attrs.append(b["selected_attrs"])
        uids.append(b["uid"])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "ent_positions": ent_positions,
        "text_offset": text_offset,
        "text_mask": text_mask,
        "spans": all_spans,
        "selected_attrs": all_selected_attrs,
        "uids": uids,
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LOSS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def compute_loss(logits, span_starts, span_ends, span_mask,
                 batch_spans, text_offset, ent_positions,
                 exclusivity_weight=0.5):
    B, n_spans, M = logits.shape
    device = logits.device

    span_logits_list = []
    span_targets_list = []
    excl_logits_list = []
    excl_targets_list = []
    ent_mask = (ent_positions >= 0)

    for b in range(B):
        t_off = text_offset[b].item()
        for span in batch_spans[b]:
            gt_start_global, gt_end_global, local_attr = span[0], span[1], span[2]
            gt_start_local = gt_start_global - t_off
            gt_end_local = gt_end_global - t_off

            if gt_start_local < 0 or gt_end_local < 0:
                continue

            match_mask = (span_starts == gt_start_local) & (span_ends == gt_end_local)
            match_idx = match_mask.nonzero(as_tuple=True)[0]
            if len(match_idx) == 0:
                continue

            span_idx = match_idx[0].item()

            attr_logits = logits[b, :, local_attr]
            if span_mask is not None:
                attr_logits = attr_logits.masked_fill(span_mask[b] == 0, -1e9)

            span_logits_list.append(attr_logits)
            span_targets_list.append(span_idx)

            if exclusivity_weight > 0:
                span_attr_logits = logits[b, span_idx, :]
                span_attr_logits = span_attr_logits.masked_fill(~ent_mask[b], -1e9)
                excl_logits_list.append(span_attr_logits)
                excl_targets_list.append(local_attr)

    if not span_logits_list:
        zero = torch.tensor(0.0, device=device, requires_grad=True)
        return zero, zero, zero

    all_span_logits = torch.stack(span_logits_list)
    all_span_targets = torch.tensor(span_targets_list, device=device, dtype=torch.long)
    loss_span = F.cross_entropy(all_span_logits, all_span_targets)

    if excl_logits_list and exclusivity_weight > 0:
        all_excl_logits = torch.stack(excl_logits_list)
        all_excl_targets = torch.tensor(excl_targets_list, device=device, dtype=torch.long)
        loss_excl = F.cross_entropy(all_excl_logits, all_excl_targets)
    else:
        loss_excl = torch.tensor(0.0, device=device)

    total = loss_span + exclusivity_weight * loss_excl
    return total, loss_span, loss_excl


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EVALUATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def normalize_value(v):
    if not v:
        return ""
    v = v.strip().lower()
    v = v.replace(" ", "").replace("\u3000", "")
    return v


def fuzzy_match(pred, gt):
    if not pred or not gt:
        return False
    p = normalize_value(pred)
    g = normalize_value(gt)
    if p == g:
        return True
    if g in p or p in g:
        return True
    return False


@torch.no_grad()
def evaluate(model, backbone, dataloader, tokenizer,
             attr_names, device, max_samples=5):
    model.eval()
    n_attrs = len(attr_names)
    per_attr = defaultdict(lambda: {"correct": 0, "total": 0})
    samples = []

    for batch in dataloader:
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
            gt_spans = batch["spans"][b]
            t_off = text_offset_t[b].item()
            selected = batch["selected_attrs"][b]

            for span in gt_spans:
                gt_start_global, gt_end_global, local_attr = span[0], span[1], span[2]
                gt_start_local = gt_start_global - t_off
                gt_end_local = gt_end_global - t_off

                if gt_start_local < 0 or gt_end_local < 0:
                    continue

                if local_attr < len(selected):
                    global_attr = selected[local_attr]
                    attr_name = attr_names[global_attr] if global_attr < n_attrs else "unknown"
                else:
                    attr_name = "unknown"
                per_attr[attr_name]["total"] += 1

                attr_logits = logits[b, :, local_attr]
                if span_mask is not None:
                    attr_logits = attr_logits.masked_fill(span_mask[b] == 0, -1e9)

                probs = torch.sigmoid(attr_logits)
                best_idx = probs.argmax().item()
                pred_start = span_starts[best_idx].item()
                pred_end = span_ends[best_idx].item()

                pred_start_global = pred_start + t_off
                pred_end_global = pred_end + t_off

                tokens_b = input_ids[b].tolist()
                pred_tokens = tokens_b[pred_start_global:pred_end_global + 1]
                gt_tokens = tokens_b[gt_start_global:gt_end_global + 1]
                pred_text = tokenizer.decode(pred_tokens, skip_special_tokens=True)
                gt_text = tokenizer.decode(gt_tokens, skip_special_tokens=True)

                if fuzzy_match(pred_text, gt_text):
                    per_attr[attr_name]["correct"] += 1

                if len(samples) < max_samples:
                    samples.append({
                        "attr": attr_name,
                        "gt": gt_text,
                        "pred": pred_text,
                        "match": fuzzy_match(pred_text, gt_text),
                    })

    results = {}
    total_correct = 0
    total_count = 0
    for attr_name in attr_names:
        s = per_attr[attr_name]
        if s["total"] > 0:
            acc = s["correct"] / s["total"] * 100
            results[attr_name] = {"accuracy": acc, "n_total": s["total"], "n_correct": s["correct"]}
            total_correct += s["correct"]
            total_count += s["total"]

    macro_acc = sum(r["accuracy"] for r in results.values()) / max(1, len(results))
    micro_acc = total_correct / max(1, total_count) * 100

    model.train()
    return results, macro_acc, micro_acc, samples


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TRAINING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def train(args):
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"  Device: CUDA ({torch.cuda.get_device_name(0)})")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("  Device: Apple MPS")
    else:
        device = torch.device("cpu")
        print("  Device: CPU")

    print("=" * 60)
    print("  V90 Local Training — Span Exclusivity + Hard Negatives")
    print("  Backbone: %s" % args.model_id)
    print("  Batch: %d, Epochs: %d" % (args.batch_size, args.num_epochs))
    print("  Exclusivity weight: %.2f" % args.exclusivity_weight)
    print("  Hard negatives: %s" % args.hard_negatives)
    print("=" * 60)

    # Load backbone
    print("\n[1/5] Loading backbone...")
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    backbone = AutoModel.from_pretrained(args.model_id, torch_dtype=torch.float32).to(device)

    # Add [ENT] token
    print("\n[2/5] Setting up [ENT] token...")
    ent_token_id = setup_tokenizer(tokenizer, backbone)

    if args.max_length > 512:
        extend_position_embeddings(backbone, args.max_length)

    # Load metadata
    meta_path = os.path.join(args.data_dir, "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    attr_names = meta["attribute_names"]
    n_attrs = len(attr_names)
    print("  Attributes: %d" % n_attrs)
    for i, name in enumerate(attr_names):
        print("    [%d] %s" % (i, name))

    # Create model
    print("\n[3/5] Creating V82JointSpanMatcher...")
    model = V82JointSpanMatcher(
        hidden_dim=768,
        d_model=args.d_model,
        max_span_len=args.max_span_len,
        dropout=args.dropout,
    ).to(device)

    n_head_params = sum(p.numel() for p in model.parameters())
    print("  Head params: %d (%.1fK)" % (n_head_params, n_head_params / 1000))

    # Load data
    print("\n[4/5] Loading data...")
    train_ds = SpanDataset(
        os.path.join(args.data_dir, "train.jsonl"),
        tokenizer, ent_token_id, attr_names,
        max_length=args.max_length,
        neg_ratio=args.neg_ratio,
        shuffle_attrs=args.shuffle_attrs,
        attr_dropout=args.attr_dropout,
        max_attrs_per_sample=args.max_attrs_per_sample,
        hard_negatives=args.hard_negatives,
    )
    val_ds = SpanDataset(
        os.path.join(args.data_dir, "val.jsonl"),
        tokenizer, ent_token_id, attr_names,
        max_length=args.max_length,
        neg_ratio=args.neg_ratio,
        shuffle_attrs=False,
        attr_dropout=0.0,
        max_attrs_per_sample=args.max_attrs_per_sample,
        hard_negatives=args.hard_negatives,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: collate_fn(b, args.max_length),
        num_workers=0, pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False,
        collate_fn=lambda b: collate_fn(b, args.max_length),
        num_workers=0, pin_memory=False,
    )
    print("  Train: %d items, Val: %d items" % (len(train_ds), len(val_ds)))

    # Optimizer — stage 1: head only (backbone frozen)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    head_params = list(model.parameters())
    optimizer = torch.optim.AdamW(head_params, lr=args.learning_rate, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.num_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print("\n[5/5] Starting training...")
    print("  Steps/epoch: %d, Total steps: %d" % (steps_per_epoch, total_steps))
    print("  Head LR: %s, Warmup: %d steps" % (args.learning_rate, warmup_steps))
    if args.finetune_backbone:
        print("  Backbone LR: %s (active after epoch %d)" % (
            args.backbone_lr, args.freeze_backbone_epochs))
    print("  Loss: L_span + %.2f * L_exclusivity" % args.exclusivity_weight)

    os.makedirs(args.output_dir, exist_ok=True)
    global_step = 0
    best_macro_acc = 0
    backbone_frozen = True

    for epoch in range(args.num_epochs):
        model.train()

        # Unfreeze backbone after warmup epochs
        if args.finetune_backbone and backbone_frozen and epoch >= args.freeze_backbone_epochs:
            print("\n  >>> Unfreezing backbone at epoch %d <<<" % (epoch + 1))
            backbone.train()
            for p in backbone.parameters():
                p.requires_grad = True
            backbone_frozen = False

            backbone_params = list(backbone.parameters())
            optimizer = torch.optim.AdamW([
                {"params": head_params, "lr": args.learning_rate},
                {"params": backbone_params, "lr": args.backbone_lr},
            ], weight_decay=args.weight_decay)

            remaining_steps = total_steps - global_step
            bb_warmup = int(remaining_steps * 0.1)

            def lr_lambda_head_ft(step):
                actual_step = global_step + step
                if actual_step < warmup_steps:
                    return actual_step / max(1, warmup_steps)
                progress = (actual_step - warmup_steps) / max(1, total_steps - warmup_steps)
                return 0.5 * (1 + math.cos(math.pi * progress))

            def lr_lambda_backbone(step):
                if step < bb_warmup:
                    return step / max(1, bb_warmup)
                progress = (step - bb_warmup) / max(1, remaining_steps - bb_warmup)
                return 0.5 * (1 + math.cos(math.pi * progress))

            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, [lr_lambda_head_ft, lr_lambda_backbone])

        is_finetuning = args.finetune_backbone and not backbone_frozen

        epoch_loss = 0
        epoch_loss_span = 0
        epoch_loss_excl = 0
        epoch_batches = 0
        t0 = time.time()

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            ent_positions = batch["ent_positions"].to(device)
            text_offset_t = batch["text_offset"].to(device)
            text_mask = batch["text_mask"].to(device)

            if is_finetuning:
                outputs = backbone(input_ids=input_ids, attention_mask=attention_mask,
                                   output_hidden_states=True)
            else:
                with torch.no_grad():
                    outputs = backbone(input_ids=input_ids, attention_mask=attention_mask,
                                       output_hidden_states=True)

            hidden = outputs.last_hidden_state.float()

            logits, span_starts, span_ends, span_mask = model(
                hidden, ent_positions, text_offset_t, text_mask
            )

            loss, loss_span, loss_excl = compute_loss(
                logits, span_starts, span_ends, span_mask,
                batch["spans"], text_offset_t, ent_positions,
                exclusivity_weight=args.exclusivity_weight,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if is_finetuning:
                torch.nn.utils.clip_grad_norm_(backbone.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            epoch_loss += loss.item()
            epoch_loss_span += loss_span.item()
            epoch_loss_excl += loss_excl.item()
            epoch_batches += 1

            if global_step % args.log_every == 0:
                avg_loss = epoch_loss / epoch_batches
                lrs = scheduler.get_last_lr()
                elapsed = time.time() - t0
                print("  [E%d S%d] loss=%.4f (span=%.4f excl=%.4f) lr=%.2e (%.1fs)" % (
                    epoch + 1, global_step, avg_loss,
                    epoch_loss_span / epoch_batches,
                    epoch_loss_excl / epoch_batches,
                    lrs[0], elapsed))

        avg_loss = epoch_loss / max(1, epoch_batches)
        elapsed = time.time() - t0
        print("\n  Epoch %d: avg_loss=%.4f (%.1fs)" % (epoch + 1, avg_loss, elapsed))

        # Eval
        if (epoch + 1) % args.eval_every == 0:
            print("  Evaluating...")
            backbone.eval()
            results, macro_acc, micro_acc, samples = evaluate(
                model, backbone, val_loader, tokenizer,
                attr_names, device,
            )
            if is_finetuning:
                backbone.train()

            print("  Macro: %.1f%%  Micro: %.1f%%" % (macro_acc, micro_acc))
            for name in attr_names:
                if name in results:
                    r = results[name]
                    print("    %s: %.1f%% (%d/%d)" % (name, r["accuracy"], r["n_correct"], r["n_total"]))

            if samples:
                print("\n  Sample predictions:")
                for s in samples[:5]:
                    mark = "OK" if s["match"] else "MISS"
                    print("    [%s] %s  gt='%s'  pred='%s'" % (mark, s["attr"], s["gt"], s["pred"]))

            if macro_acc > best_macro_acc:
                best_macro_acc = macro_acc
                ckpt_path = os.path.join(args.output_dir, "best_checkpoint.pt")
                save_dict = {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "macro_acc": macro_acc,
                    "micro_acc": micro_acc,
                    "results": results,
                    "args": vars(args),
                    "backbone_model_id": args.model_id,
                    "ent_token_id": ent_token_id,
                    "model_class": "V82JointSpanMatcher",
                    "version": "v90_local",
                }
                if args.finetune_backbone:
                    save_dict["backbone_state_dict"] = backbone.state_dict()
                torch.save(save_dict, ckpt_path)
                print("  Saved best (%.1f%%) -> %s" % (macro_acc, ckpt_path))

        # Epoch checkpoint
        ckpt_path = os.path.join(args.output_dir, "checkpoint_epoch_%d.pt" % (epoch + 1))
        epoch_save = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": avg_loss,
            "args": vars(args),
            "backbone_model_id": args.model_id,
            "ent_token_id": ent_token_id,
        }
        if args.finetune_backbone:
            epoch_save["backbone_state_dict"] = backbone.state_dict()
        torch.save(epoch_save, ckpt_path)
        print("  Checkpoint -> %s" % ckpt_path)

    print("\n" + "=" * 60)
    print("  Training complete! Best macro accuracy: %.1f%%" % best_macro_acc)
    print("=" * 60)


def parse_args():
    p = argparse.ArgumentParser(description="V90 Local Training (Mac M2)")

    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model-id", default="tohoku-nlp/bert-base-japanese")
    p.add_argument("--max-length", type=int, default=512)

    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--max-span-len", type=int, default=12)
    p.add_argument("--dropout", type=float, default=0.4)

    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--num-epochs", type=int, default=5)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--neg-ratio", type=float, default=0.5)

    p.add_argument("--attr-dropout", type=float, default=0.1)
    p.add_argument("--shuffle-attrs", action="store_true")
    p.add_argument("--max-attrs-per-sample", type=int, default=30)

    p.add_argument("--exclusivity-weight", type=float, default=1.0)
    p.add_argument("--hard-negatives", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--finetune-backbone", action="store_true")
    p.add_argument("--backbone-lr", type=float, default=2e-5)
    p.add_argument("--freeze-backbone-epochs", type=int, default=1)

    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=1)

    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
