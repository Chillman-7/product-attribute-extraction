#!/usr/bin/env python3
"""
Inference CLI: extract attribute values from a single product listing.

Usage:
    python predict.py \
        --checkpoint local_run/checkpoints/best_checkpoint.pt \
        --meta local_run/meta.json \
        --title "ナイキ レディース コットン ワンピース ブラック M" \
        --description "やわらかい綿100%の素材です。"

    # restrict to some attributes, emit JSON
    python predict.py --checkpoint ... --meta ... --title "..." \
        --attributes カラー ブランド名 --json

Output: for every requested attribute, the highest-scoring span, its score
(sigmoid of the matching logit) and the character text it covers.
"""
import argparse
import json
import os
import sys
import unicodedata

import torch

from train_local import (
    JointSpanMatcher, setup_tokenizer, extend_position_embeddings,
)


def normalize(text):
    return unicodedata.normalize("NFKC", text or "")


def build_input(tokenizer, ent_token_id, attr_names, text_ids, max_length):
    """Assemble [CLS] attr1 [ENT] attr2 [ENT] ... [SEP] text [SEP] for one listing.

    Returns (input_ids, ent_positions, text_offset), mirroring SpanDataset.
    """
    prefix = []
    ent_positions = []
    for name in attr_names:
        prefix.extend(tokenizer.encode(name, add_special_tokens=False))
        prefix.append(ent_token_id)
        ent_positions.append(len(prefix))  # +1 for [CLS]
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    body = text_ids[1:] if text_ids and text_ids[0] == cls_id else text_ids
    ids = [cls_id] + prefix + [sep_id] + body
    if ids[-1] != sep_id:
        ids.append(sep_id)
    text_offset = 1 + len(prefix) + 1
    ids = ids[:max_length]
    ent_positions = [p for p in ent_positions if p < len(ids)]
    return ids, ent_positions, text_offset


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class AttributeExtractor:
    """Loads a trained checkpoint and extracts attribute spans from raw text."""

    def __init__(self, checkpoint, attribute_names, model_id=None,
                 max_length=512, device=None):
        from transformers import AutoTokenizer, AutoModel

        self.device = device or pick_device()
        ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)
        args = ckpt.get("args", {})
        model_id = model_id or ckpt.get("backbone_model_id", "tohoku-nlp/bert-base-japanese")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.backbone = AutoModel.from_pretrained(model_id, torch_dtype=torch.float32).to(self.device)
        self.ent_token_id = setup_tokenizer(self.tokenizer, self.backbone)
        self.max_length = max_length or args.get("max_length", 512)
        if self.max_length > 512:
            extend_position_embeddings(self.backbone, self.max_length)
        if "backbone_state_dict" in ckpt:
            self.backbone.load_state_dict(ckpt["backbone_state_dict"])
        self.backbone.eval()

        self.model = JointSpanMatcher(
            hidden_dim=768,
            d_model=args.get("d_model", 128),
            max_span_len=args.get("max_span_len", 12),
            dropout=args.get("dropout", 0.4),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.attribute_names = list(attribute_names)

    @torch.no_grad()
    def extract(self, title="", description="", sku="", attributes=None):
        attrs = list(attributes or self.attribute_names)
        parts = [normalize(p) for p in (sku, title, description[:3000]) if p]
        text = "\n".join(parts)
        if not text:
            raise ValueError("Provide at least one of title / description / sku")
        text_ids = self.tokenizer.encode(text, add_special_tokens=True,
                                         max_length=self.max_length, truncation=True)
        ids, ent_pos, t_off = build_input(
            self.tokenizer, self.ent_token_id, attrs, text_ids, self.max_length)

        input_ids = torch.tensor([ids], device=self.device)
        hidden = self.backbone(input_ids=input_ids,
                               attention_mask=torch.ones_like(input_ids)).last_hidden_state.float()
        text_len = len(ids) - t_off
        logits, starts, ends, span_mask = self.model(
            hidden,
            torch.tensor([ent_pos], device=self.device),
            torch.tensor([t_off], device=self.device),
            torch.ones(1, max(text_len, 1), dtype=torch.long, device=self.device),
        )
        results = {}
        for j, name in enumerate(attrs[:len(ent_pos)]):
            lg = logits[0, :, j].masked_fill(span_mask[0] == 0, -1e9)
            best = int(lg.argmax())
            s, e = int(starts[best]) + t_off, int(ends[best]) + t_off
            results[name] = {
                "value": self.tokenizer.decode(ids[s:e + 1], skip_special_tokens=True).replace(" ", ""),
                "score": round(float(torch.sigmoid(lg[best])), 4),
                "token_span": [s - t_off, e - t_off],
            }
        return results


def main():
    p = argparse.ArgumentParser(description="Extract product attributes from a listing")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--meta", required=True, help="meta.json written by prep_local.py")
    p.add_argument("--title", default="")
    p.add_argument("--description", default="")
    p.add_argument("--sku", default="")
    p.add_argument("--attributes", nargs="*", help="Subset of attributes (default: all in meta)")
    p.add_argument("--model-id", default=None)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--min-score", type=float, default=0.0, help="Hide predictions below this score")
    p.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    args = p.parse_args()

    if not os.path.isfile(args.meta):
        sys.exit(f"meta file not found: {args.meta}")
    with open(args.meta, encoding="utf-8") as f:
        attr_names = json.load(f)["attribute_names"]
    unknown = set(args.attributes or []) - set(attr_names)
    if unknown:
        sys.exit(f"Unknown attributes: {sorted(unknown)}. Available: {attr_names}")

    extractor = AttributeExtractor(args.checkpoint, attr_names, args.model_id, args.max_length)
    out = extractor.extract(args.title, args.description, args.sku, args.attributes)
    out = {k: v for k, v in out.items() if v["score"] >= args.min_score}

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        for name, r in out.items():
            print(f"{name:<24} {r['value']:<24} score={r['score']:.3f}")


if __name__ == "__main__":
    main()
