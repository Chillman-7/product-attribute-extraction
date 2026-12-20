"""Unit tests that run offline (no model download, no GPU)."""
import json

import openpyxl
import torch

from train_local import (
    JointSpanMatcher, SpanDataset, collate_fn, compute_loss, fuzzy_match,
    normalize_value,
)
from predict import build_input


class StubTokenizer:
    cls_token_id, sep_token_id = 1, 2

    def encode(self, text, add_special_tokens=False, **_):
        return [10 + (ord(c) % 50) for c in text]


def test_normalize_and_fuzzy_match():
    assert normalize_value(" Ｂlack　 ") == "ｂlack"
    assert fuzzy_match("ブラック", "ブラック")
    assert fuzzy_match("ブラック系", "ブラック")
    assert not fuzzy_match("レッド", "ブラック")
    assert not fuzzy_match("", "ブラック")


def test_span_enumeration_count():
    m = JointSpanMatcher(hidden_dim=16, d_model=8, max_span_len=3)
    starts, ends = m.enumerate_spans(5, "cpu")
    assert len(starts) == 5 + 4 + 3          # widths 1..3
    assert bool((ends - starts).max() == 2)


def test_forward_shapes_and_loss_backprop():
    torch.manual_seed(0)
    m = JointSpanMatcher(hidden_dim=16, d_model=8, max_span_len=4)
    B, S, T = 2, 12, 6
    hidden = torch.randn(B, S, 16, requires_grad=True)
    ent_pos = torch.tensor([[1, 3], [1, -1]])
    text_offset = torch.tensor([6, 6])
    text_mask = torch.ones(B, T, dtype=torch.long)
    logits, starts, ends, span_mask = m(hidden, ent_pos, text_offset, text_mask)
    assert logits.shape == (B, len(starts), 2)
    spans = [[[6, 7, 0]], [[8, 8, 0]]]
    total, l_span, l_excl = compute_loss(logits, starts, ends, span_mask, spans,
                                         text_offset, ent_pos, exclusivity_weight=1.0)
    assert torch.isfinite(total)
    total.backward()
    assert hidden.grad is not None


def test_dataset_and_collate_layout(tmp_path):
    rec = {"uid": "u1", "input_ids": [1, 30, 31, 32, 2], "spans": [[2, 3, 0]]}
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    ds = SpanDataset(str(path), StubTokenizer(), ent_token_id=99,
                     attr_names=["カラー", "ブランド名"], hard_negatives=False)
    item = ds[0]
    ids = item["input_ids"].tolist()
    # every [ENT] position must actually hold the [ENT] token
    assert all(ids[p] == 99 for p in item["ent_positions"])
    # the shifted span must still cover the original tokens
    s, e, _ = item["spans"][0]
    assert ids[s:e + 1] == [31, 32]
    batch = collate_fn([item], max_length=64)
    assert batch["attention_mask"].sum() == len(ids)


def test_predict_build_input_matches_training_layout():
    ids, ent_pos, t_off = build_input(StubTokenizer(), 99, ["カラー", "ブランド名"],
                                      [1, 30, 31, 2], max_length=64)
    assert all(ids[p] == 99 for p in ent_pos)
    assert ids[t_off - 1] == 2 and ids[t_off] == 30


def test_demo_data_generator(tmp_path):
    import make_demo_data
    import sys
    sys.argv = ["x", "--output-dir", str(tmp_path), "--rows-per-attr", "10"]
    make_demo_data.main()
    files = sorted(tmp_path.glob("*.xlsx"))
    assert len(files) == 4
    wb = openpyxl.load_workbook(files[0], read_only=True)
    assert {"Canonical", "Non-Canonical"} <= set(wb.sheetnames)
    ws = wb["Canonical"]
    header, *rows = list(ws.iter_rows(values_only=True))
    value_i, title_i, desc_i = (header.index(c) for c in ("input_value", "title", "pc_caption"))
    # the labelled value must be findable in the text, or prep would drop the row
    assert all(r[value_i] in (r[title_i] + r[desc_i] + (r[header.index("sku_info")] or "")) for r in rows)
