#!/usr/bin/env python3
"""
Generate a small synthetic Japanese product-listing dataset so the whole
pipeline can be run end to end without any proprietary data.

Writes one Excel file per attribute (sheets: Canonical, Non-Canonical) in the
schema consumed by prep_local.py --input-dir.

Usage:
    python make_demo_data.py --output-dir data/demo --rows-per-attr 120
"""
import argparse
import os
import random

import openpyxl

COLORS = ["ブラック", "ホワイト", "レッド", "ブルー", "グリーン", "ピンク", "グレー", "ネイビー"]
BRANDS = ["ナイキ", "アディダス", "ユニクロ", "ザラ", "ノースフェイス", "プーマ"]
SIZES = ["XS", "XL", "2L", "3L"]
MATERIALS = ["綿", "ポリエステル", "ウール", "麻", "ナイロン", "シルク"]
ITEMS = ["ワンピース", "Tシャツ", "ジャケット", "パーカー", "スカート", "コート"]
FILLER = ["送料無料", "新品未使用", "人気商品", "即日発送", "春夏新作", "大特価"]
GENDER = ["レディース", "メンズ", "キッズ"]

ATTRS = {
    "カラー": COLORS,
    "ブランド名": BRANDS,
    "サイズ（S/M/L）": SIZES,
    "素材（生地・毛糸）": MATERIALS,
}
HEADERS = ["attribute_name", "source_dataset", "shop_id", "item_id", "gn1",
           "title", "sku_info", "pc_caption", "input_value", "is_canonical"]


def make_listing(rng, attr, value):
    vals = {"カラー": rng.choice(COLORS), "ブランド名": rng.choice(BRANDS),
            "サイズ（S/M/L）": rng.choice(SIZES), "素材（生地・毛糸）": rng.choice(MATERIALS)}
    vals[attr] = value
    item = rng.choice(ITEMS)
    title = " ".join([vals["ブランド名"], rng.choice(GENDER), item, vals["カラー"], rng.choice(FILLER)])
    sku = f"サイズ:{vals['サイズ（S/M/L）']} カラー:{vals['カラー']}"
    desc = f"{vals['素材（生地・毛糸）']}素材を使用した{item}です。{rng.choice(FILLER)}。ブランドは{vals['ブランド名']}。"
    # Randomly hide the value from some fields so the model must read varied text.
    if rng.random() < 0.3:
        sku = ""
    return title, sku, desc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="data/demo")
    ap.add_argument("--rows-per-attr", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    for attr, values in ATTRS.items():
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        for sheet, share in (("Canonical", 0.8), ("Non-Canonical", 0.2)):
            ws = wb.create_sheet(sheet)
            ws.append(HEADERS)
            for i in range(int(args.rows_per_attr * share)):
                value = rng.choice(values)
                title, sku, desc = make_listing(rng, attr, value)
                ws.append([attr, "CSV", f"shop{rng.randint(1, 30)}", f"item{i}",
                           "ファッション", title, sku, desc, value, sheet == "Canonical"])
        path = os.path.join(args.output_dir, f"{attr.replace('/', '_')}.xlsx")
        wb.save(path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
