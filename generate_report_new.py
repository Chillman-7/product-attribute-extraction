#!/usr/bin/env python3
"""
Generate a self-contained HTML report from per-attribute eval CSVs.

Extends generate_report.py with dataset statistics:
  - Training examples (N)        : n_train from meta.json
  - Raw values count             : unique ground_truth values in train + val
  - Error analysis input rows    : n_val (val set fed into eval / error analysis)
  - Non-Canonical rows           : rows where sheet == 'Non-Canonical' in train + val

Reads from per-attribute subdirectories under --base-dir:
  <attr>/meta.json
  <attr>/train.csv, <attr>/val.csv
  <attr>/eval_results/eval_<attr>.csv

Usage:
    python generate_report_new.py \
        --base-dir local_run/per_attr \
        --output report_per_attr.html \
        --total-attrs 46 \
        --team-size 6
"""
import argparse
import csv
import json
import os
import html as html_mod
from collections import defaultdict
from datetime import datetime

ATTR_EN = {
    "中古状態": "Used Condition",
    "対象": "Target Audience",
    "対象年齢": "Target Age",
    "状態": "Condition",
    "猫砂の素材": "Cat Litter Material",
    "適正犬種": "Suitable Dog Breed",
}

GENRE_EN = {
    "CD・DVD": "CD / DVD",
    "TV・オーディオ・カメラ": "TV / Audio / Camera",
    "おもちゃ": "Toys",
    "インテリア・寝具・収納": "Interior / Bedding / Storage",
    "インナー・下着・ナイトウェア": "Innerwear / Underwear / Nightwear",
    "キッズ・ベビー・マタニティ": "Kids / Baby / Maternity",
    "キッチン用品・食器・調理器具": "Kitchen / Tableware / Cookware",
    "サービス・リフォーム": "Services / Renovation",
    "ジュエリー・アクセサリー": "Jewelry / Accessories",
    "スポーツ・アウトドア": "Sports / Outdoor",
    "スマートフォン・タブレット": "Smartphone / Tablet",
    "ダイエット・健康": "Diet / Health",
    "テレビゲーム": "Video Games",
    "バッグ・小物・ブランド雑貨": "Bags / Accessories / Brand Goods",
    "パソコン・周辺機器": "PC / Peripherals",
    "ビール・洋酒": "Beer / Western Liquor",
    "ペット・ペットグッズ": "Pets / Pet Supplies",
    "ホビー": "Hobby",
    "メンズファッション": "Men's Fashion",
    "レディースファッション": "Women's Fashion",
    "医薬品・コンタクト・介護": "Medicine / Contact Lens / Care",
    "家電": "Home Appliances",
    "日本酒・焼酎": "Sake / Shochu",
    "日用品雑貨・文房具・手芸": "Daily Goods / Stationery / Crafts",
    "本・雑誌・コミック": "Books / Magazines / Comics",
    "楽器・音響機器": "Musical Instruments / Audio",
    "美容・コスメ・香水": "Beauty / Cosmetics / Perfume",
    "腕時計": "Watches",
    "花・ガーデン・DIY": "Flowers / Garden / DIY",
    "車用品・バイク用品": "Car / Motorcycle Parts",
    "靴": "Shoes",
}


def discover_attrs(base_dir):
    attrs = []
    for name in sorted(os.listdir(base_dir)):
        d = os.path.join(base_dir, name)
        if not os.path.isdir(d):
            continue
        eval_dir = os.path.join(d, "eval_results")
        if os.path.isdir(eval_dir):
            csvs = [f for f in os.listdir(eval_dir) if f.endswith(".csv")]
            if csvs:
                attrs.append((name, d, os.path.join(eval_dir, csvs[0])))
    return attrs


def load_csv_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_dataset_stats(attr_dir):
    """
    Read meta.json, train.csv, val.csv to extract:
      n_train          - training example count (from meta.json)
      n_val            - val/eval example count (error analysis input rows)
      n_raw_total      - n_train + n_val (total labeled examples before split)
      n_unique_values  - distinct ground_truth values across train + val
      n_non_canonical  - rows from Non-Canonical sheet in train + val
    """
    meta_path = os.path.join(attr_dir, "meta.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

    n_train = meta.get("n_train", 0) or 0
    n_val = meta.get("n_val", 0) or 0

    train_rows = load_csv_rows(os.path.join(attr_dir, "train.csv"))
    val_rows = load_csv_rows(os.path.join(attr_dir, "val.csv"))
    all_split_rows = train_rows + val_rows

    unique_values = set(
        r.get("ground_truth", "").strip()
        for r in all_split_rows
        if r.get("ground_truth", "").strip()
    )

    n_canonical = sum(
        1 for r in all_split_rows
        if str(r.get("sheet", "")).strip() == "Canonical"
    )
    n_non_canonical = sum(
        1 for r in all_split_rows
        if str(r.get("sheet", "")).strip() == "Non-Canonical"
    )

    return {
        "n_train": n_train,
        "n_val": n_val,
        "n_raw_total": n_train + n_val,
        "n_unique_values": len(unique_values),
        "n_canonical": n_canonical,
        "n_non_canonical": n_non_canonical,
    }


def build_data(base_dir):
    attrs = discover_attrs(base_dir)
    results = []
    for attr_name, attr_dir, csv_path in attrs:
        rows = load_csv_rows(csv_path)
        total = len(rows)
        correct = sum(1 for r in rows if r.get("match") == "TRUE")
        misses = [r for r in rows if r.get("match") != "TRUE"]
        acc = correct / total * 100 if total else 0

        genre_stats = defaultdict(lambda: {"correct": 0, "total": 0})
        for r in rows:
            g = r.get("gn1", "") or r.get("genre", "") or "unknown"
            genre_stats[g]["total"] += 1
            if r.get("match") == "TRUE":
                genre_stats[g]["correct"] += 1
        genre_breakdown = []
        for g in sorted(genre_stats.keys()):
            gs = genre_stats[g]
            g_acc = gs["correct"] / gs["total"] * 100 if gs["total"] else 0
            genre_breakdown.append({
                "genre": g, "genre_en": GENRE_EN.get(g, g),
                "correct": gs["correct"],
                "total": gs["total"], "acc": round(g_acc, 1),
            })
        genre_breakdown.sort(key=lambda x: x["acc"])

        ds = load_dataset_stats(attr_dir)

        results.append({
            "attr": attr_name,
            "en": ATTR_EN.get(attr_name, attr_name),
            "correct": correct,
            "miss": len(misses),
            "total": total,
            "acc": round(acc, 1),
            "misses": [
                {
                    "uid": m.get("uid", ""),
                    "gn1": m.get("gn1", "") or m.get("genre", ""),
                    "title": m.get("title", ""),
                    "sku_info": m.get("sku_info", ""),
                    "pc_caption": m.get("pc_caption", ""),
                    "gt": m.get("ground_truth", ""),
                    "pred": m.get("prediction", ""),
                    "sheet": m.get("sheet", ""),
                    "is_canonical": m.get("is_canonical", ""),
                }
                for m in misses
            ],
            "genre_breakdown": genre_breakdown,
            # --- new dataset stats ---
            "n_train": ds["n_train"],
            "n_val": ds["n_val"],
            "n_raw_total": ds["n_raw_total"],
            "n_unique_values": ds["n_unique_values"],
            "n_canonical": ds["n_canonical"],
            "n_non_canonical": ds["n_non_canonical"],
        })
    results.sort(key=lambda r: r["acc"])
    return results


def generate_html(results, output_path, total_attrs=46, team_size=6):
    total_correct = sum(r["correct"] for r in results)
    total_samples = sum(r["total"] for r in results)
    total_miss = sum(r["miss"] for r in results)
    total_train = sum(r["n_train"] for r in results)
    total_val = sum(r["n_val"] for r in results)
    total_non_canonical = sum(r["n_non_canonical"] for r in results)
    n_attrs = len(results)
    micro = round(total_correct / max(1, total_samples) * 100, 1)
    macro = round(sum(r["acc"] for r in results) / max(1, n_attrs), 1)
    today = datetime.now().strftime("%d %b %Y")
    perfect_count = sum(1 for r in results if r["acc"] >= 99.95)
    remaining_attrs = total_attrs - n_attrs

    def esc(s):
        return html_mod.escape(str(s))

    def acc_color(v):
        if v >= 95:
            return "var(--green)"
        if v >= 85:
            return "var(--blue)"
        return "var(--red)"

    def acc_bg(v):
        if v >= 95:
            return "rgba(22,163,74,.08)"
        if v >= 85:
            return "rgba(37,99,235,.06)"
        return "rgba(220,38,38,.06)"

    def acc_label(v):
        if v >= 95:
            return "Excellent"
        if v >= 85:
            return "Good"
        return "Needs Work"

    def status_dot(v):
        c = acc_color(v)
        return f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:{c};margin-right:6px"></span>'

    # ── Accuracy table rows ──────────────────────────────────────────────────
    rows_html = ""
    for i, r in enumerate(results):
        c = acc_color(r["acc"])
        bg = acc_bg(r["acc"])
        miss_link = ""
        if r["miss"] > 0:
            miss_link = f' <a href="#miss-{esc(r["attr"])}" class="miss-link">view&darr;</a>'
        rows_html += f"""<tr style="background:{bg if i % 2 == 0 else 'transparent'}">
  <td>{status_dot(r['acc'])}<strong>{esc(r['attr'])}</strong></td>
  <td class="muted">{esc(r['en'])}</td>
  <td class="num">{r['n_train']}</td>
  <td class="num">{r['n_val']}</td>
  <td class="num">{r['n_canonical']:,}</td>
  <td class="num">{r['n_non_canonical']:,}</td>
  <td class="num">{r['correct']}</td>
  <td class="num" style="color:{'var(--red)' if r['miss'] > 0 else 'var(--muted)'};font-weight:{'600' if r['miss'] > 0 else '400'}">{r['miss']}{miss_link}</td>
  <td class="num">{r['total']}</td>
  <td class="num" style="color:{c};font-weight:700">{r['acc']}%</td>
  <td><div class="bar-track"><div class="bar-fill" style="width:{r['acc']}%;background:{c}"></div></div></td>
</tr>"""

    # ── Miss cards with scrollable eval table ────────────────────────────────
    miss_cards = ""
    for r in results:
        if r["miss"] == 0:
            continue
        miss_rows = ""
        for j, m in enumerate(r["misses"]):
            title_trunc = m['title'][:80] + ('…' if len(m['title']) > 80 else '')
            sku_trunc = m['sku_info'][:40] + ('…' if len(m['sku_info']) > 40 else '')
            caption_trunc = m['pc_caption'][:80] + ('…' if len(m['pc_caption']) > 80 else '')
            row_bg = ' style="background:var(--row-alt)"' if j % 2 == 0 else ''
            miss_rows += f"""<tr{row_bg}>
  <td class="miss-cell-idx">{j + 1}</td>
  <td class="miss-cell-uid" title="{esc(m['uid'])}">{esc(m['uid'][-30:])}</td>
  <td class="miss-cell-genre">{esc(m['gn1'])}</td>
  <td class="miss-cell-title" title="{esc(m['title'])}">{esc(title_trunc)}</td>
  <td class="miss-cell-caption" title="{esc(m['pc_caption'])}">{esc(caption_trunc)}</td>
  <td class="miss-cell-sku" title="{esc(m['sku_info'])}">{esc(sku_trunc)}</td>
  <td><span class="gt-val">{esc(m['gt'])}</span></td>
  <td><span class="pred-val">{esc(m['pred'])}</span></td>
  <td class="miss-cell-sheet">{esc(m['sheet'])}</td>
</tr>"""
        miss_cards += f"""
<div class="miss-card" id="miss-{esc(r['attr'])}">
  <div class="miss-hdr">
    <div class="miss-title">{esc(r['attr'])} <span class="miss-en">{esc(r['en'])}</span></div>
    <span class="miss-badge">{r['miss']} miss{'es' if r['miss'] != 1 else ''} / {r['total']} samples</span>
  </div>
  <div class="miss-scroll">
    <table class="miss-tbl">
      <thead><tr>
        <th>#</th>
        <th>UID</th>
        <th>Genre</th>
        <th>Title</th>
        <th>PC Caption</th>
        <th>SKU</th>
        <th>Ground Truth</th>
        <th>Prediction</th>
        <th>Sheet</th>
      </tr></thead>
      <tbody>{miss_rows}</tbody>
    </table>
  </div>
</div>"""

    # ── Genre breakdown cards ─────────────────────────────────────────────────
    genre_cards = ""
    for r in results:
        gbd = r.get("genre_breakdown", [])
        if not gbd:
            continue
        g_rows = ""
        for j, g in enumerate(gbd):
            gc = acc_color(g["acc"])
            g_row_bg = ' style="background:var(--row-alt)"' if j % 2 == 0 else ''
            g_rows += f"""<tr{g_row_bg}>
  <td>{esc(g['genre'])}<br><span class="muted" style="font-size:.78rem">{esc(g['genre_en'])}</span></td>
  <td class="num">{g['correct']}</td>
  <td class="num">{g['total']}</td>
  <td class="num" style="color:{gc};font-weight:700">{g['acc']}%</td>
  <td><div class="genre-bar-track"><div class="genre-bar-fill" style="width:{g['acc']}%;background:{gc}"></div></div></td>
</tr>"""
        genre_cards += f"""
<div class="genre-card" id="genre-{esc(r['attr'])}">
  <div class="genre-hdr">
    <div class="genre-title">{esc(r['attr'])} <span class="genre-en">{esc(r['en'])}</span></div>
  </div>
  <table class="genre-tbl">
    <thead><tr><th>Genre</th><th class="num">Correct</th><th class="num">Total</th><th class="num">Accuracy</th><th style="width:100px">Visual</th></tr></thead>
    <tbody>{g_rows}</tbody>
  </table>
</div>"""

    perfect_badges = ""
    perfect_attrs = [r for r in results if r["miss"] == 0]
    if perfect_attrs:
        badges = " ".join(
            f'<span class="perfect-badge">{esc(r["attr"])}</span>'
            for r in perfect_attrs
        )
        perfect_badges = f'<div class="perfect-row"><span class="perfect-icon">&#10003;</span> <strong>{len(perfect_attrs)} attribute{"s" if len(perfect_attrs) != 1 else ""} with 100% accuracy:</strong> {badges}</div>'

    chart_labels = json.dumps([r["attr"] for r in results], ensure_ascii=False)
    chart_data = json.dumps([r["acc"] for r in results])
    chart_colors = json.dumps([
        "#16a34a" if r["acc"] >= 95 else "#2563eb" if r["acc"] >= 85 else "#dc2626"
        for r in results
    ])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Catalog SLM - Per-Attribute Performance Report</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #f8fafc; --surface: #ffffff; --surface2: #e2e8f0;
    --text: #1e293b; --muted: #64748b; --blue: #2563eb;
    --green: #16a34a; --red: #dc2626; --orange: #ea580c;
    --row-alt: #f1f5f9; --radius: 10px;
    --shadow: 0 1px 3px rgba(0,0,0,.06), 0 1px 2px rgba(0,0,0,.04);
    --shadow-lg: 0 4px 12px rgba(0,0,0,.08);
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', -apple-system, system-ui, sans-serif; background: var(--bg); color: var(--text); line-height: 1.6; }}
  .container {{ max-width: 1100px; margin: 0 auto; padding: 2.5rem 1.5rem; }}

  .header {{ margin-bottom: 2rem; }}
  .header h1 {{ font-size: 1.75rem; font-weight: 700; color: var(--text); }}
  .header .subtitle {{ color: var(--muted); font-size: .92rem; margin-top: .3rem; }}

  .info-bar {{ display: flex; gap: 1.5rem; flex-wrap: wrap; background: var(--surface); border-radius: var(--radius);
    padding: .9rem 1.25rem; margin-bottom: 1.5rem; box-shadow: var(--shadow); font-size: .85rem; color: var(--muted); align-items: center; }}
  .info-bar .sep {{ color: var(--surface2); }}
  .info-bar strong {{ color: var(--text); }}

  h2 {{ font-size: 1.2rem; font-weight: 700; margin: 2rem 0 .75rem; color: var(--text); }}
  h2 .h2-sub {{ font-weight: 400; color: var(--muted); font-size: .85rem; margin-left: .5rem; }}

  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: .85rem; margin-bottom: 2rem; }}
  .card {{ background: var(--surface); border-radius: var(--radius); padding: 1.2rem 1rem; text-align: center;
    box-shadow: var(--shadow); border: 1px solid var(--surface2); }}
  .card .label {{ font-size: .7rem; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }}
  .card .val {{ font-size: 1.9rem; font-weight: 700; margin: .15rem 0; }}
  .card .note {{ font-size: .78rem; color: var(--muted); }}

  .table-wrap {{ background: var(--surface); border-radius: var(--radius); box-shadow: var(--shadow);
    overflow: hidden; margin-bottom: 2rem; border: 1px solid var(--surface2); overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .85rem; min-width: 900px; }}
  th {{ text-align: left; padding: .7rem .55rem; color: var(--muted); font-weight: 600;
       border-bottom: 2px solid var(--surface2); font-size: .7rem; text-transform: uppercase; letter-spacing: .04em;
       background: var(--bg); white-space: nowrap; }}
  td {{ padding: .5rem .55rem; border-bottom: 1px solid #f1f5f9; }}
  tr:hover td {{ background: rgba(37,99,235,.03); }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .muted {{ color: var(--muted); }}

  .bar-track {{ display: inline-block; width: 100%; max-width: 120px; height: 7px; border-radius: 4px; background: var(--surface2); overflow: hidden; vertical-align: middle; }}
  .bar-fill {{ height: 100%; border-radius: 4px; transition: width .3s; }}

  .miss-link {{ color: var(--blue); font-size: .78rem; text-decoration: none; margin-left: .4rem; font-weight: 500; }}
  .miss-link:hover {{ text-decoration: underline; }}

  .chart-box {{ background: var(--surface); border-radius: var(--radius); padding: 1.25rem; margin-bottom: 2rem;
    box-shadow: var(--shadow); border: 1px solid var(--surface2); }}
  .chart-box canvas {{ max-height: 280px; }}

  .perfect-row {{ background: rgba(22,163,74,.06); border: 1px solid rgba(22,163,74,.15); border-radius: var(--radius);
    padding: .8rem 1.2rem; margin-bottom: 1.25rem; font-size: .88rem; display: flex; align-items: center; flex-wrap: wrap; gap: .5rem; }}
  .perfect-icon {{ color: var(--green); font-size: 1.1rem; font-weight: 700; }}
  .perfect-badge {{ display: inline-block; background: rgba(22,163,74,.1); color: var(--green); font-weight: 600;
    font-size: .8rem; padding: .2rem .6rem; border-radius: 6px; }}

  .miss-card {{ background: var(--surface); border-radius: var(--radius); padding: 1.25rem;
    margin-bottom: 1.25rem; border-left: 4px solid var(--red); box-shadow: var(--shadow); }}
  .miss-hdr {{ margin-bottom: .6rem; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: .5rem; }}
  .miss-title {{ font-weight: 700; font-size: 1rem; }}
  .miss-en {{ color: var(--muted); font-weight: 400; font-size: .88rem; margin-left: .3rem; }}
  .miss-badge {{ background: rgba(220,38,38,.08); color: var(--red); font-size: .78rem;
    font-weight: 700; padding: .25rem .7rem; border-radius: 6px; white-space: nowrap; }}
  .miss-scroll {{ max-height: 400px; overflow: auto; border: 1px solid var(--surface2); border-radius: 8px; }}
  .miss-tbl {{ min-width: 1100px; width: 100%; border-collapse: collapse; }}
  .miss-tbl th {{ background: #fef2f2; color: var(--red); font-size: .7rem; position: sticky; top: 0; z-index: 1;
    padding: .55rem .5rem; text-align: left; text-transform: uppercase; letter-spacing: .04em;
    font-weight: 600; border-bottom: 2px solid var(--surface2); white-space: nowrap; }}
  .miss-tbl td {{ font-size: .82rem; padding: .45rem .5rem; border-bottom: 1px solid #f1f5f9; white-space: nowrap; }}
  .miss-tbl tr:hover td {{ background: rgba(220,38,38,.03); }}
  .miss-cell-idx {{ color: var(--muted); font-size: .75rem; width: 30px; text-align: center; }}
  .miss-cell-uid {{ max-width: 180px; overflow: hidden; text-overflow: ellipsis; font-size: .75rem; color: var(--muted); }}
  .miss-cell-genre {{ max-width: 140px; overflow: hidden; text-overflow: ellipsis; }}
  .miss-cell-title {{ max-width: 220px; overflow: hidden; text-overflow: ellipsis; }}
  .miss-cell-caption {{ max-width: 220px; overflow: hidden; text-overflow: ellipsis; color: var(--muted); font-size: .8rem; }}
  .miss-cell-sku {{ max-width: 140px; overflow: hidden; text-overflow: ellipsis; color: var(--muted); font-size: .8rem; }}
  .miss-cell-sheet {{ font-size: .75rem; color: var(--muted); }}
  .gt-val {{ color: var(--green); font-weight: 600; }}
  .pred-val {{ color: var(--red); font-weight: 600; }}

  .genre-card {{ background: var(--surface); border-radius: var(--radius); padding: 1.25rem;
    margin-bottom: 1rem; border-left: 4px solid var(--blue); box-shadow: var(--shadow); }}
  .genre-card .genre-hdr {{ margin-bottom: .6rem; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: .5rem; }}
  .genre-card .genre-title {{ font-weight: 700; font-size: 1rem; }}
  .genre-card .genre-en {{ color: var(--muted); font-weight: 400; font-size: .88rem; margin-left: .3rem; }}
  .genre-tbl {{ border: 1px solid var(--surface2); border-radius: 8px; overflow: hidden; width: 100%; border-collapse: collapse; font-size: .88rem; min-width: unset; }}
  .genre-tbl th {{ background: rgba(37,99,235,.05); color: var(--blue); font-size: .72rem; text-transform: uppercase;
    letter-spacing: .04em; font-weight: 600; padding: .55rem .6rem; text-align: left; border-bottom: 2px solid var(--surface2); white-space: normal; }}
  .genre-tbl td {{ padding: .45rem .6rem; border-bottom: 1px solid #f1f5f9; }}
  .genre-tbl tr:hover td {{ background: rgba(37,99,235,.03); }}
  .genre-bar-track {{ display: inline-block; width: 80px; height: 6px; border-radius: 3px; background: var(--surface2); overflow: hidden; vertical-align: middle; }}
  .genre-bar-fill {{ height: 100%; border-radius: 3px; }}

  .legend {{ display: flex; gap: 1.5rem; font-size: .8rem; color: var(--muted); margin-bottom: 1rem; flex-wrap: wrap; }}
  .legend-item {{ display: flex; align-items: center; gap: .35rem; }}
  .legend-dot {{ width: 10px; height: 10px; border-radius: 3px; }}

  .section-note {{ background: rgba(234,88,12,.06); border: 1px solid rgba(234,88,12,.15); border-radius: var(--radius);
    padding: .7rem 1.1rem; font-size: .83rem; color: var(--orange); margin-bottom: 1rem; }}

  .footer {{ text-align: center; color: var(--muted); font-size: .78rem; margin-top: 3rem;
    padding-top: 1.5rem; border-top: 1px solid var(--surface2); }}

  @media print {{
    body {{ background: #fff; }}
    .chart-box, .miss-link {{ page-break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>Catalog SLM &mdash; Per-Attribute Performance Report</h1>
    <p class="subtitle">Span-extraction model (BERT-Japanese) evaluated independently per attribute</p>
  </div>

  <div class="info-bar">
    <div><strong>{total_attrs}</strong> total attributes in scope</div>
    <span class="sep">|</span>
    <div><strong>{n_attrs}</strong> attributes evaluated so far</div>
    <span class="sep">|</span>
    <div><strong>{remaining_attrs}</strong> remaining</div>
    <span class="sep">|</span>
    <div><strong>{team_size}</strong> team members</div>
    <span class="sep">|</span>
    <div>Generated <strong>{today}</strong></div>
  </div>

  <div class="cards">
    <div class="card">
      <div class="label">Macro Accuracy</div>
      <div class="val" style="color:{acc_color(macro)}">{macro}%</div>
      <div class="note">avg across {n_attrs} attrs</div>
    </div>
    <div class="card">
      <div class="label">Micro Accuracy</div>
      <div class="val" style="color:{acc_color(micro)}">{micro}%</div>
      <div class="note">{total_correct} / {total_samples} correct</div>
    </div>
    <div class="card">
      <div class="label">Perfect Attrs</div>
      <div class="val" style="color:var(--green)">{perfect_count}</div>
      <div class="note">100% accuracy</div>
    </div>
    <div class="card">
      <div class="label">Total Misses</div>
      <div class="val" style="color:{'var(--red)' if total_miss > 0 else 'var(--green)'}">{total_miss}</div>
      <div class="note">{round(total_miss / max(1, total_samples) * 100, 1)}% miss rate</div>
    </div>
    <div class="card">
      <div class="label">Training Examples</div>
      <div class="val" style="color:var(--blue)">{total_train:,}</div>
      <div class="note">across {n_attrs} attrs</div>
    </div>
    <div class="card">
      <div class="label">Progress</div>
      <div class="val" style="color:var(--blue)">{round(n_attrs / max(1, total_attrs) * 100)}%</div>
      <div class="note">{n_attrs} / {total_attrs} attrs done</div>
    </div>
  </div>

  <h2>Accuracy by Attribute<span class="h2-sub">sorted lowest to highest</span></h2>
  <div class="chart-box"><canvas id="accChart"></canvas></div>

  <div class="legend">
    <div class="legend-item"><span class="legend-dot" style="background:#16a34a"></span> &ge;95% Excellent</div>
    <div class="legend-item"><span class="legend-dot" style="background:#2563eb"></span> &ge;85% Good</div>
    <div class="legend-item"><span class="legend-dot" style="background:#dc2626"></span> &lt;85% Needs Work</div>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Attribute</th>
          <th>English</th>
          <th class="num" title="Number of training examples used to fine-tune the model">Train N</th>
          <th class="num" title="Validation rows fed into error analysis">Eval N</th>
          <th class="num" title="Rows from Canonical sheet in train + val">Canonical</th>
          <th class="num" title="Rows from Non-Canonical sheet in train + val">Non-Canonical</th>
          <th class="num">Correct</th>
          <th class="num">Miss</th>
          <th class="num">Total</th>
          <th class="num">Accuracy</th>
          <th style="width:140px">Visual</th>
        </tr>
      </thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>

  <h2>Miss Details<span class="h2-sub">{total_miss} misses across {sum(1 for r in results if r['miss'] > 0)} attributes</span></h2>
  {perfect_badges}
  {miss_cards}

  <h2>Genre Breakdown<span class="h2-sub">accuracy by genre within each attribute</span></h2>
  {genre_cards}

  <div class="footer">Catalog SLM &mdash; Per-Attribute Performance Report &middot; {n_attrs} / {total_attrs} attributes &middot; {team_size} team members &middot; {today}</div>
</div>

<script>
Chart.defaults.color = '#64748b';
Chart.defaults.font.family = "'Inter', -apple-system, system-ui, sans-serif";
new Chart(document.getElementById('accChart'), {{
  type: 'bar',
  data: {{
    labels: {chart_labels},
    datasets: [{{
      label: 'Accuracy %',
      data: {chart_data},
      backgroundColor: {chart_colors},
      borderRadius: 5,
      barThickness: 28,
    }}]
  }},
  options: {{
    indexAxis: 'y',
    plugins: {{
      legend: {{ display: false }},
      tooltip: {{ callbacks: {{ label: ctx => ctx.raw + '%' }} }}
    }},
    scales: {{
      x: {{ min: 0, max: 100,
        grid: {{ color: 'rgba(0,0,0,.06)' }},
        ticks: {{ callback: v => v + '%', font: {{ size: 11 }} }}
      }},
      y: {{ grid: {{ display: false }}, ticks: {{ font: {{ size: 12, weight: 500 }} }} }}
    }}
  }}
}});
</script>
</body>
</html>"""

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Report written to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate per-attribute performance report with dataset statistics")
    parser.add_argument("--base-dir", required=True, help="Directory with per-attribute subdirectories")
    default_output = f"report_per_attr_{datetime.now().strftime('%d_%b_%Y').lower()}.html"
    parser.add_argument("--output", default=default_output, help="Output HTML path")
    parser.add_argument("--total-attrs", type=int, default=46, help="Total attributes in the project scope")
    parser.add_argument("--team-size", type=int, default=6, help="Number of team members")
    args = parser.parse_args()

    results = build_data(args.base_dir)
    if not results:
        print(f"No eval results found in {args.base_dir}")
        return

    print(f"Found {len(results)} attributes:")
    for r in results:
        print(
            f"  {r['attr']:15s}  acc={r['acc']:5.1f}%  "
            f"train={r['n_train']:>5,}  val={r['n_val']:>4,}  "
            f"canonical={r['n_canonical']:>5,}  non_canonical={r['n_non_canonical']:>4,}"
        )

    generate_html(results, args.output,
                  total_attrs=args.total_attrs, team_size=args.team_size)


if __name__ == "__main__":
    main()
