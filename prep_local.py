#!/usr/bin/env python3
"""
Local data preparation: mst_attr CSV or per-attribute Excel files -> train/val JSONL.

Supports two input modes:
  --input   : single mst_attr CSV (legacy)
  --input-dir : directory of per-attribute .xlsx files (Canonical + Non-Canonical sheets)

For --input-dir, field mapping depends on the source_dataset column:
  BigQuery -> name, desc, sku          (value from attribute_value)
  CSV      -> title, sku_info, pc_caption (value from input_value)

Usage:
    python prep_local.py \
        --input-dir data/sampled_distribution \
        --output-dir ./local_run \
        --max-length 256 --val-ratio 0.2 --min-val-per-attr 20
"""
import argparse
import csv
import json
import os
import random
import sys
import unicodedata
from collections import Counter, defaultdict
from tqdm import tqdm

_FW = str.maketrans(
    '\uff21\uff22\uff23\uff24\uff25\uff26\uff27\uff28\uff29\uff2a\uff2b\uff2c\uff2d\uff2e\uff2f'
    '\uff30\uff31\uff32\uff33\uff34\uff35\uff36\uff37\uff38\uff39\uff3a'
    '\uff41\uff42\uff43\uff44\uff45\uff46\uff47\uff48\uff49\uff4a\uff4b\uff4c\uff4d\uff4e\uff4f'
    '\uff50\uff51\uff52\uff53\uff54\uff55\uff56\uff57\uff58\uff59\uff5a'
    '\uff10\uff11\uff12\uff13\uff14\uff15\uff16\uff17\uff18\uff19',
    'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    'abcdefghijklmnopqrstuvwxyz'
    '0123456789',
)


COLUMN_ALIASES = {
    "name": "title",
    "desc": "pc_caption",
    "sku": "sku_info",
    "attribute_value": "input_value",
}

LABEL_BLOCKLIST = {
    ("対象年齢", "大人気"),
    ("適正犬種", "全"),
}

MIN_VALUE_LENGTH = 2


def remap_row(row):
    """Remap BQ column names to prep_local expected names if needed."""
    for bq_col, local_col in COLUMN_ALIASES.items():
        if local_col not in row and bq_col in row:
            row[local_col] = row[bq_col]
    return row


def normalize(s):
    if not s:
        return ""
    return unicodedata.normalize('NFKC', s.translate(_FW))


def find_span_in_tokens(tokenizer, tokens, value):
    """Locate value in the decoded token stream. Returns (start, end_inclusive) or None."""
    token_strs = tokenizer.convert_ids_to_tokens(tokens)

    token_texts = []
    token_starts = []
    char_pos = 0

    for i, tok in enumerate(token_strs):
        if tok in ('[CLS]', '[SEP]', '[PAD]', '[UNK]'):
            token_texts.append('')
            token_starts.append(char_pos)
            continue
        clean = tok[2:] if tok.startswith('##') else tok
        token_texts.append(clean)
        token_starts.append(char_pos)
        char_pos += len(clean)

    recon = ''.join(token_texts).lower()
    val_norm = normalize(value).lower().replace(' ', '')

    if not val_norm or len(val_norm) < 1:
        return None

    idx = recon.find(val_norm)
    if idx < 0:
        return None

    start_tok = None
    end_tok = None
    cum_len = 0

    for i, ttext in enumerate(token_texts):
        if not ttext:
            continue
        tok_start_c = cum_len
        tok_end_c = cum_len + len(ttext)

        if start_tok is None and tok_end_c > idx:
            start_tok = i

        if start_tok is not None and tok_start_c >= idx + len(val_norm):
            end_tok = i
            break

        cum_len = tok_end_c

    if start_tok is not None and end_tok is None:
        end_tok = len(tokens) - 1

    if start_tok is None or end_tok is None or start_tok >= end_tok:
        return None

    # end_tok is exclusive above; make it inclusive for the span format
    end_inclusive = end_tok - 1

    # Verify by decoding back
    span_decoded = tokenizer.decode(tokens[start_tok:end_inclusive + 1], skip_special_tokens=True)
    span_clean = span_decoded.replace(' ', '').lower()
    if val_norm in span_clean or span_clean in val_norm:
        return (start_tok, end_inclusive)

    return None


def load_xlsx_rows(input_dir):
    """Load rows from all .xlsx files in input_dir (Canonical + Non-Canonical sheets)."""
    import openpyxl
    raw_rows = []
    all_attrs = set()
    xlsx_files = sorted(
        f for f in os.listdir(input_dir)
        if f.endswith('.xlsx') and not f.startswith('~$')
    )
    if not xlsx_files:
        print(f"ERROR: No .xlsx files found in {input_dir}")
        sys.exit(1)

    print(f"Found {len(xlsx_files)} Excel files in {input_dir}")
    for fname in xlsx_files:
        fpath = os.path.join(input_dir, fname)
        wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
        for sheet_name in ['Canonical', 'Non-Canonical']:
            if sheet_name not in wb.sheetnames:
                print(f"  WARNING: sheet '{sheet_name}' missing in {fname}, skipping")
                continue
            ws = wb[sheet_name]
            headers = None
            for row_vals in ws.iter_rows(values_only=True):
                if headers is None:
                    headers = [str(h).strip() if h else '' for h in row_vals]
                    continue
                row = dict(zip(headers, row_vals))

                attr = str(row.get('attribute_name', '') or '').strip()
                src = str(row.get('source_dataset', '') or '').strip()

                if src == 'BigQuery':
                    sku = str(row.get('sku', '') or '').strip()
                    title = str(row.get('name', '') or '').strip()
                    desc = str(row.get('desc', '') or '').strip()
                    value = str(row.get('attribute_value', '') or '').strip()
                else:
                    sku = str(row.get('sku_info', '') or '').strip()
                    title = str(row.get('title', '') or '').strip()
                    desc = str(row.get('pc_caption', '') or '').strip()
                    value = str(row.get('input_value', '') or '').strip()
                    if not src:
                        src = 'CSV'

                if not attr or not value or value in ('-', 'nan', '', 'None'):
                    continue

                genre = str(row.get('gn1', '') or '').strip()

                orig = {k: (str(v).strip() if v is not None else '') for k, v in row.items()}
                orig['sheet'] = sheet_name
                raw_rows.append({
                    'attribute_name': attr,
                    'sku': sku,
                    'title': title,
                    'desc': desc,
                    'value': value,
                    'genre': genre,
                    'source_dataset': src,
                    'sheet': sheet_name,
                    'source_file': fname,
                    '_orig': orig,
                })
                all_attrs.add(attr)
        wb.close()
        print(f"  {fname}: loaded {sum(1 for r in raw_rows if r['source_file'] == fname)} rows")

    return raw_rows, all_attrs


def main():
    parser = argparse.ArgumentParser(description="Prepare local training data")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input', help='Path to mst_attr CSV (legacy mode)')
    group.add_argument('--input-dir', help='Directory of per-attribute .xlsx files')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--min-val-per-attr', type=int, default=0,
                        help='Minimum val samples per attribute (enables stratified val split)')
    parser.add_argument('--model-id', default='tohoku-nlp/bert-base-japanese',
                        help='HF tokenizer/backbone id; must match the id used for training')
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--max-rows', type=int, default=0, help='0 = no limit')
    parser.add_argument('--stratified', action='store_true',
                        help='Scan entire CSV, then stratified-sample --max-rows across all attrs')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    csv.field_size_limit(10_000_000)

    print(f"Loading tokenizer ({args.model_id})...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    # --- Pass 1: read rows and discover attributes ---
    use_xlsx = args.input_dir is not None
    raw_rows = []
    all_attrs = set()

    if use_xlsx:
        raw_rows, all_attrs = load_xlsx_rows(args.input_dir)
    elif args.stratified and args.max_rows > 0:
        print(f"Reading CSV: {args.input}")
        buckets = defaultdict(list)
        total_scanned = 0
        with open(args.input, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_scanned += 1
                row = remap_row(row)
                attr = row.get('attribute_name', '').strip()
                value = (row.get('input_value') or '').strip()
                if not attr or not value or value in ('-', 'nan', ''):
                    continue
                all_attrs.add(attr)
                buckets[attr].append(row)
        n_attrs = len(all_attrs)
        per_attr_budget = max(1, args.max_rows // n_attrs)
        print(f"  Scanned {total_scanned:,} rows, {n_attrs} attrs, budget {per_attr_budget}/attr")
        random.seed(42)
        for attr in sorted(buckets.keys()):
            rows = buckets[attr]
            if len(rows) > per_attr_budget:
                rows = random.sample(rows, per_attr_budget)
            raw_rows.extend(rows)
        random.shuffle(raw_rows)
    else:
        print(f"Reading CSV: {args.input}")
        with open(args.input, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if args.max_rows > 0 and i >= args.max_rows:
                    break
                row = remap_row(row)
                attr = row.get('attribute_name', '').strip()
                value = (row.get('input_value') or '').strip()
                if not attr or not value or value in ('-', 'nan', ''):
                    continue
                all_attrs.add(attr)
                raw_rows.append(row)

    attr_list = sorted(all_attrs)
    attr_to_idx = {a: i for i, a in enumerate(attr_list)}
    print(f"  Rows read: {len(raw_rows):,}  |  Unique attrs: {len(attr_list)}")

    # --- Pass 2: tokenize and find spans ---
    random.seed(42)
    all_processed = []

    stats = Counter()
    attr_success = Counter()
    attr_fail = Counter()

    FUNNEL_STAGES = [
        'excel_total', 'after_blocklist', 'after_short_text',
        'after_text_match', 'after_span_find',
    ]
    funnel = defaultdict(lambda: {s: 0 for s in FUNNEL_STAGES})
    for row in raw_rows:
        funnel[row.get('attribute_name', '').strip()]['excel_total'] += 1

    for row_idx, row in enumerate(tqdm(raw_rows, desc="Tokenizing & span-finding", unit="row")):
        attr = row.get('attribute_name', '').strip()
        attr_idx = attr_to_idx[attr]

        if use_xlsx:
            value = row.get('value', '').strip()
            sku = normalize(row.get('sku', ''))
            title = normalize(row.get('title', ''))
            desc = normalize(row.get('desc', ''))
            genre = row.get('genre', '')
            source_ds = row.get('source_dataset', '')
            orig_cols = row.get('_orig', {})
        else:
            value = (row.get('input_value') or '').strip()
            sku = normalize((row.get('sku_info') or '').strip())
            title = normalize((row.get('title') or '').strip())
            desc = normalize((row.get('pc_caption') or '').strip())
            genre = ''
            source_ds = 'csv_legacy'
            orig_cols = {}

        if (attr, value) in LABEL_BLOCKLIST or len(value) < MIN_VALUE_LENGTH:
            stats['skip_noisy_label'] += 1
            continue
        funnel[attr]['after_blocklist'] += 1

        parts = []
        if sku:
            parts.append(sku)
        if title:
            parts.append(title)
        if desc:
            parts.append(desc[:3000])

        text = '\n'.join(parts)
        if not text or len(text) < 10:
            stats['skip_short_text'] += 1
            continue
        funnel[attr]['after_short_text'] += 1

        text_lower = text.lower().replace(' ', '')
        val_lower = normalize(value).lower().replace(' ', '')
        if len(val_lower) >= 2 and val_lower not in text_lower:
            stats['skip_not_in_text'] += 1
            attr_fail[attr] += 1
            continue
        funnel[attr]['after_text_match'] += 1

        tokens = tokenizer.encode(text, add_special_tokens=True,
                                   max_length=args.max_length, truncation=True)

        span = find_span_in_tokens(tokenizer, tokens, value)
        if span is None:
            stats['skip_span_fail'] += 1
            attr_fail[attr] += 1
            continue
        funnel[attr]['after_span_find'] += 1

        start, end = span
        stats['success'] += 1
        attr_success[attr] += 1

        uid = f"{row.get('shop_id', row.get('source_file', ''))}_r{row_idx}_{attr_idx}"

        out_row = {
            'uid': uid,
            'input_ids': tokens,
            'spans': [[start, end, attr_idx]],
            'n_tokens': len(tokens),
            'text': text[:500],
            'source': source_ds,
            'genre': genre,
            'fields': {'sku': sku[:200], 'title': title[:200], 'desc': desc[:300]},
            'ground_truth': value,
            '_orig': orig_cols,
        }
        all_processed.append((attr, out_row))

    # --- Split into train/val ---
    random.shuffle(all_processed)
    train_rows = []
    val_rows = []

    if args.min_val_per_attr > 0:
        attr_row_counts = Counter(attr for attr, _ in all_processed)
        attr_val_budget = {}
        for a in attr_list:
            budget_from_ratio = max(1, int(attr_row_counts.get(a, 0) * args.val_ratio))
            attr_val_budget[a] = max(args.min_val_per_attr, budget_from_ratio)
        attr_val_used = Counter()

        for attr, out_row in all_processed:
            if attr_val_used[attr] < attr_val_budget[attr]:
                val_rows.append(out_row)
                attr_val_used[attr] += 1
            else:
                train_rows.append(out_row)

        print(f"  Stratified val split (min {args.min_val_per_attr}/attr):")
        for a in attr_list:
            print(f"    {a}: {attr_val_used[a]} val / {attr_row_counts[a]} total")
    else:
        for attr, out_row in all_processed:
            if random.random() < args.val_ratio:
                val_rows.append(out_row)
            else:
                train_rows.append(out_row)

    if len(val_rows) == 0 and len(train_rows) > 2:
        val_rows.append(train_rows.pop())

    # --- Write outputs ---
    print(f"\nWriting {len(train_rows):,} train + {len(val_rows):,} val rows...")

    def jsonl_row(r):
        """Return row dict without _orig (too large for JSONL training files)."""
        return {k: v for k, v in r.items() if k != '_orig'}

    with open(os.path.join(args.output_dir, 'train.jsonl'), 'w', encoding='utf-8') as f:
        for r in train_rows:
            f.write(json.dumps(jsonl_row(r), ensure_ascii=False) + '\n')

    with open(os.path.join(args.output_dir, 'val.jsonl'), 'w', encoding='utf-8') as f:
        for r in val_rows:
            f.write(json.dumps(jsonl_row(r), ensure_ascii=False) + '\n')

    meta = {
        'attribute_names': attr_list,
        'n_attrs': len(attr_list),
        'backbone': args.model_id,
        'hidden_dim': 768,
        'max_span_len': 12,
        'text_order': 'sku_name_desc',
        'add_special_tokens': False,
        'n_train': len(train_rows),
        'n_val': len(val_rows),
        'source': 'mst_attr_local (verified in-text spans)',
    }
    with open(os.path.join(args.output_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # --- Per-attribute output ---
    per_attr_base = os.path.join(args.output_dir, 'per_attr')
    print(f"\nWriting per-attribute files to: {per_attr_base}")

    attr_train = {a: [] for a in attr_list}
    attr_val = {a: [] for a in attr_list}

    val_ids = {id(r) for r in val_rows}
    for attr, out_row in all_processed:
        if id(out_row) in val_ids:
            attr_val[attr].append(out_row)
        else:
            attr_train[attr].append(out_row)

    CSV_COLUMNS = [
        'item_id', 'shop_id', 'gn1',
        'title', 'pc_caption', 'sku_info',
        'attribute_name', 'attribute_value', 'source', 'tier', 'label_method',
        'in_text', 'is_canonical', 'source_dataset',
        'genre_id', 'caption',
        'attribute_id', 'image_url',
        'raw_html_description', 'sheet',
    ]
    COLUMN_MERGE = {
        'title': ('title', 'name'),
        'pc_caption': ('pc_caption', 'desc'),
        'sku_info': ('sku_info', 'sku'),
        'attribute_value': ('attribute_value', 'input_value'),
    }
    csv_columns = ['uid', 'ground_truth'] + CSV_COLUMNS

    for attr in attr_list:
        safe_attr = attr.replace('/', '_').replace('（', '(').replace('）', ')')
        attr_dir = os.path.join(per_attr_base, safe_attr)
        os.makedirs(attr_dir, exist_ok=True)

        a_train = attr_train[attr]
        a_val = attr_val[attr]

        for split_name, split_rows in [('train', a_train), ('val', a_val)]:
            with open(os.path.join(attr_dir, f'{split_name}.jsonl'), 'w', encoding='utf-8') as f:
                for r in split_rows:
                    remapped = jsonl_row(r)
                    remapped['spans'] = [[s[0], s[1], 0] for s in r['spans']]
                    f.write(json.dumps(remapped, ensure_ascii=False) + '\n')

            with open(os.path.join(attr_dir, f'{split_name}.csv'), 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=csv_columns)
                writer.writeheader()
                for r in split_rows:
                    orig = r.get('_orig', {})
                    csv_row = {'uid': r['uid'], 'ground_truth': r.get('ground_truth', '')}
                    for col in CSV_COLUMNS:
                        if col in COLUMN_MERGE:
                            primary, fallback = COLUMN_MERGE[col]
                            csv_row[col] = orig.get(primary, '') or orig.get(fallback, '')
                        else:
                            csv_row[col] = orig.get(col, '')
                    writer.writerow(csv_row)

        a_meta = {
            'attribute_names': [attr],
            'n_attrs': 1,
            'backbone': args.model_id,
            'hidden_dim': 768,
            'max_span_len': 12,
            'text_order': 'sku_name_desc',
            'add_special_tokens': False,
            'n_train': len(a_train),
            'n_val': len(a_val),
            'source': 'mst_attr_local (per-attribute)',
        }
        with open(os.path.join(attr_dir, 'meta.json'), 'w', encoding='utf-8') as f:
            json.dump(a_meta, f, ensure_ascii=False, indent=2)

        print(f"  {attr:20s}  train={len(a_train):>5,}  val={len(a_val):>4,}  -> {attr_dir}")

    # --- Funnel Excel ---
    import pandas as pd

    PIC_ASSIGNMENTS = {
        "ウエスト": "annotator_1", "キッズ・ベビーのサイズ": "annotator_1",
        "バスト": "annotator_1", "ヒップ": "annotator_1",
        "メンズ号数": "annotator_1", "レディース号数": "annotator_1",
        "洋服の丈": "annotator_1", "着丈（トップス・コート・ジャケット）": "annotator_1",
        "スカートのスタイル": "annotator_2", "スカート丈": "annotator_2",
        "ネックのスタイル": "annotator_2", "パンツのスタイル": "annotator_2",
        "パンツ脚幅": "annotator_2", "ブラジャーのスタイル": "annotator_2",
        "ワンピース・ドレスのシルエット": "annotator_2", "メンズ靴チップデザイン": "annotator_2",
        "ブーツ丈": "annotator_4", "素材": "annotator_4", "袖の長さ": "annotator_4",
        "裄丈": "annotator_4", "裾の長さ": "annotator_4", "日用品・文房具の素材": "annotator_4",
        "容器の形状": "annotator_4", "マスクの形状": "annotator_4",
        "IH調理器対応": "annotator_6", "TVディスプレイサイズ（型）": "annotator_6",
        "インチ": "annotator_6", "ストレージ容量合計": "annotator_6",
        "定格内容積": "annotator_6", "洗濯容量": "annotator_6",
        "画面サイズ": "annotator_6", "シート取付方法": "annotator_6",
        "トイレットペーパーの種類": "annotator_5", "本体・詰め替え": "annotator_5",
        "果実・野菜テイスト": "annotator_5", "水の硬度": "annotator_5",
        "洗剤の形状": "annotator_5", "炭酸なし/炭酸入り": "annotator_5",
        "おむつのサイズ": "annotator_5", "おむつのタイプ": "annotator_5",
        "中古状態": "annotator_3", "状態": "annotator_3", "対象": "annotator_3",
        "対象年齢": "annotator_3", "猫砂の素材": "annotator_3", "適正犬種": "annotator_3",
    }

    pic_name = None
    for attr in attr_list:
        p = PIC_ASSIGNMENTS.get(attr)
        if p:
            pic_name = p
            break
    if not pic_name:
        pic_name = "Unknown"

    ATTR_EN = {
        "中古状態": "Used Condition", "対象": "Target Audience",
        "対象年齢": "Target Age", "状態": "Condition",
        "猫砂の素材": "Cat Litter Material", "適正犬種": "Suitable Dog Breed",
        "ウエスト": "Waist", "キッズ・ベビーのサイズ": "Kids/Baby Size",
        "バスト": "Bust", "ヒップ": "Hip",
        "メンズ号数": "Men's Size Number", "レディース号数": "Women's Size Number",
        "洋服の丈": "Clothing Length",
        "着丈（トップス・コート・ジャケット）": "Body Length (Tops/Coats/Jackets)",
        "スカートのスタイル": "Skirt Style", "スカート丈": "Skirt Length",
        "ネックのスタイル": "Neckline Style", "パンツのスタイル": "Pants Style",
        "パンツ脚幅": "Pants Leg Width", "ブラジャーのスタイル": "Bra Style",
        "ワンピース・ドレスのシルエット": "Dress Silhouette",
        "メンズ靴チップデザイン": "Men's Shoe Tip Design",
        "ブーツ丈": "Boot Length", "素材": "Material",
        "袖の長さ": "Sleeve Length", "裄丈": "Sleeve + Shoulder Length",
        "裾の長さ": "Hem Length", "日用品・文房具の素材": "Daily Goods/Stationery Material",
        "容器の形状": "Container Shape", "マスクの形状": "Mask Shape",
        "IH調理器対応": "IH Cooker Compatible",
        "TVディスプレイサイズ（型）": "TV Display Size (Type)",
        "インチ": "Inches", "ストレージ容量合計": "Total Storage Capacity",
        "定格内容積": "Rated Internal Volume", "洗濯容量": "Wash Capacity",
        "画面サイズ": "Screen Size", "シート取付方法": "Seat Mounting Method",
        "トイレットペーパーの種類": "Toilet Paper Type",
        "本体・詰め替え": "Main Unit / Refill",
        "果実・野菜テイスト": "Fruit/Vegetable Taste",
        "水の硬度": "Water Hardness", "洗剤の形状": "Detergent Form",
        "炭酸なし/炭酸入り": "Still / Carbonated",
        "おむつのサイズ": "Diaper Size", "おむつのタイプ": "Diaper Type",
    }

    funnel_rows = []
    for attr in attr_list:
        af = funnel[attr]
        initial = af['excel_total']
        for stage in FUNNEL_STAGES:
            remaining = af[stage]
            dropped = initial - remaining
            cum_pct = round(dropped / initial * 100, 1) if initial > 0 else 0.0
            funnel_rows.append({
                'attribute': attr,
                'attribute_en': ATTR_EN.get(attr, attr),
                'stage': stage,
                'rows_remaining': remaining,
                'rows_dropped': dropped,
                'cumulative_drop_pct': cum_pct,
            })

    index_data = [
        {'field': 'excel_total', 'description': 'Total rows loaded from Excel (Canonical + Non-Canonical sheets), after removing rows with empty/invalid attribute values'},
        {'field': 'after_blocklist', 'description': 'Rows remaining after removing entries in LABEL_BLOCKLIST and values shorter than MIN_VALUE_LENGTH (2 chars)'},
        {'field': 'after_short_text', 'description': 'Rows remaining after removing rows where the concatenated model input text (sku_info + title + pc_caption) is empty or shorter than 10 characters'},
        {'field': 'after_text_match', 'description': 'Rows remaining after removing rows where the attribute value is not found as a substring in the concatenated model input text'},
        {'field': 'after_span_find', 'description': 'Rows remaining after tokenization and span-finding -- the final usable count for training/validation'},
    ]

    funnel_xlsx = os.path.join(args.output_dir, f'{pic_name}_funnel.xlsx')
    funnel_df = pd.DataFrame(funnel_rows)
    index_df = pd.DataFrame(index_data)

    with pd.ExcelWriter(funnel_xlsx, engine='openpyxl') as writer:
        index_df.to_excel(writer, sheet_name='Index', index=False)
        funnel_df.to_excel(writer, sheet_name='Funnel', index=False)
    print(f"\n  Funnel report saved to: {funnel_xlsx}")

    # --- Funnel HTML visualization ---
    stage_labels = {
        'excel_total': 'Excel Total',
        'after_blocklist': 'After Blocklist',
        'after_short_text': 'After Short Text',
        'after_text_match': 'After Text Match',
        'after_span_find': 'After Span Find',
    }

    total_funnel = {s: sum(funnel[a][s] for a in attr_list) for s in FUNNEL_STAGES}
    grand_total = total_funnel['excel_total']

    summary_rows_html = ""
    for s in FUNNEL_STAGES:
        val = total_funnel[s]
        pct = val / grand_total * 100 if grand_total > 0 else 0
        bar_w = pct
        dropped = grand_total - val
        summary_rows_html += f"""
        <tr>
          <td style="white-space:nowrap">{stage_labels[s]}</td>
          <td style="text-align:right">{val:,}</td>
          <td style="text-align:right">{dropped:,}</td>
          <td style="text-align:right">{pct:.1f}%</td>
          <td style="width:50%"><div style="background:linear-gradient(90deg,#4f8cff {bar_w:.1f}%,#e8edf3 {bar_w:.1f}%);height:22px;border-radius:4px"></div></td>
        </tr>"""

    attr_cards_html = ""
    for attr in attr_list:
        af = funnel[attr]
        en = ATTR_EN.get(attr, attr)
        initial = af['excel_total']
        rows_html = ""
        for s in FUNNEL_STAGES:
            val = af[s]
            pct = val / initial * 100 if initial > 0 else 0
            bar_w = pct
            dropped = initial - val
            color = '#4f8cff' if s != 'after_span_find' else '#22c55e'
            rows_html += f"""
            <tr>
              <td style="white-space:nowrap">{stage_labels[s]}</td>
              <td style="text-align:right">{val:,}</td>
              <td style="text-align:right">{dropped:,}</td>
              <td style="text-align:right">{pct:.1f}%</td>
              <td style="width:50%"><div style="background:linear-gradient(90deg,{color} {bar_w:.1f}%,#e8edf3 {bar_w:.1f}%);height:20px;border-radius:4px"></div></td>
            </tr>"""

        final = af['after_span_find']
        retention = final / initial * 100 if initial > 0 else 0
        badge_color = '#22c55e' if retention >= 30 else '#f59e0b' if retention >= 10 else '#ef4444'
        attr_cards_html += f"""
        <div style="border:1px solid #e2e8f0;border-radius:8px;padding:16px;margin-bottom:16px">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
            <h3 style="margin:0">{attr} <span style="color:#64748b;font-weight:normal;font-size:0.9em">({en})</span></h3>
            <span style="background:{badge_color};color:#fff;padding:2px 10px;border-radius:12px;font-size:0.85em">{retention:.1f}% retained</span>
          </div>
          <table style="width:100%;border-collapse:collapse;font-size:0.9em">
            <tr style="border-bottom:1px solid #e2e8f0;color:#64748b;font-size:0.85em">
              <th style="text-align:left;padding:4px 8px">Stage</th>
              <th style="text-align:right;padding:4px 8px">Remaining</th>
              <th style="text-align:right;padding:4px 8px">Dropped</th>
              <th style="text-align:right;padding:4px 8px">Retention</th>
              <th style="padding:4px 8px"></th>
            </tr>
            {rows_html}
          </table>
        </div>"""

    from datetime import datetime
    now = datetime.now().strftime('%Y-%m-%d %H:%M')
    funnel_html_content = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Data Loss Funnel - {pic_name}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; max-width: 960px; margin: 20px auto; padding: 0 16px; color: #1e293b; background: #f8fafc; }}
  h1 {{ font-size: 1.5em; }}
  h2 {{ font-size: 1.2em; margin-top: 32px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  table {{ width: 100%; border-collapse: collapse; }}
  td, th {{ padding: 5px 8px; }}
  tr:hover {{ background: #f1f5f9; }}
  .meta {{ color: #64748b; font-size: 0.85em; margin-bottom: 24px; }}
</style></head><body>
<h1>Data Loss Funnel &mdash; {pic_name}</h1>
<div class="meta">Generated: {now} &nbsp;|&nbsp; Total input rows: {grand_total:,} &nbsp;|&nbsp; Final usable: {total_funnel['after_span_find']:,} ({total_funnel['after_span_find']/grand_total*100:.1f}%)</div>

<h2>Overall Summary</h2>
<table>
  <tr style="border-bottom:1px solid #e2e8f0;color:#64748b;font-size:0.85em">
    <th style="text-align:left">Stage</th><th style="text-align:right">Remaining</th><th style="text-align:right">Dropped</th><th style="text-align:right">Retention</th><th></th>
  </tr>
  {summary_rows_html}
</table>

<h2>Per Attribute</h2>
{attr_cards_html}

<h2>Stage Definitions</h2>
<table style="font-size:0.88em">
  <tr style="border-bottom:1px solid #e2e8f0;color:#64748b"><th style="text-align:left">Field</th><th style="text-align:left">Description</th></tr>
  {''.join(f'<tr><td style="white-space:nowrap;font-weight:600">{d["field"]}</td><td>{d["description"]}</td></tr>' for d in index_data)}
</table>
</body></html>"""

    funnel_html_path = os.path.join(args.output_dir, f'{pic_name}_funnel.html')
    with open(funnel_html_path, 'w', encoding='utf-8') as f:
        f.write(funnel_html_content)
    print(f"  Funnel HTML saved to: {funnel_html_path}")

    # --- Report ---
    print(f"\n{'='*60}")
    print(f"  Input rows:  {len(raw_rows):,}")
    for k, v in stats.most_common():
        print(f"  {k:25s}  {v:>8,}")
    print(f"  Train: {len(train_rows):,}  |  Val: {len(val_rows):,}")
    print(f"  Attributes: {len(attr_list)}")

    print("\nData Loss Funnel (per attribute):")
    hdr = f"  {'Attribute':20s}"
    for stage in FUNNEL_STAGES:
        hdr += f" {stage:>16s}"
    print(hdr)
    print(f"  {'-' * (20 + 17 * len(FUNNEL_STAGES))}")
    for attr in attr_list:
        af = funnel[attr]
        line = f"  {attr:20s}"
        for stage in FUNNEL_STAGES:
            line += f" {af[stage]:>16,}"
        print(line)
    totals_line = f"  {'TOTAL':20s}"
    for stage in FUNNEL_STAGES:
        totals_line += f" {sum(funnel[a][stage] for a in attr_list):>16,}"
    print(f"  {'-' * (20 + 17 * len(FUNNEL_STAGES))}")
    print(totals_line)

    print(f"\n  Output: {args.output_dir}")


if __name__ == '__main__':
    main()
