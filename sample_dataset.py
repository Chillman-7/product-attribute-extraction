"""
CSV-only dataset sampler with canonical/non-canonical distribution.

For each of the 42 tracked attributes:
  - Uses only mst_attr_20260509.csv as the data source
  - Deduplicates on (shop_id, item_id, inventory_id)
  - Ensures diversity across attribute values AND shop_id
  - Outputs per-attribute Excel files under sampled_distribution_enlarged/{PIC}/

Each Excel has 4 sheets: Canonical, Non-Canonical, Validation, Funnel.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CSV_PATH = "mst_attr_20260509.csv"
GENRE_ATTR_JSON = "overlap_analysis/level1_genre_filtered_attributes_mapping.json"
OUTPUT_DIR = "sampled_distribution_enlarged"
SAMPLES_PER_ATTR = 50_000
DEDUP_COLS = ["shop_id", "item_id", "inventory_id", "attribute_name"]

PIC_ASSIGNMENTS = {
    "ウエスト": "annotator_1",
    "キッズ・ベビーのサイズ": "annotator_1",
    "バスト": "annotator_1",
    "ヒップ": "annotator_1",
    "メンズ号数": "annotator_1",
    "レディース号数": "annotator_1",
    "洋服の丈": "annotator_1",
    "着丈（トップス・コート・ジャケット）": "annotator_1",
    "スカートのスタイル": "annotator_2",
    "スカート丈": "annotator_2",
    "ネックのスタイル": "annotator_2",
    "パンツのスタイル": "annotator_2",
    "パンツ脚幅": "annotator_2",
    "ブラジャーのスタイル": "annotator_2",
    "ワンピース・ドレスのシルエット": "annotator_2",
    "メンズ靴チップデザイン": "annotator_2",
    "ブーツ丈": "annotator_4",
    "素材": "annotator_4",
    "袖の長さ": "annotator_4",
    "裄丈": "annotator_4",
    "裾の長さ": "annotator_4",
    "日用品・文房具の素材": "annotator_4",
    "容器の形状": "annotator_4",
    "マスクの形状": "annotator_4",
    "IH調理器対応": "annotator_6",
    "TVディスプレイサイズ（型）": "annotator_6",
    "インチ": "annotator_6",
    "ストレージ容量合計": "annotator_6",
    "定格内容積": "annotator_6",
    "洗濯容量": "annotator_6",
    "画面サイズ": "annotator_6",
    "シート取付方法": "annotator_6",
    "トイレットペーパーの種類": "annotator_5",
    "本体・詰め替え": "annotator_5",
    "果実・野菜テイスト": "annotator_5",
    "水の硬度": "annotator_5",
    "洗剤の形状": "annotator_5",
    "炭酸なし/炭酸入り": "annotator_5",
    "おむつのサイズ": "annotator_5",
    "おむつのタイプ": "annotator_5",
    "中古状態": "annotator_3",
    "状態": "annotator_3",
    "対象": "annotator_3",
    "対象年齢": "annotator_3",
    "猫砂の素材": "annotator_3",
    "適正犬種": "annotator_3",
}


# ---------------------------------------------------------------------------
# Load genre-specific dictionary
# ---------------------------------------------------------------------------
def load_dictionary() -> dict[str, dict[str, set[str]]]:
    with open(GENRE_ATTR_JSON, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        genre: {attr: set(vals) for attr, vals in attrs.items()}
        for genre, attrs in raw.items()
    }


# ---------------------------------------------------------------------------
# Stratified diverse subsample (value + shop diversity)
# ---------------------------------------------------------------------------
def stratified_subsample(df: pd.DataFrame, budget: int, value_col: str) -> pd.DataFrame:
    """Subsample df to `budget` rows with maximum value AND shop diversity.

    Two-level diversity:
      1. Distribute rows evenly across unique attribute values.
      2. Within each value, prioritize unique shop_id before repeating shops.
    """
    if len(df) <= budget:
        return df

    unique_vals = df[value_col].nunique()
    per_val = max(1, math.ceil(budget / unique_vals))

    indices = []
    for _, grp in df.groupby(value_col):
        n_needed = min(len(grp), per_val)
        if "shop_id" in grp.columns:
            shop_rank = grp.groupby("shop_id").cumcount()
            grp_sorted = grp.assign(_shop_rank=shop_rank).sort_values(
                ["_shop_rank"], kind="mergesort"
            )
            indices.extend(grp_sorted.index[:n_needed].tolist())
        else:
            indices.extend(grp.sample(n=n_needed, random_state=42).index.tolist())

    sampled = df.loc[indices]

    if len(sampled) > budget:
        sampled = sampled.sample(n=budget, random_state=42)
    elif len(sampled) < budget:
        remaining = df[~df.index.isin(sampled.index)]
        if "shop_id" in remaining.columns:
            shop_rank = remaining.groupby("shop_id").cumcount()
            remaining = remaining.assign(_shop_rank=shop_rank).sort_values(
                ["_shop_rank"], kind="mergesort"
            )
            extra = remaining.head(min(len(remaining), budget - len(sampled)))
        else:
            extra = remaining.sample(
                n=min(len(remaining), budget - len(sampled)), random_state=42
            )
        sampled = pd.concat([sampled, extra])

    sampled = sampled.drop(columns=["_shop_rank"], errors="ignore")
    return sampled


# ---------------------------------------------------------------------------
# Build validation sheet
# ---------------------------------------------------------------------------
def build_validation_sheet(
    canon_df: pd.DataFrame,
    non_canon_df: pd.DataFrame,
    target_canon_pct: float,
) -> pd.DataFrame:
    """Build validation sheet comparing target vs actual proportions per gn1."""
    combined = pd.concat([
        canon_df.assign(_is_canonical=True),
        non_canon_df.assign(_is_canonical=False),
    ])

    if combined.empty:
        return pd.DataFrame()

    actual_agg = (
        combined.groupby("gn1")
        .agg(
            canonical_sample_count=("_is_canonical", "sum"),
            total_sample_count=("_is_canonical", "size"),
        )
        .reset_index()
    )
    actual_agg["non_canonical_sample_count"] = (
        actual_agg["total_sample_count"] - actual_agg["canonical_sample_count"]
    )
    actual_agg["actual_canonical_pct"] = np.where(
        actual_agg["total_sample_count"] > 0,
        (actual_agg["canonical_sample_count"] / actual_agg["total_sample_count"] * 100).round(2),
        0.0,
    )
    actual_agg["actual_non_canonical_pct"] = (100 - actual_agg["actual_canonical_pct"]).round(2)

    actual_agg["target_canonical_pct"] = round(target_canon_pct * 100, 2)
    actual_agg["target_non_canonical_pct"] = round((1 - target_canon_pct) * 100, 2)

    actual_agg["status"] = np.where(
        abs(actual_agg["actual_canonical_pct"] - actual_agg["target_canonical_pct"]) <= 5,
        "PASS", "WARN",
    )

    cols = [
        "gn1", "target_canonical_pct", "actual_canonical_pct",
        "target_non_canonical_pct", "actual_non_canonical_pct",
        "canonical_sample_count", "non_canonical_sample_count",
        "total_sample_count", "status",
    ]
    validation = actual_agg[cols].sort_values("gn1").reset_index(drop=True)

    total_canon = int(validation["canonical_sample_count"].sum())
    total_non = int(validation["non_canonical_sample_count"].sum())
    total_all = int(validation["total_sample_count"].sum())
    overall_actual_pct = round(total_canon / total_all * 100, 2) if total_all > 0 else 0

    summary = pd.DataFrame([{
        "gn1": "OVERALL",
        "target_canonical_pct": round(target_canon_pct * 100, 2),
        "actual_canonical_pct": overall_actual_pct,
        "target_non_canonical_pct": round((1 - target_canon_pct) * 100, 2),
        "actual_non_canonical_pct": round(100 - overall_actual_pct, 2),
        "canonical_sample_count": total_canon,
        "non_canonical_sample_count": total_non,
        "total_sample_count": total_all,
        "status": "PASS" if abs(overall_actual_pct - target_canon_pct * 100) <= 5 else "WARN",
    }])

    return pd.concat([validation, summary], ignore_index=True)


# ---------------------------------------------------------------------------
# Build funnel sheet
# ---------------------------------------------------------------------------
def build_funnel_sheet(funnel_stages: list[tuple[str, int]]) -> pd.DataFrame:
    """Build a transparency sheet showing row counts at each filter stage.

    funnel_stages: list of (stage_name, row_count) tuples in pipeline order.
    """
    initial = funnel_stages[0][1] if funnel_stages else 0
    rows = []
    for stage_name, count in funnel_stages:
        prev = rows[-1]["rows"] if rows else count
        dropped = prev - count
        cum_drop_pct = round((1 - count / initial) * 100, 2) if initial > 0 else 0.0
        rows.append({
            "stage": stage_name,
            "rows": count,
            "dropped_at_this_stage": dropped,
            "cumulative_drop_pct": cum_drop_pct,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Sample a balanced per-attribute dataset")
    ap.add_argument("--csv", default=CSV_PATH, help="Raw attribute master CSV")
    ap.add_argument("--genre-attr-json", default=GENRE_ATTR_JSON,
                    help="JSON mapping genre -> attribute -> allowed values")
    ap.add_argument("--output-dir", default=OUTPUT_DIR)
    ap.add_argument("--samples-per-attr", type=int, default=SAMPLES_PER_ATTR)
    return ap.parse_args()


def main():
    global CSV_PATH, GENRE_ATTR_JSON, OUTPUT_DIR, SAMPLES_PER_ATTR
    cli = parse_args()
    CSV_PATH, GENRE_ATTR_JSON = cli.csv, cli.genre_attr_json
    OUTPUT_DIR, SAMPLES_PER_ATTR = cli.output_dir, cli.samples_per_attr
    overall_start = time.time()
    print("=" * 60)
    print("  CSV-Only Dataset Sampling (sample_dataset.py)")
    print("=" * 60)

    # --- Load dictionary ---
    print("\nStep 1: Loading dictionary …", flush=True)
    dictionary = load_dictionary()
    valid_pairs = {
        (genre, attr) for genre, attrs in dictionary.items() for attr in attrs
    }
    n_pairs = len(valid_pairs)
    print(f"  Dictionary: {len(dictionary)} genres, {n_pairs} (genre, attr) pairs", flush=True)

    target_attrs = set(PIC_ASSIGNMENTS.keys())
    valid_attrs_in_dict = {a for _, a in valid_pairs}
    attrs_to_process = target_attrs & valid_attrs_in_dict
    print(f"  Attributes to process: {len(attrs_to_process)}", flush=True)

    # --- Load CSV ---
    print("\nStep 2: Loading CSV …", flush=True)
    t0 = time.time()
    raw_df = pd.read_csv(CSV_PATH, dtype=str)
    print(f"  Loaded {len(raw_df):,} rows ({time.time()-t0:.1f}s)", flush=True)

    # Global pair filter
    valid_genres = {g for g, _ in valid_pairs}
    df = raw_df[
        raw_df["gn1"].isin(valid_genres) & raw_df["attribute_name"].isin(valid_attrs_in_dict)
    ].copy()
    df["_pair"] = list(zip(df["gn1"], df["attribute_name"]))
    df = df[df["_pair"].isin(valid_pairs)].drop(columns=["_pair"])
    print(f"  After (gn1, attribute) pair filter: {len(df):,} rows", flush=True)

    for col in ["input_value", "title", "sku_info", "pc_caption"]:
        df[col] = df[col].fillna("")

    # --- Process per attribute ---
    print("\nStep 3: Processing per attribute …", flush=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total_attrs = len(attrs_to_process)
    summary_rows = []

    for idx, attr_name in enumerate(sorted(attrs_to_process), 1):
        print(f"\n  [{idx}/{total_attrs}] {attr_name}", flush=True)
        t_attr = time.time()

        funnel = []

        # Stage 1: all rows for this attribute
        attr_df = df[df["attribute_name"] == attr_name].copy()
        funnel.append(("All CSV rows for this attribute", len(attr_df)))
        print(f"    Raw rows: {len(attr_df):,}", flush=True)

        # Stage 2: remove empty input_value
        attr_df = attr_df[attr_df["input_value"].str.strip() != ""].copy()
        funnel.append(("After removing empty input_value", len(attr_df)))

        # Stage 3: compute in_text column (kept for reference, no filtering)
        def _in_text(row):
            val = row["input_value"]
            if not val:
                return False
            return (val in row["title"]) or (val in row["sku_info"]) or (val in row["pc_caption"])

        attr_df["in_text"] = attr_df.apply(_in_text, axis=1)
        n_in_text = int(attr_df["in_text"].sum())
        funnel.append((f"in_text column computed (TRUE={n_in_text:,}, FALSE={len(attr_df)-n_in_text:,})", len(attr_df)))
        print(f"    in_text: TRUE={n_in_text:,}  FALSE={len(attr_df)-n_in_text:,}  (no filter applied)", flush=True)

        # Stage 4: dedup on (shop_id, item_id, inventory_id)
        before_dedup = len(attr_df)
        attr_df = attr_df.drop_duplicates(subset=DEDUP_COLS)
        funnel.append((f"After dedup on ({', '.join(DEDUP_COLS)})", len(attr_df)))
        if before_dedup != len(attr_df):
            print(f"    Dedup: {before_dedup:,} -> {len(attr_df):,}", flush=True)

        # Stage 5: classify canonical / non-canonical
        if attr_df.empty:
            attr_df["is_canonical"] = pd.Series(dtype=bool)
        else:
            attr_df["is_canonical"] = attr_df.apply(
                lambda r: r["input_value"].strip()
                in dictionary.get(r["gn1"], {}).get(r["attribute_name"], set()),
                axis=1,
            )

        canon_df = attr_df[attr_df["is_canonical"]].copy()
        non_canon_df = attr_df[~attr_df["is_canonical"]].copy()
        n_canon = len(canon_df)
        n_non_canon = len(non_canon_df)
        n_total = n_canon + n_non_canon

        # Compute budget from actual data ratio
        if n_total > 0:
            canon_pct = n_canon / n_total
        else:
            canon_pct = 0.5
        canon_budget = round(SAMPLES_PER_ATTR * canon_pct)
        canon_budget = max(1, min(canon_budget, SAMPLES_PER_ATTR - 1)) if n_total > 0 else 0
        non_canon_budget = SAMPLES_PER_ATTR - canon_budget if n_total > 0 else 0

        print(f"    Canonical: {n_canon:,}  Non-canonical: {n_non_canon:,}  "
              f"(budget: {canon_budget:,} / {non_canon_budget:,})", flush=True)

        # Stage 6: stratified subsample
        sampled_canon = stratified_subsample(canon_df, canon_budget, "input_value")
        sampled_non_canon = stratified_subsample(non_canon_df, non_canon_budget, "input_value")

        # Sort
        sampled_canon = sampled_canon.sort_values(
            "input_value", key=lambda s: s.fillna("")
        ).reset_index(drop=True)
        sampled_non_canon = sampled_non_canon.sort_values(
            "input_value", key=lambda s: s.fillna("")
        ).reset_index(drop=True)

        # Build validation & funnel sheets
        validation = build_validation_sheet(sampled_canon, sampled_non_canon, canon_pct)
        funnel_df = build_funnel_sheet(funnel)

        # Write Excel
        pic = PIC_ASSIGNMENTS.get(attr_name, "Unknown")
        pic_dir = os.path.join(OUTPUT_DIR, pic)
        os.makedirs(pic_dir, exist_ok=True)

        safe_name = attr_name.replace("/", "／")
        out_path = os.path.join(pic_dir, f"{safe_name}.xlsx")
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            if not sampled_canon.empty:
                sampled_canon.to_excel(writer, sheet_name="Canonical", index=False)
            else:
                pd.DataFrame().to_excel(writer, sheet_name="Canonical", index=False)
            if not sampled_non_canon.empty:
                sampled_non_canon.to_excel(writer, sheet_name="Non-Canonical", index=False)
            else:
                pd.DataFrame().to_excel(writer, sheet_name="Non-Canonical", index=False)
            if not validation.empty:
                validation.to_excel(writer, sheet_name="Validation", index=False)
            funnel_df.to_excel(writer, sheet_name="Funnel", index=False)

        final_total = len(sampled_canon) + len(sampled_non_canon)
        combined_final = pd.concat([sampled_canon, sampled_non_canon])
        n_shops = combined_final["shop_id"].nunique() if not combined_final.empty else 0
        n_values = combined_final["input_value"].nunique() if not combined_final.empty else 0

        print(f"    -> {pic}/{safe_name}.xlsx  "
              f"canon={len(sampled_canon):,}  non_canon={len(sampled_non_canon):,}  "
              f"total={final_total:,}  shops={n_shops:,}  values={n_values:,}  "
              f"({time.time()-t_attr:.1f}s)", flush=True)

        summary_rows.append({
            "attribute": attr_name,
            "pic": pic,
            "canonical": len(sampled_canon),
            "non_canonical": len(sampled_non_canon),
            "total": final_total,
            "unique_shops": n_shops,
            "unique_values": n_values,
        })

    # --- Summary report ---
    print("\n" + "=" * 90, flush=True)
    print(f"  {'Attribute':<35} {'PIC':<16} {'Canon':>8} {'NonCan':>8} {'Total':>8} {'Shops':>7} {'Vals':>6}")
    print("  " + "-" * 88)
    for r in summary_rows:
        print(f"  {r['attribute'][:35]:<35} {r['pic']:<16} "
              f"{r['canonical']:>8,} {r['non_canonical']:>8,} {r['total']:>8,} "
              f"{r['unique_shops']:>7,} {r['unique_values']:>6,}")
    print("  " + "-" * 88)
    grand_total = sum(r["total"] for r in summary_rows)
    print(f"  {'GRAND TOTAL':<35} {'':<16} {sum(r['canonical'] for r in summary_rows):>8,} "
          f"{sum(r['non_canonical'] for r in summary_rows):>8,} {grand_total:>8,}")
    print("=" * 90)

    # Save summary CSV
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(OUTPUT_DIR, "_summary_report.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\n  Summary report saved to: {summary_path}", flush=True)

    total_elapsed = time.time() - overall_start
    print(f"\nDone. Output written to {OUTPUT_DIR}/", flush=True)
    print(f"Total elapsed: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
