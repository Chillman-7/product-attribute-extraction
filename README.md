# Product Attribute Extraction

**Span-extraction NLP system that pulls structured product attributes (color, size, material, condition, target audience, etc.) out of unstructured Japanese e-commerce listings.**

`Python` · `PyTorch` · `Hugging Face Transformers` · `BERT (Japanese)` · `NLP` · `Information Extraction` · `Named Entity Recognition` · `Apple MPS / CUDA`

---

## Overview

E-commerce catalogs contain millions of listings whose attributes live inside free-text titles, descriptions, and SKU fields. This project extracts attribute values directly from that text as **spans**, so every prediction is traceable to the source field it came from.

The system covers the full ML lifecycle: dataset sampling, preprocessing, training, evaluation, and automated reporting, across **40+ product attributes** and multiple product genres.

## Key Features

- **Joint span-extraction model**: attribute names and product text are encoded together in a single forward pass (GLiNER-style). Attribute embeddings come from `[ENT]` token hidden states, so they are context-dependent.
- **Span exclusivity loss**: a span-level cross-entropy plus an exclusivity term that keeps one span from being claimed by competing attributes.
- **Hard-negative mining via confusion groups**: curated sets of easily confused attributes (e.g. `Color` vs `Representative Color`, `Brand` vs `Series`, `Target` vs `Target Age`) are sampled as negatives to sharpen decision boundaries.
- **Japanese-native backbone**: `tohoku-nlp/bert-base-japanese` with extended position embeddings for long inputs, and optional staged backbone fine-tuning (freeze, then unfreeze at a lower learning rate).
- **Canonical / non-canonical data sampling**: sampling is balanced across attribute values and shops to limit head-value and seller bias.
- **Hardware-portable training**: runs on CUDA, Apple Silicon (MPS), or CPU.
- **Per-attribute evaluation and reporting**: exports predictions with the source field identified, and builds a self-contained HTML report.

## Architecture

```
 Titles / descriptions / SKU info  ─┐
                                    ├─►  [ATTR names][ENT] ... product text  ─►  BERT encoder
 Attribute names (as [ENT] tokens) ─┘                                                  │
                                                                                       ▼
                         span enumeration (width ≤ max_span_len)  ◄──  hidden states
                                                │
                         span FFN + width embedding ──┐
                                                      ├─►  scaled dot-product scores  ─►  span CE + exclusivity CE
                         attribute FFN ───────────────┘
```

## Pipeline

| Stage | Script | Purpose |
|---|---|---|
| 1. Sample | `sample_dataset.py` | Deduplicates the raw catalog and samples per attribute, balancing attribute values and shops. Outputs per-attribute Excel files (Canonical, Non-Canonical, Validation, Funnel sheets). |
| 2. Prepare | `prep_local.py` | Converts Excel or CSV into tokenized train/val JSONL with span annotations and a stratified validation split. Accepts `--model-id` so the tokenizer matches the backbone. |
| 3. Train | `train_local.py` | Trains the span matcher with exclusivity loss and hard negatives. |
| 4. Evaluate | `eval_to_csv.py` | Writes per-attribute CSVs of ground truth vs. prediction with the source field. |
| 5. Orchestrate | `run_per_attr.py` | Trains and evaluates one model per attribute and prints a summary table. |
| 6. Report | `generate_report_new.py` | Builds an HTML report with dataset statistics and accuracy per attribute and genre. |

## Getting Started

```bash
git clone https://github.com/Patilzzz6/product-attribute-extraction.git
cd product-attribute-extraction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Quick start (no proprietary data needed)

```bash
bash run_pipeline.sh 3     # synthetic data -> prep -> train -> evaluate -> predict
make test                  # unit tests
```

### 1. Prepare data

Place per-attribute `.xlsx` files (with `Canonical` and `Non-Canonical` sheets) in a directory, then run:

```bash
python prep_local.py \
  --input-dir data/sampled_distribution/<annotator> \
  --output-dir local_run \
  --max-length 1024 --val-ratio 0.2 --min-val-per-attr 20
```

### 2. Train

```bash
python train_local.py \
  --data-dir local_run \
  --output-dir local_run/checkpoints \
  --model-id tohoku-nlp/bert-base-japanese \
  --num-epochs 5 --batch-size 4 \
  --finetune-backbone --backbone-lr 2e-5 --freeze-backbone-epochs 1
```

### 3. Evaluate

```bash
python eval_to_csv.py \
  --data-dir local_run \
  --checkpoint local_run/checkpoints/best_checkpoint.pt \
  --output-dir local_run/eval_results
```

### 4. Predict on a new listing

```bash
python predict.py --checkpoint local_run/checkpoints/best_checkpoint.pt \
  --meta local_run/meta.json --title "ナイキ レディース ワンピース ブルー" --json
```

### 5. Per-attribute training and report

```bash
python run_per_attr.py --base-dir local_run/per_attr --num-epochs 5 --finetune-backbone
python generate_report_new.py --base-dir local_run/per_attr --output report_per_attr.html
```

## Key Hyperparameters

| Flag | Default | Description |
|---|---|---|
| `--max-span-len` | 12 | Longest candidate span, in tokens |
| `--d-model` | 128 | Projection size for span/attribute matching |
| `--exclusivity-weight` | 1.0 | Weight of the span-exclusivity loss |
| `--neg-ratio` | 0.5 | Share of negative attributes per sample |
| `--hard-negatives` | on | Enable confusion-group negative mining |
| `--attr-dropout` | 0.1 | Randomly drops attribute prompts for robustness |
| `--freeze-backbone-epochs` | 1 | Epochs the backbone stays frozen before fine-tuning |

## Repository Structure

```
├── sample_dataset.py        # Dataset sampling and deduplication
├── prep_local.py            # Span-annotated JSONL preparation
├── make_demo_data.py        # Synthetic dataset for the demo
├── predict.py               # Inference CLI
├── run_pipeline.sh          # One-command end-to-end demo
├── tests/                   # Unit tests (pytest)
├── train_local.py           # Model, loss, and training loop
├── eval_to_csv.py           # Per-attribute evaluation export
├── run_per_attr.py          # Per-attribute train + eval orchestrator
├── generate_report_new.py   # HTML report generator
├── requirements.txt
└── data/                    # Local data (git-ignored)
```

## Backbone Note

`tohoku-nlp/bert-base-japanese` only ships a legacy `.bin` checkpoint that recent PyTorch/Transformers refuse to load. The demo therefore defaults to `google-bert/bert-base-multilingual-cased`; set `MODEL_ID` to use another backbone.

## Data Note

The training data (marketplace listings) is proprietary and is not included in this repository. The code expects per-attribute Excel files in the format described in `prep_local.py`.

## Tech Stack

Python, PyTorch, Hugging Face Transformers, pandas, NumPy, openpyxl, tqdm, Bash

## License

Released under the [MIT License](LICENSE).
