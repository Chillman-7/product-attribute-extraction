#!/usr/bin/env bash
# End-to-end demo: synthetic data -> prep -> train -> evaluate -> HTML report.
# Usage: ./run_pipeline.sh [EPOCHS]   (default 3)
set -euo pipefail

EPOCHS="${1:-3}"
RUN="local_run"
PY="${PYTHON:-python}"
# Demo backbone: multilingual BERT ships safetensors weights, so it loads on any recent
# PyTorch/Transformers. Override with MODEL_ID=tohoku-nlp/bert-base-japanese if your
# environment can load legacy .bin checkpoints.
MODEL_ID="${MODEL_ID:-google-bert/bert-base-multilingual-cased}"
export PYTHONUTF8=1   # safe Japanese output on Windows consoles

echo "[1/5] Generating synthetic dataset"
$PY make_demo_data.py --output-dir data/demo --rows-per-attr 200

echo "[2/5] Preparing train/val JSONL"
$PY prep_local.py --input-dir data/demo --output-dir "$RUN" \
    --model-id "$MODEL_ID" --max-length 128 --val-ratio 0.2 --min-val-per-attr 10

echo "[3/5] Training joint model"
$PY train_local.py --data-dir "$RUN" --output-dir "$RUN/checkpoints" \
    --model-id "$MODEL_ID" --max-length 128 --num-epochs "$EPOCHS" --batch-size 8 --learning-rate 1e-3

echo "[4/5] Evaluating"
$PY eval_to_csv.py --data-dir "$RUN" --checkpoint "$RUN/checkpoints/best_checkpoint.pt" \
    --model-id "$MODEL_ID" --max-length 128 --output-dir "$RUN/eval_results"

echo "[5/5] Inference demo"
$PY predict.py --checkpoint "$RUN/checkpoints/best_checkpoint.pt" --meta "$RUN/meta.json" \
    --model-id "$MODEL_ID" --max-length 128 --title "ナイキ レディース ワンピース ブルー 送料無料" \
    --sku "サイズ:L カラー:ブルー" --description "綿素材を使用したワンピースです。"
