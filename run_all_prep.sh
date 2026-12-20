#!/bin/bash
set -e

PICS=(
  "Ananya"
  "Manju"
  "Manoj"
  "Poorvitha BG"
  "Prabhath Kumar"
  "Sarvesh Balaji"
)

LOG_DIR="prep_logs"
mkdir -p "$LOG_DIR"

for pic in "${PICS[@]}"; do
  safe_name=$(echo "$pic" | tr ' ' '_')
  log_file="${LOG_DIR}/${safe_name}.log"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting: $pic -> $log_file"

  python prep_local.py \
    --input-dir "sampled_distribution_enlarged/${pic}" \
    --output-dir "local_run_${safe_name}" \
    --max-length 1024 \
    --val-ratio 0.2 \
    --min-val-per-attr 20 \
    > "$log_file" 2>&1

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $pic (exit=$?)"
done

echo ""
echo "All 6 PICs completed. Logs in ${LOG_DIR}/"
