#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$ROOT_DIR/code"
MODELS_DIR="$ROOT_DIR/models"
OUT_DIR="$ROOT_DIR/outputs"
RECON_DIR="$ROOT_DIR/reconstructed_images"

DATA_DIR="${DATA_DIR:-$ROOT_DIR/data}"
EPOCHS="${EPOCHS:-50}"
TUNE_TRIALS="${TUNE_TRIALS:-20}"
TUNE_EPOCHS="${TUNE_EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-8192}"
SEED="${SEED:-0}"

mkdir -p "$MODELS_DIR" "$OUT_DIR" "$RECON_DIR"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
TRAIN_LOG="$OUT_DIR/training_times_${RUN_TAG}.json"
METRICS_JSON="$OUT_DIR/metrics_summary_${RUN_TAG}.json"
METRICS_CSV="$OUT_DIR/metrics_summary_${RUN_TAG}.csv"

FFN_CKPT="$MODELS_DIR/ffn_${RUN_TAG}.pt"
SIREN_CKPT="$MODELS_DIR/siren_${RUN_TAG}.pt"
WIRE_CKPT="$MODELS_DIR/wire_${RUN_TAG}.pt"

run_pipeline() {
  local model_name="$1"
  local ckpt_path="$2"
  local params_json="$OUT_DIR/${model_name}_best_params.json"
  
  echo "----------------------------------------"
  echo ">>> [1/2] Tuning $model_name for $TUNE_TRIALS trials ($TUNE_EPOCHS epochs each) ..."
  echo "----------------------------------------"
  # We use --fast to tune on a partial fraction of data for speed
  python "$CODE_DIR/tune.py" \
    --data-dir "$DATA_DIR" \
    --model "$model_name" \
    --n-trials "$TUNE_TRIALS" \
    --epochs "$TUNE_EPOCHS" \
    --seed "$SEED" \
    --preprocess "images-based-minmax" \
    --fast
  
  # Parse out the best hyperparameters using python json module
  local lr
  local hidden_dim
  local depth
  
  if [ ! -f "$params_json" ]; then
      echo "Error: Best params JSON not found at $params_json. Did tune.py fail?"
      exit 1
  fi

  lr=$(python -c "import json; print(json.load(open('$params_json'))['lr'])")
  hidden_dim=$(python -c "import json; print(json.load(open('$params_json'))['hidden_dim'])")
  depth=$(python -c "import json; print(json.load(open('$params_json'))['depth'])")

  echo "----------------------------------------"
  echo ">>> [2/2] Training $model_name for $EPOCHS epochs ..."
  echo "    Best Params -> LR: $lr | Hidden Dim: $hidden_dim | Depth: $depth"
  echo "----------------------------------------"
  
  python "$CODE_DIR/trainer.py" \
    --data-dir "$DATA_DIR" \
    --model "$model_name" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --lr "$lr" \
    --hidden-dim "$hidden_dim" \
    --depth "$depth" \
    --preprocess "images-based-minmax" \
    --seed "$SEED" \
    --save-path "$ckpt_path" \
    --record-file "$TRAIN_LOG"
}

# Run the pipeline for each model
run_pipeline "ffn" "$FFN_CKPT"
run_pipeline "siren" "$SIREN_CKPT"
run_pipeline "wire" "$WIRE_CKPT"

echo "========================================"
echo ">>> Reconstructing and evaluating all three models..."
echo "========================================"
python "$CODE_DIR/reconstruct_and_eval.py" \
  --data-dir "$DATA_DIR" \
  --output-dir "$RECON_DIR" \
  --preprocess "images-based-minmax" \
  --checkpoints "$FFN_CKPT" "$SIREN_CKPT" "$WIRE_CKPT" \
  --metrics-json "$METRICS_JSON" \
  --metrics-csv "$METRICS_CSV"

echo "Done."
echo "Checkpoints:"
echo "  $FFN_CKPT"
echo "  $SIREN_CKPT"
echo "  $WIRE_CKPT"
echo "Training times JSON: $TRAIN_LOG"
echo "Metrics JSON: $METRICS_JSON"
echo "Metrics CSV: $METRICS_CSV"
echo "Reconstructions: $RECON_DIR"
