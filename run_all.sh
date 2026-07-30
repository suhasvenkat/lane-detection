#!/bin/bash
# Full pipeline runner — runs sequentially in one terminal session.
# Usage:
#   bash run_all.sh synthetic          — retune + train on synthetic data
#   bash run_all.sh culane             — train on full CULane (skips retuning, Optuna already done)
#   bash run_all.sh culane --retune    — also rerun Optuna on CULane
set -e
PYTHON=/opt/anaconda3/envs/mask/bin/python
DATA=${1:-synthetic}
RETUNE=${2:-""}

if [ "$DATA" = "culane" ]; then
  DATA_PATH=/Users/suhasvenkat/Projects/Lane_detection/data/CULane
  # 20+5 epochs: ~20-25 hrs on MPS overnight (Optuna already done on real data)
  EPOCHS=20
  FT_EPOCHS=5
else
  DATA_PATH=/Users/suhasvenkat/Projects/Lane_detection/data/SyntheticLane
  EPOCHS=50
  FT_EPOCHS=10
fi

echo "======================================"
echo " Lane Detection Full Pipeline"
echo " Data:    $DATA_PATH"
echo " Epochs:  ${EPOCHS} + ${FT_EPOCHS} fine-tune"
echo "======================================"

if [ "$DATA" = "synthetic" ] || [ "$RETUNE" = "--retune" ]; then
  # Step 1: Optuna tuning — ERFNet
  echo -e "\n[1/5] Hyperparameter tuning: ERFNet"
  $PYTHON training/tune_hyperparams.py \
    --model erfnet --data $DATA_PATH \
    --trials 20 --fast_epochs 8 \
    --out training/optuna_runs

  # Step 2: Optuna tuning — PolyLaneNet
  echo -e "\n[2/5] Hyperparameter tuning: PolyLaneNet"
  $PYTHON training/tune_hyperparams.py \
    --model polylane --data $DATA_PATH \
    --trials 20 --fast_epochs 8 \
    --out training/optuna_runs
else
  echo -e "\n[1/5] Skipping Optuna — using existing best params from training/optuna_runs/"
  echo "[2/5] (skipped)"
fi

# Step 3: Final training — ERFNet
echo -e "\n[3/5] Final training: ERFNet (${EPOCHS} epochs + ${FT_EPOCHS} fine-tune)"
$PYTHON training/train_final.py \
  --model erfnet --data $DATA_PATH \
  --epochs $EPOCHS --ft_epochs $FT_EPOCHS \
  --optuna_dir training/optuna_runs \
  --out backend/weights

# Step 4: Final training — PolyLaneNet
echo -e "\n[4/5] Final training: PolyLaneNet (${EPOCHS} epochs + ${FT_EPOCHS} fine-tune)"
$PYTHON training/train_final.py \
  --model polylane --data $DATA_PATH \
  --epochs $EPOCHS --ft_epochs $FT_EPOCHS \
  --optuna_dir training/optuna_runs \
  --out backend/weights

# Step 5: Evaluation
echo -e "\n[5/5] Evaluation on test set"
$PYTHON evaluation/evaluate.py \
  --data $DATA_PATH \
  --weights_dir backend/weights \
  --out evaluation/results.json

echo -e "\n======================================"
echo " Pipeline complete!"
echo " Results: evaluation/results.json"
echo " Weights: backend/weights/"
echo "======================================"
