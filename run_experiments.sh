#!/bin/bash
set -e
T=8
mkdir -p logs

echo "=== [1/3] Baseline evaluation and sample ==="
python evaluate.py --checkpoint runs/baseline/best.pt --split val  --threads $T 2>&1 | tee logs/baseline_val.log
python evaluate.py --checkpoint runs/baseline/best.pt --split test --threads $T 2>&1 | tee logs/baseline_test.log
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time" --threads $T 2>&1 | tee logs/baseline_sample.log

echo "=== [2/3] Exp A: Pre-LN, lr 3e-4 ==="
python train.py --module model_refined --out runs/refined_preln --device auto --threads $T 2>&1 | tee logs/refined_preln_train.log
python evaluate.py --module model_refined --checkpoint runs/refined_preln/best.pt --split val --threads $T 2>&1 | tee logs/refined_preln_val.log

echo "=== [3/3] Exp B: Pre-LN, lr 6e-4 ==="
python train.py --module model_refined --out runs/refined_preln_lr6e-4 --lr 6e-4 --device auto --threads $T 2>&1 | tee logs/refined_preln_lr6e-4_train.log
python evaluate.py --module model_refined --checkpoint runs/refined_preln_lr6e-4/best.pt --split val --threads $T 2>&1 | tee logs/refined_preln_lr6e-4_val.log

echo "=== ALL DONE ==="
grep -h "Best validation PPL" logs/*_train.log
