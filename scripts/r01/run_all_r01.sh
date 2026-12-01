#!/usr/bin/env bash
# R0.1 full experiment sequence.  Runs strictly sequentially on ONE GPU so that
# only a single inference process is ever alive.
set -uo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
PY=~/venvs/rpds-r01/bin/python
mkdir -p logs

echo "=== [0/5] instrumentation identity gate $(date -Is)"
$PY -u scripts/r01/verify_capture_identity.py --n 20 2>&1 | tail -6 || { echo "IDENTITY GATE FAILED"; exit 1; }

echo "=== [1/5] val A-F reallocation $(date -Is)"
$PY -u scripts/r01/run_attention_reallocation.py --split val --conditions A,B,C,D,E,F 2>&1 | tail -5

echo "=== [2/5] test A-F reallocation $(date -Is)"
$PY -u scripts/r01/run_attention_reallocation.py --split test --conditions A,B,C,D,E,F 2>&1 | tail -5

echo "=== [3/5] full-layer attention diagnostic (val, condition A) $(date -Is)"
$PY -u scripts/r01/run_attention_diagnostic.py --split val --conditions A --layers 0,1,2,3,4,5 2>&1 | tail -12

echo "=== [4/5] intervention attention-mass check (val, layer 5) $(date -Is)"
$PY -u scripts/r01/run_attention_diagnostic.py --split val --conditions A,D,E,F --layers 5 --out-tag _mass 2>&1 | tail -12

echo "=== [5/5] environment snapshot $(date -Is)"
$PY -u scripts/r01/check_environment.py 2>&1 | tail -5

echo "=== ALL DONE $(date -Is)"
