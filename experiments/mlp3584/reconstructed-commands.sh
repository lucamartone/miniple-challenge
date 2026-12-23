#!/usr/bin/env bash
set -euo pipefail
: "${PREPARED_DATA:?Set a verified corpus directory}"
[[ ! -e runs/reproduction ]] || { echo "runs/reproduction already exists" >&2; exit 1; }
# Reconstructed from recorded args; run only in the matching materialized workspace.
# No failed attempt is deliberately reproduced; no environment override is claimed as observed.
# Defaults reproduced from the source launcher; historical overrides were not recorded.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export PYTHONUNBUFFERED=1
GPU_ID="${GPU_ID:-0}"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU_ID" --query-gpu=uuid --format=csv,noheader)"
.venv/bin/python -u train.py --data-dir "${PREPARED_DATA}" --out-dir runs/reproduction --mlp-pilot --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 0.0006 --muon-lr 0.0008 --muon-momentum 0.95 --muon-ns-steps 5 --warmup-tokens 10000000 --weight-decay 0.1 --beta1 0.9 --beta2 0.95 --grad-clip 1.0 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --log-interval 10 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode max-autotune-no-cudagraphs --ce-chunk-size 2048 --device auto --dtype bf16 --seed 1337
.venv/bin/python -u train.py --data-dir "${PREPARED_DATA}" --out-dir runs/reproduction --stop-at-step 2000 --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 0.0006 --muon-lr 0.0008 --muon-momentum 0.95 --muon-ns-steps 5 --warmup-tokens 10000000 --weight-decay 0.1 --beta1 0.9 --beta2 0.95 --grad-clip 1.0 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --log-interval 10 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode max-autotune-no-cudagraphs --ce-chunk-size 2048 --device auto --dtype bf16 --seed 1337 --resume runs/reproduction/latest.pt
.venv/bin/python -u train.py --data-dir "${PREPARED_DATA}" --out-dir runs/reproduction --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 0.0006 --muon-lr 0.0008 --muon-momentum 0.95 --muon-ns-steps 5 --warmup-tokens 10000000 --weight-decay 0.1 --beta1 0.9 --beta2 0.95 --grad-clip 1.0 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --log-interval 10 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode max-autotune-no-cudagraphs --ce-chunk-size 2048 --device auto --dtype bf16 --seed 1337 --resume runs/reproduction/latest.pt
