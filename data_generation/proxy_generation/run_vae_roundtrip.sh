#!/usr/bin/env bash
set -euo pipefail
source ~/envs/proxypose-vae/bin/activate
cd /datasets/lindell-proj/rzhang97/proxypose/data_generation/proxy_generation
nvidia-smi --query-gpu=name,memory.total --format=csv
python vae_roundtrip_test.py \
  --out-dir /datasets/lindell-proj/rzhang97/proxypose/generated.vae_roundtrip \
  --task-id "${SLURM_ARRAY_TASK_ID}" --num-tasks "${SLURM_ARRAY_TASK_COUNT}"
