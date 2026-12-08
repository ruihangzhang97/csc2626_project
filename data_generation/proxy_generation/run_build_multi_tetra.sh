#!/usr/bin/env bash
set -euo pipefail
source ~/envs/proxypose-vae/bin/activate
cd /datasets/lindell-proj/rzhang97/proxypose/data_generation/proxy_generation
python build_multi_tetra_dataset.py \
  --out /datasets/lindell-proj/rzhang97/proxypose/generated.multi_tetra.v1 \
  --num-clips 600 --sets-per-clip 2 --latent-res 256 \
  --task-id "${SLURM_ARRAY_TASK_ID}" --num-tasks "${SLURM_ARRAY_TASK_COUNT}"
