#!/bin/bash
set -e
STAGE=$1; INIT=$2
case $STAGE in
  1) CFG=configs/teacher/stage1_14b_256_25f.yaml ;;
  2) CFG=configs/teacher/stage2_14b_512_29f.yaml ;;
  3) CFG=configs/teacher/stage3_14b_512_49f.yaml ;;
  *) echo "stage must be 1, 2 or 3"; exit 1 ;;
esac
EXTRA=(); [ -n "$INIT" ] && EXTRA=(--resume_from "$INIT")   # a bare step_N.safetensors starts a new stage at step N
python -m accelerate.commands.launch --num_processes "${NGPU:-1}" --mixed_precision no \
    proxyposepro/train_partial_noise.py --config "$CFG" "${EXTRA[@]}" "${@:3}"
