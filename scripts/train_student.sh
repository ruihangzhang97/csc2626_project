#!/bin/bash
set -e
case $1 in
  finetune) python -m accelerate.commands.launch --num_processes "${NGPU:-1}" --mixed_precision no \
                proxyposepro/train_partial_noise.py --config configs/student/finetune_1.3b_256_25f.yaml "${@:2}" ;;
  dmd)      torchrun --standalone --nproc_per_node "${NGPU:-1}" proxyposepro/distill_multitetra.py dmd \
                --config configs/student/dmd_1.3b_512_49f.yaml "${@:2}" ;;
  *) echo "usage: train_student.sh finetune|dmd [extra args]"; exit 1 ;;
esac
