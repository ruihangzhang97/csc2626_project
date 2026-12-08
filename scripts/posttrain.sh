#!/bin/bash
set -e
case $1 in
  hands_query) CFG=configs/posttrain/hands_query_ego100.yaml ;;
  hands_automatic) CFG=configs/posttrain/hands_automatic_ego100.yaml ;;
  faces_query) CFG=configs/posttrain/faces_query_5pt.yaml ;;
  faces_automatic) CFG=configs/posttrain/faces_automatic_5pt.yaml ;;
  *) echo "task: hands_query | hands_automatic | faces_query | faces_automatic"; exit 1 ;;
esac
python -m accelerate.commands.launch --num_processes "${NGPU:-1}" --mixed_precision no \
    proxyposepro/train_partial_noise.py --config "$CFG" --resume_from "$2" "${@:3}"
