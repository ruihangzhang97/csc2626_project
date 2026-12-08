#!/bin/bash
set -e
python proxyposepro/preprocess_encode_multitetra_latents.py --data_dir "$1" --output_dir "$2" --res "${3:-512}" --num_frames "${4:-49}" "${@:5}"
