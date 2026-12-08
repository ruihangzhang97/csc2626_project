#!/bin/bash
set -e
python proxyposepro/fast_chunked.py --lora "$1" --video "$2" --queries "$3" --out_dir "$4" --distinct_hues --vis "${@:5}"
python proxyposepro/render_axes_vis.py "$4"
