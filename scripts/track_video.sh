#!/bin/bash
set -e
python proxypose++/fast_chunked.py --lora "$1" --video "$2" --queries "$3" --out_dir "$4" --distinct_hues --vis "${@:5}"
python proxypose++/render_axes_vis.py "$4"
