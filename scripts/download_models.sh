#!/bin/bash
set -e
cd "$(dirname "$0")/.."
python - "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repos = ["Wan-AI/Wan2.1-T2V-1.3B"] + (["Wan-AI/Wan2.1-T2V-14B"] if "--with-14b" in sys.argv else [])
for r in repos:
    snapshot_download(r, local_dir=f"models/{r}")
    print("downloaded", r)
PY
