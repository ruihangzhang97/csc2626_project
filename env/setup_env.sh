#!/bin/bash
set -e
cd "$(dirname "$0")"
conda env create -f environment.yml
echo "done: conda activate proxyposepro"
