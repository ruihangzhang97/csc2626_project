#!/usr/bin/env bash

set -euo pipefail

REPO="<path to this blender_generation folder>"
cd "${REPO}" || exit 1

_GEN_ROOT="$(pwd)"
if [ ! -f "${_GEN_ROOT}/drop_phy_with_mask_retry.inc.sh" ]; then
  echo "FATAL: ${_GEN_ROOT}/drop_phy_with_mask_retry.inc.sh not found" >&2
  exit 1
fi
source "${_GEN_ROOT}/drop_phy_with_mask_retry.inc.sh" || exit 1

if [ -z "${ASSET_BASE:-}" ]; then
  echo "FATAL: set ASSET_BASE to your tracking-data root (e.g. <tracking-data root>)" >&2
  exit 1
fi

export SKIP_PLANE_TEXTURE_PROB="${SKIP_PLANE_TEXTURE_PROB:-0.3}"

OUT_ROOT="${OUT_ROOT:-${REPO}/test-4}"
mkdir -p "${OUT_ROOT}"

FIRST_CLIP_INDEX="${FIRST_CLIP_INDEX:-1}"
NUM_CLIPS="${NUM_CLIPS:-5}"
if ! [[ "${NUM_CLIPS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "FATAL: NUM_CLIPS must be a positive integer, got: ${NUM_CLIPS}" >&2
  exit 1
fi

VID_FIRST=$((900 + FIRST_CLIP_INDEX))
VID_LAST=$((900 + FIRST_CLIP_INDEX + NUM_CLIPS - 1))

SEED_BASE="${SEED_BASE:-240000}"
SEED_STRIDE="${SEED_STRIDE:-31}"

for ((offset = 0; offset < NUM_CLIPS; offset++)); do
  i=$((FIRST_CLIP_INDEX + offset))
  VIDEO_ID=$((900 + i))
  SEED=$((SEED_BASE + i * SEED_STRIDE))
  TEMP_DIR="/tmp/video_dot_${VIDEO_ID}_$$"
  FINAL_DIR="${OUT_ROOT}/video_dot_$(printf '%06d' "${VIDEO_ID}")"

  echo "=== generate_five_test_with_dot: VIDEO_ID=${VIDEO_ID} SEED=${SEED} OUT=${FINAL_DIR} ==="

  if run_drop_phy_with_mask_retry; then
    python "${REPO}/scripts/overlay_object_center_dot.py" --clip-dir "${FINAL_DIR}"
  else
    echo "FATAL: generation failed for VIDEO_ID=${VIDEO_ID}" >&2
    exit 1
  fi
done

echo "Done. Outputs: ${OUT_ROOT}/video_dot_$(printf '%06d' "${VID_FIRST}") .. ${OUT_ROOT}/video_dot_$(printf '%06d' "${VID_LAST}") (0000.rgb.dot.mp4, 0000.masked.dot.mp4)"
