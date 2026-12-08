run_multi_objects_with_mask_retry() {
  local skip_prob="${SKIP_PLANE_TEXTURE_PROB:-0.3}"
  local min_mask="${MIN_MASK_BYTES:-15360}"
  local max_try="${MASK_RETRY_MAX:-8}"
  local seed="${SEED}"
  local attempt=0
  local nested=""

  while [ "${attempt}" -lt "${max_try}" ]; do
    rm -rf "${TEMP_DIR}"
    mkdir -p "${TEMP_DIR}"
    local glbs_per_scene
    glbs_per_scene=$(python3 -c "import random; random.seed(${seed}); print(random.randint(2, 5))")

    echo "=== multi mask-retry attempt $((attempt + 1))/${max_try} video_id=${VIDEO_ID} seed=${seed} glbs_per_scene=${glbs_per_scene} ==="

    python blender_datagen_compose.py \
      --config configs/render_drop_phy.yaml \
      out_dir="${TEMP_DIR}" \
      base_path="${ASSET_BASE}/objaverse/train" \
      envlight="${ASSET_BASE}/envmaps_polyhaven" \
      placement_plane_textures="${ASSET_BASE}/textures_polyhaven" \
      num_rendering=1 \
      num_frames=64 \
      dump_video=true \
      dump_features=true \
      dump_blend=false \
      glbs_per_scene="${glbs_per_scene}" \
      shapes_per_scene=0 \
      glbs_check_bbox=true \
      num_lighting=1 \
      seed="${seed}" \
      use_denoise=OPENIMAGEDENOISE \
      resolution='[512,512]' \
      spawn.region.center='[0.0,0.0,2.0]' \
      spawn.region.size='[0.55,0.55,1.0]' \
      radius_range='[2.2,2.5]' \
      placement_plane_offset='[0,0,0]' \
      cam_phi_range='[0,360]' \
      cam_theta_range='[5,60]' \
      transparent_bg=false \
      skip_plane_texture_prob="${skip_prob}" || true

    echo "Python exit code = $?"

    nested=$(find "${TEMP_DIR}" -name "0000.rgb.mp4" -exec dirname {} \; 2>/dev/null | head -1)
    echo "NESTED_DIR = ${nested}"

    if [ -z "${nested}" ] || [ ! -d "${nested}" ]; then
      echo "No rgb output; bump seed and retry"
      seed=$((seed + 900000 + VIDEO_ID * 31 + attempt * 104729))
      attempt=$((attempt + 1))
      continue
    fi

    rm -rf "${FINAL_DIR}"
    mkdir -p "${FINAL_DIR}"
    cp "${nested}/0000.rgb.mp4" "${FINAL_DIR}/"
    cp "${nested}/0000.masked.mp4" "${FINAL_DIR}/"
    cp "${nested}/0000.meta.json" "${FINAL_DIR}/"

    local sz
    sz=$(stat -c%s "${FINAL_DIR}/0000.masked.mp4" 2>/dev/null || echo 0)
    echo "0000.masked.mp4 size: ${sz} bytes (minimum ${min_mask})"

    if [ "${sz}" -ge "${min_mask}" ]; then
      SEED="${seed}"
      export SEED
      NESTED_DIR="${nested}"
      ls -lh "${FINAL_DIR}/"

      python -c "
import json, sys
try:
    with open('${NESTED_DIR}/0000.meta.json') as f:
        meta = json.load(f)
    objs = meta['frames'][0]['object_transforms']
    object_paths = [o['object_name'] for o in objs]
    object_ids = [p.split('/')[-1].replace('.glb', '') for p in object_paths]
    metadata = {
        'pair_id': 'multi_$(printf '%07d' "${VIDEO_ID}")',
        'seed': int(${SEED}),
        'glbs_per_scene': int(${glbs_per_scene}),
        'num_objects': len(objs),
        'object_ids': object_ids,
        'object_paths': object_paths,
        'background_hdri': meta['envmap'],
        'num_frames': len(meta['frames']),
        'camera_angle_x': meta['camera_angle_x'],
        'cam_radius': meta['cam_radius'],
        'mask_mp4_bytes': int(${sz}),
    }
    with open('${FINAL_DIR}/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
except Exception as e:
    print(f'Warning: Could not create metadata.json: {e}', file=sys.stderr)
" 2>/dev/null

      rm -rf "${TEMP_DIR}"
      echo "Successfully generated multi-object video ${VIDEO_ID} (seed=${SEED}, masked_bytes=${sz})"
      return 0
    fi

    echo "Masked video too small (${sz} < ${min_mask}); removing output and retrying with different seed"
    rm -rf "${FINAL_DIR}"
    seed=$((seed + 1600000 + VIDEO_ID * 97 + attempt * 7919 + RANDOM % 50000))
    attempt=$((attempt + 1))
  done

  echo "ERROR: exhausted ${max_try} mask retries for multi video ${VIDEO_ID}" >&2
  rm -rf "${TEMP_DIR}"
  rm -rf "${FINAL_DIR}"
  return 1
}
