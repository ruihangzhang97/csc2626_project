# ProxyPosePro

Multi-point 6-DoF tracking with video diffusion models.

Given a video and a set of points in the first frame, ProxyPosePro returns a rotation and translation for every
point in every frame. It works in two steps:

1. **Proxy generation.** A fine-tuned Wan2.1 video model generates a *proxy video* in which each point is drawn as
   a small coloured tetrahedron that moves rigidly with the surface around it.
2. **Pose fitting.** A tracker detects the four markers of each tetrahedron in every frame and solves for its pose
   with Hungarian matching and robust PnP.

We train a 14B teacher, then distill it into a 1.3B student with a 4-step sampler. Long videos are processed in
49-frame chunks with a 13-frame overlap.

## Installation

```bash
conda env create -f env/environment.yml
conda activate proxyposepro
bash scripts/download_models.sh              # Wan2.1-T2V-1.3B  (~17 GB)
bash scripts/download_models.sh --with-14b   # also Wan2.1-T2V-14B (~70 GB, only for the teacher)
```

`env/requirements.txt` lists the pinned packages. `env/requirements_full_freeze.txt` is the full environment we
used (Python 3.10, PyTorch 2.11, CUDA 13), but any recent CUDA build of PyTorch should work.
`render_axes3d_3panel.py` additionally needs `pyrender` and EGL.

Run all commands from the repository root.

| Task | GPU memory |
|---|---|
| Student inference | ~40 GB |
| Teacher inference | 80 GB |
| Teacher and student training | 8 × 80 GB |

## Quick start: track points in a video

```bash
bash scripts/track_video.sh <student.safetensors> video.mp4 "220,300;260,310" outputs/my_video
```

The points are pixel coordinates `x,y` separated by `;`, given in the 512×512 square centre crop of the first frame.
Extra flags are passed to `proxyposepro/fast_chunked.py`:

| Flag | Meaning |
|---|---|
| `--start_frame`, `--end_frame` | frame range to track |
| `--crop_x0`, `--crop_w` | use a different square crop |

The output folder contains:

| File | Contents |
|---|---|
| `tracks.json` | per point and frame: rotation `R`, translation `t`, and a validity flag `ok` |
| `visualization_axes.mp4` | input, proxy and 6-DoF axes side by side |
| `result.json` | timing |

Translations are relative, in units of each point's first-frame depth. To get metric units, multiply by a known
depth from a depth sensor or a monocular estimate. Unless intrinsics are given, the camera is assumed to have a
45° field of view.

Optional post-processing:

```bash
python proxyposepro/smooth_tracks.py outputs/my_video outputs/my_video_smooth             # temporal smoothing
python proxyposepro/render_axes3d_3panel.py outputs/my_video_smooth outputs/my_video_3d.mp4  # shaded 3D axes
```

To run the 14B teacher on a clip instead:

```bash
python proxyposepro/infer_multitetra.py --config configs/teacher/stage3_14b_512_49f.yaml \
    --lora <teacher.safetensors> --video video.mp4 --queries "220,300;260,310" --res 512 --out_dir outputs/teacher
```

## Training

### 1. Data

Training pairs are rendered in Blender from Objaverse assets. Each pair is an RGB video (`rgb.mp4`) and a proxy
video (`proxy.mp4`) that shows one tetrahedron per point following its ground-truth trajectory.

- `data_generation/blender_generation/blender_datagen_compose.py` composes and simulates the scenes. It needs `bpy`.
- `data_generation/proxy_generation/build_multi_tetra_dataset.py` renders the proxy videos and writes the manifest.

Then encode the pairs into VAE latents:

```bash
bash scripts/encode_latents.sh data/generated data/latents/pp2_latents       256 25   # stage 1
bash scripts/encode_latents.sh data/generated data/latents/512.latents.49f   512 49   # stages 2-3, student
```

Add `--task_id i --num_tasks N` to split the encoding across GPUs.

### 2. Teacher (Wan2.1-T2V-14B, LoRA rank 64)

Train in three stages. Each stage starts from the previous stage's checkpoint.

```bash
NGPU=8 bash scripts/train_teacher.sh 1                                   # 256 px, 25 frames
NGPU=8 bash scripts/train_teacher.sh 2 <stage-1 step_N.safetensors>      # 512 px, 29 frames
NGPU=8 bash scripts/train_teacher.sh 3 <stage-2 step_N.safetensors>      # 512 px, 49 frames
```

At each training step, the model is conditioned on either the first proxy frame or the first 13 frames. The
13-frame case matches how later chunks of a long video are generated. Checkpoints are written to
`outputs/checkpoints/<run>/checkpoints/`. To resume a run, pass `--resume_from <checkpoint>`.

### 3. Student (Wan2.1-T2V-1.3B)

```bash
NGPU=8 bash scripts/train_student.sh finetune   # LoRA fine-tuning, 256 px, 25 frames
NGPU=8 bash scripts/train_student.sh dmd        # DMD distillation from the teacher, 512 px, 49 frames
```

Before running `dmd`, set these in `configs/student/dmd_1.3b_512_49f.yaml`:

| Key | Value |
|---|---|
| `teacher_lora` | the stage-3 teacher checkpoint |
| `student_lora` | the fine-tuned student checkpoint |
| `student_init` | a DMD checkpoint to continue from; delete the line to start fresh |

The result is `student_step_N.safetensors`, which is used by `track_video.sh`.

### 4. Post-training for hands and faces (optional)

These runs start from the stage-3 teacher:

```bash
NGPU=1 bash scripts/posttrain.sh hands_query     <stage-3 checkpoint>
NGPU=1 bash scripts/posttrain.sh hands_automatic <stage-3 checkpoint>
NGPU=1 bash scripts/posttrain.sh faces_query     <stage-3 checkpoint>
NGPU=1 bash scripts/posttrain.sh faces_automatic <stage-3 checkpoint>
```

- **Query models.** Every landmark (fingertips and wrist, or face regions) has a fixed colour.
- **Automatic models.** These are trained with the first proxy frame fully noised, so they need no input points.
  Run them with `teacher_infer_qfree.py`, which generates the proxy video, followed by `track_qfree.py`, which
  finds and tracks each landmark.

## Evaluation (HO3D, YCBInEOAT)

```bash
bash scripts/eval_benchmark.sh student <student.safetensors> ho3d      <benchmark_dir> outputs/eval/ho3d_student
bash scripts/eval_benchmark.sh teacher <teacher.safetensors> ycbineoat <benchmark_dir> outputs/eval/ycb_teacher
```

**Benchmark format.** `evaluation/dataset.py` reads one folder per sequence, containing colour frames, per-frame
object poses in `meta/`, `prompt_meta.json` and `frame_meta.json`. The evaluated 49-frame windows are listed in
`evaluation/benchmarks/<benchmark>/w1_f49.json`.

**Protocol.**
- Four points are sampled from the object mask in each video.
- Predictions are anchored to the ground-truth pose in the first frame.
- Translations are scaled by the ground-truth depth at each point in the first frame.

**Metrics.** ATE, ARE, RPE-t, RPE-r and 2D error, averaged over points and videos.

## Repository layout

| Path | Contents |
|---|---|
| `proxyposepro/` | training, inference, tracking and evaluation scripts |
| `diffsynth/` | Wan2.1 model and trainer, modified from DiffSynth-Studio |
| `distillation/` | DMD and consistency distillation |
| `evaluation/` | benchmark loaders, metrics and window lists |
| `data_generation/` | Blender scene rendering and proxy video rendering |
| `inference/visualization.py` | pyrender axes renderer |
| `configs/` | teacher stages, student, evaluation, post-training |
| `scripts/` | shell entry points for each stage |
| `env/` | conda environment and requirements |
| `models/`, `data/`, `outputs/` | default locations for weights, data and results |

Main scripts in `proxyposepro/`:

| Script | Purpose |
|---|---|
| `train_partial_noise.py` | LoRA training of the teacher and student |
| `distill_multitetra.py` | DMD distillation |
| `preprocess_encode_multitetra_latents.py` | video pairs to latents |
| `fast_chunked.py` | student inference on long videos |
| `infer_multitetra.py` | teacher inference |
| `fit_tetra_poses.py`, `fit_fast.py` | marker detection and pose fitting |
| `eval_student.py`, `eval_benchmark_multitetra.py` | benchmark inference |
| `train_gt.py` | post-training on ground-truth proxies |
| `teacher_infer_qfree.py`, `track_qfree.py` | automatic tracking |
| `render_axes_vis.py`, `render_axes3d_3panel.py` | visualisation |
| `smooth_tracks.py`, `trim_tracks.py` | track post-processing |

To keep weights, data or results elsewhere, set `PP_MODELS`, `PP_TRAIN_DATA`, `PP_OUT` and `PP_BENCH`.
`env/paths.env.example` shows an example. Paths in `configs/*.yaml` are relative to the repository root.

## Acknowledgements

`diffsynth/` is a modified copy of [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)
(Apache 2.0, see `diffsynth/LICENSE`). The base models are
[Wan2.1](https://github.com/Wan-Video/Wan2.1), which are distributed under their own license.
