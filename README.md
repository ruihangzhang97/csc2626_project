# ProxyPosePro: Multi-Point 6-DoF Tracking with Video Models

Code for training and running ProxyPosePro. Given a video and a few tracked points in its first frame, a video
diffusion model (Wan2.1) generates a *proxy video* in which every point is drawn as a small coloured tetrahedron
(four soft markers) that follows the local rigid motion of the surface. A geometric tracker then fits each
tetrahedron in every frame to recover the point's full 6-DoF pose. A 14B teacher is distilled into a 1.3B student
that runs at about 9 FPS on long videos, processed in overlapping 49-frame chunks.

This folder is a self-contained copy of the research code. Only import paths and machine-specific file paths were
changed; the model, training and tracking code are as used for the paper.

## Layout

```
proxyposepro/                 all ProxyPosePro scripts (flat; each starts with `import _setup_path`)
  train_partial_noise.py        teacher / student LoRA training (YAML config, flags override config keys)
  distill_multitetra.py         DMD distillation of the 14B teacher into the 1.3B student
  preprocess_encode_multitetra_latents.py   (rgb, proxy) video pairs -> VAE latent pairs for training
  infer_multitetra.py           teacher inference on a clip (50-step sampler) + tetrahedron fitting
  fast_chunked.py               real-time student inference on long videos (49-frame chunks, 13-frame overlap)
  chunked_multitetra.py, chunked_student.py   reference (slower) chunked inference used by fast_chunked.py
  fit_tetra_poses.py, fit_fast.py             marker detection + robust PnP tracker (fit_fast = analytic Jacobian)
  eval_benchmark_multitetra.py  HO3D / YCBInEOAT evaluation with the teacher
  eval_student.py               the same with the distilled student
  train_gt.py                   post-training of the student on ground-truth proxies
  teacher_infer_qfree.py, track_qfree.py      automatic (query-free) tracking: generate, then locate and track landmarks
  render_axes_vis.py            input | proxy | 6-DoF axes video from a tracking run
  render_axes3d_3panel.py       the same with shaded 3D axes (pyrender, needs EGL)
  smooth_tracks.py, trim_tracks.py            temporal pose smoothing; keep N frames / drop points
diffsynth/                    Wan2.1 trainer library (DiffSynth fork with 4D RoPE and two-stream token concatenation)
distillation/                 DMD / consistency distillation trainers used by distill_multitetra.py
inference/visualization.py    pyrender axes renderer
evaluation/                   benchmark loaders and metrics (ATE, ARE, RPE-t, RPE-r, 2D)
data_generation/              Blender scene rendering (blender_generation/) and tetrahedron proxy rendering (proxy_generation/)
configs/                      teacher stages, student fine-tuning + DMD, evaluation, post-training
scripts/                      one shell script per stage (below)
env/                          environment files
models/ data/ outputs/        default locations for weights, data and results (override with env/paths.env)
pp_paths.py                   resolves those locations
```

## Setup

```bash
bash env/setup_env.sh && conda activate proxyposepro      # Python 3.10 + requirements.txt
bash scripts/download_models.sh [--with-14b]              # Wan2.1-T2V-1.3B (and 14B) into models/Wan-AI/
```
`env/requirements.txt` lists the main packages; `env/requirements_full_freeze.txt` is the exact environment used
for the paper (PyTorch 2.11, CUDA 13). Any recent CUDA build of PyTorch works. All commands are run from this folder.
GPU memory: student inference ~40 GB; 14B teacher inference and training need 80-96 GB GPUs (8 GPUs for training).

## 1. Training data

Paired videos are rendered in Blender from Objaverse assets: a source video (`rgb.mp4`) and a proxy video
(`proxy.mp4`) with one tetrahedron per tracked point following its ground-truth 6-DoF trajectory.
Scenes are composed and simulated with `data_generation/blender_generation/blender_datagen_compose.py` (configs in
`configs/`, physics notes in `physics/README.md`; needs `bpy`, see its `requirements.txt`), and the tetrahedron proxy
videos and dataset manifest are built with `data_generation/proxy_generation/build_multi_tetra_dataset.py`
(`run_build_multi_tetra.sh` shows the call). Then encode the pairs:

```bash
bash scripts/encode_latents.sh data/generated data/latents/512.latents.49f 512 49    # 512 px, 49 frames
bash scripts/encode_latents.sh data/generated data/latents/pp2_latents 256 25        # 256 px, 25 frames (stage 1)
```

## 2. Teacher (Wan2.1-T2V-14B, LoRA rank 64)

```bash
NGPU=8 bash scripts/train_teacher.sh 1                                       # 256 px, 25 frames
NGPU=8 bash scripts/train_teacher.sh 2 outputs/checkpoints/<stage1>/checkpoints/step_100000.safetensors   # 512 px, 29 frames
NGPU=8 bash scripts/train_teacher.sh 3 outputs/checkpoints/<stage2>/checkpoints/step_110000.safetensors   # 512 px, 49 frames
```
Each step randomly conditions on the first proxy frame or the first 13 (the latter matches later chunks of a long
video). Training state is saved every 1000 steps; pass `--resume_from <state>` to continue.

## 3. Student (Wan2.1-T2V-1.3B) and distillation

```bash
NGPU=8 bash scripts/train_student.sh finetune      # LoRA fine-tuning of the 1.3B model on the same data
NGPU=8 bash scripts/train_student.sh dmd           # DMD distillation from the stage-3 teacher (set paths in the config)
```
The result is `outputs/checkpoints/<run>/student_step_N.safetensors`, a full 1.3B DiT used with a 4-step sampler.

## 4. Tracking a video

```bash
bash scripts/track_video.sh models/checkpoints/student_step_7000.safetensors my_video.mp4 "220,300;260,310" outputs/my_video
```
Query pixels are given in 512x512 coordinates of the square centre crop of the first frame (`--crop_x0`/`--crop_w`
pick another crop, `--start_frame`/`--end_frame` a range). Outputs: `tracks.json` (per point and frame: rotation `R`,
translation `t` in units of the point's first-frame depth, `ok`), `result.json` (timings) and
`visualization_axes.mp4`. Optional post-processing: `smooth_tracks.py` (temporal smoothing) and
`render_axes3d_3panel.py` (shaded 3D axes).
The 14B teacher: `python proxyposepro/infer_multitetra.py --config configs/teacher/stage3_14b_512_49f.yaml --lora <ckpt> --video ... --queries ... --res 512 --out_dir ...`.

## 5. Evaluation (HO3D, YCBInEOAT)

```bash
bash scripts/eval_benchmark.sh student models/checkpoints/student_step_7000.safetensors ho3d <benchmark_dir> outputs/eval/ho3d_student
bash scripts/eval_benchmark.sh teacher <stage3 step_N.safetensors>                     ho3d <benchmark_dir> outputs/eval/ho3d_teacher
```
The benchmark folder uses the uniform format read by `evaluation/dataset.py` (one folder per sequence with color
frames, per-frame `meta/` object poses, `prompt_meta.json`, `frame_meta.json`); `evaluation/benchmarks/*/w1_f49.json`
select the 49-frame windows. Four points per video are sampled from the object mask. Predictions are anchored to the
first-frame ground-truth pose and translations are scaled by the ground-truth first-frame depth at each point.

## 6. Task-specific post-training (hands, faces) and automatic tracking

```bash
NGPU=1 bash scripts/posttrain.sh hands_query     outputs/checkpoints/<stage3>/checkpoints/step_112000.safetensors
NGPU=1 bash scripts/posttrain.sh hands_automatic outputs/checkpoints/<stage3>/checkpoints/step_112000.safetensors
NGPU=1 bash scripts/posttrain.sh faces_automatic outputs/checkpoints/<stage3>/checkpoints/step_112000.safetensors
```
Each landmark (fingertips, wrist; face regions) has a fixed colour. The automatic variants are trained with the first
proxy frame fully noised, so they need no query points: `teacher_infer_qfree.py` generates the proxy video and
`track_qfree.py` finds each landmark colour in the frame where it is most visible and tracks it in both directions.

## Notes

- Locations default to `models/`, `data/`, `outputs/` in this folder; set `PP_MODELS`, `PP_TRAIN_DATA`, `PP_OUT`,
  `PP_BENCH` (see `env/paths.env.example`) to use other folders. Paths inside `configs/*.yaml` are relative to this folder.
- Unless camera intrinsics are given, a 45° field of view is assumed. Translations are defined up to each point's
  first-frame depth; multiply by a known depth (sensor or monocular estimate) to get metric units.
- `diffsynth/` is a modified copy of DiffSynth-Studio (Apache 2.0, see its LICENSE). Wan2.1 weights are under their own license.
