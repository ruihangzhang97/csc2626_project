#!/usr/bin/env python3
from __future__ import annotations

import argparse
import colorsys
import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_HERE))

from safetensors.torch import load_file

import fit_tetra_poses as fit
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from train_partial_noise import encode_prompt, load_config, split_train_val

RES = 256
HALF_PX = 15.5
BLOB_SIGMA_PX = 0.012 * RES
PALETTE_HUES = [0.0, 33.3, 49.7, 71.1, 120.7, 153.0, 168.2, 180.1, 190.2, 200.8, 209.0, 222.8,
                241.0, 288.6, 314.4, 336.9]


def configure_resolution(res):
    global RES, HALF_PX, BLOB_SIGMA_PX
    RES, HALF_PX, BLOB_SIGMA_PX = res, 15.5 * res / 256, 0.012 * res
    fit.RES = res
    fit.F_PX = 0.5 * res / np.tan(np.deg2rad(45.0) / 2)
    fit.CX = fit.CY = 0.5 * res
    fit.mean_shift.__defaults__ = (5.0 * res / 256, 6)


def build_pipeline(cfg, lora_path, device="cuda"):
    paths = json.loads(cfg.model_paths)
    configs = [ModelConfig(path=p) for p in paths]
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=device, model_configs=configs,
        tokenizer_config=ModelConfig(cfg.tokenizer_path), redirect_common_files=False)
    pipe.dit.has_image_input = True
    pipe.dit.use_token_concat = True
    pipe.dit.require_vae_embedding = False

    context = encode_prompt(pipe, cfg.prompt).to(device=device, dtype=torch.bfloat16) if cfg.prompt else \
        torch.zeros((1, 256, 4096), dtype=torch.bfloat16, device=device)
    if context.dim() == 2:
        context = context.unsqueeze(0)
    pipe.text_encoder = None
    pipe.tokenizer = None
    torch.cuda.empty_cache()

    sd = {k.replace("_orig_mod.", "").replace(cfg.remove_prefix_in_ckpt or "\0", ""): v
          for k, v in load_file(lora_path).items()}
    params = dict(pipe.dit.named_parameters())
    pairs = {}
    for k, v in sd.items():
        for tag in (".lora_A.", ".lora_B."):
            if tag in k:
                pairs.setdefault(k.split(tag)[0], {})[tag[6]] = v
    merged = 0
    for base, ab in pairs.items():
        w = params.get(base + ".weight")
        if w is None or "A" not in ab or "B" not in ab:
            continue
        w.data.add_((ab["B"].to(device, torch.float32) @ ab["A"].to(device, torch.float32)).to(w.dtype))
        merged += 1
    if merged != len(pairs) or merged == 0:
        raise SystemExit(f"LoRA merge failed: merged {merged} of {len(pairs)} layers from {lora_path}")
    print(f"Merged {merged} LoRA layers from {lora_path}")
    pipe.dit.eval()
    return pipe, context


@torch.no_grad()
def sample(pipe, context, zs, z_f1, num_frames_lat, npf, noise_offset, steps=50, seed=0):
    device = pipe.device
    g = torch.Generator(device=device).manual_seed(seed)
    shape = (1, z_f1.shape[1], num_frames_lat, *z_f1.shape[-2:])
    z_gen = torch.randn(shape, generator=g, device=device, dtype=pipe.torch_dtype)
    noise_f1 = torch.randn(z_f1.shape, generator=g, device=device, dtype=pipe.torch_dtype)
    pipe.scheduler.set_timesteps(steps)
    for timestep in pipe.scheduler.timesteps:
        t_partial = max(timestep.item() - noise_offset, 0.0)
        if npf > 0 and noise_offset > 0:
            z_gen[:, :, :npf] = pipe.scheduler.add_noise(z_f1, noise_f1, t_partial) if t_partial > 0 else z_f1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            flow = pipe.dit(x=z_gen, timestep=timestep.unsqueeze(0).to(device), context=context, y=zs,
                            clip_feature=None, num_clean_x_frames=npf,
                            frame1_timestep=torch.tensor([t_partial], dtype=pipe.torch_dtype, device=device))
        z_gen[:, :, npf:] = pipe.scheduler.step(flow, timestep, z_gen)[:, :, npf:]
    z_gen[:, :, :npf] = z_f1
    return z_gen


def decode(pipe, z):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        v = pipe.vae.decode(z.to(torch.bfloat16), device=pipe.device).float().cpu()[0]
    return ((v.clamp(-1, 1) + 1) * 127.5 + 0.5).byte().permute(1, 2, 3, 0).numpy()


def encode(pipe, frames_u8):
    x = torch.from_numpy(frames_u8).float().div(127.5).sub(1).permute(3, 0, 1, 2)[None]
    with torch.no_grad():
        return pipe.vae.encode(x.to(torch.bfloat16), device=pipe.device).to(pipe.device, pipe.torch_dtype)


def first_frame_corners(pixels):
    half = HALF_PX / fit.F_PX
    out = []
    for uv in pixels:
        t = fit.ray_at_unit_depth(uv)
        out.append(fit.project(fit.corners_of(fit.canonical_rotation(t), t, half)))
    return np.array(out)


def assign_hues(pixels, seed=0):
    rng = np.random.default_rng(seed)
    hues = []
    for i, uv in enumerate(pixels):
        near = [hues[j] for j in range(i) if np.hypot(*(pixels[j] - uv)) < 6 * HALF_PX]
        cand = rng.permutation(PALETTE_HUES)
        if near:
            d = [min(abs((c - h + 180) % 360 - 180) for h in near) for c in cand]
            cand = cand[np.argsort(d)[::-1]]
        hues.append(float(cand[0]))
    return hues


def random_queries(n, rng, min_dist=40.0, margin=2 * HALF_PX):
    pts = []
    for _ in range(2000):
        p = rng.uniform(margin, RES - margin, size=2)
        if all(np.hypot(*(p - q)) >= min_dist for q in pts):
            pts.append(p)
            if len(pts) == n:
                break
    return np.array(pts)


def render_first_frame(pixels, hues):
    img = np.zeros((RES, RES, 3), np.float32)
    ys, xs = np.mgrid[0:RES, 0:RES].astype(np.float32)
    for corners, h in zip(first_frame_corners(pixels), hues):
        col = np.array(colorsys.hsv_to_rgb(h / 360.0, 1.0, 1.0), np.float32)
        for u, v in corners:
            a = np.exp(-((xs - u) ** 2 + (ys - v) ** 2) / (2 * BLOB_SIGMA_PX ** 2))[..., None]
            img = img * (1 - a) + col * a
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def snap_hue(h):
    return min(PALETTE_HUES, key=lambda c: abs((c - h + 180) % 360 - 180))


def load_video(path, start, num_frames):
    v = iio.imread(path)[..., :3]
    v = v[start:start + num_frames]
    if len(v) < num_frames:
        raise SystemExit(f"{path}: need {num_frames} frames from {start}, got {len(v)}")
    h, w = v.shape[1:3]
    s = min(h, w)
    v = v[:, (h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return np.stack([np.asarray(Image.fromarray(f).resize((RES, RES), Image.BILINEAR)) for f in v])


def two_tone(gen, gt):
    p, g = gen.max(-1), gt.max(-1)
    return np.stack([p, g, p], -1)


def track(gen, pixels, hues):
    hsv = [fit.rgb_to_hsv(f) for f in gen]
    half = HALF_PX / fit.F_PX
    out = []
    for uv, h in zip(pixels, hues):
        R, t, err, ok = fit.track_query(hsv, uv, h, half)
        R_unit = R
        R_rel = R_unit @ R_unit[0].T[None]
        corners = np.array([fit.project(fit.corners_of(R_unit[n], t[n], half)) for n in range(len(R))])
        out.append({"pixel": [float(x) for x in uv], "hue": float(h), "R": R_unit.tolist(), "R_rel": R_rel.tolist(),
                    "R_rel_angle_deg": fit.rot_angle_deg(R_rel, np.eye(3)[None]).tolist(), "t": t.tolist(),
                    "corners_2d": corners.tolist(), "corner_err_px": np.nan_to_num(err, nan=-1).tolist(),
                    "ok": ok.tolist()})
    return out


def draw_tracks(src, tracks):
    frames = []
    for n in range(len(src)):
        im = Image.fromarray(src[n]).resize((2 * RES, 2 * RES), Image.BILINEAR)
        dr = ImageDraw.Draw(im)
        for q in tracks:
            c = np.array(q["corners_2d"][n]) * 2 + 1
            col = tuple(int(255 * x) for x in colorsys.hsv_to_rgb(q["hue"] / 360, 1, 1)) if q["ok"][n] else (128, 128, 128)
            for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
                dr.line([*c[a], *c[b]], fill=col, width=2)
        frames.append(np.array(im))
    return np.stack(frames)


def save(out, name, src, gen, gt, z_gen, pixels, hues, fps):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    panels = [src, gen] + ([gt, two_tone(gen, gt)] if gt is not None else [])
    iio.imwrite(d / "video.mp4", np.concatenate(panels, 2), fps=fps)
    tracks = track(gen, pixels, hues)
    (d / "tracks.json").write_text(json.dumps({"res": RES, "half_px": HALF_PX, "f_px": fit.F_PX, "queries": tracks}))
    track_frames = draw_tracks(src, tracks)
    iio.imwrite(d / "tracks.mp4", track_frames, fps=fps)
    up = np.concatenate(panels, 2).repeat(2, axis=1).repeat(2, axis=2)
    iio.imwrite(d / "visualization.mp4", np.concatenate([track_frames, up], 2), fps=fps)
    torch.save(z_gen.cpu(), d / "z_gen.pt")
    if gt is not None:
        g, p = gt[1:].max(-1) > 60, gen[1:].max(-1) > 60
        return float((g & p).sum() / max((g | p).sum(), 1))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="training config (model paths, prompt, noise offset, frames)")
    ap.add_argument("--lora", required=True, help="step_N.safetensors from <run>/checkpoints/")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pairs", nargs="*", default=[], help="cached pair_*.pt files")
    ap.add_argument("--split", choices=["train", "val"], help="use the training run's train/val split")
    ap.add_argument("--num", type=int, default=8, help="with --split: number of pairs (evenly spaced)")
    ap.add_argument("--first_frame", choices=["cached", "render"], default="cached",
                    help="cached pairs: use the cached first proxy latent, or re-render it (tests the renderer)")
    ap.add_argument("--video", nargs="*", default=[], help="raw source video(s)")
    ap.add_argument("--video_dir", help="add every *.mp4 in this directory to --video")
    ap.add_argument("--jobs", help='JSON file: [{"video": path, "queries": "x,y;...", "start_frame": n}, ...], '
                                   'queries in --query_res coords; one model load for all')
    ap.add_argument("--queries", help='query pixels "x,y;x,y;..." (in --query_res coords of the square crop)')
    ap.add_argument("--random_queries", type=int, default=0,
                    help="instead of --queries: N random query pixels per video, >= 40 px apart at 256")
    ap.add_argument("--query_res", type=int, default=RES)
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--res", type=int, default=256, help="generation resolution (512 for the 512 models)")
    args = ap.parse_args()
    if args.res != RES:
        configure_resolution(args.res)

    cfg = load_config(["--config", args.config])
    mlf = cfg.max_latent_frames
    num_frames = 4 * (mlf - 1) + 1
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pipe, context = build_pipeline(cfg, args.lora)
    run = lambda zs, zf1: sample(pipe, context, zs, zf1, zs.shape[2], cfg.num_partial_frames,
                                 cfg.noise_offset, args.steps, args.seed)

    if args.jobs:
        for job in json.loads(Path(args.jobs).read_text()):
            pixels = np.array([[float(x) for x in q.split(",")] for q in job["queries"].split(";")]) * RES / args.query_res
            src = load_video(job["video"], int(job.get("start_frame", 0)), num_frames)
            hues = assign_hues(pixels, args.seed)
            z_gen = run(encode(pipe, src), encode(pipe, render_first_frame(pixels, hues)[None]))
            name = job.get("name") or Path(job["video"]).stem.replace(" ", "_").replace("(", "").replace(")", "")
            save(out, name, src, decode(pipe, z_gen), None, z_gen, pixels, hues, args.fps)
            print(f"wrote {out / name}  start_frame {job.get('start_frame', 0)}  {len(pixels)} queries", flush=True)
        return
    if args.video_dir:
        args.video += sorted(str(p) for p in Path(args.video_dir).glob("*.mp4"))
    if args.video:
        rng = np.random.default_rng(args.seed)
        for video in args.video:
            if args.random_queries:
                pixels = random_queries(args.random_queries, rng)
            else:
                pixels = np.array([[float(x) for x in q.split(",")] for q in args.queries.split(";")]) * RES / args.query_res
            src = load_video(video, args.start_frame, num_frames)
            hues = assign_hues(pixels, args.seed)
            z_f1 = encode(pipe, render_first_frame(pixels, hues)[None])
            z_gen = run(encode(pipe, src), z_f1)
            name = Path(video).stem.replace(" ", "_").replace("(", "").replace(")", "")
            save(out, name, src, decode(pipe, z_gen), None, z_gen, pixels, hues, args.fps)
            print(f"wrote {out / name}  queries (256 px): {np.round(pixels).astype(int).tolist()}", flush=True)
        return

    pairs = [Path(p) for p in args.pairs]
    if args.split:
        tr, va = split_train_val(cfg.latent_cache_dir, cfg.cache_start_pair, cfg.cache_end_pair, cfg.num_val)
        L = va if args.split == "val" else tr
        pairs += [L[i] for i in np.linspace(0, len(L) - 1, min(args.num, len(L)), dtype=int)]
    scores = []
    for p in pairs:
        d = torch.load(p, map_location="cpu", weights_only=False)
        zs = d["z_source"][:, :, :mlf].to(pipe.device, pipe.torch_dtype)
        zp = d["z_proxy"][:, :, :mlf].to(pipe.device, pipe.torch_dtype)
        pixels = np.array(d["prompt_pixels"], np.float64) / 2.0
        gt = decode(pipe, zp)
        hsv0 = fit.rgb_to_hsv(gt[0])
        hues = [snap_hue(fit.query_hue(hsv0, uv, HALF_PX) or 0.0) for uv in pixels]
        z_f1 = zp[:, :, :cfg.num_partial_frames]
        if args.first_frame == "render":
            z_f1 = encode(pipe, render_first_frame(pixels, hues)[None])
        z_gen = run(zs, z_f1)
        score = save(out, p.stem, decode(pipe, zs), decode(pipe, z_gen), gt, z_gen, pixels, hues, args.fps)
        scores.append(score)
        print(f"{p.stem}: {d.get('layout')} Q={len(pixels)}  overlap IoU (frames 1+) {score:.3f}", flush=True)
    if scores:
        print(f"mean overlap IoU over {len(scores)} pairs: {np.mean(scores):.3f}  -> {out}")


if __name__ == "__main__":
    main()
