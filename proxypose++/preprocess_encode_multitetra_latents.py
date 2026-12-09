import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch

TRAINER_REPO = str(Path(__file__).resolve().parents[1])
VAE_PATH = os.environ.get("PP_MODELS", "models") + "/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"
sys.path.insert(0, TRAINER_REPO)
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline


def load_vae(device):
    pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device,
                                            model_configs=[ModelConfig(path=VAE_PATH)],
                                            tokenizer_config=None, redirect_common_files=False)
    return pipe


@torch.no_grad()
def read_video(path):
    gen = imageio_ffmpeg.read_frames(str(path), input_params=["-threads", "1"], output_params=["-threads", "1"])
    meta = next(gen)
    w, h = meta["size"]
    return np.stack([np.frombuffer(f, np.uint8).reshape(h, w, 3) for f in gen])


def encode(pipe, path, num_frames, res):
    frames = read_video(path)
    if len(frames) < num_frames:
        raise ValueError(f"{path}: {len(frames)} frames < {num_frames}")
    frames = frames[:num_frames]
    if frames.shape[1:3] != (res, res):
        raise ValueError(f"{path}: frames are {frames.shape[1:3]}, expected {res}x{res}")
    x = torch.from_numpy(frames).float().div(127.5).sub(1).permute(3, 0, 1, 2)[None]
    return pipe.vae.encode(x.to(torch.bfloat16), device=pipe.device).float().cpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--num_frames", type=int, default=49)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--task_id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--num_tasks", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N manifest rows (testing)")
    args = ap.parse_args()

    data_dir, out = Path(args.data_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.reader(open(data_dir / "manifest.tsv"), delimiter="\t") if r and r[0].startswith("pair_")]
    if args.limit:
        rows = rows[:args.limit]
    rows = rows[args.task_id::args.num_tasks]
    todo = [r for r in rows if not (out / f"{r[0]}.pt").exists()]
    print(f"task {args.task_id}/{args.num_tasks}: {len(rows)} pairs, {len(rows) - len(todo)} done already", flush=True)
    if not todo:
        return

    torch.set_num_threads(4)
    pipe = load_vae("cuda")
    t0, ok, bad = time.time(), 0, 0
    for i, (pair, sample_id, *_rest) in enumerate(todo):
        if (out / f"{pair}.pt").exists():
            continue
        sdir = data_dir / "samples" / sample_id
        try:
            meta = json.loads((sdir / "proxy.json").read_text())
            z_source = encode(pipe, sdir / "rgb.mp4", args.num_frames, args.res)
            z_proxy = encode(pipe, sdir / "proxy.mp4", args.num_frames, args.res)
            item = {
                "z_source": z_source, "z_proxy": z_proxy,
                "num_frames": args.num_frames, "height": args.res, "width": args.res,
                "prompt_frame_id": int(meta["start_frame"]),
                "prompt_pixels": [list(q["pixel_xy"]) for q in meta["queries"]],
                "clip": meta["clip_id"], "sample_id": sample_id, "subset": _rest[1] if len(_rest) > 1 else None,
                "layout": meta["layout"], "num_queries": int(meta["num_queries"]),
                "latent_dot_radius": float(meta["dot_radius"]), "style": meta["style"],
                "blob_sigma": float(meta["blob_sigma"]),
            }
            tmp = out / f".{pair}.pt.tmp"
            torch.save(item, tmp)
            os.replace(tmp, out / f"{pair}.pt")
            ok += 1
        except Exception as e:
            bad += 1
            print(f"FAILED {pair} {sample_id}: {e}", flush=True)
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            el = time.time() - t0
            print(f"  {i + 1}/{len(todo)} encoded ({ok} ok, {bad} failed), {el / (i + 1):.2f} s/pair, "
                  f"~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
