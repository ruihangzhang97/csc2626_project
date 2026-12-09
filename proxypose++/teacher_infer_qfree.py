#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

import _setup_path
import infer_multitetra as im
import distillation.common as common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--num_frames", type=int, default=49)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    a = ap.parse_args()

    im.configure_resolution(512)
    cfg = im.load_config(["--config", a.config])
    pipe, context = im.build_pipeline(cfg, a.lora)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = sorted(Path(a.videos).glob("*.mp4"))[a.shard::a.num_shards]
    for v in videos:
        if (out / f"{v.stem}.mp4").exists():
            continue
        frames = im.load_video(str(v), a.start_frame, a.num_frames)
        zs = im.encode(pipe, frames)
        z_f1 = zs[:, :, :0]
        with torch.no_grad():
            z = im.sample(pipe, context, zs, z_f1, zs.shape[2], 0, cfg.noise_offset, a.steps, a.seed)
        proxy = im.decode(pipe, z)
        T = min(len(proxy), len(frames))
        torch.save(z.cpu(), out / f"{v.stem}.latent.pt")
        common.write_mp4(proxy[:T], out / f"{v.stem}.proxy.mp4", fps=30)
        common.write_mp4(np.concatenate([frames[:T], proxy[:T]], axis=2), out / f"{v.stem}.mp4", fps=30)
        print(f"{v.stem} ok (proxy max {int(proxy.max())}, bright px/frame {(proxy.max(-1) > 100).sum() / T:.0f})",
              flush=True)


if __name__ == "__main__":
    main()
