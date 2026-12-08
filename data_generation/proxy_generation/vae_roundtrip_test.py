#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_multi_tetra_proxy as mt

DATASET = Path("/datasets/lindell-proj/rzhang97/proxypose.dataset")
MAPPING = Path("/datasets/lindell-proj/rzhang97/proxypose.dataset.mapping.tsv")
VAE_PATH = Path("/datasets/lindell-proj/rzhang97/models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")

SWEEP = {
    512: {"dot_radius": [2.0, 3.0, 4.0]},
    256: {"dot_radius": [1.5, 2.0, 3.0]},
}
NUM_QUERIES = [12, 24, 32]
CORNER_CODES = ["uniform", "marked"]


def all_configs():
    out = []
    for res, opts in SWEEP.items():
        for r, k, code in itertools.product(opts["dot_radius"], NUM_QUERIES, CORNER_CODES):
            out.append({"resolution": res, "dot_radius": r, "num_queries": k, "corner_code": code})
    return out


def config_name(c):
    return f"res{c['resolution']}_r{c['dot_radius']:g}_q{c['num_queries']:02d}_{c['corner_code']}"


def pick_clips(n, seed=0):
    by_subset = {}
    for line in MAPPING.read_text().splitlines():
        src, cid = line.split("\t")
        parts = src.split("/")
        if "multi" in parts:
            by_subset.setdefault(parts[-2], []).append(cid)
    rng = np.random.default_rng(seed)
    pools = [list(rng.permutation(v)) for _, v in sorted(by_subset.items())]
    clips = []
    while len(clips) < n:
        for p in pools:
            if p and len(clips) < n:
                clips.append(p.pop())
    return clips


def render_clip(clip_id, cfg, num_frames, seed):
    input_dir = DATASET / clip_id
    clip = mt.load_clip(input_dir)
    rng = np.random.default_rng(seed)
    F = min(num_frames, clip["num_frames"])
    tetra_frac = 0.07
    tetra_px = tetra_frac * clip["resolution"][1]
    for _ in range(20):
        start = int(rng.integers(0, clip["num_frames"] - F + 1))
        depth, masks = mt.load_start_frame(input_dir, clip, start)
        try:
            queries = mt.sample_queries(depth, masks, cfg["num_queries"], rng, "mixed", tetra_px,
                                        spacing=1.0)
            break
        except ValueError:
            continue
    else:
        return None
    _, corners, _ = mt.compute_tetra_tracks(clip, queries, start, F, tetra_frac)
    colors = mt.assign_colors(queries["pixel"].astype(np.float64), rng, cfg["num_queries"],
                              tetra_px)
    palette = mt.make_palette(max(cfg["num_queries"], len(colors)))
    color_idx = np.array([int(np.argmin(np.abs(palette - c).sum(1))) for c in colors])
    s = cfg["resolution"] / clip["resolution"][1]
    K = clip["K"] * np.array([s, s, s, s])
    res = (int(round(clip["resolution"][0] * s)), cfg["resolution"])
    frames = mt.render_tetra_frames(corners, colors, K, res, cfg["dot_radius"], cfg["corner_code"])
    uv, z = mt.project(corners, K)
    return {"frames": frames, "uv": uv, "colors": colors, "palette": palette,
            "color_idx": color_idx, "clip_id": clip_id,
            "layout": queries["layout"], "num_queries": len(colors)}


def load_vae(device):
    from diffsynth.models.wan_video_vae import WanVideoVAE
    vae = WanVideoVAE()
    sd = torch.load(VAE_PATH, map_location="cpu", weights_only=False)
    sd = sd.get("model_state", sd)
    missing, unexpected = vae.load_state_dict({"model." + k: v for k, v in sd.items()}, strict=False)
    assert not unexpected and all(m in ("mean", "std") for m in missing), (missing, unexpected)
    return vae.to(device=device, dtype=torch.bfloat16).eval()


@torch.no_grad()
def roundtrip(vae, frames, device):
    x = torch.from_numpy(frames).float().div(127.5).sub(1).permute(3, 0, 1, 2)[None]
    z = vae.encode(x.to(torch.bfloat16), device=device)
    y = vae.decode(z, device=device)[0].float().permute(1, 2, 3, 0).cpu().numpy()
    return ((y + 1) * 127.5).clip(0, 255).round().astype(np.uint8), tuple(z.shape)


def score(decoded, render, cfg):
    frames = decoded.astype(np.float32) / 255.0
    uv, colors = render["uv"], render["colors"]
    Q, F = uv.shape[:2]
    h, w = frames.shape[1:3]
    r = cfg["dot_radius"]
    lab_pal = mt.srgb_to_lab(render["palette"])
    color_idx = render["color_idx"]
    match_px = max(2.0, r)
    iso_gap = 2 * r + 2
    yy, xx = np.mgrid[0:h, 0:w]

    hits, det, total, loc, cacc, de = 0, 0, 0, [], [], []
    marked_ok, marked_n, leak = 0, 0, []
    for n in range(F):
        img = frames[n]
        pts = uv[:, n].reshape(-1, 2)
        ok = np.isfinite(pts).all(1)
        ok &= (pts[:, 0] >= r) & (pts[:, 0] < w - r) & (pts[:, 1] >= r) & (pts[:, 1] < h - r)
        valid = pts[ok]
        bright = img.max(axis=-1)
        lab, nb = ndimage.label(bright > 0.25)
        if nb:
            idx = np.arange(1, nb + 1)
            wsum = ndimage.sum(bright, lab, idx)
            cx = ndimage.sum(bright * xx, lab, idx) / np.maximum(wsum, 1e-6)
            cy = ndimage.sum(bright * yy, lab, idx) / np.maximum(wsum, 1e-6)
            blobs = np.stack([cx, cy], 1)
        else:
            blobs = np.zeros((0, 2))
        far = np.ones((h, w), dtype=bool)
        for p in valid:
            y0, y1 = int(max(0, p[1] - 3 * r)), int(min(h, p[1] + 3 * r + 1))
            x0, x1 = int(max(0, p[0] - 3 * r)), int(min(w, p[0] + 3 * r + 1))
            far[y0:y1, x0:x1] = False
        if far.any():
            leak.append(float(bright[far].mean()))

        for flat in np.where(ok)[0]:
            q, k = divmod(int(flat), 4)
            p = pts[flat]
            others = np.delete(pts[ok], np.where(np.where(ok)[0] == flat)[0], axis=0)
            if len(others) and np.min(np.linalg.norm(others - p, axis=1)) < iso_gap:
                continue
            total += 1
            core = (xx - p[0]) ** 2 + (yy - p[1]) ** 2 <= max(0.8, 0.6 * r) ** 2
            if cfg["corner_code"] == "marked" and k == 0:
                d2 = (xx - p[0]) ** 2 + (yy - p[1]) ** 2
                core = (d2 >= (0.9 * r) ** 2) & (d2 <= (1.3 * r) ** 2)
            col = img[core].mean(0)
            col = col / max(col.max(), 1e-3)
            dist = np.linalg.norm(mt.srgb_to_lab(col[None]) - lab_pal, axis=1)
            right_color = int(np.argmin(dist)) == color_idx[q]
            cacc.append(right_color)
            de.append(float(dist[color_idx[q]]))
            if len(blobs):
                bd = np.linalg.norm(blobs - p, axis=1)
                j = int(np.argmin(bd))
                if bd[j] <= match_px:
                    det += 1
                    loc.append(float(bd[j]))
                    hits += right_color
        if cfg["corner_code"] == "marked":
            for q in range(Q):
                p4 = uv[q, n]
                if not np.isfinite(p4).all():
                    continue
                if (p4[:, 0] < 0).any() or (p4[:, 0] >= w).any() or (p4[:, 1] < 0).any() \
                        or (p4[:, 1] >= h).any():
                    continue
                pd = np.linalg.norm(p4[:, None] - p4[None], axis=-1) + np.eye(4) * 1e9
                if pd.min() < iso_gap:
                    continue
                cores = [img[(xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= max(0.8, 0.5 * r) ** 2]
                         .min(axis=-1).mean() for c in p4]
                marked_n += 1
                marked_ok += int(np.argmax(cores) == 0)
    return {
        "recall": hits / max(total, 1), "det_recall": det / max(total, 1),
        "isolated_dots": total,
        "loc_err": float(np.mean(loc)) if loc else float("nan"),
        "color_acc": float(np.mean(cacc)) if cacc else float("nan"),
        "delta_e": float(np.mean(de)) if de else float("nan"),
        "marked_acc": marked_ok / marked_n if marked_n else float("nan"),
        "bg_leak": float(np.mean(leak)) if leak else float("nan"),
    }


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-6)))


def save_sample(path, render, decoded, cfg):
    rows = []
    for n in (0, len(decoded) // 2):
        a, b = render["frames"][n], decoded[n]
        uv = render["uv"][:, n].reshape(-1, 2)
        uv = uv[np.isfinite(uv).all(1)]
        c = np.median(uv, 0) if len(uv) else np.array([a.shape[1] / 2, a.shape[0] / 2])
        half = a.shape[0] // 8
        x0 = int(np.clip(c[0] - half, 0, a.shape[1] - 2 * half))
        y0 = int(np.clip(c[1] - half, 0, a.shape[0] - 2 * half))
        zoom = [np.kron(im[y0:y0 + 2 * half, x0:x0 + 2 * half], np.ones((4, 4, 1), np.uint8))
                for im in (a, b)]
        rows.append(np.concatenate([a, b] + [np.asarray(Image.fromarray(z).resize(a.shape[1::-1]))
                                             for z in zoom], axis=1))
    Image.fromarray(np.concatenate(rows, 0)).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--num-tasks", type=int, default=1)
    ap.add_argument("--num-clips", type=int, default=12)
    ap.add_argument("--num-frames", type=int, default=49)
    ap.add_argument("--list-configs", action="store_true")
    args = ap.parse_args()

    configs = all_configs()
    if args.list_configs:
        for i, c in enumerate(configs):
            print(i, config_name(c))
        return
    if args.out_dir is None:
        ap.error("--out-dir is required")
    mine = configs[args.task_id::args.num_tasks]
    clips = pick_clips(args.num_clips)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    vae = load_vae(device)
    print(f"task {args.task_id}/{args.num_tasks}: {len(mine)} configs x {len(clips)} clips", flush=True)

    for cfg in mine:
        name = config_name(cfg)
        out_path = args.out_dir / f"{name}.json"
        if out_path.exists():
            print(f"skip {name}", flush=True)
            continue
        per_clip = []
        for ci, clip_id in enumerate(clips):
            t0 = time.time()
            render = render_clip(clip_id, cfg, args.num_frames, seed=1000 + ci)
            if render is None:
                continue
            decoded, zshape = roundtrip(vae, render["frames"], device)
            res = {"clip_id": clip_id, "layout": render["layout"],
                   "num_queries": render["num_queries"], "latent_shape": zshape,
                   "psnr": psnr(decoded, render["frames"]),
                   "decoded": score(decoded, render, cfg),
                   "reference": score(render["frames"], render, cfg)}
            per_clip.append(res)
            if ci < 2:
                save_sample(args.out_dir / f"{name}.{ci}.png", render, decoded, cfg)
            print(f"{name} {clip_id} {time.time() - t0:.1f}s recall={res['decoded']['recall']:.3f} "
                  f"color={res['decoded']['color_acc']:.3f} ref={res['reference']['recall']:.3f}",
                  flush=True)
        keys = per_clip[0]["decoded"].keys()
        summary = {k: float(np.nanmean([p["decoded"][k] for p in per_clip])) for k in keys}
        summary["psnr"] = float(np.mean([p["psnr"] for p in per_clip]))
        summary["reference_recall"] = float(np.mean([p["reference"]["recall"] for p in per_clip]))
        summary["mean_num_queries"] = float(np.mean([p["num_queries"] for p in per_clip]))
        out_path.write_text(json.dumps({"config": cfg, "summary": summary, "clips": per_clip},
                                       indent=1))
        print(f"== {name}: " + ", ".join(f"{k}={v:.3f}" for k, v in summary.items()), flush=True)


if __name__ == "__main__":
    main()
