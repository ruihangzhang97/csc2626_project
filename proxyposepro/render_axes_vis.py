#!/usr/bin/env python3
import argparse
import colorsys
import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import _setup_path
import fit_tetra_poses as fit

AXIS_COLORS = [(255, 64, 64), (64, 230, 64), (70, 140, 255)]
SS = 2


def load_frames(video, start, stride, n, res, crop_x0=-1, crop_w=0):
    out = []
    for i, f in enumerate(iio.imiter(video)):
        if i < start or (i - start) % stride:
            continue
        f = f[..., :3]
        h, w = f.shape[:2]
        s = min(h, w)
        if crop_w > s:
            x0 = (w - crop_w) // 2 if crop_x0 < 0 else crop_x0
            pad = (crop_w - h) // 2
            sq = np.pad(f[:, x0:x0 + crop_w], ((pad, crop_w - h - pad), (0, 0), (0, 0)))
        else:
            x0 = (w - s) // 2 if crop_x0 < 0 else crop_x0
            sq = f[(h - s) // 2:(h - s) // 2 + s, x0:x0 + s]
        out.append(np.asarray(Image.fromarray(sq).resize((res, res), Image.BILINEAR)))
        if len(out) == n:
            break
    return np.stack(out)


def hue_rgb(h, v=1.0):
    return tuple(int(255 * x) for x in colorsys.hsv_to_rgb(h / 360, 0.85, v))


def draw_arrow(dr, a, b, col, width):
    a, b = np.array(a), np.array(b)
    d = b - a
    L = np.hypot(*d)
    head = min(3.2 * width, 0.6 * L)
    black = (0, 0, 0, col[3])
    if L < 1.5 * width:
        r = 1.1 * width
        dr.ellipse([b[0] - r - SS, b[1] - r - SS, b[0] + r + SS, b[1] + r + SS], fill=black)
        dr.ellipse([b[0] - r, b[1] - r, b[0] + r, b[1] + r], fill=col)
        return
    u = d / L
    n = np.array([-u[1], u[0]])
    base = b - head * u
    tri = [tuple(b + 0.6 * width * u), tuple(base + 1.25 * width * n), tuple(base - 1.25 * width * n)]
    tri_out = [tuple(b + (0.6 * width + 2.2 * SS) * u), tuple(base - 1.2 * SS * u + (1.25 * width + 1.8 * SS) * n),
               tuple(base - 1.2 * SS * u - (1.25 * width + 1.8 * SS) * n)]
    dr.line([tuple(a), tuple(base)], fill=black, width=int(width + 3 * SS))
    dr.polygon(tri_out, fill=black)
    dr.line([tuple(a), tuple(base + 0.3 * head * u)], fill=col, width=int(width))
    dr.polygon(tri, fill=col)


def draw_axes(frame, tracks, f, axis_len, trail, font, width):
    img = Image.fromarray(frame).resize((frame.shape[1] * SS, frame.shape[0] * SS), Image.BILINEAR).convert("RGBA")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(over)
    sc = lambda p: (float(p[0] + 0.5) * SS, float(p[1] + 0.5) * SS)
    for q, tr in enumerate(tracks):
        ok = tr["ok"]
        good = [i for i in range(f + 1) if ok[i]]
        if not good:
            continue
        g = f if ok[f] else good[-1]
        alpha = 255 if ok[f] else 90
        R, t = np.array(tr["R"][g]), np.array(tr["t"][g])
        col = hue_rgb(tr["hue"])
        pts = [sc(fit.project(np.array(tr["t"][i]))) for i in good if i > f - trail]
        for a, b in zip(pts, pts[1:]):
            dr.line([a, b], fill=col + (alpha // 2,), width=2 * SS)
        o = fit.project(t)
        ends = [fit.project(t + axis_len * R[:, k]) for k in range(3)]
        depth = [-(t + axis_len * R[:, k])[2] for k in range(3)]
        for k in sorted(range(3), key=lambda k: -depth[k]):
            draw_arrow(dr, sc(o), sc(ends[k]), AXIS_COLORS[k] + (alpha,), width * SS)
        c = sc(o)
        r = 5 * SS
        dr.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=col + (alpha,), width=2 * SS)
        dr.text((c[0] + 8 * SS, c[1] - 20 * SS), str(q + 1), fill=col + (alpha,), font=font,
                stroke_width=2 * SS, stroke_fill=(0, 0, 0, alpha))
    img = Image.alpha_composite(img, over).convert("RGB")
    return np.asarray(img.resize((frame.shape[1], frame.shape[0]), Image.LANCZOS))


def render(out_dir, axis_scale, trail, fps, width):
    out = Path(out_dir)
    T = json.loads((out / "tracks.json").read_text())
    log = json.loads((out / "result.json").read_text())
    res = T["res"]
    fit.RES, fit.F_PX, fit.CX, fit.CY = res, T["f_px"], 0.5 * res, 0.5 * res
    tracks = T["queries"]
    n = len(tracks[0]["ok"])
    frames = load_frames(log["video"], log.get("start_frame", T.get("start_frame", 0)), log.get("stride", T.get("stride", 1)), n, res,
                         log.get("crop_x0", -1), log.get("crop_w", 0))
    proxy = [None] * n
    for k, ch in enumerate(log["chunks"]):
        c = out / "cache" / f"chunk_{k:03d}.npz"
        if "start" in ch and c.is_file():
            gen = np.load(c)["gen"]
            for i in range(min(len(gen), n - ch["start"])):
                proxy[ch["start"] + i] = gen[i]
    axis_len = axis_scale * T["half_px"] / T["f_px"]
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16 * SS)
    except OSError:
        font = ImageFont.load_default()
    vis = []
    for f in range(n):
        p = proxy[f] if proxy[f] is not None else np.zeros_like(frames[f])
        vis.append(np.concatenate([frames[f], p, draw_axes(frames[f], tracks, f, axis_len, trail, font, width)], 1))
    iio.imwrite(out / "visualization_axes.mp4", np.stack(vis), fps=fps)
    print(f"wrote {out}/visualization_axes.mp4 ({n} frames, {len(tracks)} queries)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dirs", nargs="+")
    ap.add_argument("--axis_scale", type=float, default=1.5, help="axis length in tetra half-sizes")
    ap.add_argument("--width", type=float, default=5, help="arrow shaft width in output px")
    ap.add_argument("--trail", type=int, default=12, help="frames of centre trail")
    ap.add_argument("--fps", type=int, default=25)
    a = ap.parse_args()
    for d in a.out_dirs:
        render(d, a.axis_scale, a.trail, a.fps, a.width)
