#!/usr/bin/env python3
import argparse
import colorsys
import json
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image, ImageDraw

import _setup_path
import infer_multitetra as im

fit = im.fit


def chunk_starts(n, chunk, overlap):
    if n < chunk:
        raise SystemExit(f"video has {n} frames, need at least {chunk}")
    starts = list(range(0, n - chunk + 1, chunk - overlap))
    if starts[-1] + chunk < n:
        starts.append(n - chunk)
    return starts


def distinct_hues(n, seed=0):
    pal = list(im.PALETTE_HUES)
    dist = lambda a, b: abs((a - b + 180) % 360 - 180)
    out = [float(pal[np.random.default_rng(seed).integers(len(pal))])]
    while len(out) < n:
        out.append(float(max((h for h in pal if h not in out), key=lambda h: min(dist(h, o) for o in out))))
    return out


def render_tetras(poses, hues):
    half = im.HALF_PX / fit.F_PX
    items = []
    for p, h in zip(poses, hues):
        if p is None:
            continue
        c3 = fit.corners_of(p[0], p[1], half)
        items.append((-c3[:, 2].mean(), fit.project(c3), h))
    img = np.zeros((im.RES, im.RES, 3), np.float32)
    ys, xs = np.mgrid[0:im.RES, 0:im.RES].astype(np.float32)
    s2 = 2 * im.BLOB_SIGMA_PX ** 2
    for _, corners, h in sorted(items, key=lambda x: -x[0]):
        col = np.array(colorsys.hsv_to_rgb(h / 360.0, 1.0, 1.0), np.float32)
        for u, v in corners:
            if not (np.isfinite(u) and np.isfinite(v)):
                continue
            a = np.exp(-((xs - u) ** 2 + (ys - v) ** 2) / s2)[..., None]
            img = img * (1 - a) + col * a
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--queries", required=True, help='"x,y;x,y;..." on --start_frame, in --query_res coords')
    ap.add_argument("--query_res", type=int, default=512)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--end_frame", type=int, default=0, help="exclusive; 0 = end of the video")
    ap.add_argument("--stride", type=int, default=1, help="use every stride-th frame (2 for 60 fps video)")
    ap.add_argument("--distinct_hues", action="store_true",
                    help="spread the queries' hues evenly over the palette instead of only keeping nearby ones apart")
    ap.add_argument("--crop_x0", type=int, default=-1,
                    help="left edge (input px) of the full-height square crop; -1 = centre crop (e.g. 660 keeps both hands of a 1920x1080 egodex video)")
    ap.add_argument("--crop_w", type=int, default=0,
                    help="crop width (input px) > the frame height: a full-height crop_w-wide window at --crop_x0, padded with "
                         "black top and bottom to a crop_w square (keeps two spread-out hands in view); 0 = height-square crop")
    ap.add_argument("--chunk_len", type=int, default=49)
    ap.add_argument("--overlap", type=int, default=13)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--min_overlap_ok", type=float, default=0.5,
                    help="drop a query when its tetra was found in fewer than this fraction of the overlap frames")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    C, O = args.chunk_len, args.overlap
    assert C % 4 == 1 and O % 4 == 1 and C > O
    im.configure_resolution(args.res)
    out = Path(args.out_dir)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    frames = iio.imread(args.video)[..., :3]
    end = args.end_frame or len(frames)
    frames = frames[args.start_frame:end:args.stride]
    h, w = frames.shape[1:3]
    s = min(h, w)
    if args.crop_w > s:
        cw = min(args.crop_w, w)
        x0 = (w - cw) // 2 if args.crop_x0 < 0 else args.crop_x0
        assert 0 <= x0 <= w - cw, f"--crop_x0 {x0} outside 0..{w - cw}"
        pad = (cw - h) // 2
        frames = np.pad(frames[:, :, x0:x0 + cw], ((0, 0), (pad, cw - h - pad), (0, 0), (0, 0)))
        s = cw
    else:
        x0 = (w - s) // 2 if args.crop_x0 < 0 else args.crop_x0
        assert 0 <= x0 <= w - s, f"--crop_x0 {x0} outside 0..{w - s}"
        frames = frames[:, (h - s) // 2:(h - s) // 2 + s, x0:x0 + s]
    if s != im.RES:
        frames = np.stack([np.asarray(Image.fromarray(f).resize((im.RES, im.RES), Image.BILINEAR)) for f in frames])
    N = len(frames)
    pixels = np.array([[float(x) for x in q.split(",")] for q in args.queries.split(";")]) * im.RES / args.query_res
    Q = len(pixels)
    hues = distinct_hues(len(pixels), args.seed) if args.distinct_hues else im.assign_hues(pixels, args.seed)
    starts = chunk_starts(N, C, O)
    print(f"{N} frames (from {args.start_frame}), {Q} queries, {len(starts)} chunks of {C} overlapping by {O}: {starts}",
          flush=True)

    cfg = im.load_config(["--config", args.config])
    assert 4 * (cfg.max_latent_frames - 1) + 1 == C, f"config clip length != --chunk_len {C}"
    pipe, context = im.build_pipeline(cfg, args.lora)
    half = im.HALF_PX / fit.F_PX

    R = np.full((Q, N, 3, 3), np.nan)
    T = np.full((Q, N, 3), np.nan)
    OK = np.zeros((Q, N), bool)
    proxy = [None] * N
    active = np.ones(Q, bool)
    log = {"video": args.video, "crop_x0": int(x0), "crop_w": int(s), "start_frame": args.start_frame, "stride": args.stride, "queries": pixels.tolist(), "hues": hues,
           "res": im.RES, "chunk_len": C, "overlap": O, "lora": args.lora, "chunks": []}

    for k, s0 in enumerate(starts):
        cpath = cache / f"chunk_{k:03d}.npz"
        if cpath.is_file():
            c = np.load(cpath)
            e = json.loads(str(c["entry"]))
            assert e["start"] == s0, f"{cpath} is for start {e['start']}, schedule says {s0}: use a new out_dir"
            n = min(C, N - s0)
            R[:, s0:s0 + n], T[:, s0:s0 + n], OK[:, s0:s0 + n] = c["R"], c["T"], c["OK"]
            for i in range(n):
                proxy[s0 + i] = c["gen"][i]
            active = c["active"]
            log["chunks"].append(e)
            print(f"chunk {k}: loaded from cache", flush=True)
            continue
        t0 = time.time()
        src = frames[s0:s0 + C]
        G = np.tile(np.eye(3), (Q, 1, 1))
        zs = np.ones(Q)
        anchor = np.zeros(Q, int)
        uv0 = pixels.copy()
        if k == 0:
            cond = im.render_first_frame(pixels, hues)[None]
        else:
            for q in np.where(active)[0]:
                frac = OK[q, s0:s0 + O].mean()
                if not OK[q, s0:s0 + O].any() or frac < args.min_overlap_ok:
                    active[q] = False
                    print(f"chunk {k}: query {q} dropped (found in {frac:.0%} of the overlap)", flush=True)
                elif not OK[q, s0]:
                    anchor[q] = int(np.argmax(OK[q, s0:s0 + O]))
                    print(f"chunk {k}: query {q} lost at the overlap start, anchored at overlap frame {anchor[q]} "
                          f"(found in {frac:.0%} of the overlap)", flush=True)
            if not active.any():
                print(f"chunk {k}: all queries lost, stopping", flush=True)
                log["chunks"].append({"start": s0, "stopped": "all queries lost"})
                break
            poses = [[None] * Q for _ in range(O)]
            for q in np.where(active)[0]:
                a = anchor[q]
                Rs, ts = R[q, s0 + a], T[q, s0 + a]
                zs[q] = -ts[2]
                tc = ts / zs[q]
                uv0[q] = fit.project(tc[None])[0]
                G[q] = Rs.T @ fit.canonical_rotation(tc)
                for i in range(a, O):
                    if np.isfinite(R[q, s0 + i]).all():
                        poses[i][q] = (R[q, s0 + i] @ G[q], T[q, s0 + i] / zs[q])
            cond = np.stack([render_tetras(p, hues) for p in poses])
            iio.imwrite(out / f"chunk_{k:03d}_cond.mp4", cond, fps=args.fps)
        z = im.sample(pipe, context, im.encode(pipe, src), im.encode(pipe, cond), (C - 1) // 4 + 1,
                      (len(cond) - 1) // 4 + 1, cfg.noise_offset, args.steps, args.seed + k)
        gen = im.decode(pipe, z)
        hsv = [fit.rgb_to_hsv(f) for f in gen]
        n = min(C, N - s0)
        Rc, Tc, OKc = np.full((Q, n, 3, 3), np.nan), np.full((Q, n, 3), np.nan), np.zeros((Q, n), bool)
        for q in np.where(active)[0]:
            a = anchor[q]
            Rt, tt, _, okq = fit.track_query(hsv[a:], uv0[q], hues[q], half)
            Rc[q, a:] = Rt[:n - a] @ G[q].T
            Tc[q, a:] = tt[:n - a] * zs[q]
            OKc[q, a:] = okq[:n - a]
            if a:
                Rc[q, :a], Tc[q, :a], OKc[q, :a] = R[q, s0:s0 + a], T[q, s0:s0 + a], OK[q, s0:s0 + a]
        R[:, s0:s0 + n], T[:, s0:s0 + n], OK[:, s0:s0 + n] = Rc, Tc, OKc
        for i in range(n):
            proxy[s0 + i] = gen[i]
        e = {"start": s0, "cond_frames": int(len(cond)), "active": int(active.sum()),
             "found_frac": float(OKc[active].mean()) if active.any() else 0.0, "seconds": round(time.time() - t0, 1)}
        log["chunks"].append(e)
        print(f"chunk {k}: frames {s0}-{s0 + C - 1}, {len(cond)} cond frame(s), {e['active']} active queries, "
              f"found in {e['found_frac']:.0%} of frames, {e['seconds']} s", flush=True)
        iio.imwrite(out / f"chunk_{k:03d}_proxy.mp4", np.concatenate([src[:n], gen[:n]], 2), fps=args.fps)
        np.savez(cache / f"chunk_{k:03d}.tmp.npz", R=Rc, T=Tc, OK=OKc, gen=gen[:n], active=active, entry=json.dumps(e))
        (cache / f"chunk_{k:03d}.tmp.npz").replace(cpath)

    n = max(i for i in range(N) if proxy[i] is not None) + 1
    tracks = []
    for q in range(Q):
        corners = [fit.project(fit.corners_of(R[q, f], T[q, f], half)).tolist() if np.isfinite(R[q, f]).all() else None
                   for f in range(n)]
        tracks.append({"pixel": pixels[q].tolist(), "hue": hues[q], "R": np.nan_to_num(R[q, :n]).tolist(),
                       "t": np.nan_to_num(T[q, :n]).tolist(), "ok": OK[q, :n].tolist(), "corners_2d": corners})
    (out / "tracks.json").write_text(json.dumps({"res": im.RES, "half_px": im.HALF_PX, "f_px": fit.F_PX,
                                                 "start_frame": args.start_frame, "stride": args.stride,
                                                 "queries": tracks}))
    (out / "result.json").write_text(json.dumps(log, indent=1))
    vis = []
    for f in range(n):
        img = Image.fromarray(frames[f])
        dr = ImageDraw.Draw(img)
        for q, tr in enumerate(tracks):
            c = tr["corners_2d"][f]
            if c is None:
                continue
            col = tuple(int(255 * x) for x in colorsys.hsv_to_rgb(hues[q] / 360, 1, 1)) if OK[q, f] else (128, 128, 128)
            for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
                dr.line([*c[a], *c[b]], fill=col, width=2)
        vis.append(np.concatenate([frames[f], proxy[f], np.asarray(img)], 1))
    iio.imwrite(out / "visualization.mp4", np.stack(vis), fps=args.fps)
    print(f"wrote {out}/visualization.mp4 (input | generated proxy | tracked tetras), tracks.json, {n} frames", flush=True)


if __name__ == "__main__":
    main()
