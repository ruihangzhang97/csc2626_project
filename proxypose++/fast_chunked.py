#!/usr/bin/env python3
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse
import colorsys
import json
import multiprocessing as mp
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from pathlib import Path

from pathlib import Path
PL = TRAIN = EVAL = TOOLS = str(Path(__file__).resolve().parent)
REPO = str(Path(__file__).resolve().parents[1])
sys.path[0:0] = [PL, REPO]
import distill_multitetra
import chunked_multitetra as cm
sys.path.insert(0, EVAL)
import eval_student as es
import distillation.common as common
from distill_multitetra import multiframe_cond
sys.path.insert(0, TOOLS)
import fit_fast

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

im, fit = cm.im, cm.fit
fit_fast.patch(fit, solver="jac", blobs=True)
_hue_map_orig = fit.hue_map


def _hue_map(hsv, hue, sigma_deg=18.0):
    return hsv if isinstance(hsv, np.ndarray) else _hue_map_orig(hsv, hue, sigma_deg)


fit.hue_map = _hue_map

_SHM = {}


def _worker_track(job):
    name, shape, q, a, uv0, hue, half = job
    if name not in _SHM:
        _SHM.clear()
        s = shared_memory.SharedMemory(name=name)
        _SHM[name] = (s, np.ndarray(shape, np.float32, buffer=s.buf))
    maps = _SHM[name][1]
    Rt, tt, _, okq = fit.track_query([maps[q, i] for i in range(a, shape[1])], uv0, hue, half)
    return q, Rt, tt, okq


def gpu_hue_maps(gen, hues, out):
    x = (gen.double() / 255.0).float()
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1).values, x.min(-1).values
    d = torch.clamp(mx - mn, min=1e-6)
    h = torch.where(mx == r, torch.remainder((g - b) / d, 6.0),
                    torch.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    s = (mx - mn) / torch.clamp(mx, min=1e-6)
    gate = ((s > 0.25) & (mx > 0.2)).float()
    k = torch.exp(-0.5 * torch.arange(-4, 5, device=gen.device, dtype=torch.float64) ** 2)
    k = (k / k.sum()).float()
    for i, hue in enumerate(hues):
        dh = (h - hue).abs()
        dh = torch.minimum(dh, 360.0 - dh)
        w = (mx * torch.exp(-0.5 * (dh / 18.0) ** 2) * gate)[:, None]
        w = torch.cat([w[:, :, :4].flip(2), w, w[:, :, -4:].flip(2)], 2)
        w = F.conv2d(w, k.view(1, 1, 9, 1))
        w = torch.cat([w[..., :4].flip(3), w, w[..., -4:].flip(3)], 3)
        out[i] = F.conv2d(w, k.view(1, 1, 1, 9))[:, 0]


_GRID = {}


def render_tetras_gpu(poses_per_frame, hues, device):
    R = im.RES
    if R not in _GRID:
        ys, xs = torch.meshgrid(torch.arange(R, dtype=torch.float64, device=device),
                                torch.arange(R, dtype=torch.float64, device=device), indexing="ij")
        _GRID[R] = (ys, xs)
    ys, xs = _GRID[R]
    half = im.HALF_PX / fit.F_PX
    s2 = 2 * im.BLOB_SIGMA_PX ** 2
    out = []
    for poses in poses_per_frame:
        items = []
        for p, h in zip(poses, hues):
            if p is None:
                continue
            c3 = fit.corners_of(p[0], p[1], half)
            items.append((-c3[:, 2].mean(), fit.project(c3), h))
        img = torch.zeros(R, R, 3, dtype=torch.float64, device=device)
        for _, corners, h in sorted(items, key=lambda x: -x[0]):
            col = torch.tensor(np.array(colorsys.hsv_to_rgb(h / 360.0, 1.0, 1.0), np.float32), dtype=torch.float64,
                               device=device)
            for u, v in corners:
                if not (np.isfinite(u) and np.isfinite(v)):
                    continue
                a = torch.exp(-((xs - float(u)) ** 2 + (ys - float(v)) ** 2) / s2)[..., None]
                img = img * (1 - a) + col * a
        out.append((torch.clamp(img, 0, 1) * 255 + 0.5).to(torch.uint8))
    return torch.stack(out)


def encode_gpu(pipe, frames_u8):
    if torch.is_tensor(frames_u8):
        frames_u8 = frames_u8.cpu().numpy()
    with torch.no_grad():
        return im.encode(pipe, frames_u8)


def decode_gpu(pipe, z):
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        v = pipe.vae.decode(z.to(torch.bfloat16), device=pipe.device).to(pipe.device).float()[0]
    return ((v.clamp(-1, 1) + 1) * 127.5 + 0.5).to(torch.uint8).permute(1, 2, 3, 0).contiguous()


def load_frames(args):
    frames = iio.imread(args.video)[..., :3]
    end = args.end_frame or len(frames)
    frames = frames[args.start_frame:end:args.stride]
    h, w = frames.shape[1:3]
    s = min(h, w)
    if args.crop_w > s:
        cw = min(args.crop_w, w)
        x0 = (w - cw) // 2 if args.crop_x0 < 0 else args.crop_x0
        pad = (cw - h) // 2
        frames = np.pad(frames[:, :, x0:x0 + cw], ((0, 0), (pad, cw - h - pad), (0, 0), (0, 0)))
        s = cw
    else:
        x0 = (w - s) // 2 if args.crop_x0 < 0 else args.crop_x0
        frames = frames[:, (h - s) // 2:(h - s) // 2 + s, x0:x0 + s]
    if s != im.RES:
        frames = np.stack([np.asarray(Image.fromarray(f).resize((im.RES, im.RES), Image.BILINEAR)) for f in frames])
    return frames, x0, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=f"{REPO}/configs/student_1.3b_512_49f_eval.yaml")
    ap.add_argument("--lora", required=True, help="student_step_N.safetensors")
    ap.add_argument("--student_steps", type=int, default=4)
    ap.add_argument("--video", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--query_res", type=int, default=512)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--end_frame", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--distinct_hues", action="store_true")
    ap.add_argument("--crop_x0", type=int, default=-1)
    ap.add_argument("--crop_w", type=int, default=0)
    ap.add_argument("--chunk_len", type=int, default=49)
    ap.add_argument("--overlap", type=int, default=13)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--min_overlap_ok", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=0, help="tracking processes (0 = one per query, up to the CPUs)")
    ap.add_argument("--vis", action="store_true", help="also write the original's cache/, chunk mp4s, visualization.mp4")
    ap.add_argument("--repeat", type=int, default=1, help="run the video N times (model loaded once), for warm timings")
    ap.add_argument("--orig_fit", action="store_true",
                    help="original fit_pose / blobs_with_mass instead of fit_fast (for exact parity checks)")
    ap.add_argument("--cpu_render", action="store_true",
                    help="original numpy render_tetras for the conditioning frames (for exact parity checks)")
    ap.add_argument("--cpu_maps", action="store_true",
                    help="original numpy HSV/hue maps instead of the GPU ones (for exact parity checks; slow)")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    if args.orig_fit:
        fit_fast.unpatch(fit)
    C, O = args.chunk_len, args.overlap
    assert C % 4 == 1 and O % 4 == 1 and C > O
    im.configure_resolution(args.res)
    Q = len(args.queries.split(";"))
    ncpu = len(os.sched_getaffinity(0))
    nw = args.workers or max(1, min(Q, ncpu - 1))

    shape = (Q, C, im.RES, im.RES)
    shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape)) * 4)
    maps_np = np.ndarray(shape, np.float32, buffer=shm.buf)
    pool = mp.get_context("fork").Pool(nw)

    _, common.predict_v = multiframe_cond([1])
    sigmas = es.student_sigmas(es.make_grid(50, 5.0), args.student_steps)

    def sample(pipe, context, zs, z_f1, npf, seed):
        torch.manual_seed(seed)
        zs, z_f1 = zs.to(pipe.device, torch.bfloat16), z_f1.to(pipe.device, torch.bfloat16)
        cond = common.Cond(y=zs, z_f1=z_f1, noise_f1=torch.randn_like(z_f1), context=context)
        x0 = common.student_sample(pipe.dit, cond, sigmas, zs[:, :, npf:].shape, cfg.noise_offset)
        return torch.cat([z_f1, x0.to(z_f1.dtype)], dim=2)

    cfg = im.load_config(["--config", args.config])
    assert 4 * (cfg.max_latent_frames - 1) + 1 == C
    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(load_frames, args)
        t0 = time.time()
        pipe, context = es.build_student_pipeline(cfg, args.lora)
        t_load = time.time() - t0
        frames, x0, s = fut.result()
    dev = pipe.device
    writer = ThreadPoolExecutor(1)
    try:
        for r in range(args.repeat):
            out = Path(args.out_dir) / (f"rep{r}" if args.repeat > 1 else "")
            run(args, pipe, context, cfg, sample, frames, x0, s, dev, pool, shm, maps_np, writer, out, t_load if r == 0 else 0)
    finally:
        writer.shutdown(wait=True)
        pool.close(); pool.join()
        shm.close(); shm.unlink()


def run(args, pipe, context, cfg, sample, frames, x0, s, dev, pool, shm, maps_np, writer, out, t_load):
    C, O = args.chunk_len, args.overlap
    out.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    times = defaultdict(float)

    def sync():
        torch.cuda.synchronize()
        return time.time()

    N = len(frames)
    pixels = np.array([[float(x) for x in q.split(",")] for q in args.queries.split(";")]) * im.RES / args.query_res
    Q = len(pixels)
    hues = cm.distinct_hues(Q, args.seed) if args.distinct_hues else im.assign_hues(pixels, args.seed)
    starts = cm.chunk_starts(N, C, O)
    print(f"{N} frames, {Q} queries, {len(starts)} chunks of {C} overlapping by {O}", flush=True)
    half = im.HALF_PX / fit.F_PX
    R = np.full((Q, N, 3, 3), np.nan); T = np.full((Q, N, 3), np.nan); OK = np.zeros((Q, N), bool)
    active = np.ones(Q, bool)
    maps_gpu = torch.empty((Q, C, im.RES, im.RES), dtype=torch.float32, device=dev)
    maps_t = torch.from_numpy(maps_np)
    log = {"video": args.video, "crop_x0": int(x0), "crop_w": int(s), "start_frame": args.start_frame,
           "stride": args.stride, "queries": pixels.tolist(), "hues": hues, "res": im.RES, "chunk_len": C,
           "overlap": O, "lora": args.lora, "pipeline": "fast_infer/fast_chunked.py", "chunks": []}
    proxy_cpu = {} if args.vis else None
    if args.vis:
        (out / "cache").mkdir(exist_ok=True)

    t = sync()
    zs_next = encode_gpu(pipe, frames[starts[0]:starts[0] + C])
    times["VAE encode (source)"] += sync() - t
    for k, s0 in enumerate(starts):
        tc0 = time.time()
        zsrc = zs_next
        G = np.tile(np.eye(3), (Q, 1, 1)); zsc = np.ones(Q); anchor = np.zeros(Q, int); uv0 = pixels.copy()
        t = sync()
        if k == 0:
            cond = torch.from_numpy(im.render_first_frame(pixels, hues)[None]).to(dev)
        else:
            for q in np.where(active)[0]:
                frac = OK[q, s0:s0 + O].mean()
                if not OK[q, s0:s0 + O].any() or frac < args.min_overlap_ok:
                    active[q] = False
                    print(f"chunk {k}: query {q} dropped (found in {frac:.0%} of the overlap)", flush=True)
                elif not OK[q, s0]:
                    anchor[q] = int(np.argmax(OK[q, s0:s0 + O]))
            if not active.any():
                log["chunks"].append({"start": s0, "stopped": "all queries lost"})
                break
            poses = [[None] * Q for _ in range(O)]
            for q in np.where(active)[0]:
                a = anchor[q]
                Rs, ts = R[q, s0 + a], T[q, s0 + a]
                zsc[q] = -ts[2]
                tcn = ts / zsc[q]
                uv0[q] = fit.project(tcn[None])[0]
                G[q] = Rs.T @ fit.canonical_rotation(tcn)
                for i in range(a, O):
                    if np.isfinite(R[q, s0 + i]).all():
                        poses[i][q] = (R[q, s0 + i] @ G[q], T[q, s0 + i] / zsc[q])
            cond = (torch.from_numpy(np.stack([cm.render_tetras(p, hues) for p in poses])).to(dev) if args.cpu_render
                    else render_tetras_gpu(poses, hues, dev))
        times["render cond"] += sync() - t
        t = time.time()
        zc = encode_gpu(pipe, cond)
        times["VAE encode (cond)"] += sync() - t
        t = time.time()
        z = sample(pipe, context, zsrc, zc, zc.shape[2], args.seed + k)
        times["student sampling"] += sync() - t
        t = time.time()
        gen = decode_gpu(pipe, z)
        times["VAE decode"] += sync() - t
        t = time.time()
        act = np.where(active)[0]
        if args.cpu_maps:
            gnp = gen.cpu().numpy()
            hsv = [fit.rgb_to_hsv(f) for f in gnp]
            for q in act:
                for i in range(len(gnp)):
                    maps_np[q, i] = _hue_map_orig(hsv[i], hues[q])
        else:
            gpu_hue_maps(gen, [hues[q] for q in act], maps_gpu)
            for j, q in enumerate(act):
                maps_t[q].copy_(maps_gpu[j], non_blocking=False)
        times["hue maps (GPU)"] += sync() - t
        t = time.time()
        jobs = [(shm.name, maps_np.shape, int(q), int(anchor[q]), uv0[q], hues[q], half) for q in act]
        res = pool.map_async(_worker_track, jobs)
        if k + 1 < len(starts):
            zs_next = encode_gpu(pipe, frames[starts[k + 1]:starts[k + 1] + C])
            torch.cuda.synchronize()
        n = min(C, N - s0)
        if args.vis:
            gen_cpu = gen[:n].cpu().numpy()
            for i in range(n):
                proxy_cpu[s0 + i] = gen_cpu[i]
            cond_cpu = cond.cpu().numpy() if k else None
        t_ov = time.time() - t
        results = res.get()
        times["tracking (wall, after overlap)"] += time.time() - t - t_ov
        times["source encode overlapped w/ tracking"] += t_ov
        Rc, Tc, OKc = np.full((Q, n, 3, 3), np.nan), np.full((Q, n, 3), np.nan), np.zeros((Q, n), bool)
        for q, Rt, tt, okq in results:
            a = anchor[q]
            Rc[q, a:] = Rt[:n - a] @ G[q].T
            Tc[q, a:] = tt[:n - a] * zsc[q]
            OKc[q, a:] = okq[:n - a]
            if a:
                Rc[q, :a], Tc[q, :a], OKc[q, :a] = R[q, s0:s0 + a], T[q, s0:s0 + a], OK[q, s0:s0 + a]
        R[:, s0:s0 + n], T[:, s0:s0 + n], OK[:, s0:s0 + n] = Rc, Tc, OKc
        e = {"start": s0, "cond_frames": int(len(cond)), "active": int(active.sum()),
             "found_frac": float(OKc[active].mean()) if active.any() else 0.0, "seconds": round(time.time() - tc0, 2)}
        log["chunks"].append(e)
        print(f"chunk {k}: frames {s0}-{s0 + C - 1}, {e['active']} active, found {e['found_frac']:.0%}, {e['seconds']} s",
              flush=True)
        if args.vis:
            src_cpu = frames[s0:s0 + n]
            ent = json.dumps(e)

            def _w(k=k, src=src_cpu, g=gen_cpu, c=cond_cpu, Rc=Rc, Tc=Tc, OKc=OKc, act=active.copy(), ent=ent):
                iio.imwrite(out / f"chunk_{k:03d}_proxy.mp4", np.concatenate([src, g], 2), fps=args.fps)
                if c is not None:
                    iio.imwrite(out / f"chunk_{k:03d}_cond.mp4", c, fps=args.fps)
                np.savez(out / "cache" / f"chunk_{k:03d}.npz", R=Rc, T=Tc, OK=OKc, gen=g, active=act, entry=ent)
            writer.submit(_w)
    t_track_done = time.time()
    done = [c["start"] for c in log["chunks"] if "stopped" not in c]
    n = min(N, done[-1] + C)
    tracks = []
    for q in range(Q):
        corners = [fit.project(fit.corners_of(R[q, f], T[q, f], half)).tolist() if np.isfinite(R[q, f]).all() else None
                   for f in range(n)]
        tracks.append({"pixel": pixels[q].tolist(), "hue": hues[q], "R": np.nan_to_num(R[q, :n]).tolist(),
                       "t": np.nan_to_num(T[q, :n]).tolist(), "ok": OK[q, :n].tolist(), "corners_2d": corners})
    (out / "tracks.json").write_text(json.dumps({"res": im.RES, "half_px": im.HALF_PX, "f_px": fit.F_PX,
                                                 "start_frame": args.start_frame, "stride": args.stride,
                                                 "queries": tracks}))
    times["write tracks.json"] += time.time() - t_track_done
    total_pipeline = time.time() - T0
    if args.vis:
        def _vis():
            vis = []
            for f in range(n):
                img = Image.fromarray(frames[f]); dr = ImageDraw.Draw(img)
                for q, tr in enumerate(tracks):
                    c = tr["corners_2d"][f]
                    if c is None:
                        continue
                    col = tuple(int(255 * x) for x in colorsys.hsv_to_rgb(hues[q] / 360, 1, 1)) if OK[q, f] else (128, 128, 128)
                    for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
                        dr.line([*c[a], *c[b]], fill=col, width=2)
                vis.append(np.concatenate([frames[f], proxy_cpu[f], np.asarray(img)], 1))
            iio.imwrite(out / "visualization.mp4", np.stack(vis), fps=args.fps)
        writer.submit(_vis)
        t = time.time()
        writer.submit(lambda: None).result()
        times["vis outputs (wait at end)"] += time.time() - t
    log["timing"] = {k: round(v, 2) for k, v in times.items()}
    log["timing"]["total_pipeline_s"] = round(total_pipeline, 2)
    log["timing"]["total_with_outputs_s"] = round(time.time() - T0, 2)
    log["timing"]["fps_pipeline"] = round(n / total_pipeline, 2)
    log["timing"]["fps_with_outputs"] = round(n / (time.time() - T0), 2)
    (out / "result.json").write_text(json.dumps(log, indent=1))
    if t_load:
        print(f"timing: load models {t_load:.2f} s (video read in parallel)")
    for k_, v in log["timing"].items():
        print(f"timing: {k_:40s} {v}", flush=True)


if __name__ == "__main__":
    main()
