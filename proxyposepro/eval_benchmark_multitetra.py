#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image

import _setup_path
import infer_multitetra as im
from infer_multitetra import fit
from train_partial_noise import load_config

RES = im.RES


def configure_resolution(res):
    global RES
    RES = res
    im.RES = res
    im.HALF_PX = 15.5 * res / 256
    im.BLOB_SIGMA_PX = 0.012 * res
    fit.RES = res
    fit.mean_shift.__defaults__ = (5.0 * res / 256, 6)
S = np.diag([1.0, -1.0, -1.0])


def get_square_crop_prompt(prompt_pixel, resolution):
    h, w = resolution
    u, v = prompt_pixel
    side = min(h, w)
    x1 = int(np.clip(u - side // 2, 0, w - side))
    y1 = int(np.clip(v - side // 2, 0, h - side))
    return x1, y1, x1 + side, y1 + side


def adjust_intrinsics_crop(K, crop_box, res):
    x1, y1, x2, y2 = crop_box
    K = K.copy()
    K[0, 2] -= x1
    K[1, 2] -= y1
    sx, sy = res / (x2 - x1), res / (y2 - y1)
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] *= sx
    K[1, 2] *= sy
    return K


def set_camera(K):
    fit.F_PX = 0.5 * (K[0, 0] + K[1, 1])
    fit.CX = K[0, 2] + 0.5
    fit.CY = K[1, 2] + 0.5


def convert_tracking_results(input_depth, input_transform, T_camera_proxys):
    T = T_camera_proxys.copy()
    T[:, :3, 3] *= input_depth / T[0, 2, 3]
    T_proxy_object = np.linalg.inv(T[0]) @ input_transform
    return T @ T_proxy_object[None]


def load_scene(seq, num_frames, extra=0, stride=1):
    frame_meta = json.loads((seq / "frame_meta.json").read_text())
    win = frame_meta["top_windows"][0]
    start, end = win["anchor_frame"], win["end_frame"]
    oid = frame_meta["reference_obj_id"]
    scene_meta = json.loads((seq / "scene_meta.json").read_text())
    prompt = tuple(json.loads((seq / "prompt_meta.json").read_text())["pixel_coordinates"][0])
    depth = np.asarray(Image.open(sorted((seq / "depth").glob("*.png"))[start])).astype(np.float32)
    depth *= scene_meta["depth_scale_to_meters"]
    meta = json.loads(sorted((seq / "meta").glob("*.json"))[start].read_text())["objects"][str(oid)]
    T_gt0 = np.eye(4)
    T_gt0[:3, :3] = np.array(meta["R"])
    T_gt0[:3, 3] = np.array(meta["t"])
    color = sorted((seq / "color").glob("*.*"))[start:start + (num_frames + extra - 1) * stride + 1:stride]
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in color]
    frames += [frames[-1]] * (num_frames + extra - len(frames))
    return {"frame_meta": frame_meta, "scene_meta": scene_meta, "oid": oid, "prompt": prompt,
            "prompt_depth": float(depth[prompt[1], prompt[0]]), "T_gt0": T_gt0, "frames": frames,
            "K": np.array(scene_meta["K"], dtype=np.float64)}


def to_cv(R_bl, t_bl):
    T = np.tile(np.eye(4), (len(R_bl), 1, 1))
    T[:, :3, :3] = S[None] @ R_bl
    T[:, :3, 3] = (S[None] @ t_bl[..., None])[..., 0]
    return T


def generate_and_track(pipe, context, cfg, src, q, seed, steps):
    hues = im.assign_hues(q, seed)
    zs = im.encode(pipe, src)
    z_f1 = im.encode(pipe, im.render_first_frame(q, hues)[None])
    z_gen = im.sample(pipe, context, zs, z_f1, zs.shape[2], cfg.num_partial_frames, cfg.noise_offset, steps, seed)
    gen = im.decode(pipe, z_gen)
    tr = im.track(gen, q, hues)[0]
    return to_cv(np.array(tr["R"]), np.array(tr["t"])), tr, gen, z_gen, hues


def track_window(pipe, context, cfg, src, q, total, clip, mode, seed, steps):
    if mode == "direct" or total <= clip:
        T, tr, gen, z, hues = generate_and_track(pipe, context, cfg, src[:total], q, seed, steps)
        return T, [(tr, src[:total], gen, z, q, hues)]
    T_all = np.zeros((total, 4, 4))
    clips, a = [], 0
    while True:
        if a == 0:
            qa = q
        else:
            qa = fit.project(S @ T_all[a, :3, 3])[None]
        T, tr, gen, z, hues = generate_and_track(pipe, context, cfg, src[a:a + clip], qa, seed, steps)
        clips.append((tr, src[a:a + clip], gen, z, qa, hues))
        n = min(clip, total - a)
        if a == 0:
            T_all[:n] = T[:n]
        else:
            T = T.copy()
            T[:, :3, 3] *= T_all[a, 2, 3] / T[0, 2, 3]
            M = T @ np.linalg.inv(T[0])[None]
            T_all[a:a + n] = M[:n] @ T_all[a][None]
        if a + n >= total:
            return T_all, clips
        a += clip - 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--benchmark_path", required=True)
    ap.add_argument("--filter_json", required=True, nargs="+",
                    help="benchmark window file(s); only their scenes are run (one model load for all)")
    ap.add_argument("--out_json", required=True, nargs="+", help="one results file per --filter_json; existing ones are skipped")
    ap.add_argument("--vis_dir", default=None, help="optional, single benchmark: per-scene visualization.mp4 here")
    ap.add_argument("--vis", action="store_true", help="per-scene visualizations next to each out_json (<out>_vis/)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--tracker", default=None, choices=["v1", "v2", "v3"],
                    help="analysis/fit_tetra_poses.py TRACKER (default: its own default, v3)")
    ap.add_argument("--seed", type=int, nargs="+", default=[0],
                    help="one or more seeds, all with one model load; with several, --out_json must contain {seed}")
    ap.add_argument("--res", type=int, default=256, help="generation resolution (the model was trained at 256)")
    ap.add_argument("--frames", type=int, default=None, help="frames of each window to predict (default: one clip, 29)")
    ap.add_argument("--stride", type=int, nargs="+", default=[1],
                    help="take every stride-th window frame (2 for models trained on every 2nd frame); poses are "
                         "written at window offsets 0, stride, 2 stride, ... so scoring compares the matching GT frames; several: --out_json must contain {stride}")
    ap.add_argument("--mode", choices=["chain", "direct"], default="chain",
                    help="--frames beyond one clip: chain 29-frame clips, or generate all frames at once")
    args = ap.parse_args()
    if args.tracker:
        fit.TRACKER = args.tracker
    configure_resolution(args.res)

    cfg = load_config(["--config", args.config])
    num_frames = 4 * (cfg.max_latent_frames - 1) + 1
    if len(args.filter_json) != len(args.out_json):
        raise SystemExit("--filter_json and --out_json need the same number of entries")
    if len(args.seed) > 1 and not all("{seed}" in o for o in args.out_json) or \
            len(args.stride) > 1 and not all("{stride}" in o for o in args.out_json):
        raise SystemExit("several --seed/--stride values need {seed}/{stride} in every --out_json")
    runs = [(Path(f), Path(o.format(seed=sd, stride=st)), sd, st)
            for sd in args.seed for st in args.stride for f, o in zip(args.filter_json, args.out_json)]
    todo = [r for r in runs if not r[1].exists()]
    for f, o, _, _ in runs:
        if o.exists():
            print(f"skip {f}: {o} exists")
    if not todo:
        return
    t_load = time.time()
    pipe, context = im.build_pipeline(cfg, args.lora)
    print(f"model loaded in {time.time() - t_load:.0f} s", flush=True)

    for filter_json, out, seed, stride in todo:
        if out.exists():
            print(f"skip {filter_json}: {out} exists")
            continue
        filt = json.loads(filter_json.read_text())
        scenes = [Path(args.benchmark_path) / f"{filt['dataset']}_{s['scene_id']:05d}" for s in filt["scenes"]]
        vis_dir = Path(args.vis_dir) if args.vis_dir else (out.parent / f"{out.stem}_vis" if args.vis else None)
        print(f"=== {filt['dataset']}: {len(scenes)} scenes at {RES} px, seed {seed}, stride {stride} -> {out}", flush=True)
        results = []
        for seq in scenes:
            total = args.frames or num_frames
            sc = load_scene(seq, total, extra=(num_frames if args.mode == "chain" and total > num_frames else 0),
                            stride=stride)
            h, w = sc["frames"][0].shape[:2]
            box = get_square_crop_prompt(sc["prompt"], (h, w))
            x1, y1, x2, y2 = box
            src = np.stack([np.asarray(Image.fromarray(f[y1:y2, x1:x2]).resize((RES, RES), Image.BILINEAR))
                            for f in sc["frames"]])
            set_camera(adjust_intrinsics_crop(sc["K"], box, RES))
            s = RES / (x2 - x1)
            q = np.array([[(sc["prompt"][0] - x1) * s, (sc["prompt"][1] - y1) * s]])
            t_gen = time.time()
            T_cp, clips = track_window(pipe, context, cfg, src, q, total, num_frames, args.mode, seed, args.steps)
            t_gen = time.time() - t_gen
            poses = convert_tracking_results(sc["prompt_depth"], sc["T_gt0"], T_cp)
            obj_meta = sc["scene_meta"]["objects"][str(sc["oid"])]
            for f, T in enumerate(poses):
                results.append({"scene_name": sc["scene_meta"]["scene_name"], "dataset": sc["scene_meta"]["dataset"],
                                "obj_id": sc["oid"], "object_class": obj_meta.get("class_name"), "frame_idx": f * stride,
                                "pose_4x4": T.tolist(), "time_sec": 0.0})
            rot = np.degrees(np.arccos(np.clip((np.trace(T_cp[-1, :3, :3] @ T_cp[0, :3, :3].T) - 1) / 2, -1, 1)))
            print(f"{seq.name}: {len(poses)} frames in {len(clips)} clip(s), tracked "
                  f"{'+'.join(str(sum(c[0]['ok'])) for c in clips)}, rotation by last frame {rot:.1f} deg, "
                  f"{t_gen:.1f} s generate+track ({t_gen / sum(len(c[1]) for c in clips):.2f} s/frame)", flush=True)
            if vis_dir:
                for k, (tr, csrc, gen, z, cq, hues) in enumerate(clips):
                    im.save(vis_dir, seq.name + (f"_clip{k}" if len(clips) > 1 else ""), csrc, gen, None, z, cq, hues, 8)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results))
        print(f"wrote {len(results)} poses for {len(scenes)} scenes -> {out}", flush=True)


if __name__ == "__main__":
    main()
