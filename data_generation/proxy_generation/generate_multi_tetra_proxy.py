#!/usr/bin/env python3
from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import OpenEXR
from PIL import Image

TETRA_VERTS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
LAYOUTS = ("mixed", "spread", "same_object", "grid")
FAR_DEPTH = 1e9


def read_depth_exr(path):
    f = OpenEXR.InputFile(str(path))
    dw = f.header()["dataWindow"]
    w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
    channel = list(f.header()["channels"].keys())[0]
    return np.frombuffer(f.channel(channel), dtype=np.float32).reshape(h, w)


def read_mask(input_dir, mask_index, frame):
    path = input_dir / "instance_maps" / f"{mask_index:04d}.{frame:04d}.instance.png"
    return np.asarray(Image.open(path)) > 127


def load_clip(input_dir):
    meta = json.loads((input_dir / "0000.meta.json").read_text())
    frames = meta["frames"]
    cams = np.array([f["transform_matrix"] for f in frames], dtype=np.float64)
    object_ids = [o["object_id"] for o in frames[0]["object_transforms"]]
    objs = np.zeros((len(object_ids), len(frames), 4, 4))
    for n, f in enumerate(frames):
        by_id = {o["object_id"]: o["transform_matrix"] for o in f["object_transforms"]}
        for k, oid in enumerate(object_ids):
            objs[k, n] = by_id[oid]
    w, h = meta.get("resolution", [512, 512])
    if "intrinsics" in meta:
        intr = meta["intrinsics"]
        K = np.array([intr["fx"], intr["fy"], intr["cx"], intr["cy"]], dtype=np.float64)
    else:
        f = 0.5 * w / np.tan(0.5 * meta["camera_angle_x"])
        K = np.array([f, f, 0.5 * w, 0.5 * h])
    return {"cams": cams, "objs": objs, "object_ids": object_ids, "K": K,
            "resolution": (w, h), "num_frames": len(frames)}


def load_start_frame(input_dir, clip, start):
    depth = read_depth_exr(input_dir / "depth" / f"{start:04d}.depth.exr")
    masks = np.stack([read_mask(input_dir, oid - 1, start) for oid in clip["object_ids"]])
    return depth, masks


def unproject(pixels_xy, depth, K):
    fx, fy, cx, cy = K
    x = (pixels_xy[:, 0] + 0.5 - cx) / fx
    y = -(pixels_xy[:, 1] + 0.5 - cy) / fy
    return np.stack([x, y, -np.ones_like(x)], axis=1) * depth[:, None]


def project(points_cam, K):
    fx, fy, cx, cy = K
    z = -points_cam[..., 2]
    zs = np.where(z > 1e-6, z, np.nan)
    u = fx * points_cam[..., 0] / zs + cx - 0.5
    v = -fy * points_cam[..., 1] / zs + cy - 0.5
    return np.stack([u, v], axis=-1), z


def relative_motions(clip, owner, start, frames):
    cams = clip["cams"]
    inv_c = np.linalg.inv(cams[frames])
    if owner < 0:
        return inv_c @ cams[start]
    objs = clip["objs"][owner]
    return inv_c @ objs[frames] @ np.linalg.inv(objs[start]) @ cams[start]


def canonical_rotation(center):
    z = -center / np.linalg.norm(center)
    x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def compute_tetra_tracks(clip, queries, start, num_frames, tetra_frac):
    K = clip["K"]
    h = clip["resolution"][1]
    frames = np.arange(start, start + num_frames)
    half = 0.5 * tetra_frac * h / K[1]
    Q = len(queries["pixel"])
    T_proxy = np.zeros((Q, num_frames, 4, 4))
    corners = np.zeros((Q, num_frames, 4, 3))
    surface = np.zeros((Q, num_frames, 3))
    for q in range(Q):
        p0 = unproject(queries["pixel"][q][None], queries["depth"][q][None], K)[0]
        d = queries["depth"][q]
        center = p0 / d
        T0 = np.eye(4)
        T0[:3, :3] = canonical_rotation(center) * half
        T0[:3, 3] = center
        M = relative_motions(clip, queries["owner"][q], start, frames)
        M_proxy = M.copy()
        M_proxy[:, :3, 3] = 0.0 if d >= FAR_DEPTH else M[:, :3, 3] / d
        T_proxy[q] = M_proxy @ T0
        corners[q] = (T_proxy[q][:, None, :3, :3] @ TETRA_VERTS[None, :, :, None])[..., 0] \
            + T_proxy[q][:, None, :3, 3]
        surface[q] = (M[:, :3, :3] @ p0) + M[:, :3, 3]
    return T_proxy, corners, surface


def erode(mask, r):
    if r <= 0:
        return mask
    out = mask.copy()
    padded = np.pad(mask, r, constant_values=False)
    h, w = mask.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r * r:
                out &= padded[r + dy:r + dy + h, r + dx:r + dx + w]
    return out


def region_masks(depth, masks, margin, edge_px, max_bg_depth):
    h, w = depth.shape
    inside = np.zeros((h, w), dtype=bool)
    inside[margin:h - margin, margin:w - margin] = True
    finite = np.isfinite(depth) & (depth > 0)
    regions = [erode(m, edge_px) & inside & finite for m in masks]
    bg = ~masks.any(axis=0) & finite & (depth <= max_bg_depth)
    regions.append(erode(bg, edge_px) & inside)
    return regions


def poisson_pick(candidates, n, min_dist, rng, taken):
    picked = []
    for idx in rng.permutation(len(candidates))[:4000]:
        if len(picked) == n:
            break
        c = candidates[idx]
        if taken and np.min(np.linalg.norm(np.asarray(taken) - c, axis=1)) < min_dist:
            continue
        picked.append(c)
        taken.append(c)
    return picked


def sample_queries(depth, masks, num_queries, rng, layout="mixed", tetra_px=36.0,
                   spacing=1.25, bg_prob=0.5, max_bg_frac=0.25, edge_px=3, max_bg_depth=np.inf,
                   min_area=200):
    if layout == "mixed":
        layout = rng.choice(["spread", "same_object", "grid"], p=[0.5, 0.3, 0.2])
    margin = int(np.ceil(0.6 * tetra_px))
    regions = region_masks(depth, masks, margin, edge_px, max_bg_depth)
    areas = np.array([r.sum() for r in regions])
    owners = list(range(len(masks))) + [-1]
    visible = [i for i in range(len(masks)) if areas[i] >= min_area]
    if not visible:
        raise ValueError("no object is sufficiently visible in the start frame")
    use_bg = areas[-1] >= min_area and rng.random() < bg_prob

    taken, pix, own = [], [], []

    def add(region_idx, n, min_dist):
        cand = np.argwhere(regions[region_idx])[:, ::-1]
        for p in poisson_pick(cand, n, min_dist, rng, taken):
            pix.append(p)
            own.append(owners[region_idx])

    if layout == "same_object":
        target = rng.choice(visible, p=areas[visible] / areas[visible].sum())
        add(target, num_queries, 0.8 * spacing * tetra_px)
    elif layout == "grid":
        h, w = depth.shape
        valid = np.zeros_like(regions[0])
        for i in visible + ([len(masks)] if use_bg else []):
            valid |= regions[i]
        step = max(np.sqrt(valid.sum() / num_queries), spacing * tetra_px)
        offset = rng.uniform(0, step, 2)
        for gy in range(int(h / step) + 1):
            for gx in range(int(w / step) + 1):
                c = offset + (np.array([gx, gy]) + rng.uniform(-0.2, 0.2, 2)) * step
                x, y = np.clip(c.astype(int), 0, [w - 1, h - 1])
                if valid[y, x]:
                    idx = next(i for i in range(len(regions)) if regions[i][y, x])
                    pix.append(np.array([x, y]))
                    own.append(owners[idx])
        if len(pix) > num_queries:
            keep = rng.choice(len(pix), num_queries, replace=False)
            pix, own = [pix[i] for i in keep], [own[i] for i in keep]
    else:
        pool = visible + ([len(masks)] if use_bg else [])
        share = rng.dirichlet(np.full(len(pool), 0.7)) * np.sqrt(areas[pool])
        share /= share.sum()
        counts = np.maximum(1, np.round(share * num_queries)).astype(int)
        while counts.sum() > max(num_queries, len(pool)):
            counts[np.argmax(counts)] -= 1
        bg_cap = max(1, int(round(max_bg_frac * num_queries)))
        if use_bg:
            counts[-1] = min(counts[-1], bg_cap)
        for i, n in zip(pool, counts):
            add(i, n, spacing * tetra_px)
        for i in rng.permutation(visible):
            if len(pix) < num_queries:
                add(i, num_queries - len(pix), spacing * tetra_px)
        if use_bg:
            n_bg = sum(o == -1 for o in own)
            add(len(masks), min(num_queries - len(pix), bg_cap - n_bg), spacing * tetra_px)

    if not pix:
        raise ValueError("could not place any queries")
    pix = np.array(pix, dtype=np.int64)
    return {"pixel": pix, "owner": np.array(own, dtype=np.int64),
            "depth": depth[pix[:, 1], pix[:, 0]].astype(np.float64), "layout": str(layout)}


def srgb_to_lab(rgb):
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722],
                        [0.0193, 0.1192, 0.9505]]).T
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def make_palette(n):
    cand = [colorsys.hsv_to_rgb(h / 90, s, 1.0) for s in (1.0, 0.7, 0.45) for h in range(90)]
    cand = np.array(cand + [(1.0, 1.0, 1.0)])
    lab = srgb_to_lab(cand)
    picked = [0]
    dist = np.linalg.norm(lab - lab[0], axis=1)
    while len(picked) < n:
        picked.append(int(np.argmax(dist)))
        dist = np.minimum(dist, np.linalg.norm(lab - lab[picked[-1]], axis=1))
    return cand[picked]


def assign_colors(pixels, rng, palette_size, tetra_px):
    palette = make_palette(max(palette_size, len(pixels)))
    palette = palette[rng.permutation(len(palette))]
    lab = srgb_to_lab(palette)
    free = list(range(len(palette)))
    chosen = np.full(len(pixels), -1)
    for q in rng.permutation(len(pixels)):
        done = np.where(chosen >= 0)[0]
        if len(done) == 0:
            best = free[0]
        else:
            dist_px = np.linalg.norm(pixels[done] - pixels[q], axis=1) / tetra_px
            weight = np.exp(-dist_px / 3.0)
            cdist = np.linalg.norm(lab[free][:, None] - lab[chosen[done]][None], axis=-1)
            score = np.min(cdist / np.maximum(weight[None], 1e-3), axis=1)
            best = free[int(np.argmax(score))]
        chosen[q] = best
        free.remove(best)
    return palette[chosen]


def render_tetra_frames(corners, colors, K, resolution, dot_radius=3.0, corner_code="uniform"):
    w, h = resolution
    Q, F = corners.shape[:2]
    uv, z = project(corners, K)
    frames = np.zeros((F, h, w, 3), dtype=np.float32)
    rad = np.full(4, dot_radius, dtype=np.float64)
    if corner_code == "marked":
        rad[0] = dot_radius * 1.5
    reach = int(np.ceil(rad.max() + 1))
    oy, ox = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    for n in range(F):
        img = frames[n]
        order = np.argsort(-z[:, n].reshape(-1))
        for flat in order:
            q, k = divmod(int(flat), 4)
            if not np.isfinite(uv[q, n, k]).all():
                continue
            u, v = uv[q, n, k]
            cx, cy = int(np.floor(u)), int(np.floor(v))
            ys, xs = cy + oy, cx + ox
            ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            if not ok.any():
                continue
            d = np.hypot(xs - u, ys - v)
            alpha = np.clip(rad[k] + 0.5 - d, 0.0, 1.0)[ok][:, None]
            col = np.broadcast_to(colors[q], (alpha.shape[0], 3))
            if corner_code == "marked" and k == 0:
                core = np.clip(0.5 * rad[k] + 0.5 - d, 0.0, 1.0)[ok][:, None]
                col = col * (1 - core) + core
            img[ys[ok], xs[ok]] = img[ys[ok], xs[ok]] * (1 - alpha) + col * alpha
    return (np.clip(frames, 0, 1) * 255 + 0.5).astype(np.uint8)


def crowding_per_frame(corners_2d, tetra_px):
    centers = np.nanmean(corners_2d, axis=2)
    if len(centers) < 2:
        return np.zeros(centers.shape[1])
    d = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
    d[np.arange(len(centers)), np.arange(len(centers))] = np.inf
    return (np.nan_to_num(d, nan=np.inf).min(axis=1) < tetra_px).mean(axis=0)


def surface_visibility(input_dir, clip, queries, surface, start, tol=0.03):
    K = clip["K"]
    w, h = clip["resolution"]
    uv, z = project(surface, K)
    Q, F = surface.shape[:2]
    vis = np.zeros((Q, F), dtype=bool)
    for n in range(F):
        depth = read_depth_exr(input_dir / "depth" / f"{start + n:04d}.depth.exr")
        for q in range(Q):
            if not np.isfinite(uv[q, n]).all():
                continue
            x, y = int(round(uv[q, n, 0])), int(round(uv[q, n, 1]))
            if not (0 <= x < w and 0 <= y < h):
                continue
            ok = abs(depth[y, x] - z[q, n]) < tol * z[q, n]
            owner = queries["owner"][q]
            if owner >= 0:
                ok &= read_mask(input_dir, clip["object_ids"][owner] - 1, start + n)[y, x]
            vis[q, n] = ok
    return vis


def write_video(path, frames, fps):
    imageio.mimwrite(str(path), list(frames), fps=fps, codec="libx264", quality=None,
                     output_params=["-crf", "15"], macro_block_size=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input-dir", type=Path, required=True, help="clip dir with 0000.meta.json")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="defaults to <input-dir>/multi_tetra")
    ap.add_argument("--num-queries", type=int, default=20)
    ap.add_argument("--layout", choices=LAYOUTS, default="mixed")
    ap.add_argument("--num-frames", type=int, default=49)
    ap.add_argument("--start-frame", type=int, default=-1, help="-1: random")
    ap.add_argument("--tetra-size", type=float, default=0.07,
                    help="first-frame projected square width, as a fraction of image height")
    ap.add_argument("--spacing", type=float, default=1.25,
                    help="min query spacing in tetra widths (same_object uses 0.8x)")
    ap.add_argument("--dot-radius", type=float, default=3.0, help="pixels")
    ap.add_argument("--corner-code", choices=("uniform", "marked"), default="uniform")
    ap.add_argument("--palette-size", type=int, default=24,
                    help="colors are drawn from the first max(palette-size, K) palette entries")
    ap.add_argument("--bg-prob", type=float, default=0.5)
    ap.add_argument("--max-bg-depth", type=float, default=np.inf,
                    help="exclude background pixels farther than this (e.g. 1e9 drops the envmap)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--no-visibility", action="store_true", help="skip the per-frame depth check")
    ap.add_argument("--debug", action="store_true", help="also write rgb | proxy | overlay video")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    input_dir = args.input_dir.resolve()
    out_dir = (args.output_dir or input_dir / "multi_tetra").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    clip = load_clip(input_dir)
    F = min(args.num_frames, clip["num_frames"])
    tetra_px = args.tetra_size * clip["resolution"][1]
    for _ in range(20):
        start = args.start_frame if args.start_frame >= 0 else int(
            rng.integers(0, clip["num_frames"] - F + 1))
        depth, masks = load_start_frame(input_dir, clip, start)
        try:
            queries = sample_queries(depth, masks, args.num_queries, rng, args.layout, tetra_px,
                                     args.spacing, args.bg_prob,
                                     max_bg_depth=args.max_bg_depth)
            break
        except ValueError as e:
            print(f"start frame {start}: {e}; retrying")
    else:
        raise SystemExit("could not sample queries for this clip")

    T_proxy, corners, surface = compute_tetra_tracks(clip, queries, start, F, args.tetra_size)
    colors = assign_colors(queries["pixel"].astype(np.float64), rng, args.palette_size, tetra_px)
    frames = render_tetra_frames(corners, colors, clip["K"], clip["resolution"],
                                 args.dot_radius, args.corner_code)
    corners_2d, _ = project(corners, clip["K"])
    crowding = crowding_per_frame(corners_2d, tetra_px)

    tag = f"{queries['layout']}_q{len(queries['pixel']):02d}_s{args.seed:04d}"
    write_video(out_dir / f"{tag}.proxy.mp4", frames, args.fps)

    record = {
        "source_video": str(input_dir / "0000.rgb.mp4"),
        "start_frame": start, "num_frames": F, "layout": queries["layout"],
        "tetra_size": args.tetra_size, "dot_radius": args.dot_radius,
        "corner_code": args.corner_code, "intrinsics": clip["K"].tolist(),
        "camera_convention": "blender (x right, y up, looking down -z); pixel centers at +0.5",
        "tetra_vertices_local": TETRA_VERTS.tolist(),
        "queries": [{
            "pixel_xy": queries["pixel"][q].tolist(),
            "object_id": int(clip["object_ids"][o]) if o >= 0 else 0,
            "depth": float(queries["depth"][q]),
            "color_rgb": colors[q].tolist(),
        } for q, o in enumerate(queries["owner"])],
        "T_cam_proxy": T_proxy.round(6).tolist(),
        "crowding": crowding.round(3).tolist(),
        "corners_2d": np.nan_to_num(corners_2d, nan=-1e4).round(3).tolist(),
    }
    if not args.no_visibility:
        vis = surface_visibility(input_dir, clip, queries, surface, start)
        record["surface_visible"] = vis.astype(int).tolist()
        print(f"surface visible in start frame: {vis[:, 0].mean():.2f} "
              f"(should be 1.00), overall: {vis.mean():.2f}")
    (out_dir / f"{tag}.proxy.json").write_text(json.dumps(record))

    per_owner = {int(o): int((queries["owner"] == o).sum()) for o in np.unique(queries["owner"])}
    print(f"crowding: first frame {crowding[0]:.2f}, max {crowding.max():.2f}")
    print(f"{tag}: start={start}, frames={F}, queries per owner (-1=bg): {per_owner}")

    if args.debug:
        rgb = np.stack(imageio.mimread(str(input_dir / "0000.rgb.mp4"), memtest=False))
        rgb = rgb[start:start + F, ..., :3]
        overlay = rgb.copy()
        lit = frames.max(axis=-1, keepdims=True) > 0
        overlay = np.where(lit, frames, (overlay * 0.6).astype(np.uint8))
        write_video(out_dir / f"{tag}.debug.mp4", np.concatenate([rgb, frames, overlay], axis=2),
                    args.fps)
    print(f"wrote {out_dir}/{tag}.*")


if __name__ == "__main__":
    main()
