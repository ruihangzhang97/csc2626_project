#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw

_AABB_EDGES = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


def _world_center_from_frame(frame_obj: dict) -> np.ndarray | None:
    ots = frame_obj.get("object_transforms") or []
    if not ots:
        return None
    acc = np.zeros(3, dtype=np.float64)
    for o in ots:
        M = np.asarray(o["transform_matrix"], dtype=np.float64)
        acc += M[:3, 3]
    return acc / len(ots)


def _world_aabb_union_from_frame(frame_obj: dict) -> tuple[np.ndarray, np.ndarray] | None:
    ots = frame_obj.get("object_transforms") or []
    mns: list[np.ndarray] = []
    mxs: list[np.ndarray] = []
    for o in ots:
        if "world_aabb_min" in o and "world_aabb_max" in o:
            mns.append(np.asarray(o["world_aabb_min"], dtype=np.float64))
            mxs.append(np.asarray(o["world_aabb_max"], dtype=np.float64))
    if not mns:
        return None
    return np.min(np.stack(mns), axis=0), np.max(np.stack(mxs), axis=0)


def _aabb_corners(mn: np.ndarray, mx: np.ndarray) -> list[np.ndarray]:
    x0, y0, z0 = mn.tolist()
    x1, y1, z1 = mx.tolist()
    return [
        np.array([x0, y0, z0], dtype=np.float64),
        np.array([x1, y0, z0], dtype=np.float64),
        np.array([x0, y1, z0], dtype=np.float64),
        np.array([x1, y1, z0], dtype=np.float64),
        np.array([x0, y0, z1], dtype=np.float64),
        np.array([x1, y0, z1], dtype=np.float64),
        np.array([x0, y1, z1], dtype=np.float64),
        np.array([x1, y1, z1], dtype=np.float64),
    ]


def project_world_to_pixel(
    P_world: np.ndarray,
    c2w: np.ndarray,
    camera_angle_x: float,
    width: int,
    height: int,
) -> tuple[int, int] | None:
    w2c = np.linalg.inv(np.asarray(c2w, dtype=np.float64))
    pw = np.array(
        [P_world[0], P_world[1], P_world[2], 1.0], dtype=np.float64
    )
    pc = w2c @ pw
    x, y, z = float(pc[0]), float(pc[1]), float(pc[2])
    if z >= -1e-8:
        return None
    tan_x = np.tan(camera_angle_x * 0.5)
    tan_y = tan_x * (height / width)
    sx = x / (-z)
    sy = y / (-z)
    ndc_x = sx / tan_x
    ndc_y = sy / tan_y
    u = (ndc_x * 0.5 + 0.5) * width
    v = (1.0 - (ndc_y * 0.5 + 0.5)) * height
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    ui = int(round(u))
    vi = int(round(v))
    return ui, vi


def _to_uint8_rgb(frame: np.ndarray) -> np.ndarray:
    out = np.asarray(frame)
    if out.dtype.kind == "f":
        out = np.clip(out, 0.0, 1.0)
        out = (out * 255.0 + 0.5).astype(np.uint8)
    else:
        out = np.clip(out, 0, 255).astype(np.uint8)
    if out.ndim == 2:
        out = np.repeat(out[..., None], 3, axis=-1)
    elif out.shape[2] == 4:
        out = out[:, :, :3].copy()
    return out


def _annotate_frame(
    frame: np.ndarray,
    c2w: np.ndarray,
    camera_angle_x: float,
    center_w: np.ndarray | None,
    aabb: tuple[np.ndarray, np.ndarray] | None,
    *,
    radius: int,
    draw_bbox: bool,
    bbox_color: tuple[int, int, int] = (0, 255, 0),
    line_width: int = 2,
) -> np.ndarray:
    out = _to_uint8_rgb(frame)
    h, w = out.shape[:2]
    pil = Image.fromarray(out, mode="RGB")
    draw = ImageDraw.Draw(pil)

    if draw_bbox and aabb is not None:
        mn, mx = aabb
        corners = _aabb_corners(mn, mx)
        for ia, ib in _AABB_EDGES:
            pa = project_world_to_pixel(corners[ia], c2w, camera_angle_x, w, h)
            pb = project_world_to_pixel(corners[ib], c2w, camera_angle_x, w, h)
            if pa is not None and pb is not None:
                draw.line(
                    (pa[0], pa[1], pb[0], pb[1]),
                    fill=bbox_color,
                    width=line_width,
                )

    if center_w is not None:
        uv = project_world_to_pixel(center_w, c2w, camera_angle_x, w, h)
        if uv is not None:
            uu = int(np.clip(uv[0], 0, w - 1))
            vv = int(np.clip(uv[1], 0, h - 1))
            r = radius
            draw.ellipse((uu - r, vv - r, uu + r, vv + r), fill=(255, 0, 0))

    return np.asarray(pil)


def process_clip_dir(
    clip_dir: Path,
    radius: int,
    fps: float | None,
    *,
    draw_bbox: bool,
) -> None:
    meta_path = clip_dir / "0000.meta.json"
    rgb_in = clip_dir / "0000.rgb.mp4"
    if not meta_path.is_file() or not rgb_in.is_file():
        print(f"Skip (missing meta or rgb): {clip_dir}", file=sys.stderr)
        return

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    camera_angle_x = float(meta["camera_angle_x"])
    frames_meta = meta["frames"]
    if not frames_meta:
        print(f"Skip (no frames in meta): {clip_dir}", file=sys.stderr)
        return

    rgb_out = clip_dir / "0000.rgb.dot.mp4"
    masked_in = clip_dir / "0000.masked.mp4"
    masked_out = clip_dir / "0000.masked.dot.mp4"

    n_meta = len(frames_meta)
    rgb_reader = imageio.get_reader(str(rgb_in))
    try:
        vid_meta = rgb_reader.get_meta_data()
        if fps is None:
            fps = float(vid_meta.get("fps", 24.0))
    except Exception:
        if fps is None:
            fps = 24.0

    rgb_frames: list[np.ndarray] = []
    try:
        for frame in rgb_reader:
            rgb_frames.append(np.asarray(frame))
    finally:
        rgb_reader.close()

    n_vid = len(rgb_frames)
    if n_vid != n_meta:
        print(
            f"Warning: frame count mismatch meta={n_meta} video={n_vid} in {clip_dir}",
            file=sys.stderr,
        )
    n = min(n_meta, n_vid)

    with imageio.get_writer(str(rgb_out), fps=fps) as writer:
        for fidx in range(n):
            frame = rgb_frames[fidx]
            fm = frames_meta[fidx]
            c2w = np.asarray(fm["transform_matrix"], dtype=np.float64)
            center_w = _world_center_from_frame(fm)
            aabb = _world_aabb_union_from_frame(fm) if draw_bbox else None
            out_f = _annotate_frame(
                frame,
                c2w,
                camera_angle_x,
                center_w,
                aabb,
                radius=radius,
                draw_bbox=draw_bbox,
            )
            writer.append_data(out_f)
    print(f"Wrote {rgb_out}")

    if masked_in.is_file():
        m_reader = imageio.get_reader(str(masked_in))
        try:
            masked_frames = [np.asarray(f) for f in m_reader]
        finally:
            m_reader.close()
        n_use = min(n, len(masked_frames))
        with imageio.get_writer(str(masked_out), fps=fps) as writer:
            for fidx in range(n_use):
                frame = masked_frames[fidx]
                fm = frames_meta[fidx]
                c2w = np.asarray(fm["transform_matrix"], dtype=np.float64)
                center_w = _world_center_from_frame(fm)
                aabb = _world_aabb_union_from_frame(fm) if draw_bbox else None
                out_f = _annotate_frame(
                    frame,
                    c2w,
                    camera_angle_x,
                    center_w,
                    aabb,
                    radius=radius,
                    draw_bbox=draw_bbox,
                )
                writer.append_data(out_f)
        print(f"Wrote {masked_out}")


def iter_clip_dirs(root: Path) -> list[Path]:
    dirs: list[Path] = []
    for meta in root.rglob("0000.meta.json"):
        d = meta.parent
        if (d / "0000.rgb.mp4").is_file():
            dirs.append(d)
    return sorted(set(dirs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Walk under this directory for 0000.meta.json + 0000.rgb.mp4 pairs",
    )
    ap.add_argument(
        "--clip-dir",
        type=Path,
        action="append",
        default=[],
        help="Single clip directory (repeatable)",
    )
    ap.add_argument("--radius", type=int, default=6, help="Dot radius in pixels")
    ap.add_argument("--fps", type=float, default=None, help="Output FPS (default: from source)")
    ap.add_argument(
        "--no-bbox",
        action="store_true",
        help="Do not draw world AABB wireframe (dot only)",
    )
    args = ap.parse_args()

    clips: list[Path] = []
    for c in args.clip_dir:
        clips.append(c.resolve())
    if args.root is not None:
        clips.extend(iter_clip_dirs(args.root.resolve()))

    if not clips:
        ap.print_help()
        raise SystemExit("Provide --root and/or --clip-dir")

    draw_bbox = not args.no_bbox
    for d in clips:
        process_clip_dir(d, radius=args.radius, fps=args.fps, draw_bbox=draw_bbox)


if __name__ == "__main__":
    main()
