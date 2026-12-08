#!/usr/bin/env python3
import argparse, colorsys, json, sys
from pathlib import Path
import numpy as np, imageio.v3 as iio
import _setup_path
import render_axes_vis as rv
from inference.visualization import AxesRenderer
ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("out")
ap.add_argument("--fps", type=float, default=0); ap.add_argument("--max_frames", type=int, default=0)
ap.add_argument("--video", default=""); ap.add_argument("--scale", type=float, default=1.4)
ap.add_argument("--radius", type=float, default=0.08); ap.add_argument("--tracks", default=""); ap.add_argument("--valid_rows", default=""); ap.add_argument("--inpaint", default=""); ap.add_argument("--inpaint_if_overlay", action="store_true"); ap.add_argument("--proxy_from_poses", action="store_true"); ap.add_argument("--proxy_video", default=""); ap.add_argument("--frames", default=""); ap.add_argument("--png", default="")
a = ap.parse_args()
run = Path(a.run)
tf = run / a.tracks if a.tracks else (run / "tracks.json" if (run / "tracks.json").exists() else run / "tracks_illustrative.json")
T = json.loads(tf.read_text()); log = json.loads((run / "result.json").read_text())
res = T["res"]; F = T["f_px"]; rv.fit.RES, rv.fit.F_PX, rv.fit.CX, rv.fit.CY = res, F, 0.5 * res, 0.5 * res
Q = T["queries"]; n = len(Q[0]["ok"])
if a.max_frames: n = min(n, a.max_frames)
video = a.video or log["video"]
st = log.get("stride", T.get("stride", 1))
fps = a.fps or float(iio.immeta(video).get("fps", 30)) / st
A = rv.load_frames(video, log.get("start_frame", T.get("start_frame", 0)), st, n, res, log.get("crop_x0", -1), log.get("crop_w", 0))
n = min(n, len(A))
if a.inpaint:
    import cv2
    boxes = [tuple(map(int, b.split(","))) for b in a.inpaint.split(";")]
    A = [x.copy() for x in A]; nin = 0
    for f in range(n):
        m = np.zeros(A[f].shape[:2], np.uint8)
        for x0, y0, x1, y1 in boxes:
            if a.inpaint_if_overlay:
                hsv = cv2.cvtColor(A[f][y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
                if ((hsv[..., 1] < 40) & (hsv[..., 2] < 90)).mean() < 0.35: continue
            m[y0:y1, x0:x1] = 255
        if m.any(): A[f] = cv2.inpaint(A[f], m, 7, cv2.INPAINT_TELEA); nin += 1
    print("inpainted", nin, "of", n, "frames")
VR = tuple(map(int, a.valid_rows.split(","))) if a.valid_rows else None
proxy = np.zeros((n, res, res, 3), np.uint8); have = np.zeros(n, bool)
for k, ch in enumerate([] if a.proxy_from_poses else log.get("chunks", [])):
    c = run / "cache" / f"chunk_{k:03d}.npz"
    if c.exists():
        g = np.load(c)["gen"]
        for i in range(min(len(g), n - ch["start"])): proxy[ch["start"] + i] = g[i][..., :3]; have[ch["start"] + i] = True
if a.proxy_video:
    pv = iio.imread(a.proxy_video)[..., :3]
    for f in range(min(n, len(pv))): proxy[f] = pv[f]; have[f] = True
if not have.all():
    half = T["half_px"] / F; ys, xs = np.mgrid[0:res, 0:res].astype(np.float32); sig = 0.012 * res
    for f in np.where(~have)[0]:
        img = np.zeros((res, res, 3), np.float32); items = []
        for q in Q:
            if not q["ok"][f]: continue
            R, t = np.array(q["R"][f], float), np.array(q["t"][f], float)
            if VR is not None and not (VR[0] <= rv.fit.project(t)[1] <= VR[1]): continue
            items.append((-t[2], rv.fit.project(rv.fit.corners_of(R, t, half)), q["hue"]))
        for _, cs, h in sorted(items, key=lambda x: -x[0]):
            col = np.array(colorsys.hsv_to_rgb(h / 360, 1, 1), np.float32)
            for u, v in cs:
                al = np.exp(-((xs - u) ** 2 + (ys - v) ** 2) / (2 * sig ** 2))[..., None]; img = img * (1 - al) + col * al
        proxy[f] = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
if VR is not None: proxy[:, :VR[0]] = 0; proxy[:, VR[1] + 1:] = 0
K = np.array([[F, 0, 0.5 * res - 0.5], [0, F, 0.5 * res - 0.5], [0, 0, 1.0]])
S = np.diag([1.0, -1.0, -1.0, 1.0])
ren = AxesRenderer(scale=a.scale * T["half_px"] / F, radius_ratio=a.radius, superres=2)
cols = [colorsys.hsv_to_rgb(q["hue"] / 360, 1, 1) for q in Q]
def axes_frame(f):
    Ts, bc = [], []
    for q, c in zip(Q, cols):
        if not q["ok"][f]: continue
        if VR is not None:
            o = rv.fit.project(np.array(q["t"][f], float))
            if not (VR[0] <= o[1] <= VR[1]): continue
        Tg = np.eye(4); Tg[:3, :3] = np.array(q["R"][f], float); Tg[:3, 3] = np.array(q["t"][f], float)
        Ts.append(S @ Tg); bc.append(c)
    if not Ts: return A[f].copy()
    out = ren.render_axis(np.ascontiguousarray(A[f][..., ::-1]), K, Ts, ball_colors=bc)[..., ::-1].copy()
    if VR is not None: out[:VR[0]] = A[f][:VR[0]]; out[VR[1] + 1:] = A[f][VR[1] + 1:]
    return out
if a.frames:
    import cv2; Path(a.png).mkdir(parents=True, exist_ok=True)
    for f in map(int, a.frames.split(",")):
        cv2.imwrite(f"{a.png}/f{f:03d}.png", np.concatenate([A[f], proxy[f], axes_frame(f)], 1)[..., ::-1])
    print("wrote stills", a.png); sys.exit()
vis = [np.concatenate([A[f], proxy[f], axes_frame(f)], 1) for f in range(n)]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
iio.imwrite(a.out, np.stack(vis), fps=fps)
print(f"wrote {a.out} ({n} frames, {fps:g} fps, proxy from {'cache' if have.all() else 'poses'})")
