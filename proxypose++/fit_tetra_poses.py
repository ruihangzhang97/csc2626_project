#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, label, center_of_mass, sum as ndi_sum
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation

TETRA_VERTS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
RES = 256
F_PX = 0.5 * RES / np.tan(np.deg2rad(45.0) / 2)
CX = CY = 0.5 * RES
REACQUIRE = False
TRACKER = "v3"
V2_COARSE, V2_PARTIAL, V2_RELOCK = False, False, True
V2_DISTINCT = None


def project(p):
    z = -p[..., 2]
    return np.stack([F_PX * p[..., 0] / z + CX - 0.5, -F_PX * p[..., 1] / z + CY - 0.5], -1)


def ray_at_unit_depth(uv):
    return np.array([(uv[0] + 0.5 - CX) / F_PX, -(uv[1] + 0.5 - CY) / F_PX, -1.0])


def canonical_rotation(center):
    z = -center / np.linalg.norm(center)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def corners_of(R, t, half):
    return (R @ (half * TETRA_VERTS).T).T + t


def rgb_to_hsv(img):
    x = img.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    return h, (mx - mn) / np.maximum(mx, 1e-6), mx


def hue_map(hsv, hue, sigma_deg=18.0):
    h, s, v = hsv
    dh = np.abs(h - hue)
    dh = np.minimum(dh, 360 - dh)
    w = v * np.exp(-0.5 * (dh / sigma_deg) ** 2) * (s > 0.25) * (v > 0.2)
    return gaussian_filter(w, 1.0)


def mean_shift(L, uv, radius=5.0, iters=6):
    ys, xs = np.mgrid[0:L.shape[0], 0:L.shape[1]]
    p = np.array(uv, dtype=np.float64)
    mass = 0.0
    for _ in range(iters):
        x0, x1 = int(max(p[0] - radius, 0)), int(min(p[0] + radius + 1, L.shape[1]))
        y0, y1 = int(max(p[1] - radius, 0)), int(min(p[1] + radius + 1, L.shape[0]))
        if x1 <= x0 or y1 <= y0:
            return p, 0.0
        w = L[y0:y1, x0:x1] * (np.hypot(xs[y0:y1, x0:x1] - p[0], ys[y0:y1, x0:x1] - p[1]) <= radius)
        mass = w.sum()
        if mass < 1e-3:
            return p, 0.0
        new = np.array([(w * xs[y0:y1, x0:x1]).sum(), (w * ys[y0:y1, x0:x1]).sum()]) / mass
        if np.hypot(*(new - p)) < 0.05:
            p = new
            break
        p = new
    return p, mass


def fit_pose(R, t, half, meas, wts):
    def resid(x):
        Rx = Rotation.from_rotvec(x[:3]).as_matrix() @ R
        return ((project(corners_of(Rx, t + x[3:], half)) - meas) * np.sqrt(wts)[:, None]).ravel()
    sol = least_squares(resid, np.zeros(6), loss="soft_l1", f_scale=1.5, x_scale=[0.05] * 3 + [0.01] * 3)
    R_new = Rotation.from_rotvec(sol.x[:3]).as_matrix() @ R
    t_new = t + sol.x[3:]
    err = np.hypot(*(project(corners_of(R_new, t_new, half)) - meas).T)
    return R_new, t_new, err


def find_blobs(L, rel_thresh=0.25, min_px=4, max_blobs=4):
    if L.max() <= 0:
        return np.zeros((0, 2))
    m = L > rel_thresh * L.max()
    lab, k = label(m)
    if k == 0:
        return np.zeros((0, 2))
    idx = np.arange(1, k + 1)
    area, mass = ndi_sum(m, lab, idx), ndi_sum(L, lab, idx)
    keep = [i for i in np.argsort(-mass) if area[i] >= min_px][:max_blobs]
    return np.array([center_of_mass(L, lab, idx[i])[::-1] for i in keep]).reshape(-1, 2)


def shift_to_translation(duv, t):
    z = -t[2] if t[2] < 0 else t[2]
    return np.array([duv[0] * z / F_PX, -duv[1] * z / F_PX, 0.0])


def distinct(meas, mass, good, min_sep=None):
    min_sep = 1.5 * mean_shift.__defaults__[0] if min_sep is None else min_sep
    good = good.copy()
    for i in np.argsort(-mass):
        if good[i]:
            for j in range(len(meas)):
                if j != i and good[j] and mass[j] <= mass[i] and np.hypot(*(meas[i] - meas[j])) < min_sep:
                    good[j] = False
    return good


def track_query(frames_hsv, uv0, hue, half, min_mass=0.5):
    if TRACKER == "v2":
        return track_query_v2(frames_hsv, uv0, hue, half, min_mass)
    if TRACKER == "v3":
        return track_query_v3(frames_hsv, uv0, hue, half, min_mass=min_mass)
    t = ray_at_unit_depth(uv0)
    R = canonical_rotation(t)
    F = len(frames_hsv)
    Rs, ts = np.zeros((F, 3, 3)), np.zeros((F, 3))
    errs, ok = np.full((F, 4), np.nan), np.zeros(F, bool)
    vel_R, vel_t = np.eye(3), np.zeros(3)
    was_lost = False
    for n in range(F):
        L = hue_map(frames_hsv[n], hue)
        if n > 0:
            R_pred, t_pred = vel_R @ R, t + vel_t
        else:
            R_pred, t_pred = R, t
        pred = project(corners_of(R_pred, t_pred, half))
        meas, mass = zip(*(mean_shift(L, p) for p in pred))
        meas, mass = np.array(meas), np.array(mass)
        good = mass > min_mass
        if REACQUIRE and was_lost:
            good = distinct(meas, mass, good)
        relocked = False
        if REACQUIRE and good.sum() < 3 and n > 0:
            blobs = find_blobs(L)
            if len(blobs) >= 2:
                shift = blobs.mean(0) - pred.mean(0)
                t_try = t_pred + shift_to_translation(shift, t_pred)
                pred2 = project(corners_of(R_pred, t_try, half))
                m2, ms2 = zip(*(mean_shift(L, p) for p in pred2))
                m2, ms2 = np.array(m2), np.array(ms2)
                g2 = distinct(m2, ms2, ms2 > min_mass)
                if g2.sum() > good.sum():
                    t_pred, pred, meas, mass, good, relocked = t_try, pred2, m2, ms2, g2, True
        if good.sum() >= 3:
            R_new, t_new, err = fit_pose(R_pred, t_pred, half, meas, good.astype(float) + 1e-3)
            if REACQUIRE and was_lost and abs(np.log(t_new[2] / t_pred[2])) > np.log(1.25):
                R_new, t_new = R_pred, t_pred
            else:
                errs[n] = np.where(good, err, np.nan)
                ok[n] = True
        elif REACQUIRE and good.sum() == 2:
            d = (meas[good] - pred[good]).mean(0)
            R_new, t_new = R_pred, t_pred + shift_to_translation(d, t_pred)
        else:
            R_new, t_new = R_pred, t_pred
        was_lost = was_lost or not ok[n]
        if REACQUIRE and relocked:
            R, t = R_new, t_new
            vel_R, vel_t = np.eye(3), np.zeros(3)
            Rs[n], ts[n] = R, t
            continue
        if n > 0:
            vel_R, vel_t = R_new @ R.T, t_new - t
            vel_R = Rotation.from_rotvec(0.5 * Rotation.from_matrix(vel_R).as_rotvec()).as_matrix()
            vel_t = 0.5 * vel_t
        R, t = R_new, t_new
        Rs[n], ts[n] = R, t
    return Rs, ts, errs, ok


def relock(L, R_pred, t_pred, half, max_dist):
    pred = project(corners_of(R_pred, t_pred, half))
    c = pred.mean(0)
    blobs = find_blobs(L, max_blobs=8)
    blobs = blobs[np.hypot(*(blobs - c).T) < max_dist] if len(blobs) else blobs
    if len(blobs) < 3:
        return None
    blobs = blobs[np.argsort(np.hypot(*(blobs - c).T))][:4]
    shifted = pred - pred.mean(0) + blobs.mean(0)
    rows, cols = linear_sum_assignment(np.hypot(*(shifted[:, None] - blobs[None]).transpose(2, 0, 1)))
    meas, wts = pred.copy(), np.full(4, 1e-3)
    meas[rows], wts[rows] = blobs[cols], 1.0
    t0 = t_pred + shift_to_translation(blobs.mean(0) - pred[rows].mean(0), t_pred)
    R_new, t_new, err = fit_pose(R_pred, t0, half, meas, wts)
    side = np.hypot(*(pred[0] - pred[1]))
    if np.nanmean(err[rows]) > 0.25 * side or abs(np.log(t_new[2] / t_pred[2])) > np.log(1.3):
        return None
    m = np.zeros(4, bool)
    m[rows] = True
    return R_new, t_new, err, m


def track_query_v2(frames_hsv, uv0, hue, half, min_mass=0.5):
    r0 = mean_shift.__defaults__[0]
    t = ray_at_unit_depth(uv0)
    R = canonical_rotation(t)
    F = len(frames_hsv)
    Rs, ts = np.zeros((F, 3, 3)), np.zeros((F, 3))
    errs, ok = np.full((F, 4), np.nan), np.zeros(F, bool)
    vel_R, vel_t = np.eye(3), np.zeros(3)
    prev = project(corners_of(R, t, half))
    spacing = np.hypot(*(prev[0] - prev[1]))
    for n in range(F):
        L = hue_map(frames_hsv[n], hue)
        R_pred, t_pred = (vel_R @ R, t + vel_t) if n > 0 else (R, t)
        pred = project(corners_of(R_pred, t_pred, half))
        motion = np.hypot(*(pred - prev).T).mean()
        rc = min(r0 + 1.5 * motion, 0.4 * spacing)
        coarse = [mean_shift(L, p, radius=rc)[0] for p in pred] if V2_COARSE and rc > r0 * 1.2 else pred
        meas, mass = zip(*(mean_shift(L, p) for p in coarse))
        meas, mass = np.array(meas), np.array(mass)
        good = mass > min_mass
        if V2_DISTINCT:
            good = distinct(meas, mass, good, min_sep=V2_DISTINCT)
        relocked = False
        if good.sum() >= 3:
            R_new, t_new, err = fit_pose(R_pred, t_pred, half, meas, good.astype(float) + 1e-3)
            errs[n] = np.where(good, err, np.nan)
            ok[n] = True
        else:
            r = relock(L, R_pred, t_pred, half, max_dist=2.5 * spacing) if V2_RELOCK and n > 0 else None
            if r is not None:
                R_new, t_new, err, m = r
                errs[n] = np.where(m, err, np.nan)
                ok[n] = relocked = True
            elif V2_PARTIAL and good.sum() == 2:
                d = (meas[good] - pred[good]).mean(0)
                R_new, t_new = R_pred, t_pred + shift_to_translation(d, t_pred)
            else:
                R_new, t_new = R_pred, t_pred
        if relocked:
            vel_R, vel_t = np.eye(3), np.zeros(3)
        elif n > 0:
            vel_R, vel_t = R_new @ R.T, t_new - t
            vel_R = Rotation.from_rotvec(0.5 * Rotation.from_matrix(vel_R).as_rotvec()).as_matrix()
            vel_t = 0.5 * vel_t
        R, t = R_new, t_new
        Rs[n], ts[n] = R, t
        prev = project(corners_of(R, t, half))
        spacing = np.hypot(*(prev[0] - prev[1]))
    return Rs, ts, errs, ok


def blobs_with_mass(L, rel_thresh=0.25, min_px=4, max_blobs=8, abs_thresh=0.15):
    if L.max() < abs_thresh:
        return np.zeros((0, 2)), np.zeros(0)
    m = L > max(rel_thresh * L.max(), abs_thresh)
    lab, k = label(m)
    if k == 0:
        return np.zeros((0, 2)), np.zeros(0)
    idx = np.arange(1, k + 1)
    area, mass = ndi_sum(m, lab, idx), ndi_sum(L, lab, idx)
    keep = [i for i in np.argsort(-mass) if area[i] >= min_px][:max_blobs]
    return (np.array([center_of_mass(L, lab, idx[i])[::-1] for i in keep]).reshape(-1, 2),
            np.array([mass[i] for i in keep]))


def _tilt(R, axis, deg):
    return Rotation.from_rotvec(np.radians(deg) * np.eye(3)[axis]).as_matrix() @ R


def fit_detected(R_pred, t_pred, half, blobs):
    pred = project(corners_of(R_pred, t_pred, half))
    t0 = t_pred + shift_to_translation(blobs.mean(0) - pred.mean(0), t_pred)

    def attempt(R_init, rows, cols):
        meas, wts = project(corners_of(R_init, t0, half)), np.full(4, 1e-3)
        meas[rows], wts[rows] = blobs[cols], 1.0
        R_new, t_new, err = fit_pose(R_init, t0, half, meas, wts)
        m = np.zeros(4, bool)
        m[rows] = True
        return R_new, t_new, err, m, float(np.mean(err[rows]))

    inits = [R_pred] + [_tilt(R_pred, a, d) for a in (0, 1) for d in (-25, 25)]
    fits = []
    for R_init in inits:
        p = project(corners_of(R_init, t0, half))
        rows, cols = linear_sum_assignment(np.hypot(*(p[:, None] - blobs[None]).transpose(2, 0, 1)))
        fits.append(attempt(R_init, rows, cols))
    side = np.mean([np.hypot(*(pred[i] - pred[j])) for i in range(4) for j in range(i + 1, 4)])
    if min(f[4] for f in fits) > 0.12 * side:
        import itertools
        for perm in itertools.permutations(range(4), len(blobs)):
            fits.append(attempt(R_pred, np.array(perm), np.arange(len(blobs))))
    best = min(f[4] for f in fits)
    close = [f for f in fits if f[4] <= best + 0.5]
    return min(close, key=lambda f: rot_angle_deg(f[0], R_pred))


def track_query_v3(frames_hsv, uv0, hue, half, max_err_frac=0.15, max_depth_jump=1.3, min_mass=0.5):
    t = ray_at_unit_depth(uv0)
    R = canonical_rotation(t)
    F = len(frames_hsv)
    Rs, ts = np.zeros((F, 3, 3)), np.zeros((F, 3))
    errs, ok = np.full((F, 4), np.nan), np.zeros(F, bool)
    vel_R, vel_t = np.eye(3), np.zeros(3)
    lost = 0
    for n in range(F):
        L = hue_map(frames_hsv[n], hue)
        R_pred, t_pred = (vel_R @ R, t + vel_t) if n > 0 else (R, t)
        pred = project(corners_of(R_pred, t_pred, half))
        c = pred.mean(0)
        side = np.mean([np.hypot(*(pred[i] - pred[j])) for i in range(4) for j in range(i + 1, 4)])
        motion = np.hypot(*project(t_pred[None])[0] - project(t[None])[0]) if n > 0 else 0.0
        gate = (1.0 + 0.5 * lost) * side + 2.0 * motion + 8.0
        blobs, mass = blobs_with_mass(L)
        if len(blobs):
            d = np.hypot(*(blobs - c).T)
            keep = d < gate
            blobs, d = blobs[keep], d[keep]
            blobs = blobs[np.argsort(d)][:4]
        R_new, t_new = R_pred, t_pred
        plausible = lambda e, tf: e < max_err_frac * side and abs(np.log(tf[2] / t_pred[2])) < np.log(max_depth_jump)
        if len(blobs) >= 3:
            Rf, tf, err, m, e = fit_detected(R_pred, t_pred, half, blobs)
            if plausible(e, tf):
                R_new, t_new = Rf, tf
                errs[n] = np.where(m, err, np.nan)
                ok[n] = True
        if not ok[n]:
            t_loc = t_pred
            if len(blobs):
                t_loc = t_pred + shift_to_translation(blobs.mean(0) - c, t_pred) if len(blobs) >= 2 else t_pred
            p_loc = project(corners_of(R_pred, t_loc, half))
            meas, ms = zip(*(mean_shift(L, p) for p in p_loc))
            meas, ms = np.array(meas), np.array(ms)
            good = distinct(meas, ms, ms > min_mass, min_sep=0.15 * side)
            if good.sum() >= 3:
                Rf, tf, err = fit_pose(R_pred, t_loc, half, meas, good.astype(float) + 1e-3)
                if plausible(float(np.mean(err[good])), tf):
                    R_new, t_new = Rf, tf
                    errs[n] = np.where(good, err, np.nan)
                    ok[n] = True
        if ok[n] and n > 0 and lost == 0:
            vel_R, vel_t = R_new @ R.T, t_new - t
            vel_R = Rotation.from_rotvec(0.5 * Rotation.from_matrix(vel_R).as_rotvec()).as_matrix()
            vel_t = 0.5 * vel_t
        else:
            vel_R, vel_t = np.eye(3), np.zeros(3)
        lost = 0 if ok[n] else lost + 1
        R, t = R_new, t_new
        Rs[n], ts[n] = R, t
    return Rs, ts, errs, ok


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra @ np.swapaxes(Rb, -1, -2), axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def estimate_half_px(gt0_hsv, pixels, hues_from=None):
    v = gt0_hsv[2]
    best = []
    for uv in pixels:
        scores = []
        for s in np.arange(6, 24, 0.5):
            pts = uv[None] + s * np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])
            xi, yi = np.clip(np.round(pts).astype(int), 0, RES - 1).T
            scores.append(gaussian_filter(v, 1.0)[yi, xi].mean())
        best.append(np.arange(6, 24, 0.5)[int(np.argmax(scores))])
    return np.array(best)


def query_hue(gt0_hsv, uv, s):
    h, sat, v = gt0_hsv
    hs = []
    for c in uv[None] + s * np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]):
        x, y = np.clip(np.round(c).astype(int), 0, RES - 1)
        win = (slice(max(y - 2, 0), y + 3), slice(max(x - 2, 0), x + 3))
        wv = v[win] * (sat[win] > 0.25)
        if wv.sum() > 0:
            ang = np.deg2rad(h[win])
            hs.append(np.arctan2((wv * np.sin(ang)).sum(), (wv * np.cos(ang)).sum()))
    return float(np.degrees(np.arctan2(np.mean(np.sin(hs)), np.mean(np.cos(hs)))) % 360) if hs else None


def process_video(mp4, pair_pt, half_px=None):
    v = iio.imread(mp4)
    gen, gt = v[:, :, RES:2 * RES], v[:, :, 2 * RES:]
    d = torch.load(pair_pt, weights_only=False, map_location="cpu")
    pixels = np.array(d["prompt_pixels"], dtype=np.float64) / 2.0
    gt_hsv = [rgb_to_hsv(f) for f in gt]
    gen_hsv = [rgb_to_hsv(f) for f in gen]
    if half_px is None:
        half_px = float(np.median(estimate_half_px(gt_hsv[0], pixels)))
    half = half_px / F_PX
    out = []
    for q, uv in enumerate(pixels):
        hue = query_hue(gt_hsv[0], uv, half_px)
        if hue is None:
            out.append(None)
            continue
        fits = {name: track_query(hsv, uv, hue, half) for name, hsv in (("gt", gt_hsv), ("gen", gen_hsv))}
        out.append({"pixel": uv.tolist(), "hue": hue, **{
            name: {"R": f[0], "t": f[1], "err": f[2], "ok": f[3]} for name, f in fits.items()}})
    return {"pair": Path(pair_pt).name, "layout": d.get("layout"), "num_queries": int(d.get("num_queries", len(pixels))),
            "half_px": half_px, "queries": out, "num_frames": len(gt)}


def summarize(res, skip_first=1):
    rot_err, rot_gt, ctr_err, gt_res, gen_res, gen_ok = [], [], [], [], [], []
    for q in res["queries"]:
        if q is None:
            continue
        g, p = q["gt"], q["gen"]
        rel_g = g["R"] @ g["R"][0].T[None]
        rel_p = p["R"] @ p["R"][0].T
        sl = slice(skip_first, None)
        valid = g["ok"][sl]
        rot_err.append(rot_angle_deg(rel_p, rel_g)[sl][valid])
        rot_gt.append(rot_angle_deg(rel_g, np.eye(3)[None])[sl][valid])
        ctr_err.append(np.hypot(*(project(p["t"]) - project(g["t"]))[sl][valid].T))
        gt_res.append(np.nanmean(g["err"][sl][valid], axis=1))
        gen_res.append(np.nanmean(np.where(p["ok"][sl][:, None], p["err"][sl], np.nan), axis=1)[valid])
        gen_ok.append(p["ok"][sl][valid])
    cat = lambda xs: np.concatenate(xs) if xs else np.array([])
    return {k: cat(v) for k, v in dict(rot_err=rot_err, rot_gt=rot_gt, ctr_err=ctr_err,
                                        gt_res=gt_res, gen_res=gen_res, gen_ok=gen_ok).items()}


def overlay(mp4, res, out_mp4):
    from PIL import Image, ImageDraw
    v = iio.imread(mp4)
    frames = []
    for n in range(len(v)):
        panels = []
        for name, off in (("gen", RES), ("gt", 2 * RES)):
            im = Image.fromarray(v[n, :, off:off + RES]).resize((2 * RES, 2 * RES), Image.NEAREST)
            dr = ImageDraw.Draw(im)
            for q in res["queries"]:
                if q is None:
                    continue
                f = q[name]
                uv = project(corners_of(f["R"][n], f["t"][n], res["half_px"] / F_PX)) * 2 + 1
                col = (255, 255, 255) if f["ok"][n] else (255, 80, 80)
                for k, (x, y) in enumerate(uv):
                    dr.line([x - 4, y, x + 4, y], fill=col)
                    dr.line([x, y - 4, x, y + 4], fill=col)
                for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
                    dr.line([*uv[a], *uv[b]], fill=(160, 160, 160))
            dr.text((6, 4), name, fill=(255, 255, 255))
            panels.append(np.array(im))
        frames.append(np.concatenate(panels, 1))
    iio.imwrite(out_mp4, np.stack(frames), fps=8)


def vis_pairs(cache_dir, num_val=100, n=4):
    import _setup_path
    from train_partial_noise import split_train_val
    tr, va = split_train_val(cache_dir, 0, -1, num_val)
    pick = lambda L: [L[i] for i in np.linspace(0, len(L) - 1, min(n, len(L)), dtype=int)]
    return {"train": pick(tr), "val": pick(va)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vis_step_dir", required=True, help="e.g. .../vis/<run>/step_28500")
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--num_val", type=int, default=100)
    ap.add_argument("--out_dir", default=None, help="writes per-sample JSON + overlay videos here")
    ap.add_argument("--overlays", action="store_true")
    args = ap.parse_args()
    pairs = vis_pairs(args.cache_dir, args.num_val)
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    totals = {}
    for tag, files in pairs.items():
        for i, pair in enumerate(files):
            mp4 = Path(args.vis_step_dir) / f"{tag}_{i:02d}_ref_gen_gt.mp4"
            if not mp4.exists():
                continue
            res = process_video(mp4, pair)
            s = summarize(res)
            for k, val in s.items():
                totals.setdefault(tag, {}).setdefault(k, []).append(val)
            print(f"{tag}_{i:02d} {res['pair']} {res['layout']:11s} Q={res['num_queries']:2d} half={res['half_px']:.1f}px | "
                  f"rot err med {np.median(s['rot_err']):5.1f} deg (GT motion med {np.median(s['rot_gt']):5.1f}) | "
                  f"center err med {np.median(s['ctr_err']):4.1f}px | fit resid GT {np.nanmedian(s['gt_res']):.2f} gen {np.nanmedian(s['gen_res']):.2f}px | "
                  f"gen tracked {s['gen_ok'].mean():.0%}", flush=True)
            if out_dir:
                ser = {**{k: v for k, v in res.items() if k != "queries"}, "queries": [None if q is None else {
                    "pixel": q["pixel"], "hue": q["hue"], **{n: {"R": q[n]["R"].tolist(), "t": q[n]["t"].tolist(),
                                                               "corner_err_px": np.where(np.isnan(q[n]["err"]), -1, q[n]["err"]).tolist(),
                                                               "ok": q[n]["ok"].tolist()} for n in ("gt", "gen")}}
                    for q in res["queries"]]}
                (out_dir / f"{tag}_{i:02d}.poses.json").write_text(json.dumps(ser))
                if args.overlays:
                    overlay(mp4, res, out_dir / f"{tag}_{i:02d}_fit_gen_gt.mp4")
    for tag, t in totals.items():
        c = {k: np.concatenate(v) for k, v in t.items()}
        print(f"== {tag}: {len(t['rot_err'])} videos, {len(c['rot_err'])} query-frames | rot err median {np.median(c['rot_err']):.1f} deg, "
              f"mean {np.mean(c['rot_err']):.1f}, <10deg {np.mean(c['rot_err'] < 10):.0%} | static baseline median {np.median(c['rot_gt']):.1f} deg | "
              f"center err median {np.median(c['ctr_err']):.1f}px | GT fit resid median {np.nanmedian(c['gt_res']):.2f}px")


if __name__ == "__main__":
    main()
