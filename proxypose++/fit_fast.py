#!/usr/bin/env python3
import numpy as np
from scipy.optimize import least_squares


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _exp(w):
    th = np.sqrt(w @ w)
    K = _skew(w)
    if th < 1e-8:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def _jl(w):
    th = np.sqrt(w @ w)
    K = _skew(w)
    if th < 1e-8:
        return np.eye(3) + 0.5 * K + K @ K / 6.0
    return np.eye(3) + (1 - np.cos(th)) / th ** 2 * K + (th - np.sin(th)) / th ** 3 * K @ K


def make_fit_pose(fit):
    def fit_pose(R, t, half, meas, wts):
        Q = (R @ (half * fit.TETRA_VERTS).T).T
        sw = np.sqrt(wts)
        f, cx, cy = fit.F_PX, fit.CX - 0.5, fit.CY - 0.5
        cache = {}

        def corners(x):
            key = x.tobytes()
            if key not in cache:
                cache.clear()
                E = _exp(x[:3])
                cache[key] = (E, (Q @ E.T) + t + x[3:])
            return cache[key]

        def resid(x):
            _, P = corners(x)
            z = -P[:, 2]
            uv = np.stack([f * P[:, 0] / z + cx, -f * P[:, 1] / z + cy], 1)
            return ((uv - meas) * sw[:, None]).ravel()

        def jac(x):
            E, P = corners(x)
            z = -P[:, 2]
            J = np.zeros((4, 2, 3))
            J[:, 0, 0] = f / z
            J[:, 0, 2] = f * P[:, 0] / z ** 2
            J[:, 1, 1] = -f / z
            J[:, 1, 2] = -f * P[:, 1] / z ** 2
            J *= sw[:, None, None]
            EQ = Q @ E.T
            Jl = _jl(x[:3])
            dw = np.stack([-_skew(p) @ Jl for p in EQ])
            out = np.empty((4, 2, 6))
            out[:, :, :3] = J @ dw
            out[:, :, 3:] = J
            return out.reshape(8, 6)

        sol = least_squares(resid, np.zeros(6), jac=jac, loss="soft_l1", f_scale=1.5,
                            x_scale=[0.05] * 3 + [0.01] * 3)
        R_new = _exp(sol.x[:3]) @ R
        t_new = t + sol.x[3:]
        err = np.hypot(*(fit.project(fit.corners_of(R_new, t_new, half)) - meas).T)
        return R_new, t_new, err
    return fit_pose


def make_fit_pose_lm(fit, f_scale=1.5, max_iter=50):
    xs = np.array([0.05] * 3 + [0.01] * 3)

    def fit_pose(R, t, half, meas, wts):
        Q = (R @ (half * fit.TETRA_VERTS).T).T
        sw = np.sqrt(wts)[:, None]
        f, cx, cy = fit.F_PX, fit.CX - 0.5, fit.CY - 0.5

        def rj(x, need_j=True):
            E = _exp(x[:3]); EQ = Q @ E.T; P = EQ + t + x[3:]
            z = -P[:, 2]
            r = ((np.stack([f * P[:, 0] / z + cx, -f * P[:, 1] / z + cy], 1) - meas) * sw).ravel()
            if not need_j:
                return r, None
            Jp = np.zeros((4, 2, 3))
            Jp[:, 0, 0] = f / z; Jp[:, 0, 2] = f * P[:, 0] / z ** 2
            Jp[:, 1, 1] = -f / z; Jp[:, 1, 2] = -f * P[:, 1] / z ** 2
            Jp *= sw[:, :, None]
            Jl = _jl(x[:3])
            J = np.empty((4, 2, 6))
            J[:, :, :3] = Jp @ np.stack([-_skew(p) @ Jl for p in EQ]); J[:, :, 3:] = Jp
            return r, J.reshape(8, 6) * xs

        def cost(r):
            return f_scale ** 2 * np.sum(np.sqrt(1 + (r / f_scale) ** 2) - 1)

        u = np.zeros(6)
        r, J = rj(xs * u); c = cost(r); lam = 1e-3
        for _ in range(max_iter):
            w = 1.0 / np.sqrt(1 + (r / f_scale) ** 2)
            A = J.T @ (w[:, None] * J); g = J.T @ (w * r)
            if np.max(np.abs(g)) < 1e-10:
                break
            while True:
                du = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
                r2, _ = rj(xs * (u + du), need_j=False); c2 = cost(r2)
                if c2 < c or lam > 1e8:
                    break
                lam *= 4
            if c2 >= c:
                break
            u += du; dc = c - c2; c = c2; lam = max(lam / 4, 1e-9)
            r, J = rj(xs * u)
            if dc < 1e-10 * max(c, 1e-12) or np.linalg.norm(du) < 1e-10 * (np.linalg.norm(u) + 1e-10):
                break
        x = xs * u
        R_new = _exp(x[:3]) @ R
        t_new = t + x[3:]
        err = np.hypot(*(fit.project(fit.corners_of(R_new, t_new, half)) - meas).T)
        return R_new, t_new, err
    return fit_pose


def make_blobs_with_mass(fit):
    from scipy.ndimage import label

    def blobs_with_mass(L, rel_thresh=0.25, min_px=4, max_blobs=8, abs_thresh=0.15):
        if L.max() < abs_thresh:
            return np.zeros((0, 2)), np.zeros(0)
        m = L > max(rel_thresh * L.max(), abs_thresh)
        lab, k = label(m)
        if k == 0:
            return np.zeros((0, 2)), np.zeros(0)
        ys, xs = np.nonzero(lab)
        lb = lab[ys, xs]; Lv = L[ys, xs].astype(np.float64)
        area = np.bincount(lb, minlength=k + 1)[1:]
        mass = np.bincount(lb, Lv, minlength=k + 1)[1:]
        my = np.bincount(lb, Lv * ys, minlength=k + 1)[1:]
        mx = np.bincount(lb, Lv * xs, minlength=k + 1)[1:]
        keep = [i for i in np.argsort(-mass) if area[i] >= min_px][:max_blobs]
        return (np.array([[mx[i] / mass[i], my[i] / mass[i]] for i in keep]).reshape(-1, 2),
                np.array([mass[i] for i in keep]))
    return blobs_with_mass


def patch(fit, solver="jac", blobs=False):
    unpatch(fit)
    fit.fit_pose_orig, fit.blobs_with_mass_orig = fit.fit_pose, fit.blobs_with_mass
    fit.fit_pose = make_fit_pose(fit) if solver == "jac" else make_fit_pose_lm(fit)
    if blobs:
        fit.blobs_with_mass = make_blobs_with_mass(fit)


def unpatch(fit):
    if hasattr(fit, "fit_pose_orig"):
        fit.fit_pose, fit.blobs_with_mass = fit.fit_pose_orig, fit.blobs_with_mass_orig
        del fit.fit_pose_orig, fit.blobs_with_mass_orig
