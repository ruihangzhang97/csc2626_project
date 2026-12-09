import json, subprocess, sys
from pathlib import Path
import imageio.v3 as iio
import numpy as np

import _setup_path
import distill_multitetra
import infer_multitetra as im
import fit_tetra_poses as fit

NAMES = ["thumb", "index", "middle", "ring", "pinky", "wrist"]
HUES = [288.6, 120.7, 33.3, 200.8, 336.9, 241.0]
VIDEOS = Path(__file__).resolve().parent / "videos"


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


NAMES = opt("--names", ",".join(NAMES)).split(",")
HUES = [float(h) for h in opt("--hues", ",".join(map(str, HUES))).split(",")]
VIDEOS = Path(opt("--videos", str(VIDEOS)))
RES = 512


def seed(hsv, hue):
    L = [fit.hue_map(h, hue) for h in hsv]
    m = np.array([l.sum() for l in L])
    a = int(m.argmax())
    if m[a] < 20:
        return None, None
    ys, xs = np.mgrid[0:RES, 0:RES]
    w = L[a] * (L[a] > 0.25 * L[a].max())
    return a, np.array([(xs * w).sum(), (ys * w).sum()]) / w.sum()


def main():
    im.configure_resolution(RES)
    fit.TRACKER = "v3"
    half = im.HALF_PX / fit.F_PX
    src = Path(sys.argv[1])
    root = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else src.parent / f"{src.name}_tracked"
    dirs = []
    for p in sorted(src.glob("*.proxy.mp4")):
        c = p.name.split(".")[0]
        gen = iio.imread(p)[..., :3]
        hsv = [fit.rgb_to_hsv(f) for f in gen]
        n = len(gen)
        tracks, found = [], []
        for name, hue in zip(NAMES, HUES):
            R, T, OK = np.zeros((n, 3, 3)), np.zeros((n, 3)), np.zeros(n, bool)
            a, uv = seed(hsv, hue)
            if a is not None:
                Rf, Tf, _, okf = fit.track_query(hsv[a:], uv, hue, half)
                R[a:], T[a:], OK[a:] = Rf, Tf, okf
                if a > 0:
                    Rb, Tb, _, okb = fit.track_query(hsv[a::-1], uv, hue, half)
                    R[:a + 1], T[:a + 1], OK[:a + 1] = Rb[::-1], Tb[::-1], okb[::-1]
                    R[a], T[a], OK[a] = Rf[0], Tf[0], okf[0]
            px = fit.project(T[a][None])[0].tolist() if a is not None else [0, 0]
            tracks.append({"pixel": px, "hue": hue, "name": name, "seed_frame": a, "R": np.nan_to_num(R).tolist(),
                           "t": np.nan_to_num(T).tolist(), "ok": OK.tolist()})
            found.append(OK.mean())
        out = root / c
        (out / "cache").mkdir(parents=True, exist_ok=True)
        np.savez(out / "cache" / "chunk_000.npz", gen=gen)
        (out / "tracks.json").write_text(json.dumps({"res": RES, "half_px": im.HALF_PX, "f_px": fit.F_PX,
                                                     "start_frame": 0, "stride": 1, "queries": tracks}))
        (out / "result.json").write_text(json.dumps({"video": str(VIDEOS / f"{c}.mp4"), "start_frame": 0, "stride": 1,
                                                     "res": RES, "chunks": [{"start": 0}], "query_free": True}, indent=1))
        dirs.append(str(out))
        print(f"{c}: found % " + " ".join(f"{nm} {100 * x:.0f}" for nm, x in zip(NAMES, found)), flush=True)
    if "--render" in sys.argv:
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "render_axes_vis.py"), *dirs, "--fps", "15"], check=True)


if __name__ == "__main__":
    main()
