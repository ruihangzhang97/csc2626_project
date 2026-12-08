import sys, json, os, shutil, numpy as np
src, dst, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
drop = {int(k) - 1 for k in sys.argv[4].split(",")} if len(sys.argv) > 4 and sys.argv[4] else set()
os.makedirs(f"{dst}/cache", exist_ok=True); shutil.copy(f"{src}/result.json", dst)
T = json.load(open(f"{src}/tracks.json"))
for q in T["queries"]:
    for k in ["R", "t", "ok", "corners_2d"]: q[k] = q[k][:N]
T["queries"] = [q for i, q in enumerate(T["queries"]) if i not in drop]
T["note"] = f"first {N} frames of {src}" + (f"; points {sorted(d+1 for d in drop)} removed, proxy re-rendered from remaining poses" if drop else "")
json.dump(T, open(f"{dst}/tracks.json", "w"))
chunks = json.load(open(f"{src}/result.json"))["chunks"]
if drop:
    import _setup_path
    import chunked_multitetra as cm
    im, fit = cm.im, cm.im.fit
    im.configure_resolution(T["res"]); fit.F_PX, fit.CX, fit.CY = T["f_px"], 0.5 * T["res"], 0.5 * T["res"]
    Q = T["queries"]; hues = [q["hue"] for q in Q]
for ci, ch in enumerate(chunks):
    if ch["start"] >= N: break
    z = dict(np.load(f"{src}/cache/chunk_{ci:03d}.npz"))
    if drop:
        gen = z["gen"].copy()
        for i in range(min(len(gen), N - ch["start"])):
            f = ch["start"] + i
            gen[i] = cm.render_tetras([(np.array(p["R"][f]), np.array(p["t"][f])) for p in Q], hues)
        z["gen"] = gen
    np.savez(f"{dst}/cache/chunk_{ci:03d}.npz", **z)
print("wrote", dst, len(T["queries"]), "queries", N, "frames")
