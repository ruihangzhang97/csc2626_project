import sys, json, os, shutil, numpy as np
src, dst = sys.argv[1], sys.argv[2]
ST = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
SR = float(sys.argv[4]) if len(sys.argv) > 4 else 2.5
OUT = float(sys.argv[5]) if len(sys.argv) > 5 else 20.0
def r2q(R):
    w = np.sqrt(max(1e-12, 1 + R[0,0] + R[1,1] + R[2,2])) / 2
    if w > 1e-3: return np.array([w, (R[2,1]-R[1,2])/(4*w), (R[0,2]-R[2,0])/(4*w), (R[1,0]-R[0,1])/(4*w)])
    i = np.argmax(np.diag(R)); j, k = (i+1) % 3, (i+2) % 3
    s = np.sqrt(max(1e-12, 1 + R[i,i] - R[j,j] - R[k,k])) * 2; q = np.zeros(4)
    q[0] = (R[k,j]-R[j,k])/s; q[1+i] = s/4; q[1+j] = (R[j,i]+R[i,j])/s; q[1+k] = (R[k,i]+R[i,k])/s
    return q
def q2r(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def gmean(X, keep, sig, f):
    idx = np.arange(len(X)); w = np.exp(-0.5 * ((idx - f) / sig) ** 2) * keep
    return (w[:, None] * X).sum(0) / max(w.sum(), 1e-12)
os.makedirs(dst, exist_ok=True); shutil.copy(f"{src}/result.json", dst)
if os.path.isdir(f"{dst}/cache"): shutil.rmtree(f"{dst}/cache")
shutil.copytree(f"{src}/cache", f"{dst}/cache")
T = json.load(open(f"{src}/tracks.json")); F = T["f_px"]
for k, q in enumerate(T["queries"]):
    ok = np.array(q["ok"], bool); R = np.array(q["R"]); t = np.array(q["t"]); N = len(ok)
    Q = np.array([r2q(r) for r in R])
    for i in range(1, N):
        if Q[i] @ Q[i-1] < 0: Q[i] = -Q[i]
    keep = ok.astype(float)
    for _ in range(2):
        M = np.array([gmean(Q, keep, SR * 2, f) for f in range(N)]); M /= np.linalg.norm(M, axis=1, keepdims=True)
        ang = np.degrees(2 * np.arccos(np.clip(np.abs((Q * M).sum(1)), 0, 1)))
        keep = (ok & (ang < OUT)).astype(float)
    Qs = np.array([gmean(Q, keep, SR, f) for f in range(N)])
    good = ok & np.isfinite(t).all(1) & (np.abs(t[:, 2]) > 1e-6)
    X = np.zeros((N, 3)); tg = t[good]
    X[good] = np.stack([tg[:, 0] / tg[:, 2], tg[:, 1] / tg[:, 2], np.log(np.abs(tg[:, 2]))], 1)
    Xs = np.array([gmean(X, good.astype(float), ST, f) for f in range(N)])
    zs = np.sign(t[good][0, 2]) if good.any() else -1.0
    z = zs * np.exp(Xs[:, 2])
    q["t"] = np.stack([Xs[:, 0] * z, Xs[:, 1] * z, z], 1).tolist()
    q["R"] = [q2r(x).tolist() for x in Qs]
    ok2 = ok.copy()
    for i in range(1, N - 1):
        if not ok[i] and ok[i-1] and ok[i+1]: ok2[i] = True
    q["ok"] = ok2.tolist()
    print(f"point {k+1}: {int(ok.sum()-keep.sum())} rotation outliers dropped")
T["note"] = f"poses temporally smoothed (t sigma {ST}, R sigma {SR} frames, rot outliers > {OUT} deg dropped); proxy panel = raw model output"
json.dump(T, open(f"{dst}/tracks.json", "w"))
