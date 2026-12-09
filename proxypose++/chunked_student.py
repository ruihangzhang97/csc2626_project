#!/usr/bin/env python3
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
import _setup_path
import eval_student as es

import chunked_multitetra as cm
import distillation.common as common
from distill_multitetra import multiframe_cond

if __name__ == "__main__":
    n = 4
    if "--student_steps" in sys.argv:
        i = sys.argv.index("--student_steps")
        n = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    repeat = 1
    if "--repeat" in sys.argv:
        i = sys.argv.index("--repeat")
        repeat = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    multiframe = "--allow_multiframe" in sys.argv
    if multiframe:
        sys.argv.remove("--allow_multiframe")
    _, common.predict_v = multiframe_cond([1])
    sigmas = es.student_sigmas(es.make_grid(50, 5.0), n)
    print(f"student sampler: {len(sigmas)} steps, sigmas {[round(float(x), 4) for x in sigmas]}", flush=True)

    def sample_any(pipe, context, zs, z_f1, num_frames_lat, npf, noise_offset, steps=50, seed=0):
        if npf != 1 and not multiframe:
            raise SystemExit(f"chunk conditions on {npf} latent frames; this needs a student distilled with 1-or-13 "
                             "conditioning (pass --allow_multiframe), or use --end_frame 49 for one chunk")
        import torch
        torch.manual_seed(seed)
        zs = zs.to(pipe.device, torch.bfloat16)
        z_f1 = z_f1.to(pipe.device, torch.bfloat16)
        cond = common.Cond(y=zs, z_f1=z_f1, noise_f1=torch.randn_like(z_f1), context=context)
        x0 = common.student_sample(pipe.dit, cond, sigmas, zs[:, :, npf:].shape, noise_offset)
        return torch.cat([z_f1, x0.to(z_f1.dtype)], dim=2)

    times = defaultdict(list)

    def timed(name, fn):
        def wrapped(*a, **kw):
            import torch
            torch.cuda.synchronize()
            t0 = time.time()
            r = fn(*a, **kw)
            torch.cuda.synchronize()
            times[name].append(time.time() - t0)
            return r
        return wrapped

    loaded = {}

    def build_once(cfg, path):
        if path not in loaded:
            loaded[path] = timed("load models", es.build_student_pipeline)(cfg, path)
        return loaded[path]

    cm.im.build_pipeline = build_once
    cm.im.sample = timed("student sampling", sample_any)
    cm.im.encode = timed("VAE encode", cm.im.encode)
    cm.im.decode = timed("VAE decode", cm.im.decode)
    cm.fit.track_query = timed("tetra tracking", cm.fit.track_query)
    out_i = sys.argv.index("--out_dir") + 1
    out_dir = sys.argv[out_i]
    for r in range(repeat):
        if repeat > 1:
            sys.argv[out_i] = f"{out_dir}/rep{r}"
            times.clear() if r > 0 else None
        t_start = time.time()
        cm.main()
        tag = f"run {r}{' (warm-up)' if repeat > 1 and r == 0 else ''}: " if repeat > 1 else ""
        print(f"timing: {tag}total {time.time() - t_start:.2f} s (incl. video I/O and writing outputs)", flush=True)
        for k, v in times.items():
            print(f"timing: {tag}{k:17s} {sum(v):7.2f} s over {len(v)} call(s)"
                  + (f", {sum(v) / len(v):.2f} s each" if len(v) > 1 else ""), flush=True)
