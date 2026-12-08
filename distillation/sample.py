import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from distillation.common import (
    LatentPairDataset, load_config, load_dit, load_vae_and_context, make_cond, make_grid, save_comparison,
    setup_distributed, split_train_val, student_sample, student_sigmas, teacher_sample,
)


def timed(fn):
    torch.cuda.synchronize()
    t = time.time()
    out = fn()
    torch.cuda.synchronize()
    return out, time.time() - t


def main():
    cfg = load_config()
    _, _, device = setup_distributed()
    torch.manual_seed(cfg.seed)
    out = Path(cfg.output_path)
    out.mkdir(parents=True, exist_ok=True)

    _, val_paths = split_train_val(cfg.latent_cache_dir, cfg.cache_start_pair, cfg.cache_end_pair, cfg.num_val)
    wan = Path(cfg.wan_root)
    student = load_dit(wan / cfg.student_model, device, lora_path=cfg.student_lora, full_state_path=cfg.student_init).eval()
    teacher = load_dit(wan / cfg.teacher_model, device, lora_path=cfg.teacher_lora).eval()
    vae, context = load_vae_and_context(wan / cfg.student_model, cfg.prompt, device)

    grid = make_grid(cfg.grid_steps, cfg.shift)
    sigmas = student_sigmas(grid, cfg.student_steps)

    for i, path in enumerate(val_paths[:cfg.num_vis_samples]):
        batch = {k: v.unsqueeze(0) for k, v in LatentPairDataset([path], cfg.max_latent_frames)[0].items()}
        cond, x0 = make_cond(batch, context, device)
        gen_s, t_s = timed(lambda: student_sample(student, cond, sigmas, x0.shape, cfg.noise_offset))
        gen_t, t_t = timed(lambda: teacher_sample(teacher, cond, grid, x0.shape, cfg.teacher_cfg, cfg.noise_offset))
        mse_s = torch.nn.functional.mse_loss(gen_s, x0.float()).item()
        mse_t = torch.nn.functional.mse_loss(gen_t, x0.float()).item()
        save_comparison(vae, cond, [gen_s, gen_t, x0], out / f"val_{i:02d}_src_student_teacher_gt.mp4", device)
        print(f"{path.name}: student mse={mse_s:.4f} ({t_s:.2f}s, {cfg.student_steps} steps) | "
              f"teacher mse={mse_t:.4f} ({t_t:.2f}s, {cfg.grid_steps} steps, cfg {cfg.teacher_cfg})")


if __name__ == "__main__":
    main()
