import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from distillation.common import (
    LatentPairDataset, MasterAdamW, add_noise, barrier, done_path, infinite_loader, inject_lora, is_main,
    load_config, load_dit, load_vae_and_context, log, lora_state_dict, make_cond, make_grid, predict_v, predict_x0,
    resolve_resume, save_comparison, save_dit, save_state, set_lora_enabled, setup_distributed, shift_sigma,
    split_train_val, staggered, state_path, student_rollout, student_sample, student_sigmas, time_is_up,
)


def sample_sigma(cfg):
    u = random.uniform(cfg.dmd_sigma_min, cfg.dmd_sigma_max)
    return float(shift_sigma(torch.tensor(u), cfg.shift))


def generate(student, cond, sigmas, shape, noise_offset, with_grad, grad_ckpt):
    j = random.randrange(len(sigmas))
    x_j = student_rollout(student, cond, sigmas, shape, j, noise_offset)
    if with_grad:
        return predict_x0(student, x_j, sigmas[j], cond, noise_offset=noise_offset, grad_ckpt=grad_ckpt)
    with torch.no_grad():
        return predict_x0(student, x_j, sigmas[j], cond, noise_offset=noise_offset)


def main():
    start_time = time.time()
    cfg = load_config()
    rank, world, device = setup_distributed()
    torch.manual_seed(cfg.seed + rank)
    random.seed(cfg.seed + rank)
    out = Path(cfg.output_path)
    log(f"Config: {cfg}")

    train_paths, val_paths = split_train_val(cfg.latent_cache_dir, cfg.cache_start_pair, cfg.cache_end_pair, cfg.num_val)
    log(f"Data: {len(train_paths)} train, {len(val_paths)} val")
    loader = infinite_loader(LatentPairDataset(train_paths, cfg.max_latent_frames), seed=cfg.seed)

    wan = Path(cfg.wan_root)
    teacher = staggered(lambda: load_dit(wan / cfg.teacher_model, device, lora_path=cfg.teacher_lora))
    teacher.requires_grad_(False).eval()
    fake_loras = inject_lora(teacher, cfg.fake_lora_target_modules, cfg.fake_lora_rank)
    fake_params = [p for m in fake_loras for p in (m.lora_A, m.lora_B)]
    for p in fake_params:
        p.requires_grad_(True)
    student = staggered(lambda: load_dit(wan / cfg.student_model, device, lora_path=cfg.student_lora,
                                         full_state_path=cfg.student_init))
    student.requires_grad_(True).train()
    vae, context = staggered(lambda: load_vae_and_context(wan / cfg.student_model, cfg.prompt, device))

    opt_g = MasterAdamW(student.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    opt_f = MasterAdamW(fake_params, lr=cfg.fake_learning_rate, weight_decay=cfg.weight_decay)
    log(f"Generator params: {sum(p.numel() for p in opt_g.params):,}, "
        f"fake LoRA params: {sum(p.numel() for p in opt_f.params):,} in {len(fake_loras)} layers")

    step = 0
    resume = resolve_resume(cfg)
    if resume:
        state = torch.load(resume, map_location="cpu")
        opt_g.load_state_dict(state["opt_g"])
        opt_f.load_state_dict(state["opt_f"])
        step = state["step"]
        del state
        log(f"Resumed from {resume} at step {step}")

    def save_checkpoint(save_weights):
        if is_main():
            if save_weights:
                save_dit(student, out / "checkpoints" / f"student_step_{step}.safetensors")
                save_file(lora_state_dict(teacher), str(out / "checkpoints" / f"fake_lora_step_{step}.safetensors"))
            save_state({"step": step, "opt_g": opt_g.state_dict(), "opt_f": opt_f.state_dict()}, state_path(cfg))
            log(f"Saved checkpoint at step {step}")
        barrier()

    grid = make_grid(cfg.grid_steps, cfg.shift)
    sigmas = student_sigmas(grid, cfg.student_steps)
    log(f"Student sigmas: {sigmas.tolist()}")
    writer = SummaryWriter(out / "logs") if is_main() else None
    ckpt = cfg.gradient_checkpointing

    t0 = time.time()
    gen_logs = {}
    while step < cfg.max_steps:
        cond, x0_gt = make_cond(next(loader), context, device)
        shape = x0_gt.shape
        gen_step = step >= cfg.fake_warmup_steps and step % cfg.fake_updates_per_gen == 0
        logs = {}

        if gen_step:
            x0_gen = generate(student, cond, sigmas, shape, cfg.noise_offset, with_grad=True, grad_ckpt=ckpt)
            s = sample_sigma(cfg)
            x_t = add_noise(x0_gen.detach(), torch.randn_like(x0_gen), s).to(torch.bfloat16)
            with torch.no_grad():
                set_lora_enabled(fake_loras, False)
                x0_real = predict_x0(teacher, x_t, s, cond, cfg.teacher_cfg, cfg.noise_offset)
                set_lora_enabled(fake_loras, True)
                x0_fake = predict_x0(teacher, x_t, s, cond, 1.0, cfg.noise_offset)
                set_lora_enabled(fake_loras, False)
                normalizer = (x0_gen.detach() - x0_real).abs().mean(dim=[1, 2, 3, 4], keepdim=True).clamp(min=1e-6)
                grad = (x0_fake - x0_real) / normalizer
            loss_dmd = 0.5 * F.mse_loss(x0_gen, (x0_gen - grad).detach())
            loss_g = loss_dmd
            if cfg.gt_loss_weight > 0:
                loss_gt = F.mse_loss(x0_gen, x0_gt.float())
                loss_g = loss_g + cfg.gt_loss_weight * loss_gt
                logs["dmd/loss_gt"] = loss_gt.item()
            loss_g.backward()
            logs["dmd/grad_norm_g"] = float(opt_g.step(cfg.grad_clip))
            logs["dmd/loss_dmd"] = loss_dmd.item()
            gen_logs = {k: v for k, v in logs.items()}
            if is_main():
                for k, v in gen_logs.items():
                    writer.add_scalar(k, v, step + 1)
            x0_gen = x0_gen.detach()
        else:
            x0_gen = generate(student, cond, sigmas, shape, cfg.noise_offset, with_grad=False, grad_ckpt=False)

        s = sample_sigma(cfg)
        noise = torch.randn_like(x0_gen)
        x_t = add_noise(x0_gen, noise, s).to(torch.bfloat16)
        set_lora_enabled(fake_loras, True)
        v = predict_v(teacher, x_t, s, cond, 1.0, cfg.noise_offset, grad_ckpt=ckpt)
        loss_f = F.mse_loss(v.float(), noise.float() - x0_gen.float())
        loss_f.backward()
        set_lora_enabled(fake_loras, False)
        logs["dmd/grad_norm_f"] = float(opt_f.step(cfg.grad_clip))
        logs["dmd/loss_fake"] = loss_f.item()
        step += 1

        if step % cfg.log_every == 0 and is_main():
            dt = (time.time() - t0) / cfg.log_every
            t0 = time.time()
            log(f"step {step}: " + " ".join(f"{k.split('/')[1]}={v:.5f}" for k, v in {**gen_logs, **logs}.items())
                + f" {dt:.2f}s/it peak_mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
            for k in ("dmd/grad_norm_f", "dmd/loss_fake"):
                writer.add_scalar(k, logs[k], step)

        if step % cfg.vis_every == 0 and is_main():
            vis_dir = out / "vis" / f"step_{step}"
            vis_dir.mkdir(parents=True, exist_ok=True)
            for i, path in enumerate(val_paths[:cfg.num_vis_samples]):
                batch = {k: v.unsqueeze(0) for k, v in LatentPairDataset([path], cfg.max_latent_frames)[0].items()}
                vcond, vx0 = make_cond(batch, context, device)
                gen = student_sample(student, vcond, sigmas, vx0.shape, cfg.noise_offset)
                save_comparison(vae, vcond, [gen, vx0], vis_dir / f"val_{i:02d}_src_student_gt.mp4", device)
            log(f"Saved visualizations to {vis_dir}")

        scheduled = step % cfg.save_every == 0 or step == cfg.max_steps
        out_of_time = time_is_up(start_time, cfg.max_runtime_minutes)
        if scheduled or out_of_time:
            save_checkpoint(save_weights=scheduled)
        if out_of_time and step < cfg.max_steps:
            log(f"Time budget of {cfg.max_runtime_minutes:.0f} min reached at step {step}, exiting to be requeued")
            return

    if is_main():
        done_path(cfg).touch()
        log(f"Training finished at step {step}")


if __name__ == "__main__":
    main()
