import argparse
import copy
import gc
import glob
import math
import os
import subprocess
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset

from pp_paths import MODELS, expand

import diffsynth.models.wan_video_dit as wan_dit
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

if wan_dit.FLASH_ATTN_2_AVAILABLE and not hasattr(wan_dit.flash_attn, "flash_attn_func"):
    wan_dit.FLASH_ATTN_2_AVAILABLE = False


@dataclass
class DistillConfig:
    latent_cache_dir: str = ""
    cache_start_pair: int = 0
    cache_end_pair: int = -1
    num_val: int = 100
    max_latent_frames: int = 8

    wan_root: str = f"{MODELS}/Wan-AI"
    teacher_model: str = "Wan2.1-T2V-14B"
    student_model: str = "Wan2.1-T2V-1.3B"
    teacher_lora: str = ""
    student_lora: str = ""
    student_init: Optional[str] = None
    prompt: str = ""

    noise_offset: int = 500
    teacher_cfg: float = 3.0
    shift: float = 5.0
    grid_steps: int = 50
    student_steps: int = 4

    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_steps: int = 20000
    grad_clip: float = 1.0
    gradient_checkpointing: bool = True
    seed: int = 0

    cd_skip: int = 1
    target_ema: float = 0.95
    huber_c: float = 0.0

    fake_learning_rate: float = 1e-5
    fake_lora_rank: int = 64
    fake_lora_target_modules: str = "q,k,v,o,ffn.0,ffn.2"
    fake_updates_per_gen: int = 5
    fake_warmup_steps: int = 0
    dmd_sigma_min: float = 0.02
    dmd_sigma_max: float = 0.98
    gt_loss_weight: float = 0.0

    output_path: str = ""
    log_every: int = 10
    vis_every: int = 500
    save_every: int = 1000
    num_vis_samples: int = 4
    resume_from: Optional[str] = None
    max_runtime_minutes: float = 0.0


def load_config(argv=None) -> DistillConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    for f in fields(DistillConfig):
        if f.type is bool:
            parser.add_argument(f"--{f.name}", type=lambda v: v.lower() in ("1", "true", "yes"), default=None)
        elif f.type in (int, float):
            parser.add_argument(f"--{f.name}", type=f.type, default=None)
        else:
            parser.add_argument(f"--{f.name}", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = DistillConfig()
    types = {f.name: f.type for f in fields(DistillConfig)}
    if args.config:
        with open(args.config) as fh:
            for k, v in (yaml.safe_load(fh) or {}).items():
                if k not in types:
                    print(f"Warning: unknown config key '{k}', ignoring")
                    continue
                if types[k] in (int, float) and isinstance(v, str):
                    v = types[k](v)
                setattr(cfg, k, expand(v))
    for f in fields(cfg):
        v = getattr(args, f.name, None)
        if v is not None:
            setattr(cfg, f.name, v)
    return cfg


def setup_distributed():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local_rank = 0, 1, 0
    torch.cuda.set_device(local_rank)
    return rank, world, torch.device("cuda", local_rank)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def log(msg):
    if is_main():
        print(msg, flush=True)


def staggered(fn):
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    out = None
    for r in range(world):
        if r == rank:
            out = fn()
            gc.collect()
            torch.cuda.empty_cache()
        barrier()
    return out


def load_dit(model_dir, device, lora_path=None, full_state_path=None):
    files = sorted(glob.glob(str(Path(model_dir) / "diffusion_pytorch_model*.safetensors")))
    assert files, f"no DiT weights found in {model_dir}"
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[ModelConfig(path=files if len(files) > 1 else files[0])],
        tokenizer_config=None,
        redirect_common_files=False,
    )
    dit = pipe.dit
    dit.has_image_input = True
    dit.use_token_concat = True
    dit.require_vae_embedding = False

    if full_state_path:
        dit.load_state_dict(load_file(full_state_path, device=str(device)), strict=True)
        log(f"Loaded full DiT weights from {full_state_path}")
    elif lora_path:
        pipe.load_lora(dit, lora_path, alpha=1.0)
        log(f"Fused LoRA {lora_path} into {Path(model_dir).name}")
    return dit


def encode_prompt(pipe, prompt):
    ids, mask = pipe.tokenizer(prompt, return_mask=True, add_special_tokens=True)
    ids, mask = ids.to(pipe.device), mask.to(pipe.device)
    seq_lens = mask.gt(0).sum(dim=1).long()
    with torch.no_grad():
        emb = pipe.text_encoder(ids, mask)
    for i, v in enumerate(seq_lens):
        emb[i, v:] = 0
    return emb


def load_vae_and_context(model_dir, prompt, device):
    model_dir = Path(model_dir)
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(path=str(model_dir / "Wan2.1_VAE.pth")),
            ModelConfig(path=str(model_dir / "models_t5_umt5-xxl-enc-bf16.pth")),
        ],
        tokenizer_config=ModelConfig(path=str(model_dir / "google" / "umt5-xxl")),
        redirect_common_files=False,
    )
    context = encode_prompt(pipe, prompt) if prompt else torch.zeros(1, 256, 4096, device=device)
    vae = pipe.vae
    pipe.text_encoder = None
    pipe.tokenizer = None
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return vae, context.to(device=device, dtype=torch.bfloat16)


class LoRALinear(nn.Module):

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        w = base.weight
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=w.dtype, device=w.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=w.dtype, device=w.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.enabled = False

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            out = out + (x @ self.lora_A.t()) @ self.lora_B.t()
        return out


def inject_lora(model, target_modules, rank):
    suffixes = ["." + t.strip() for t in target_modules.split(",")]
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and any(n.endswith(s) for s in suffixes)]
    wrapped = []
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        lora = LoRALinear(getattr(parent, child), rank)
        setattr(parent, child, lora)
        wrapped.append(lora)
    return wrapped


def set_lora_enabled(loras, enabled):
    for m in loras:
        m.enabled = enabled


def lora_state_dict(model):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if "lora_" in k}


def make_ema(model):
    ema = copy.deepcopy(model)
    ema.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema, master_params, decay):
    for e, m in zip(ema.parameters(), master_params):
        e.copy_((e.float() * decay + m * (1 - decay)).to(e.dtype))


class MasterAdamW:

    def __init__(self, params, lr, weight_decay=0.0, betas=(0.9, 0.999), bucket_mb=256):
        self.params = [p for p in params if p.requires_grad]
        self.master = [p.detach().float().clone().requires_grad_(True) for p in self.params]
        self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=weight_decay, betas=betas)
        self.bucket_numel = bucket_mb * 1024 * 1024 // 4

    def _allreduce(self, grads):
        world = dist.get_world_size() if dist.is_initialized() else 1
        if world == 1:
            return
        bucket = []
        numel = 0
        for g in grads + [None]:
            if g is not None:
                bucket.append(g)
                numel += g.numel()
            if bucket and (g is None or numel >= self.bucket_numel):
                flat = torch.cat([b.view(-1) for b in bucket])
                dist.all_reduce(flat)
                flat /= world
                offset = 0
                for b in bucket:
                    b.copy_(flat[offset:offset + b.numel()].view_as(b))
                    offset += b.numel()
                bucket, numel = [], 0

    def step(self, grad_clip=None):
        grads = []
        for p, m in zip(self.params, self.master):
            g = p.grad.float() if p.grad is not None else torch.zeros_like(m)
            p.grad = None
            m.grad = g
            grads.append(g)
        self._allreduce(grads)
        norm = torch.nn.utils.clip_grad_norm_(self.master, grad_clip) if grad_clip else None
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, m in zip(self.params, self.master):
                p.copy_(m)
        return norm

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def state_dict(self):
        return {"opt": self.opt.state_dict(), "master": [m.detach().cpu() for m in self.master]}

    def load_state_dict(self, state):
        with torch.no_grad():
            for p, m, saved in zip(self.params, self.master, state["master"]):
                m.copy_(saved)
                p.copy_(saved)
        self.opt.load_state_dict(state["opt"])


def shift_sigma(sigma, shift):
    return shift * sigma / (1 + (shift - 1) * sigma)


def make_grid(num_steps, shift):
    return shift_sigma(torch.linspace(1.0, 0.0, num_steps + 1), shift)


def student_sigmas(grid, num_steps):
    idx = torch.linspace(0, len(grid) - 1, num_steps + 1).round().long()[:-1]
    return grid[idx]


def _bcast(sigma, x):
    if not torch.is_tensor(sigma):
        sigma = torch.tensor(sigma)
    sigma = sigma.to(device=x.device, dtype=torch.float32).reshape(-1)
    return sigma.view(-1, *([1] * (x.dim() - 1)))


def add_noise(x0, noise, sigma):
    s = _bcast(sigma, x0)
    return ((1 - s) * x0.float() + s * noise.float()).to(x0.dtype)


@dataclass
class Cond:
    y: torch.Tensor
    z_f1: torch.Tensor
    noise_f1: torch.Tensor
    context: torch.Tensor


def make_cond(batch, context, device):
    x0 = batch["x"].to(device=device, dtype=torch.bfloat16)
    y = batch["y"].to(device=device, dtype=torch.bfloat16)
    z_f1 = x0[:, :, :1]
    cond = Cond(y=y, z_f1=z_f1, noise_f1=torch.randn_like(z_f1), context=context.expand(x0.shape[0], -1, -1))
    return cond, x0[:, :, 1:]


def predict_v(dit, x_tail, sigma, cond: Cond, cfg=1.0, noise_offset=500, grad_ckpt=False):
    B = x_tail.shape[0]
    sigma = _bcast(sigma, x_tail).view(-1).expand(B)
    t = sigma * 1000.0
    t_f1 = (t - noise_offset).clamp(min=0.0)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        f1 = add_noise(cond.z_f1, cond.noise_f1, t_f1 / 1000.0)
        v = dit(
            x=torch.cat([f1, x_tail], dim=2),
            timestep=t,
            context=cond.context,
            y=cond.y,
            clip_feature=None,
            num_clean_x_frames=1,
            frame1_timestep=t_f1,
            use_gradient_checkpointing=grad_ckpt,
        )[:, :, 1:]
        if cfg != 1.0:
            f1_u = add_noise(cond.z_f1, cond.noise_f1, sigma)
            v_u = dit(
                x=torch.cat([f1_u, x_tail], dim=2),
                timestep=t,
                context=cond.context,
                y=torch.zeros_like(cond.y),
                clip_feature=None,
                num_clean_x_frames=0,
                frame1_timestep=t,
                use_gradient_checkpointing=grad_ckpt,
            )[:, :, 1:]
            v = v_u + cfg * (v - v_u)
    return v


def predict_x0(dit, x_tail, sigma, cond: Cond, cfg=1.0, noise_offset=500, grad_ckpt=False):
    v = predict_v(dit, x_tail, sigma, cond, cfg, noise_offset, grad_ckpt)
    return x_tail.float() - _bcast(sigma, x_tail) * v.float()


@torch.no_grad()
def student_rollout(dit, cond, sigmas, shape, stop_at, noise_offset=500):
    x = torch.randn(shape, device=cond.y.device, dtype=torch.bfloat16)
    for i in range(stop_at):
        x0 = predict_x0(dit, x, sigmas[i], cond, noise_offset=noise_offset)
        x = add_noise(x0, torch.randn_like(x0), sigmas[i + 1]).to(torch.bfloat16)
    return x


@torch.no_grad()
def student_sample(dit, cond, sigmas, shape, noise_offset=500):
    x = student_rollout(dit, cond, sigmas, shape, len(sigmas) - 1, noise_offset)
    return predict_x0(dit, x, sigmas[-1], cond, noise_offset=noise_offset)


@torch.no_grad()
def teacher_sample(dit, cond, grid, shape, cfg, noise_offset=500):
    x = torch.randn(shape, device=cond.y.device, dtype=torch.bfloat16)
    for i in range(len(grid) - 1):
        v = predict_v(dit, x, grid[i], cond, cfg, noise_offset)
        x = (x.float() + (grid[i + 1] - grid[i]) * v.float()).to(torch.bfloat16)
    return x.float()


def split_train_val(cache_dir, start_pair, end_pair, num_val=100):
    root = Path(cache_dir)
    if end_pair <= 0:
        all_files = sorted(root.glob("training.*.pt")) or sorted(root.glob("pair_*.pt"))
    else:
        all_files = []
        for i in range(start_pair, end_pair + 1):
            for name in (f"training.{i:05d}.pt", f"pair_{i:06d}.pt", f"pair_{i:04d}.pt"):
                if (root / name).is_file():
                    all_files.append(root / name)
                    break
    n = len(all_files)
    if n == 0:
        return [], []
    num_val = min(num_val, n // 2)
    perm = np.random.RandomState(42).permutation(n)
    val_idx = set(perm[:num_val].tolist())
    val = [all_files[i] for i in sorted(val_idx)]
    train = [all_files[i] for i in range(n) if i not in val_idx]
    return train, val


class LatentPairDataset(Dataset):

    def __init__(self, paths, max_latent_frames=8):
        self.paths = list(paths)
        self.max_latent_frames = max_latent_frames

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        data = torch.load(self.paths[idx], map_location="cpu")
        zp = data["z_proxy_list"][0] if "z_proxy_list" in data else data["z_proxy"]
        zs = data["z_source"]
        zp = zp.squeeze(0) if zp.dim() == 5 else zp
        zs = zs.squeeze(0) if zs.dim() == 5 else zs
        if self.max_latent_frames > 0:
            zp = zp[:, :self.max_latent_frames]
            zs = zs[:, :self.max_latent_frames]
        return {"x": zp, "y": zs}


def infinite_loader(dataset, seed, batch_size=1, num_workers=2):
    sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True, seed=seed) \
        if dist.is_initialized() else torch.utils.data.RandomSampler(dataset)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    epoch = 0
    while True:
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1


def _to_uint8(video):
    video = video.permute(1, 2, 3, 0).numpy()
    return (((video + 1) / 2).clip(0, 1) * 255).astype(np.uint8)


def write_mp4(frames, path, fps=8):
    T, H, W, _ = frames.shape
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}", "-pix_fmt", "rgb24",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc.stdin.write(frames.tobytes())
    proc.stdin.close()
    proc.wait()


@torch.no_grad()
def decode(vae, latents, device):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return vae.decode(latents.to(torch.bfloat16), device=device).float().cpu()


@torch.no_grad()
def save_comparison(vae, cond, columns, path, device):
    videos = [decode(vae, cond.y, device)[0]]
    for tail in columns:
        full = torch.cat([cond.z_f1.float(), tail.float()], dim=2)
        videos.append(decode(vae, full, device)[0])
    frames = [_to_uint8(v) for v in videos]
    T = min(f.shape[0] for f in frames)
    write_mp4(np.concatenate([f[:T] for f in frames], axis=2), path)


def save_dit(dit, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{path}.tmp"
    save_file({k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in dit.state_dict().items()}, tmp)
    os.replace(tmp, path)


def save_state(state, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def state_path(cfg):
    return Path(cfg.output_path) / "checkpoints" / "training_state_latest.pt"


def done_path(cfg):
    return Path(cfg.output_path) / "DONE"


def resolve_resume(cfg):
    if cfg.resume_from:
        return cfg.resume_from
    path = state_path(cfg)
    return str(path) if path.is_file() else None


def time_is_up(start_time, max_minutes):
    up = torch.tensor(float(max_minutes > 0 and time.time() - start_time > max_minutes * 60), device="cuda")
    if dist.is_initialized():
        dist.broadcast(up, 0)
    return bool(up.item())
