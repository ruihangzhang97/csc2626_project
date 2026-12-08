#!/usr/bin/env python3
import glob
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
import _setup_path

from safetensors.torch import load_file

import distillation.common as common
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline


def merge_lora(dit, lora_path, device):
    sd = {k.replace("_orig_mod.", "").replace("pipe.dit.", ""): v for k, v in load_file(lora_path).items()}
    params = dict(dit.named_parameters())
    pairs = {}
    for k, v in sd.items():
        for tag in (".lora_A.", ".lora_B."):
            if tag in k:
                pairs.setdefault(k.split(tag)[0], {})[tag[6]] = v
    merged = 0
    for base, ab in pairs.items():
        w = params.get(base + ".weight")
        if w is None or "A" not in ab or "B" not in ab:
            continue
        w.data.add_((ab["B"].to(device, torch.float32) @ ab["A"].to(device, torch.float32)).to(w.dtype))
        merged += 1
    if merged == 0 or merged != len(pairs):
        raise SystemExit(f"LoRA merge failed: merged {merged} of {len(pairs)} layers from {lora_path}")
    common.log(f"Merged {merged} LoRA layers from {lora_path}")


def load_dit(model_dir, device, lora_path=None, full_state_path=None):
    files = sorted(glob.glob(str(Path(model_dir) / "diffusion_pytorch_model*.safetensors")))
    assert files, f"no DiT weights found in {model_dir}"
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=device,
        model_configs=[ModelConfig(path=files if len(files) > 1 else files[0])],
        tokenizer_config=None, redirect_common_files=False)
    dit = pipe.dit
    dit.has_image_input = True
    dit.use_token_concat = True
    dit.require_vae_embedding = False
    if full_state_path:
        dit.load_state_dict(load_file(full_state_path, device=str(device)), strict=True)
        common.log(f"Loaded full DiT weights from {full_state_path}")
    elif lora_path:
        merge_lora(dit, lora_path, device)
    return dit


def multiframe_cond(npf_choices):
    def make_cond(batch, context, device):
        npf = random.choice(npf_choices)
        x0 = batch["x"].to(device=device, dtype=torch.bfloat16)
        y = batch["y"].to(device=device, dtype=torch.bfloat16)
        z_f1 = x0[:, :, :npf]
        cond = common.Cond(y=y, z_f1=z_f1, noise_f1=torch.randn_like(z_f1),
                           context=context.expand(x0.shape[0], -1, -1))
        return cond, x0[:, :, npf:]

    def predict_v(dit, x_tail, sigma, cond, cfg=1.0, noise_offset=500, grad_ckpt=False):
        npf = cond.z_f1.shape[2]
        B = x_tail.shape[0]
        sigma = common._bcast(sigma, x_tail).view(-1).expand(B)
        t = sigma * 1000.0
        t_f1 = (t - noise_offset).clamp(min=0.0) if npf > 0 else t
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f1 = common.add_noise(cond.z_f1, cond.noise_f1, t_f1 / 1000.0)
            v = dit(x=torch.cat([f1, x_tail], dim=2), timestep=t, context=cond.context, y=cond.y, clip_feature=None,
                    num_clean_x_frames=npf, frame1_timestep=t_f1, use_gradient_checkpointing=grad_ckpt)[:, :, npf:]
            if cfg != 1.0:
                f1_u = common.add_noise(cond.z_f1, cond.noise_f1, sigma)
                v_u = dit(x=torch.cat([f1_u, x_tail], dim=2), timestep=t, context=cond.context,
                          y=torch.zeros_like(cond.y), clip_feature=None, num_clean_x_frames=0, frame1_timestep=t,
                          use_gradient_checkpointing=grad_ckpt)[:, :, npf:]
                v = v_u + cfg * (v - v_u)
        return v

    return make_cond, predict_v


def pop_npf_choices():
    value = ""
    if "--num_partial_frames_choices" in sys.argv:
        i = sys.argv.index("--num_partial_frames_choices")
        value = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    elif "--config" in sys.argv:
        import yaml
        with open(sys.argv[sys.argv.index("--config") + 1]) as fh:
            raw = yaml.safe_load(fh) or {}
        value = str(raw.get("num_partial_frames_choices", ""))
    return [int(c) for c in value.split(",") if c.strip()]


def long_timeout_init(init):
    from datetime import timedelta

    def wrapped(*a, **kw):
        kw.setdefault("timeout", timedelta(hours=2))
        return init(*a, **kw)
    return wrapped


if __name__ == "__main__":
    import torch.distributed as dist
    dist.init_process_group = long_timeout_init(dist.init_process_group)
    stage = sys.argv.pop(1)
    assert stage in ("dmd", "cd"), "first argument: dmd or cd"
    npf_choices = pop_npf_choices()
    common.load_dit = load_dit
    import distillation.train_cd as train_cd
    import distillation.train_dmd as train_dmd
    mod = train_dmd if stage == "dmd" else train_cd
    mod.load_dit = load_dit
    if npf_choices:
        common.log(f"Condition frames per step: random choice of {npf_choices} latent frames")
        common.make_cond, common.predict_v = multiframe_cond(npf_choices)
        for name in ("make_cond", "predict_v"):
            if hasattr(mod, name):
                setattr(mod, name, getattr(common, name))
    mod.main()
