#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import warnings
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Optional, get_type_hints

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import random
import re

from einops import rearrange as einops_rearrange
import accelerate
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter

from diffsynth.diffusion import DiffusionTrainingModule, ModelLogger
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

os.environ["TOKENIZERS_PARALLELISM"] = "false"


@dataclass
class TrainConfig:
    latent_cache_dir: str = ""
    cache_start_pair: int = 0
    cache_end_pair: int = -1
    num_val: int = 100
    max_latent_frames: int = 8

    model_id_with_origin_paths: Optional[str] = None
    model_paths: Optional[str] = None
    offload_models: Optional[str] = None
    tokenizer_path: Optional[str] = None

    lora_base_model: str = "dit"
    lora_target_modules: str = "q,k,v,o,ffn.0,ffn.2"
    lora_rank: int = 64

    learning_rate: float = 2e-4
    num_epochs: int = 1000
    dataset_repeat: int = 1
    gradient_accumulation_steps: int = 8
    use_gradient_checkpointing: bool = True
    use_gradient_checkpointing_offload: bool = False
    task: str = "sft:train"

    noise_offset: int = 200
    num_partial_frames: int = 1
    num_partial_frames_choices: str = ""

    prompt: str = ""

    output_path: str = ""
    visualizations_dir: Optional[str] = None
    visualization_steps: int = 500
    save_checkpoint_steps: int = 2000
    keep_last_training_states: int = 0
    num_vis_samples: int = 10
    remove_prefix_in_ckpt: str = "pipe.dit."

    resume_from: Optional[str] = None
    resume_weights_only: bool = False
    warmup_steps: int = 0

    cfg_uncond_prob: float = 0.0

    stream_embedding: bool = True
    stream_names: str = "xyz,roll,pitch,yaw"


def load_config(argv=None) -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    field_types = get_type_hints(TrainConfig)

    for f in fields(TrainConfig):
        flag = f"--{f.name}"
        ft = field_types.get(f.name)
        if ft is bool:
            parser.add_argument(flag, action="store_true", default=None)
        elif ft is int:
            parser.add_argument(flag, type=int, default=None)
        elif ft is float:
            parser.add_argument(flag, type=float, default=None)
        else:
            parser.add_argument(flag, type=str, default=None)

    args = parser.parse_args(argv)

    cfg = TrainConfig()

    if args.config:
        with open(args.config) as fh:
            yml = yaml.safe_load(fh) or {}
        for k, v in yml.items():
            if hasattr(cfg, k):
                ft = field_types.get(k)
                if ft is float and isinstance(v, str):
                    v = float(v)
                elif ft is int and isinstance(v, str):
                    v = int(v)
                elif ft is bool and isinstance(v, str):
                    v = v.lower() in ("true", "1", "yes")
                setattr(cfg, k, v)
            else:
                print(f"Warning: unknown config key '{k}', ignoring")

    for f in fields(cfg):
        cli_val = getattr(args, f.name, None)
        if cli_val is not None:
            setattr(cfg, f.name, cli_val)

    return cfg


def encode_prompt(pipe, prompt: str) -> torch.Tensor:
    ids, mask = pipe.tokenizer(prompt, return_mask=True, add_special_tokens=True)
    ids = ids.to(pipe.device)
    mask = mask.to(pipe.device)
    seq_lens = mask.gt(0).sum(dim=1).long()
    with torch.no_grad():
        prompt_emb = pipe.text_encoder(ids, mask)
    for i, v in enumerate(seq_lens):
        prompt_emb[:, v:] = 0
    return prompt_emb


def split_train_val(cache_dir, start_pair, end_pair, num_val=100):
    root = Path(cache_dir)
    if end_pair <= 0:
        all_files = sorted(root.glob("training.*.pt"))
        if not all_files:
            all_files = sorted(root.glob("pair_*.pt"))
    else:
        all_files = []
        for i in range(start_pair, end_pair + 1):
            for fmt in (f"training.{i:05d}.pt", f"pair_{i:06d}.pt", f"pair_{i:04d}.pt"):
                f = root / fmt
                if f.is_file():
                    all_files.append(f)
                    break
    N = len(all_files)
    if N == 0:
        return [], []
    num_val = min(num_val, N // 2)
    rng = np.random.RandomState(42)
    indices = rng.permutation(N)
    val_indices = set(indices[:num_val].tolist())
    val_paths = [all_files[i] for i in sorted(val_indices)]
    train_paths = [all_files[i] for i in range(N) if i not in val_indices]
    print(f"Split: {len(train_paths)} train, {len(val_paths)} val from {N} total")
    return train_paths, val_paths


class ProxySourceLatentDataset(Dataset):
    def __init__(self, paths, prompt="", max_latent_frames=7):
        self.paths = list(paths)
        self.prompt = prompt
        self.max_latent_frames = max_latent_frames
        print(f"Proxy-source dataset: {len(self.paths)} pairs")
        if prompt:
            print(f"Training prompt: {prompt}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        data = torch.load(self.paths[idx], map_location="cpu")
        if "z_proxy_list" in data:
            proxy_list = data["z_proxy_list"]
            zp = proxy_list[random.randint(0, len(proxy_list) - 1)]
        else:
            zp = data["z_proxy"]
        zs = data["z_source"]
        zp = zp.squeeze(0) if zp.dim() == 5 else zp
        zs = zs.squeeze(0) if zs.dim() == 5 else zs
        if self.max_latent_frames > 0:
            zp = zp[:, :self.max_latent_frames, :, :]
            zs = zs[:, :self.max_latent_frames, :, :]
        result = {
            "x": zp,
            "y": zs,
            "prompt": self.prompt,
        }
        return result

class ProxySourceLogger(ModelLogger):
    def __init__(
        self,
        output_path,
        remove_prefix_in_ckpt=None,
        latent_cache_dir=None,
        visualization_steps=200,
        visualizations_dir=None,
        save_checkpoint_steps=10000,
        num_vis_samples=10,
        train_vis_files=None,
        val_vis_files=None,
        prompt_context=None,
        noise_offset=200,
        num_partial_frames=1,
        max_latent_frames=7,
        stream_names=None,
    ):
        super().__init__(output_path, remove_prefix_in_ckpt, lambda x: x)
        self.stream_names = stream_names or []
        self.latent_cache_dir = Path(latent_cache_dir) if latent_cache_dir else None
        self.noise_offset = noise_offset
        self.num_partial_frames = num_partial_frames
        self.max_latent_frames = max_latent_frames
        self.visualization_steps = visualization_steps
        self.visualizations_dir = Path(visualizations_dir).expanduser() if visualizations_dir else None
        self.save_checkpoint_steps = save_checkpoint_steps
        self.keep_last_training_states = 0
        self.writer = SummaryWriter(log_dir=os.path.join(output_path, "logs"))
        self.num_steps = 0
        self.losses = []
        self.num_vis_samples = num_vis_samples
        self.train_vis_files = train_vis_files or []
        self.val_vis_files = val_vis_files or []
        self.prompt_context = prompt_context

    def log_loss(self, loss):
        self.losses.append(loss.item())
        self.writer.add_scalar("train/loss", loss.item(), self.num_steps)
        lr_str = f", lr={self.optimizer.param_groups[0]['lr']:.2e}" if self.optimizer else ""
        avg_str = ""
        if len(self.losses) >= 100:
            avg = sum(self.losses[-100:]) / 100
            self.writer.add_scalar("train/loss_avg_100", avg, self.num_steps)
            avg_str = f", avg_100={avg:.6f}"
            self.losses = self.losses[-100:]
        print(f"Step {self.num_steps}: loss={loss.item():.6f}{avg_str}{lr_str}")

    def should_visualize(self):
        return self.num_steps > 0 and self.num_steps % self.visualization_steps == 0

    def visualize(self, accelerator, model):
        if self.latent_cache_dir is None:
            return
        if not accelerator.is_main_process:
            return
        try:
            unwrapped = accelerator.unwrap_model(model)
            pipe = unwrapped.pipe
            device = pipe.device
            try:
                pipe.load_models_to_device(["vae"])
            except Exception:
                pass

            if self.prompt_context is not None:
                context = self.prompt_context.to(device=device, dtype=torch.bfloat16)
                if context.dim() == 2:
                    context = context.unsqueeze(0)
            else:
                context = torch.zeros((1, 256, 4096), dtype=torch.bfloat16, device=device)
            pipe.scheduler.set_timesteps(50)

            base = self.visualizations_dir if self.visualizations_dir is not None else Path(self.output_path) / "visualizations"
            vis_dir = base / f"step_{self.num_steps}"
            vis_dir.mkdir(parents=True, exist_ok=True)

            npf = self.num_partial_frames
            noff = self.noise_offset
            mlf = self.max_latent_frames

            def run_one(path: Path, tag: str):
                data = torch.load(path, map_location="cpu")
                if "z_proxy_list" in data:
                    zp = data["z_proxy_list"][0].to(device=device, dtype=pipe.torch_dtype)
                else:
                    zp = data["z_proxy"].to(device=device, dtype=pipe.torch_dtype)
                zs = data["z_source"].to(device=device, dtype=pipe.torch_dtype)
                if zp.dim() == 4:
                    zp = zp.unsqueeze(0)
                if zs.dim() == 4:
                    zs = zs.unsqueeze(0)
                if mlf > 0:
                    zp = zp[:, :, :mlf, :, :]
                    zs = zs[:, :, :mlf, :, :]

                z_clean_f1 = zp[:, :, :npf, :, :]
                noise_f1 = torch.randn_like(z_clean_f1)
                z_gen = torch.randn_like(zp)

                for i, timestep in enumerate(pipe.scheduler.timesteps):
                    t_partial = max(timestep.item() - noff, 0.0)
                    if npf > 0 and noff > 0:
                        if t_partial > 0:
                            z_gen[:, :, :npf, :, :] = pipe.scheduler.add_noise(
                                z_clean_f1, noise_f1, t_partial)
                        else:
                            z_gen[:, :, :npf, :, :] = z_clean_f1

                    t_partial_tensor = torch.tensor([t_partial], dtype=pipe.torch_dtype, device=device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        flow_pred = pipe.dit(
                            x=z_gen,
                            timestep=timestep.unsqueeze(0).to(device),
                            context=context,
                            y=zs,
                            clip_feature=None,
                            num_clean_x_frames=npf,
                            frame1_timestep=t_partial_tensor,
                        )
                    denoised_full = pipe.scheduler.step(flow_pred, timestep, z_gen)
                    z_gen[:, :, npf:, :, :] = denoised_full[:, :, npf:, :, :]

                z_gen[:, :, :npf, :, :] = z_clean_f1

                num_streams = zp.shape[1] // zs.shape[1]
                if num_streams > 1:
                    return run_one_streams(zs, zp, z_gen, num_streams, tag)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vid_ref = pipe.vae.decode(zs.bfloat16(), device=device).float().cpu()
                    vid_gen = pipe.vae.decode(z_gen.bfloat16(), device=device).float().cpu()
                    vid_gt = pipe.vae.decode(zp.bfloat16(), device=device).float().cpu()

                ref_u8 = self._to_uint8(vid_ref[0])
                gen_u8 = self._to_uint8(vid_gen[0])
                gt_u8 = self._to_uint8(vid_gt[0])

                T = min(ref_u8.shape[0], gen_u8.shape[0], gt_u8.shape[0])
                grid = np.concatenate([ref_u8[:T], gen_u8[:T], gt_u8[:T]], axis=2)
                self._write_mp4_ffmpeg(grid, str(vis_dir / f"{tag}_ref_gen_gt.mp4"))

            def run_one_streams(zs, zp, z_gen, num_streams, tag):
                c = zs.shape[1]
                names = self.stream_names if len(self.stream_names) == num_streams else [str(k) for k in range(num_streams)]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    src_u8 = self._to_uint8(pipe.vae.decode(zs.bfloat16(), device=device).float().cpu()[0])
                    gt_row, gen_row = [src_u8], [src_u8]
                    for k in range(num_streams):
                        zp_k = zp[:, k * c:(k + 1) * c]
                        zg_k = z_gen[:, k * c:(k + 1) * c]
                        gt_k = pipe.vae.decode(zp_k.bfloat16(), device=device).float().cpu()[0]
                        gen_k = pipe.vae.decode(zg_k.bfloat16(), device=device).float().cpu()[0]
                        lat_mse = torch.mean((zg_k.float() - zp_k.float()) ** 2).item()
                        pix_l1 = torch.mean((gen_k.clamp(-1, 1) - gt_k.clamp(-1, 1)).abs()).item() * 127.5
                        self.writer.add_scalar(f"vis_{tag.split('_')[0]}/{names[k]}_latent_mse", lat_mse, self.num_steps)
                        self.writer.add_scalar(f"vis_{tag.split('_')[0]}/{names[k]}_pixel_l1_u8", pix_l1, self.num_steps)
                        vis_metrics.setdefault(names[k], []).append((lat_mse, pix_l1))
                        gt_row.append(self._to_uint8(gt_k))
                        gen_row.append(self._to_uint8(gen_k))
                T = min(v.shape[0] for v in gt_row + gen_row)
                grid = np.concatenate([
                    np.concatenate([v[:T] for v in gt_row], axis=2),
                    np.concatenate([v[:T] for v in gen_row], axis=2),
                ], axis=1)
                self._write_mp4_ffmpeg(grid, str(vis_dir / f"{tag}_src_{'_'.join(names)}__top_gt__bottom_gen.mp4"))

            vis_metrics = {}
            n = self.num_vis_samples
            saved = 0

            if self.train_vis_files:
                n_train = min(n, len(self.train_vis_files))
                train_idx = np.linspace(0, len(self.train_vis_files) - 1, n_train, dtype=int)
                for i, idx in enumerate(train_idx):
                    run_one(self.train_vis_files[idx], f"train_{i:02d}")
                    saved += 1

            if self.val_vis_files:
                n_val = min(n, len(self.val_vis_files))
                val_idx = np.linspace(0, len(self.val_vis_files) - 1, n_val, dtype=int)
                for i, idx in enumerate(val_idx):
                    run_one(self.val_vis_files[idx], f"val_{i:02d}")
                    saved += 1

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for name, vals in vis_metrics.items():
                lat = sum(v[0] for v in vals) / len(vals)
                pix = sum(v[1] for v in vals) / len(vals)
                print(f"  [vis step {self.num_steps}] {name}: latent_mse={lat:.4f}, pixel_l1={pix:.2f}/255")
            print(f"Saved {saved} visualizations under {vis_dir}")
        except Exception as e:
            import traceback
            print(f"Visualization failed: {e}\n{traceback.format_exc()}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            accelerator.unwrap_model(model).pipe.scheduler.set_timesteps(1000, training=True)

    @staticmethod
    def _to_uint8(video_tensor):
        video = video_tensor.permute(1, 2, 3, 0).numpy()
        video = ((video + 1) / 2).clip(0, 1)
        return (video * 255).astype(np.uint8)

    @staticmethod
    def _write_mp4_ffmpeg(frames: np.ndarray, path: str, fps: int = 8):
        T, H, W, C = frames.shape
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "fast", "-crf", "18",
            path,
        ]
        import subprocess
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        proc.stdin.write(frames.tobytes())
        proc.stdin.close()
        proc.wait()

    def save_checkpoint(self, accelerator, model):
        accelerator.wait_for_everyone()
        if accelerator.num_processes > 1:
            with torch.no_grad():
                cs = sum(p.double().sum().item() for p in model.parameters() if p.requires_grad)
            print(f"[rank {accelerator.process_index}] step {self.num_steps} LoRA checksum {cs:.10e}", flush=True)
        if not accelerator.is_main_process:
            return
        unwrapped = accelerator.unwrap_model(model)
        ckpt_dir = Path(self.output_path) / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        lora_path = ckpt_dir / f"step_{self.num_steps}.safetensors"
        state_dict = {}
        for name, param in unwrapped.pipe.dit.named_parameters():
            if param.requires_grad:
                save_name = name
                if self.remove_prefix_in_ckpt:
                    save_name = name.replace(self.remove_prefix_in_ckpt, "")
                save_name = save_name.replace("_orig_mod.", "")
                state_dict[save_name] = param.cpu()
        from safetensors.torch import save_file
        save_file(state_dict, str(lora_path))

        resume_path = ckpt_dir / f"step_{self.num_steps}_training_state.pt"
        torch.save({
            "num_steps": self.num_steps,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "lora_state_dict": {k: v.clone() for k, v in state_dict.items()},
        }, str(resume_path))
        print(f"Saved checkpoint ({len(state_dict)} tensors) -> {lora_path}")
        print(f"Saved training state -> {resume_path}")
        if self.keep_last_training_states > 0:
            states = sorted(ckpt_dir.glob("step_*_training_state.pt"), key=lambda p: int(p.name.split("_")[1]))
            for old in states[:-self.keep_last_training_states]:
                old.unlink()
                print(f"Removed old training state {old.name}")


class ProxySourceTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None,
        model_id_with_origin_paths=None,
        tokenizer_path=None,
        audio_processor_path=None,
        trainable_models=None,
        lora_base_model=None,
        lora_target_modules=None,
        lora_rank=None,
        lora_checkpoint=None,
        preset_lora_path=None,
        preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        dataset_base_path=None,
        prompt="",
        noise_offset=200,
        num_partial_frames=1,
        num_partial_frames_choices="",
        cfg_uncond_prob=0.0,
        num_x_streams=1,
        stream_embedding=True,
    ):
        super().__init__()
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        self.task = task
        self.cfg_uncond_prob = cfg_uncond_prob
        self.prompt_context = None
        if not use_gradient_checkpointing:
            warnings.warn("Enabling gradient checkpointing to reduce memory.")
            use_gradient_checkpointing = True

        text_encoder_pattern = "umt5"
        actual_offload = offload_models
        if prompt and offload_models:
            parts = [p.strip() for p in offload_models.split(",")]
            parts = [p for p in parts if text_encoder_pattern not in p.lower()]
            actual_offload = ",".join(parts) if parts else None

        model_configs = self.parse_model_configs(
            model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=actual_offload, device=device
        )
        tokenizer_config = (
            ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")
            if tokenizer_path is None
            else ModelConfig(tokenizer_path)
        )
        audio_processor_config = (
            None
            if audio_processor_path is None
            else ModelConfig(audio_processor_path)
        )
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            audio_processor_config=audio_processor_config,
            redirect_common_files=False,
        )
        self.pipe.dit.has_image_input = True
        self.pipe.dit.use_token_concat = True
        self.pipe.dit.require_vae_embedding = False

        if prompt:
            print(f"Encoding prompt: '{prompt}'")
            self.prompt_context = encode_prompt(self.pipe, prompt).cpu()
            print(f"  Prompt context shape: {self.prompt_context.shape}")
            self.pipe.text_encoder = None
            self.pipe.tokenizer = None
            import gc; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("  Text encoder freed from memory")

        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)
        self.switch_pipe_to_training_mode(
            self.pipe,
            trainable_models,
            lora_base_model,
            lora_target_modules,
            lora_rank,
            lora_checkpoint,
            preset_lora_path,
            preset_lora_model,
            task=task,
        )
        if num_x_streams > 1 and stream_embedding:
            self.pipe.dit.x_stream_embedding = torch.nn.Parameter(
                torch.zeros(num_x_streams, self.pipe.dit.dim, dtype=torch.float32, device=self.pipe.device))
            print(f"Added learnable x_stream_embedding: ({num_x_streams}, {self.pipe.dit.dim})")
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        _noise_offset = noise_offset
        _npf_choices = [int(c) for c in num_partial_frames_choices.split(",") if c.strip()] or [num_partial_frames]
        _cfg_uncond_prob = cfg_uncond_prob

        def flow_loss(pipe, inputs_shared, inputs_posi, inputs_nega):
            max_tb = int(inputs_shared.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
            min_tb = int(inputs_shared.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
            tid = torch.randint(min_tb, max_tb, (1,))
            timestep = pipe.scheduler.timesteps[tid].to(dtype=pipe.torch_dtype, device=pipe.device)

            clean_x = inputs_shared["input_latents"]
            noise = torch.randn_like(clean_x)
            _num_partial_frames = random.choice(_npf_choices)

            is_uncond = _cfg_uncond_prob > 0 and random.random() < _cfg_uncond_prob

            if is_uncond:
                t_partial = timestep
                y_input = torch.zeros_like(inputs_shared["y"])
            else:
                t_partial = torch.clamp(timestep - _noise_offset, min=0.0)
                y_input = inputs_shared["y"]

            noisy = pipe.scheduler.add_noise(clean_x, noise, timestep)
            if not is_uncond:
                noisy[:, :, :_num_partial_frames, :, :] = pipe.scheduler.add_noise(
                    clean_x[:, :, :_num_partial_frames, :, :],
                    noise[:, :, :_num_partial_frames, :, :],
                    t_partial,
                )

            target = pipe.scheduler.training_target(clean_x, noise, timestep)

            flow_pred = pipe.dit(
                x=noisy,
                timestep=timestep,
                context=inputs_shared["context"],
                y=y_input,
                clip_feature=None,
                num_clean_x_frames=_num_partial_frames if not is_uncond else 0,
                frame1_timestep=t_partial,
                use_gradient_checkpointing=self.use_gradient_checkpointing,
                use_gradient_checkpointing_offload=self.use_gradient_checkpointing_offload,
            )

            loss = torch.nn.functional.mse_loss(flow_pred.float(), target.float())
            loss = loss * pipe.scheduler.training_weight(timestep)
            return loss

        self.task_to_loss = {"sft": flow_loss, "sft:train": flow_loss}
        self.lora_rank = lora_rank

    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data.get("prompt", "")}
        inputs_nega = {}
        x = data["x"]
        y = data["y"]
        b = x.shape[0]
        if self.prompt_context is not None:
            context = self.prompt_context.expand(b, -1, -1).clone()
        else:
            context = torch.zeros((b, 256, 4096), dtype=torch.bfloat16)
        inputs_shared = {
            "input_latents": x,
            "y": y,
            "context": context,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, empty_input_dict, inputs):
        shared, posi, nega = self.get_pipeline_inputs(inputs)
        for k, v in shared.items():
            if isinstance(v, torch.Tensor):
                shared[k] = v.to(device=self.pipe.device, dtype=self.pipe.torch_dtype)
        return self.task_to_loss[self.task](self.pipe, shared, posi, nega)


def train_loop(accelerator, dataset, model, logger: ProxySourceLogger, args):
    loader = accelerator.prepare(torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0))
    resume_step = logger.num_steps
    global_step = 0
    base_lr = args.learning_rate
    warmup_steps = args.warmup_steps
    steps_since_resume = 0
    steps_per_epoch = len(loader) * args.dataset_repeat
    for _ in range(args.num_epochs):
        if global_step + steps_per_epoch <= resume_step:
            global_step += steps_per_epoch
            continue
        if global_step < resume_step:
            global_step = resume_step
        for _ in range(args.dataset_repeat):
            for batch in loader:
                global_step += 1
                if global_step <= resume_step:
                    continue
                steps_since_resume += 1
                if warmup_steps > 0 and steps_since_resume <= warmup_steps:
                    lr = base_lr * steps_since_resume / warmup_steps
                    for pg in logger.optimizer.param_groups:
                        pg['lr'] = lr
                elif warmup_steps > 0 and steps_since_resume == warmup_steps + 1:
                    for pg in logger.optimizer.param_groups:
                        pg['lr'] = base_lr
                loss = model({}, inputs=batch)
                accelerator.backward(loss)
                uw = accelerator.unwrap_model(model)
                if hasattr(uw, "lora_rank") and (uw.lora_rank == 0 or uw.lora_rank is None):
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                logger.optimizer.step()
                logger.optimizer.zero_grad()
                logger.num_steps += 1
                logger.log_loss(loss)
                if logger.should_visualize():
                    logger.visualize(accelerator, model)
                if logger.num_steps % logger.save_checkpoint_steps == 0:
                    logger.save_checkpoint(accelerator, model)


def main():
    cfg = load_config()

    print("--- Training Config ---")
    for f in fields(cfg):
        print(f"  {f.name}: {getattr(cfg, f.name)}")
    print("-----------------------")

    train_paths, val_paths = split_train_val(
        cfg.latent_cache_dir, cfg.cache_start_pair, cfg.cache_end_pair, cfg.num_val
    )
    ds = ProxySourceLatentDataset(
        train_paths, prompt=cfg.prompt, max_latent_frames=cfg.max_latent_frames,
    )
    if len(ds) == 0:
        raise SystemExit(f"No cache files in {cfg.latent_cache_dir}")
    sample0 = ds[0]
    num_x_streams = sample0["x"].shape[0] // sample0["y"].shape[0]
    stream_names = [s.strip() for s in cfg.stream_names.split(",")] if num_x_streams > 1 else []
    print(f"Target streams: {num_x_streams} {stream_names} (x {tuple(sample0['x'].shape)}, y {tuple(sample0['y'].shape)})")

    model = ProxySourceTrainingModule(
        model_paths=cfg.model_paths,
        model_id_with_origin_paths=cfg.model_id_with_origin_paths,
        tokenizer_path=cfg.tokenizer_path,
        trainable_models=None,
        lora_base_model=cfg.lora_base_model,
        lora_target_modules=cfg.lora_target_modules,
        lora_rank=cfg.lora_rank,
        use_gradient_checkpointing=cfg.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=cfg.use_gradient_checkpointing_offload,
        offload_models=cfg.offload_models,
        task=cfg.task,
        prompt=cfg.prompt,
        noise_offset=cfg.noise_offset,
        num_partial_frames=cfg.num_partial_frames,
        num_partial_frames_choices=cfg.num_partial_frames_choices,
        cfg_uncond_prob=cfg.cfg_uncond_prob,
        num_x_streams=num_x_streams,
        stream_embedding=cfg.stream_embedding,
    )
    if cfg.cfg_uncond_prob > 0:
        print(f"CFG unconditional dropout enabled: p={cfg.cfg_uncond_prob:.0%}")

    logger = ProxySourceLogger(
        output_path=cfg.output_path,
        remove_prefix_in_ckpt=cfg.remove_prefix_in_ckpt,
        latent_cache_dir=cfg.latent_cache_dir,
        visualization_steps=cfg.visualization_steps,
        visualizations_dir=cfg.visualizations_dir,
        save_checkpoint_steps=cfg.save_checkpoint_steps,
        num_vis_samples=cfg.num_vis_samples,
        train_vis_files=train_paths,
        val_vis_files=val_paths,
        prompt_context=model.prompt_context,
        noise_offset=cfg.noise_offset,
        num_partial_frames=cfg.num_partial_frames,
        max_latent_frames=cfg.max_latent_frames,
        stream_names=stream_names,
    )
    logger.keep_last_training_states = cfg.keep_last_training_states

    from datetime import timedelta
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.InitProcessGroupKwargs(timeout=timedelta(hours=2)),
                         accelerate.DistributedDataParallelKwargs(gradient_as_bucket_view=True)])
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {len(trainable_params)} tensors, {sum(p.numel() for p in trainable_params):,} params")
    model, logger.optimizer = accelerator.prepare(model, torch.optim.AdamW(trainable_params, lr=cfg.learning_rate))

    if cfg.resume_from:
        resume_path = Path(cfg.resume_from)
        print(f"Resuming from {resume_path}")
        if resume_path.suffix == ".safetensors":
            from safetensors.torch import load_file
            m = re.match(r"step_(\d+)", resume_path.name)
            state = {"num_steps": int(m.group(1)) if m else 0,
                     "lora_state_dict": load_file(str(resume_path)), "optimizer_state_dict": None}
        else:
            state = torch.load(str(resume_path), map_location="cpu")

        lora_sd = {k.replace("_orig_mod.", ""): v for k, v in state["lora_state_dict"].items()}
        unwrapped = accelerator.unwrap_model(model)
        prefix = cfg.remove_prefix_in_ckpt or ""

        norm_before = sum(p.data.float().norm().item() for p in unwrapped.pipe.dit.parameters() if p.requires_grad)
        loaded, skipped = 0, 0
        for name, param in unwrapped.pipe.dit.named_parameters():
            if param.requires_grad:
                save_name = name.replace(prefix, "") if prefix else name
                if save_name in lora_sd:
                    param.data.copy_(lora_sd[save_name])
                    loaded += 1
                else:
                    skipped += 1
                    print(f"  WARNING: '{save_name}' not found in checkpoint")
        norm_after = sum(p.data.float().norm().item() for p in unwrapped.pipe.dit.parameters() if p.requires_grad)
        print(f"  Restored {loaded} LoRA tensors ({skipped} skipped)")
        print(f"  Trainable param norm: {norm_before:.4f} -> {norm_after:.4f}")
        ckpt_norm = sum(v.float().norm().item() for v in lora_sd.values())
        print(f"  Checkpoint LoRA norm: {ckpt_norm:.4f} ({len(lora_sd)} keys)")

        if not cfg.resume_weights_only and not state.get("optimizer_state_dict"):
            print(f"  No optimizer state in checkpoint: starting with a fresh optimizer")
        elif not cfg.resume_weights_only:
            saved_opt = state["optimizer_state_dict"]
            logger.optimizer.load_state_dict(saved_opt)
            print(f"  Restored optimizer state ({len(saved_opt['state'])} param states)")
        else:
            print(f"  Skipping optimizer state (weights-only resume)")

        logger.num_steps = state["num_steps"]
        print(f"  Resuming from step {logger.num_steps}")

    if cfg.resume_from:
        print("--- Diagnostic: eval loss on 10 samples BEFORE any training ---")
        diag_loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
        diag_losses = []
        for i, batch in enumerate(diag_loader):
            if i >= 10:
                break
            with torch.no_grad():
                loss = accelerator.unwrap_model(model)({}, inputs={
                    k: v.to(device=accelerator.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                })
            diag_losses.append(loss.item())
            print(f"  Sample {i}: loss={loss.item():.6f}")
        print(f"  Avg diag loss: {sum(diag_losses)/len(diag_losses):.6f}")
        print("--- End diagnostic ---")

    unwrapped = accelerator.unwrap_model(model)
    if os.environ.get("NO_COMPILE") != "1":
        unwrapped.pipe.dit = torch.compile(unwrapped.pipe.dit, mode="reduce-overhead")
        print(f"torch.compile applied to DIT (mode=reduce-overhead)")
    accelerator.unwrap_model = lambda m, *a, **kw: unwrapped if m is model else m

    print(f"Proxy-source PARTIAL-NOISE training (frame 1 offset={cfg.noise_offset}, frames 2..T fully noised).")
    train_loop(accelerator, ds, model, logger, cfg)


if __name__ == "__main__":
    main()
