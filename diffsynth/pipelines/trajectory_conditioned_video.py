import torch
import numpy as np
from PIL import Image
from typing import Optional, List
from pathlib import Path

from ..diffusion.base_pipeline import BasePipeline
from ..models.wan_video_vae import WanVideoVAE
from ..models.trajectory_video_transformer import TrajectoryVideoTransformer
from ..core import ModelConfig

import sys
from pathlib import Path
examples_path = Path(__file__).parent.parent.parent / "examples" / "wanvideo" / "model_training"
if str(examples_path) not in sys.path:
    sys.path.insert(0, str(examples_path))
from load_wan_vae import WanVideoVAEWrapper, load_pretrained_wan_vae


class TrajectoryConditionedVideoPipeline(BasePipeline):
    
    def __init__(self, device="cuda", torch_dtype=torch.bfloat16):
        super().__init__(
            device=device,
            torch_dtype=torch_dtype,
            height_division_factor=16,
            width_division_factor=16,
            time_division_factor=4,
            time_division_remainder=1,
        )
        
        self.vae: Optional[WanVideoVAE] = None
        self.denoiser: Optional[TrajectoryVideoTransformer] = None
        
        self.timesteps = 1000
        self.alphas_cumprod = self._create_cosine_schedule(
            timesteps=self.timesteps,
            alpha_min=0.001
        )
    
    def _create_cosine_schedule(self, timesteps=1000, alpha_min=0.001):
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + 0.008) / 1.008 * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        alphas_cumprod = torch.clamp(alphas_cumprod, min=alpha_min)
        return alphas_cumprod[:-1]
    
    def load_models(
        self,
        vae_path: str,
        denoiser_path: Optional[str] = None,
        model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        denoiser_config: Optional[dict] = None,
    ):
        print(f"Loading VAE from {vae_path}...")
        
        self.vae = load_pretrained_wan_vae(
            model_path=vae_path,
            model_id=model_id,
            device=self.device,
            torch_dtype=self.torch_dtype,
        )
        
        print(f"✅ Loaded VAE")
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad = False
        
        if denoiser_config is None:
            denoiser_config = {
                'in_channels': 16,
                'hidden_dim': 768,
                'num_heads': 12,
                'num_layers': 12,
                'patch_size': (1, 4, 4),
                'mlp_ratio': 4.0,
                'dropout': 0.0,
            }
        
        self.denoiser = TrajectoryVideoTransformer(**denoiser_config)
        self.denoiser = self.denoiser.to(device=self.device, dtype=self.torch_dtype)
        
        if denoiser_path and Path(denoiser_path).exists():
            print(f"Loading denoiser from {denoiser_path}...")
            checkpoint = torch.load(denoiser_path, map_location='cpu')
            if 'denoiser_state_dict' in checkpoint:
                self.denoiser.load_state_dict(checkpoint['denoiser_state_dict'])
            else:
                self.denoiser.load_state_dict(checkpoint)
            print(f"✅ Loaded denoiser (epoch {checkpoint.get('epoch', 'unknown')})")
        
        self.denoiser.eval()
        
        self.alphas_cumprod = self.alphas_cumprod.to(
            device=self.device,
            dtype=torch.float32
        )
    
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        latents = self.vae.encode(video)
        return latents.float()
    
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        video = self.vae.decode(latents)
        return video.float()
    
    @torch.no_grad()
    def __call__(
        self,
        conditioning_video: torch.Tensor,
        num_inference_steps: int = 50,
        guidance_scale: float = 1.0,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        if seed is not None:
            torch.manual_seed(seed)
        
        z_cond = self.encode_video(conditioning_video)
        B, C, F, H, W = z_cond.shape
        
        z_gen = torch.randn_like(z_cond, device=self.device, dtype=torch.float32)
        
        max_t = self.timesteps - 1
        step = max(1, max_t // num_inference_steps)
        timesteps = torch.arange(max_t, -1, -step, device=self.device, dtype=torch.long)
        if timesteps[-1] != 0:
            timesteps = torch.cat([timesteps, torch.zeros(1, device=self.device, dtype=torch.long)])
        
        for step_idx, t_val in enumerate(timesteps):
            t_batch = t_val.repeat(B)
            
            with torch.amp.autocast('cuda', dtype=self.torch_dtype):
                v_pred = self.denoiser(z_cond, z_gen, t_batch)
            
            ab_t = self.alphas_cumprod[t_val]
            x0_pred = torch.sqrt(ab_t) * z_gen - torch.sqrt(1 - ab_t) * v_pred.float()
            
            if step_idx == len(timesteps) - 1:
                z_gen = x0_pred
            else:
                t_next = timesteps[step_idx + 1]
                ab_next = self.alphas_cumprod[t_next]
                
                eps_pred = (z_gen - torch.sqrt(ab_t) * x0_pred) / torch.sqrt(1 - ab_t)
                
                z_gen = torch.sqrt(ab_next) * x0_pred + torch.sqrt(1 - ab_next) * eps_pred
        
        generated_video = self.decode_latents(z_gen)
        
        return generated_video
    
    def load_video_from_path(self, video_path: str, num_frames: int = 16) -> torch.Tensor:
        import imageio
        
        reader = imageio.get_reader(video_path)
        frames = []
        for i, frame in enumerate(reader):
            if i >= num_frames:
                break
            frame = torch.from_numpy(frame).float() / 255.0 * 2 - 1
            frames.append(frame)
        reader.close()
        
        video = torch.stack(frames, dim=0)
        video = video.permute(3, 0, 1, 2).unsqueeze(0)
        
        return video

