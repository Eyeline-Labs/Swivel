import os
from contextlib import contextmanager

import numpy as np
import torch
from safetensors.torch import load_file
from tqdm import tqdm

from .models.dit import A14B, WanModel
from .models.t5 import HuggingfaceTokenizer, WanTextEncoder
from .models.vae import WanVideoVAE

SWITCH_T = 900


@contextmanager
def _params_on_meta():
    old = torch.nn.Module.register_parameter

    def register(module, name, param):
        old(module, name, param)
        if param is not None:
            p = module._parameters[name]
            module._parameters[name] = type(p)(p.to("meta"), requires_grad=p.requires_grad)

    torch.nn.Module.register_parameter = register
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = old


def _load(module, state_dict, dtype, ignore=()):
    sd = {k: v.to(dtype) for k, v in state_dict.items() if not k.startswith(ignore)}
    missing, unexpected = module.load_state_dict(sd, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"checkpoint mismatch: missing {missing[:3]}, unexpected {unexpected[:3]}")
    return module.eval().requires_grad_(False)


def load_dit(path, dtype=torch.bfloat16):
    sd = load_file(path)
    sd = {k[4:] if k.startswith("dit.") else k: v for k, v in sd.items()}
    with _params_on_meta():
        dit = WanModel(**A14B)
    return _load(dit, sd, dtype, ignore=("ref_conv.",))


def pack_hole_mask(mask, h, w):
    m = 1.0 - mask.float()
    T = m.shape[0]
    if (T - 1) % 4:
        raise ValueError("the frame count must be 4k + 1")
    m = torch.nn.functional.interpolate(m[None], size=(h, w), mode="nearest")
    m = torch.cat([torch.repeat_interleave(m[:, 0:1], repeats=4, dim=1), m[:, 1:]], dim=1)
    return m.view(1, m.shape[1] // 4, 4, h, w).transpose(1, 2)


class Swivel:
    def __init__(self, dit_high, dit_low, text_encoder, tokenizer, vae,
                 device="cuda", dtype=torch.bfloat16, offload=True):
        self.dit_high, self.dit_low = dit_high, dit_low
        self.text_encoder, self.tokenizer, self.vae = text_encoder, tokenizer, vae
        self.device, self.dtype, self.offload = torch.device(device), dtype, offload
        park = "cpu" if offload else self.device
        for m in (dit_high, dit_low, text_encoder):
            m.to(park)
        vae.to(self.device)

    @classmethod
    def from_pretrained(cls, ckpt, wan, device="cuda", offload=True, dtype=torch.bfloat16):
        high = load_dit(os.path.join(ckpt, "swivel_high_noise.safetensors"), dtype)
        low = load_dit(os.path.join(ckpt, "swivel_low_noise.safetensors"), dtype)
        with _params_on_meta():
            t5 = WanTextEncoder()
        t5 = _load(t5, torch.load(os.path.join(wan, "models_t5_umt5-xxl-enc-bf16.pth"),
                                  map_location="cpu", weights_only=True, mmap=True), dtype)
        with _params_on_meta():
            vae = WanVideoVAE()
        sd = torch.load(os.path.join(wan, "Wan2.1_VAE.pth"), map_location="cpu", weights_only=True)
        vae.model = _load(vae.model, sd.get("model_state", sd), dtype)
        tok = HuggingfaceTokenizer(os.path.join(wan, "google", "umt5-xxl"), seq_len=512,
                                   clean="whitespace")
        return cls(high, low, t5, tok, vae, device=device, dtype=dtype, offload=offload)

    def _on(self, model):
        if self.offload:
            model.to(self.device)
        return model

    def _off(self, model):
        if self.offload:
            model.to("cpu")
            torch.cuda.empty_cache()

    def encode_prompt(self, prompt):
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids, mask = ids.to(self.device), mask.to(self.device)
        emb = self._on(self.text_encoder)(ids, mask)
        emb[:, int(mask.gt(0).sum()):] = 0
        return emb

    def encode_video(self, frames, tiled):
        x = torch.from_numpy(np.ascontiguousarray(frames).astype(np.float32))
        x = x.to(dtype=self.dtype, device=self.device) * (2 / 255) - 1
        x = x.permute(3, 0, 1, 2)[None]
        z = self.vae.encode(x, device=self.device, tiled=tiled,
                            tile_size=(30, 52), tile_stride=(15, 26))
        return z.to(dtype=self.dtype, device=self.device)

    @torch.no_grad()
    def __call__(self, prompt, control, masked, mask, *, seed=0, steps=30, cfg=1.0,
                 negative_prompt="", shift=5.0, vae_tiling=False, progress=True):
        T, H, W = mask.shape
        if not (len(control) == len(masked) == T) or (T - 1) % 4 or H % 16 or W % 16:
            raise ValueError("need T = 4k + 1 frames and H, W divisible by 16 for all inputs")

        gen = torch.Generator("cpu").manual_seed(seed)
        noise = torch.randn((1, 16, (T - 1) // 4 + 1, H // 8, W // 8), generator=gen,
                            dtype=torch.float32)
        latents = noise.to(dtype=self.dtype, device=self.device)

        context = self.encode_prompt(prompt)
        context_neg = self.encode_prompt(negative_prompt) if cfg != 1.0 else None
        self._off(self.text_encoder)

        y = torch.cat([self.encode_video(control, vae_tiling),
                       pack_hole_mask(torch.as_tensor(mask), H // 8, W // 8).to(self.device, self.dtype),
                       self.encode_video(masked, vae_tiling)], dim=1)

        sigmas = torch.linspace(1.0, 0.0, steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * 1000

        dit = self._on(self.dit_high)
        for i in tqdm(range(steps), disable=not progress):
            if timesteps[i].item() < SWITCH_T and dit is self.dit_high:
                self._off(self.dit_high)
                dit = self._on(self.dit_low)
            t = timesteps[i].unsqueeze(0).to(dtype=self.dtype, device=self.device)
            pred = dit(latents, t, context, y)
            if cfg != 1.0:
                pred_neg = dit(latents, t, context_neg, y)
                pred = pred_neg + cfg * (pred - pred_neg)
            sigma_next = sigmas[i + 1] if i + 1 < steps else 0
            latents = latents + pred * (sigma_next - sigmas[i])
        self._off(dit)

        video = self.vae.decode(latents, device=self.device, tiled=vae_tiling,
                                tile_size=(30, 52), tile_stride=(15, 26))[0]
        video = ((video.permute(1, 2, 3, 0) + 1) * (255 / 2)).clip(0, 255)
        return video.to(device="cpu", dtype=torch.uint8).numpy()
