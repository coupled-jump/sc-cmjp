"""VQ-VAE tokenization helpers (Lumina-DiMOO MAGVIT-style VQ, 16x downsampling, 8192 codes)."""

from __future__ import annotations

import random
from typing import List, Tuple

import torch
from PIL import Image

from .sampler import NEWLINE_TOKEN_ID, TEXT_VOCAB_SIZE

BOI_TOKEN_ID = 126349  # <image>
EOI_TOKEN_ID = 126350  # </image>


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)


# --------------------------------------------------------------------------- cropping
def generate_crop_size_list(num_patches: int, patch_size: int, max_ratio: float = 4.0) -> List[Tuple[int, int]]:
    assert max_ratio >= 1.0
    crop_size_list, wp, hp = [], num_patches, 1
    while wp > 0:
        if max(wp, hp) / min(wp, hp) <= max_ratio:
            crop_size_list.append((wp * patch_size, hp * patch_size))
        if (hp + 1) * wp <= num_patches:
            hp += 1
        else:
            wp -= 1
    return crop_size_list


def center_crop(pil_image: Image.Image, crop_size: Tuple[int, int]) -> Image.Image:
    while pil_image.size[0] >= 2 * crop_size[0] and pil_image.size[1] >= 2 * crop_size[1]:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = max(crop_size[0] / pil_image.size[0], crop_size[1] / pil_image.size[1])
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    left = random.randint(0, pil_image.size[0] - crop_size[0])
    upper = random.randint(0, pil_image.size[1] - crop_size[1])
    return pil_image.crop(box=(left, upper, left + crop_size[0], upper + crop_size[1]))


def var_center_crop(pil_image: Image.Image, crop_size_list, random_top_k: int = 1) -> Image.Image:
    w, h = pil_image.size
    rem_percent = [min(cw / w, ch / h) / max(cw / w, ch / h) for cw, ch in crop_size_list]
    crop_size = random.choice(sorted(((x, y) for x, y in zip(rem_percent, crop_size_list)), reverse=True)[:random_top_k])[1]
    return center_crop(pil_image, crop_size)


def preprocess_image(image: Image.Image, height: int = 512, width: int = 512) -> Image.Image:
    """Resize + aspect-aware center crop exactly as in the paper's evaluation."""
    img = image.convert("RGB").resize((width, height), resample=Image.BICUBIC)
    return var_center_crop(img, crop_size_list=generate_crop_size_list((height // 32) ** 2, 32))


# --------------------------------------------------------------------------- VQ tokens
def add_break_line(sequence: list, H: int, W: int, new_number: int = 0) -> list:
    """Insert a newline token after every row of ``W`` image tokens."""
    out = []
    for i in range(H):
        out.extend(sequence[i * W:(i + 1) * W] + [new_number])
    return out


def calculate_vq_params(image_height: int, image_width: int, vae_scale: int = 16):
    """Return ``(num_tokens, newline_every, grid_h, grid_w)`` for an output image."""
    grid_h, grid_w = image_height // vae_scale, image_width // vae_scale
    return grid_h * grid_w, grid_w, grid_h, grid_w


def vae_scale_factor(vqvae) -> int:
    return 2 ** (len(vqvae.config.block_out_channels) - 1)


@torch.no_grad()
def encode_img_with_breaks(img: Image.Image, vqvae, vae_scale_factor: int = 16) -> List[int]:
    """Image → ``[BOI] codes(+newlines) [EOI]`` token ids (codes offset by the text vocab)."""
    from diffusers.image_processor import VaeImageProcessor

    processor = VaeImageProcessor(vae_scale_factor=vae_scale_factor, do_normalize=False)
    x = processor.preprocess(img.convert("RGB")).to(vqvae.device)
    latents = vqvae.encode(x).latents
    bsz, _, lat_h, lat_w = latents.shape
    quantized = vqvae.quantize(latents)[2][2] + TEXT_VOCAB_SIZE
    quantized = quantized.reshape(bsz, lat_h, lat_w).flatten().tolist()
    return [BOI_TOKEN_ID] + add_break_line(quantized, lat_h, lat_w, new_number=NEWLINE_TOKEN_ID) + [EOI_TOKEN_ID]


@torch.no_grad()
def decode_vq_to_image(vq_codes: torch.LongTensor, vqvae, image_height: int = 512, image_width: int = 512) -> Image.Image:
    """VQ codes ``[1, H/16 * W/16]`` in ``[0, 8192)`` → PIL image."""
    from diffusers.image_processor import VaeImageProcessor

    scale = vae_scale_factor(vqvae)
    lat_h, lat_w = image_height // scale, image_width // scale
    if vq_codes.shape[1] != lat_h * lat_w:
        raise ValueError(f"Expected {lat_h * lat_w} VQ codes for {image_height}x{image_width}, got {vq_codes.shape[1]}.")
    latents = vq_codes.view(vq_codes.shape[0], lat_h, lat_w).long()
    recon = vqvae.decode(
        latents, force_not_quantize=True, shape=(vq_codes.shape[0], lat_h, lat_w, vqvae.config.latent_channels)
    ).sample.clip(0, 1)
    return VaeImageProcessor(vae_scale_factor=scale, do_normalize=False).postprocess(recon.detach(), output_type="pil")[0]
