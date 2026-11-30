"""CO₂Jump: the Self-Correcting Coupled Jump sampler (SC-CMJP, NeurIPS 2026).

Concurrent text + image generation with a frozen masked-diffusion MLLM.
One forward pass per denoising step (plus optional CFG passes):

  1. Self-confidence. Sample every masked position (Gumbel-max) and score it by
     the model's probability of the sampled token, ``SelfConf = p(x̂)``.
  2. Couple (image side only, chain rule of Eq. 4). Image positions read the text
     self-confidence through cross-modal attention on final-layer hidden states:
         CrossSignal_ℓ = Σ_j softmax(H_img H_txtᵀ / √D + B)_ℓj · SelfConf_txt,j
  3. Entropy gate.  λ = H̄_img / (H̄_img + H̄_txt + ε)
         Score_img = (1 - λ) · Rank(SelfConf_img) + λ · Rank(CrossSignal)
         Score_txt = Rank(SelfConf_txt)
  4. Death jump (self-correction). Inside the correction window, remask the
     ⌊σ_t · U_t⌋ committed tokens with the lowest score (σ_t ≤ (1-α_s)/α_t).
  5. Birth jump. Reveal the highest-score masked tokens: the schedule's quota plus
     the ReMDM compensation ⌊σ_t α_t / (1-α_t) · M_t⌋.

This module is a faithful, dependency-free re-implementation of the sampler used
for every number in the paper (verified token-for-token against the research code).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

# Lumina-DiMOO vocabulary layout.
MASK_TOKEN_ID = 126336
NEWLINE_TOKEN_ID = 126084
TEXT_VOCAB_SIZE = 126356  # image VQ code `c` is token `c + TEXT_VOCAB_SIZE`
CODEBOOK_SIZE = 8192
VIZ_MASK_CODE = 5442  # a grey VQ code, used to draw still-masked image cells


# --------------------------------------------------------------------------- schedules
def cosine_schedule(t: torch.Tensor) -> torch.Tensor:
    """Mask ratio 1 - α_t at time t ∈ [0, 1] (t = fraction of steps completed)."""
    return torch.cos(t * math.pi / 2)


def linear_schedule(t: torch.Tensor) -> torch.Tensor:
    return 1.0 - t


def sqrt_schedule(t: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(1.0 - t)


def cosine_square_schedule(t: torch.Tensor) -> torch.Tensor:
    return torch.cos(t * math.pi / 2) ** 2


SCHEDULES: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "cosine": cosine_schedule,
    "linear": linear_schedule,
    "sqrt": sqrt_schedule,
    "cosine_square": cosine_square_schedule,
}


# --------------------------------------------------------------------------- config
@dataclass
class CO2JumpConfig:
    """Sampling hyper-parameters. Defaults reproduce the paper's image-editing setting."""

    num_steps: int = 256
    schedule: str = "cosine"

    # Sampling
    text_temperature: float = 0.0  # 0 = greedy text
    image_temperature: float = 1.0
    image_sampling: str = "gumbel"  # "gumbel" | "multinomial"

    # Classifier-free guidance (scale <= 1 disables a term)
    cfg_text: float = 0.0
    cfg_image: float = 4.0  # text-conditional image guidance
    cfg_image_uncond: float = 2.0  # additional unconditional image guidance

    # Cross-modal coupling (Eqs. 6-9). False = image scored by SelfConf only.
    coupling: bool = True
    masked_text_weight: float = 1.0  # attention weight on still-masked text keys (mask-aware bias)

    # Self-correction via remasking (death jump)
    self_correction: bool = True
    remasking_ratio_text: float = 0.01  # σ for text tokens
    remasking_ratio_image: float = 0.01  # σ for image tokens
    correction_start: float = 0.25  # σ_t > 0 only for t ∈ [start, end)
    correction_end: float = 0.75

    def __post_init__(self):
        if self.schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule '{self.schedule}'. Choose from {list(SCHEDULES)}.")
        if self.image_sampling not in ("gumbel", "multinomial"):
            raise ValueError("image_sampling must be 'gumbel' or 'multinomial'.")


@dataclass
class JointLayout:
    """Where the generated regions live in the joint token sequence.

    ``[BOT] thinking... [EOT] [BOA] answer... [EOA] [BOI] image (with newlines) [EOI]``
    The text region scored by the sampler is ``[thinking_start, text_end)``.
    """

    thinking_start: int
    thinking_end: int
    text_start: int  # first answer token
    text_end: int
    image_start: int
    num_image_tokens: int  # VQ tokens, excluding newlines
    newline_every: int  # VQ tokens per row


@dataclass
class CO2JumpOutput:
    image_tokens: List[int]  # VQ codes in [0, codebook_size)
    answer: str  # decoded structured answer (scene graph / path / grid)
    thinking: str  # decoded reasoning trace
    token_ids: torch.LongTensor = field(repr=False)  # final joint sequence


# --------------------------------------------------------------------------- helpers
def add_gumbel_noise(logits: torch.Tensor, temperature: float, generator=None) -> torch.Tensor:
    if temperature == 0:
        return logits
    if generator is not None:
        uniform = torch.rand(logits.shape, dtype=logits.dtype, device=logits.device, generator=generator)
    else:
        uniform = torch.rand_like(logits)
    gumbel = -torch.log(-torch.log(uniform + 1e-10) + 1e-10)
    return logits + temperature * gumbel


def apply_cfg(cond: torch.Tensor, uncond: Optional[torch.Tensor], scale: float) -> torch.Tensor:
    if uncond is None or scale <= 1.0:
        return cond
    return uncond + scale * (cond - uncond)


def percentile_rank(x: torch.Tensor) -> torch.Tensor:
    """Shared percentile-rank space (§3.3): map scores to [0, 1] by rank."""
    flat = x.flatten()
    ranks = torch.argsort(torch.argsort(flat)).float()
    return (ranks / (ranks.numel() - 1 + 1e-8)).view(x.shape)


def entropy(probs: torch.Tensor) -> torch.Tensor:
    return -(probs * torch.log(probs + 1e-10)).sum(dim=-1)


def decode_with_masks(tokenizer, token_ids: torch.Tensor, mask_str: str = "<MASK>") -> str:
    parts = []
    for t in token_ids.detach().cpu().tolist():
        if t == MASK_TOKEN_ID:
            parts.append(mask_str)
        elif tokenizer is None:
            parts.append(f" {t}")
        else:
            parts.append(tokenizer.decode([t], skip_special_tokens=True, clean_up_tokenization_spaces=False))
    return "".join(parts).strip()


def _unmask_schedule(total_masked: int, num_steps: int, schedule_fn) -> List[int]:
    """Base birth quota per step so that the masked count follows the noise schedule."""
    quota, remaining = [], total_masked
    for step in range(num_steps):
        t = (step + 1) / num_steps
        target_remaining = int(total_masked * schedule_fn(torch.tensor(t)).item())
        n = max(0, remaining - target_remaining)
        quota.append(n)
        remaining -= n
    return quota


# --------------------------------------------------------------------------- sampler
@torch.no_grad()
def co2jump_sample(
    model,
    input_ids: torch.LongTensor,
    layout: JointLayout,
    config: Optional[CO2JumpConfig] = None,
    *,
    uncond_text_ids: Optional[torch.LongTensor] = None,
    uncond_image_ids: Optional[torch.LongTensor] = None,
    tokenizer=None,
    generator: Optional[torch.Generator] = None,
    step_callback: Optional[Callable[[dict], None]] = None,
    step_callback_wants_text: bool = True,
    text_vocab_size: int = TEXT_VOCAB_SIZE,
    codebook_size: int = CODEBOOK_SIZE,
    progress: bool = True,
) -> CO2JumpOutput:
    """Jointly denoise the text and image regions of ``input_ids`` with CO₂Jump.

    Args:
        model: ``LLaDAForMultiModalGeneration`` (any masked-diffusion MLLM exposing
            ``model(ids, infer=True)`` → ``.logits`` and ``.hidden_states``).
        input_ids: ``[1, L]`` joint sequence; positions to generate hold ``MASK_TOKEN_ID``.
        layout: region boundaries (see :class:`JointLayout`).
        uncond_text_ids / uncond_image_ids: prefixes for classifier-free guidance.
        step_callback: called after every step with ``{"step", "num_steps", "text", "text_ids",
            "image_vq_tokens", "image_masked"}`` (used to render trajectories).
    """
    config = config or CO2JumpConfig()
    if input_ids.shape[0] != 1:
        raise ValueError("co2jump_sample currently supports batch size 1.")
    device = input_ids.device
    schedule_fn = SCHEDULES[config.schedule]
    ids = input_ids.clone()

    t0, t1 = layout.thinking_start, layout.text_end  # text region scored by the sampler
    text_len = t1 - t0
    image_end = layout.image_start + layout.num_image_tokens + layout.num_image_tokens // layout.newline_every
    image_positions = [p for p in range(layout.image_start, image_end) if ids[0, p] != NEWLINE_TOKEN_ID]
    assert len(image_positions) == layout.num_image_tokens, (
        f"expected {layout.num_image_tokens} VQ positions, found {len(image_positions)}"
    )
    img_pos = torch.tensor(image_positions, device=device)
    n_img = len(image_positions)

    text_quota = _unmask_schedule(int((ids[0, t0:t1] == MASK_TOKEN_ID).sum()), config.num_steps, schedule_fn)
    image_quota = _unmask_schedule(int((ids[0, img_pos] == MASK_TOKEN_ID).sum()), config.num_steps, schedule_fn)

    def masks():
        return ids[:, t0:t1] == MASK_TOKEN_ID, ids[:, img_pos] == MASK_TOKEN_ID

    def forward_logits(seq):
        out = model(seq, infer=True, use_cache=False)
        return out.logits, out.hidden_states[-1]

    def with_prefix(prefix):
        seq = ids.clone()
        n = min(prefix.shape[1], seq.shape[1])
        seq[:, :n] = prefix[:, :n].to(device)
        return seq

    def guided_logits():
        logits, hidden = forward_logits(ids)
        text_logits = logits[:, t0:t1, :text_vocab_size]
        image_logits = logits[:, img_pos, text_vocab_size : text_vocab_size + codebook_size]
        text_uncond = image_uncond_text = image_uncond_full = None
        if (config.cfg_text > 1.0 or config.cfg_image > 1.0) and uncond_text_ids is not None:
            u = model(with_prefix(uncond_text_ids), infer=True, use_cache=False).logits
            if config.cfg_text > 1.0:
                text_uncond = u[:, t0:t1, :text_vocab_size]
            if config.cfg_image > 1.0:
                image_uncond_text = u[:, img_pos, text_vocab_size : text_vocab_size + codebook_size]
        if config.cfg_image_uncond > 1.0 and uncond_image_ids is not None:
            u = model(with_prefix(uncond_image_ids), infer=True, use_cache=False).logits
            image_uncond_full = u[:, img_pos, text_vocab_size : text_vocab_size + codebook_size]
        text_logits = apply_cfg(text_logits, text_uncond, config.cfg_text)
        image_logits = apply_cfg(image_logits, image_uncond_text, config.cfg_image)
        image_logits = apply_cfg(image_logits, image_uncond_full, config.cfg_image_uncond)
        return text_logits, image_logits, hidden[:, t0:t1, :], hidden[:, img_pos, :]

    def emit(step):
        if step_callback is None:
            return
        img_masked = ids[0, img_pos] == MASK_TOKEN_ID
        codes = (ids[0, img_pos] - text_vocab_size).clamp(0, codebook_size - 1)
        vq = torch.where(img_masked, torch.full_like(codes, VIZ_MASK_CODE), codes)
        step_callback({
            "step": step,
            "num_steps": config.num_steps,
            "text": decode_with_masks(tokenizer, ids[0, t0:t1]) if step_callback_wants_text else None,
            "text_ids": ids[0, t0:t1].tolist(),  # raw ids of [thinking_start, text_end); MASK_TOKEN_ID = masked
            "image_vq_tokens": vq.tolist(),  # masked positions hold VIZ_MASK_CODE (for decoding)
            "image_masked": img_masked.tolist(),
        })

    emit(0)
    image_samples = None
    for step in tqdm(range(config.num_steps), desc="CO₂Jump", disable=not progress):
        text_mask, image_mask = masks()
        text_masked_pre, image_masked_pre = int(text_mask.sum()), int(image_mask.sum())

        # ---- one forward pass: logits + final-layer hidden states ---------------------------
        text_logits, image_logits, text_hidden, image_hidden = guided_logits()

        # ---- sample candidates (Gumbel-max) ---------------------------------------------------
        text_samples = add_gumbel_noise(text_logits, config.text_temperature, generator).argmax(dim=-1)
        if config.image_temperature == 0:
            image_samples = image_logits.argmax(dim=-1)
        elif config.image_sampling == "gumbel":
            image_samples = add_gumbel_noise(image_logits, config.image_temperature, generator).argmax(dim=-1)
        else:
            probs_t = F.softmax(image_logits / config.image_temperature, dim=-1)
            image_samples = torch.multinomial(probs_t.view(-1, codebook_size), 1, generator=generator).view(1, n_img)

        # ---- self-confidence p(x̂) and per-modality entropy -----------------------------------
        text_probs = F.softmax(text_logits.float(), dim=-1)
        image_probs = F.softmax(image_logits.float(), dim=-1)
        text_self = text_probs.gather(-1, text_samples.unsqueeze(-1).long()).squeeze(-1)
        image_self = image_probs.gather(-1, image_samples.unsqueeze(-1).long()).squeeze(-1)

        # ---- coupled confidence (asymmetric: text → image) -----------------------------------
        text_score = percentile_rank(text_self)
        if config.coupling:
            scale = 1.0 / math.sqrt(text_hidden.shape[-1])
            sim = torch.bmm(text_hidden, image_hidden.transpose(1, 2)).to(torch.float32) * scale  # [1,T,I]
            key_weight = (~text_mask).float() + config.masked_text_weight * text_mask.float()
            attn = F.softmax(sim.transpose(1, 2) + torch.log(key_weight + 1e-10).unsqueeze(1), dim=-1)  # [1,I,T]
            cross_signal = torch.bmm(attn, text_self.unsqueeze(-1)).squeeze(-1)  # [1,I]

            h_txt, h_img = entropy(text_probs).mean(), entropy(image_probs).mean()
            gate = h_img / (h_img + h_txt + 1e-8)
            lam = torch.where(text_mask.any() & image_mask.any(), gate, torch.zeros_like(gate))
            image_score = (1 - lam) * percentile_rank(image_self) + lam * percentile_rank(cross_signal)
        else:
            image_score = percentile_rank(image_self)

        # ---- σ_t inside the correction window, clamped by the ReMDM constraint ----------------
        t = (step + 1) / config.num_steps
        mask_ratio_t = schedule_fn(torch.tensor(t)).item()  # 1 - α_t
        alpha_t = 1.0 - mask_ratio_t
        alpha_s = 1.0 - schedule_fn(torch.tensor(min((step + 2) / config.num_steps, 1.0))).item()
        sigma_txt = sigma_img = 0.0
        if config.self_correction and mask_ratio_t > 1e-8:
            in_window = config.correction_start <= t < config.correction_end
            sigma_txt = config.remasking_ratio_text if in_window else 0.0
            sigma_img = config.remasking_ratio_image if in_window else 0.0
            if alpha_t > 1e-8:
                sigma_txt = min(sigma_txt, (1.0 - alpha_s) / alpha_t)
                sigma_img = min(sigma_img, (1.0 - alpha_s) / alpha_t)
            sigma_txt, sigma_img = max(sigma_txt, 0.0), max(sigma_img, 0.0)

        # ---- death jump: remask the lowest-score committed tokens -----------------------------
        if sigma_txt > 0 or sigma_img > 0:
            n_txt = int((text_len - text_masked_pre) * sigma_txt)
            n_img_remask = int((n_img - image_masked_pre) * sigma_img)
            k = min(n_txt, int((~text_mask).sum()))
            if k > 0:
                cand = torch.where(~text_mask, text_score, torch.tensor(float("inf"), device=device))
                idx = torch.topk(cand[0], k=k, largest=False).indices
                ids[0, t0 + idx] = MASK_TOKEN_ID
            k = min(n_img_remask, int((~image_mask).sum()))
            if k > 0:
                cand = torch.where(~image_mask, image_score, torch.tensor(float("inf"), device=device))
                idx = torch.topk(cand[0], k=k, largest=False).indices
                ids[0, img_pos[idx]] = MASK_TOKEN_ID
            text_mask, image_mask = masks()

        # ---- birth jump: reveal the highest-score masked tokens -------------------------------
        extra_txt = extra_img = 0
        if (sigma_txt > 0 or sigma_img > 0) and mask_ratio_t > 1e-8:
            extra_txt = int(sigma_txt * alpha_t / mask_ratio_t * text_masked_pre)
            extra_img = int(sigma_img * alpha_t / mask_ratio_t * image_masked_pre)

        k = min(text_quota[step] + extra_txt, int(text_mask.sum()))
        if k > 0:
            cand = torch.where(text_mask, text_score, torch.tensor(float("-inf"), device=device))
            idx = torch.topk(cand[0], k=k, largest=True).indices
            ids[0, t0 + idx] = text_samples[0, idx]
        k = min(image_quota[step] + extra_img, int(image_mask.sum()))
        if k > 0:
            cand = torch.where(image_mask, image_score, torch.tensor(float("-inf"), device=device))
            idx = torch.topk(cand[0], k=k, largest=True).indices
            ids[0, img_pos[idx]] = image_samples[0, idx] + text_vocab_size

        emit(step + 1)

    # ---- read out the joint sample ---------------------------------------------------------
    def read_text(a, b):
        toks = [t for t in ids[0, a:b].tolist() if t != MASK_TOKEN_ID]
        return tokenizer.decode(toks, skip_special_tokens=True) if tokenizer is not None else str(toks)

    final = ids[0, img_pos]
    still_masked = final == MASK_TOKEN_ID
    fallback = image_samples[0] + text_vocab_size if image_samples is not None else final
    vq = torch.where(still_masked, fallback, final) - text_vocab_size
    return CO2JumpOutput(
        image_tokens=vq.clamp(0, codebook_size - 1).tolist(),
        answer=read_text(layout.text_start, layout.text_end),
        thinking=read_text(layout.thinking_start, layout.thinking_end),
        token_ids=ids,
    )
