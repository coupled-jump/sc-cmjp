"""High-level API: one call → edited image + grounded understanding + reasoning, generated together.

    >>> from co2jump import CO2JumpPipeline
    >>> pipe = CO2JumpPipeline.from_pretrained("lmquan/SC-CMJP-Edit")
    >>> out = pipe("examples/hiker.jpg", "Add a person walking along the dirt path.", task="edit")
    >>> out.image.save("edited.png"); print(out.answer)
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import List, Optional, Union

import torch
from PIL import Image

from .image_utils import (
    calculate_vq_params,
    decode_vq_to_image,
    encode_img_with_breaks,
    preprocess_image,
    setup_seed,
    vae_scale_factor,
)
from .sampler import CO2JumpConfig, co2jump_sample
from .tasks import TASKS, build_joint_sequence
from .viz import concat_horizontal, draw_boxes, parse_scene_graph, render_text_panel, save_gif

DEFAULT_VQVAE = "Alpha-VLLM/Lumina-DiMOO"  # Apache-2.0; the released checkpoints also ship `vqvae/`


@dataclass
class CO2JumpResult:
    task: str
    prompt: str
    source: Image.Image  # the (cropped) input image
    image: Image.Image  # generated image
    answer: str  # structured understanding / solution text
    thinking: str  # reasoning trace
    frames: List[Image.Image] = field(default_factory=list, repr=False)  # trajectory (if recorded)

    @property
    def boxes(self):
        """Scene-graph boxes parsed from the model's own text (editing task)."""
        return parse_scene_graph(self.answer)

    def grounding_visualization(self) -> Image.Image:
        """Source and edited image side by side, each with the boxes the model wrote."""
        b = self.boxes
        return concat_horizontal([draw_boxes(self.source, b["source"]), draw_boxes(self.image, b["target"])])

    def save(self, out_dir: str, name: str = "sample", gif_fps: int = 12) -> None:
        os.makedirs(out_dir, exist_ok=True)
        self.image.save(os.path.join(out_dir, f"{name}.png"))
        concat_horizontal([self.source, self.image]).save(os.path.join(out_dir, f"{name}_concat.png"))
        # Same text format as the paper's evaluation (consumed by scripts/eval/judge_*.py).
        with open(os.path.join(out_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
            if self.task == "edit":
                f.write(f"{self.thinking}\n{self.answer}\n")
            else:
                f.write(f"<thinking>\n{self.thinking}\n</thinking>\n<answer>\n{self.answer}\n</answer>\n")
        if self.task == "edit" and (self.boxes["source"] or self.boxes["target"]):
            self.grounding_visualization().save(os.path.join(out_dir, f"{name}_grounding.png"))
        if self.frames:
            save_gif(self.frames, os.path.join(out_dir, f"{name}_trajectory.gif"), fps=gif_fps)


class CO2JumpPipeline:
    def __init__(self, model, tokenizer, vqvae, device: Union[str, torch.device]):
        self.model, self.tokenizer, self.vqvae, self.device = model, tokenizer, vqvae, torch.device(device)
        self.vae_scale = vae_scale_factor(vqvae)
        cfg = model.config
        self.text_vocab_size = getattr(cfg, "text_vocab_size", 126356)
        self.codebook_size = getattr(cfg, "codebook_size", 8192)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str,
        vqvae: Optional[str] = None,
        device: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "CO2JumpPipeline":
        """Load a CO₂Jump / Lumina-DiMOO checkpoint (local folder or 🤗 Hub id)."""
        from diffusers import VQModel
        from transformers import AutoTokenizer

        from .model import LLaDAForMultiModalGeneration

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
        if str(device).startswith("cuda"):  # shard across visible GPUs if one is not enough
            model = LLaDAForMultiModalGeneration.from_pretrained(checkpoint, torch_dtype=torch_dtype, device_map="auto")
        else:
            model = LLaDAForMultiModalGeneration.from_pretrained(checkpoint, torch_dtype=torch_dtype).to(device)
        model.eval()
        vq = None
        for source in [s for s in (vqvae, checkpoint, DEFAULT_VQVAE) if s]:
            try:
                vq = VQModel.from_pretrained(source, subfolder="vqvae")
                break
            except Exception:  # checkpoint without a vqvae/ subfolder → fall back
                continue
        if vq is None:
            raise FileNotFoundError("Could not load the VQ-VAE; pass `vqvae=` (e.g. Alpha-VLLM/Lumina-DiMOO).")
        return cls(model, tokenizer, vq.to(device).eval(), device)

    @torch.no_grad()
    def __call__(
        self,
        image: Union[str, Image.Image],
        prompt: str,
        task: str = "edit",
        config: Optional[CO2JumpConfig] = None,
        seed: int = 42,
        height: int = 512,
        width: int = 512,
        record_trajectory: bool = False,
        progress: bool = True,
        **overrides,
    ) -> CO2JumpResult:
        """Run concurrent text + image generation.

        Args:
            task: ``"edit"``, ``"maze"`` or ``"nonogram"`` (selects prompt format + defaults).
            config: full :class:`CO2JumpConfig`; otherwise the task preset is used and any
                ``**overrides`` (e.g. ``num_steps=64``) are applied on top of it.
            record_trajectory: keep a text|image frame per step (for GIFs).
        """
        if task not in TASKS:
            raise ValueError(f"Unknown task '{task}'. Available: {list(TASKS)}")
        spec = TASKS[task]
        config = config or dataclasses.replace(spec.sampler, **overrides)
        if seed:
            setup_seed(seed)

        if isinstance(image, str):
            image = Image.open(image)
        source = preprocess_image(image, height, width)
        image_tokens = encode_img_with_breaks(source, self.vqvae, self.vae_scale)
        cond, uncond_text, uncond_image = spec.build_prefix(self.tokenizer, prompt, image_tokens)

        num_tokens, _, grid_h, grid_w = calculate_vq_params(height, width, self.vae_scale)
        ids, layout = build_joint_sequence(cond, spec, num_tokens, grid_h, grid_w)
        as_tensor = lambda x: torch.tensor(x, device=self.device).unsqueeze(0)

        frames: List[Image.Image] = []

        def on_step(payload):
            vq = torch.tensor(payload["image_vq_tokens"], device=self.device).unsqueeze(0)
            img = decode_vq_to_image(vq, self.vqvae, height, width)
            panel = render_text_panel(payload["text"], payload["step"], width=max(1024, width), height=height)
            frames.append(concat_horizontal([panel, img]))

        out = co2jump_sample(
            self.model,
            as_tensor(ids),
            layout,
            config,
            uncond_text_ids=as_tensor(uncond_text),
            uncond_image_ids=as_tensor(uncond_image),
            tokenizer=self.tokenizer,
            generator=torch.Generator(self.device).manual_seed(seed),
            step_callback=on_step if record_trajectory else None,
            text_vocab_size=self.text_vocab_size,
            codebook_size=self.codebook_size,
            progress=progress,
        )
        vq = torch.tensor(out.image_tokens, dtype=torch.long, device=self.device).unsqueeze(0)
        generated = decode_vq_to_image(vq, self.vqvae, height, width)
        return CO2JumpResult(task, prompt, source, generated, out.answer, out.thinking, frames)


def config_to_json(config: CO2JumpConfig) -> str:
    return json.dumps(dataclasses.asdict(config), indent=2)
