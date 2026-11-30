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
from .viz import Trajectory, TrajectoryRenderer, concat_horizontal, draw_boxes, parse_scene_graph, save_gif, save_mp4

DEFAULT_VQVAE = "Alpha-VLLM/Lumina-DiMOO"  # Apache-2.0; the released checkpoints also ship `vqvae/`


@dataclass
class CO2JumpResult:
    task: str
    prompt: str
    source: Image.Image  # the (cropped) input image
    image: Image.Image  # generated image
    answer: str  # structured understanding / solution text
    thinking: str  # reasoning trace
    trajectory: Optional[Trajectory] = field(default=None, repr=False)  # per-step states (if recorded)
    tokenizer: object = field(default=None, repr=False)

    @property
    def boxes(self):
        """Scene-graph boxes parsed from the model's own text (editing task)."""
        return parse_scene_graph(self.answer)

    def grounding_visualization(self) -> Image.Image:
        """Source and edited image side by side, each with the boxes the model wrote."""
        b = self.boxes
        return concat_horizontal([draw_boxes(self.source, b["source"]), draw_boxes(self.image, b["target"])])

    def render_trajectory(self, max_frames: int = 72):
        """Poster-style frames (input | thinking + answer | output) and their durations in ms."""
        if self.trajectory is None:
            raise ValueError("Call the pipeline with record_trajectory=True.")
        return TrajectoryRenderer(self.trajectory, self.source, self.tokenizer).frames(max_frames=max_frames)

    def save(self, out_dir: str, name: str = "sample", save_trajectory_data: bool = False) -> None:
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
        if self.trajectory is not None:
            frames, durs = self.render_trajectory()
            save_gif(frames, os.path.join(out_dir, f"{name}_trajectory.gif"), durs, width=1280)
            save_mp4(frames, os.path.join(out_dir, f"{name}_trajectory.mp4"), durs)  # needs ffmpeg
            if save_trajectory_data:  # raw states → re-render later with scripts/render_trajectory.py
                self.trajectory.save(os.path.join(out_dir, f"{name}_trajectory"), self.source,
                                     extra={"answer": self.answer, "thinking": self.thinking})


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

        traj = None
        if record_trajectory:
            traj = Trajectory(task=task, prompt=prompt, num_steps=config.num_steps,
                              thinking_len=layout.thinking_end - layout.thinking_start,
                              answer_offset=layout.text_start - layout.thinking_start,
                              answer_len=layout.text_end - layout.text_start,
                              correction_window=(config.correction_start, config.correction_end) if config.self_correction else (0.0, 0.0),
                              grid=(grid_h, grid_w))

        def on_step(payload):
            vq = torch.tensor(payload["image_vq_tokens"], device=self.device).unsqueeze(0)
            img = decode_vq_to_image(vq, self.vqvae, height, width)
            traj.append(payload["step"], payload["text_ids"], payload["image_masked"], img)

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
            step_callback_wants_text=False,
            text_vocab_size=self.text_vocab_size,
            codebook_size=self.codebook_size,
            progress=progress,
        )
        vq = torch.tensor(out.image_tokens, dtype=torch.long, device=self.device).unsqueeze(0)
        generated = decode_vq_to_image(vq, self.vqvae, height, width)
        return CO2JumpResult(task, prompt, source, generated, out.answer, out.thinking, traj, self.tokenizer)


def config_to_json(config: CO2JumpConfig) -> str:
    return json.dumps(dataclasses.asdict(config), indent=2)
