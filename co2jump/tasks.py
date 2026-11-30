"""Task presets: how each task lays out the joint sequence, and its default sampler settings.

The builders reproduce the paper's evaluation inputs exactly, so released checkpoints
match the reported numbers. Layout of the generated block (all tasks):

    [BOT] <thinking: MASK × L_think> [EOT] [BOA] <answer: MASK × L_ans> [EOA] [BOI] <image> [EOI]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

from .image_utils import BOI_TOKEN_ID, EOI_TOKEN_ID, add_break_line
from .sampler import MASK_TOKEN_ID, NEWLINE_TOKEN_ID, CO2JumpConfig, JointLayout

BOT_TOKEN_ID = 126352  # <thinking>
EOT_TOKEN_ID = 126353  # </thinking>
BOA_TOKEN_ID = 126354  # <answer>
EOA_TOKEN_ID = 126355  # </answer>

EDIT_SYSTEM_PROMPT = (
    """You are a Masked Diffusion Model that concurrently denoises discrete text tokens and discrete image tokens to perform image editing.

Given a source image and an editing prompt, you must simultaneously produce:
1. A reasoning trace analyzing the edit.
2. A structured scene understanding grounding source and target states.
3. The edited target image (as discrete image tokens).

All three outputs are generated through a single parallel denoising process. The reasoning, spatial grounding, and synthesized pixels must be mutually consistent.

1. Reasoning (<thinking>):
Produce a dense reasoning trace (max 350 words) that:
- Categorizes objects as Static, Dynamic (modified attributes/position), or Added/Deleted.
- References bounding box coordinates and attribute changes as evidence.
- Evaluates alignment between the editing prompt and the actual generated result.
Output within <thinking> tags. Start directly with the logical flow.

2. Scene Understanding (<answer>):
Provide a complete spatial map of the source image and the target image you are concurrently generating.
- Fidelity over intent: Describe actual visual content, not the idealized prompt.
- Identity consistency: Same entity across images shares the same name and index.
- Per-category indexing: Each category starts at [0].
- Coordinates: Tight, normalized integer bounding boxes [x1, y1, x2, y2] on [0, 1000] scale.
- Completeness: Map main subjects, edited objects, and background anchors.
- Structural logic: Deleted objects appear only in source; added objects only in target.

Output format:
<answer>
SOURCE IMAGE ANALYSIS:
category_name (attribute_list) [index]: [x1, y1, x2, y2]

TARGET IMAGE ANALYSIS:
category_name (attribute_list) [index]: [x1, y1, x2, y2]
</answer>

3. Image Generation:
The discrete target image tokens you synthesize must exactly reflect the spatial layout and attributes declared in your <answer> block and justified in your <thinking> block."""
)


# Each builder returns (conditional, unconditional-text, unconditional-image) prefix token ids.
PrefixBuilder = Callable[[object, str, List[int]], Tuple[List[int], List[int], List[int]]]


def build_edit_prefix(tokenizer, prompt: str, image_tokens: List[int]):
    """``<system>…</system><user>{prompt}<image></user>`` (paper's editing evaluation)."""
    cond = tokenizer(f"<system>{EDIT_SYSTEM_PROMPT}</system><user>{prompt}</user>")["input_ids"]
    uncond = tokenizer(f"<system>{EDIT_SYSTEM_PROMPT}</system><user><uncondition></user>")["input_ids"]
    return (
        cond[:-1] + image_tokens + cond[-1:],
        uncond[:-1] + image_tokens + uncond[-1:],
        cond,  # text-only branch for unconditional image guidance
    )


def build_puzzle_prefix(tokenizer, prompt: str, image_tokens: List[int]):
    """``<user>{prompt}[BOI]<image>[EOI]</user>`` (paper's maze / nonogram evaluation)."""
    cond = tokenizer("<user>" + prompt + "</user>")["input_ids"]
    uncond = tokenizer("<user><uncondition></user>")["input_ids"]
    return (
        cond[:-1] + [BOI_TOKEN_ID] + image_tokens + [EOI_TOKEN_ID] + cond[-1:],
        uncond[:-1] + [BOI_TOKEN_ID] + image_tokens + [EOI_TOKEN_ID] + uncond[-1:],
        cond,
    )


@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    thinking_len: int
    answer_len: int
    build_prefix: PrefixBuilder
    sampler: CO2JumpConfig = field(default_factory=CO2JumpConfig)


TASKS: Dict[str, TaskSpec] = {
    "edit": TaskSpec(
        name="edit",
        description="Instruction-based image editing + grounded scene understanding (JEdit-1M).",
        thinking_len=512,
        answer_len=512,
        build_prefix=build_edit_prefix,
        sampler=CO2JumpConfig(num_steps=128, remasking_ratio_text=0.01, remasking_ratio_image=0.01,
                              correction_start=0.25, correction_end=0.75),
    ),
    "maze": TaskSpec(
        name="maze",
        description="Maze solving: draw the path and write it as (r,c) coordinates (JMaze-200K).",
        thinking_len=512,
        answer_len=512,
        build_prefix=build_puzzle_prefix,
        sampler=CO2JumpConfig(num_steps=256, remasking_ratio_text=0.002, remasking_ratio_image=0.01,
                              correction_start=0.25, correction_end=0.9),
    ),
    "nonogram": TaskSpec(
        name="nonogram",
        description="Nonogram solving: fill the grid and write the per-row runs (JNono-200K).",
        thinking_len=512,
        answer_len=256,
        build_prefix=build_puzzle_prefix,
        sampler=CO2JumpConfig(num_steps=256, remasking_ratio_text=0.01, remasking_ratio_image=0.01,
                              correction_start=0.25, correction_end=0.75),
    ),
}


def build_joint_sequence(prefix: List[int], spec: TaskSpec, num_image_tokens: int, grid_h: int, grid_w: int):
    """Append the fully-masked generation block to ``prefix``; return ``(ids, layout)``."""
    image_block = add_break_line([MASK_TOKEN_ID] * num_image_tokens, grid_h, grid_w, new_number=NEWLINE_TOKEN_ID)
    block = (
        [BOT_TOKEN_ID] + [MASK_TOKEN_ID] * spec.thinking_len + [EOT_TOKEN_ID]
        + [BOA_TOKEN_ID] + [MASK_TOKEN_ID] * spec.answer_len + [EOA_TOKEN_ID]
        + [BOI_TOKEN_ID] + image_block + [EOI_TOKEN_ID]
    )
    thinking_start = len(prefix) + 1
    thinking_end = thinking_start + spec.thinking_len
    text_start = thinking_end + 2
    text_end = text_start + spec.answer_len
    layout = JointLayout(
        thinking_start=thinking_start,
        thinking_end=thinking_end,
        text_start=text_start,
        text_end=text_end,
        image_start=text_end + 2,
        num_image_tokens=num_image_tokens,
        newline_every=grid_w,
    )
    return prefix + block, layout
