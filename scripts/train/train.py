"""Fine-tune Lumina-DiMOO for joint text + image generation (editing, maze, nonogram).

Launch with torchrun (see scripts/train/train.sh), e.g. one node / 8 GPUs:

    torchrun --nproc_per_node 8 scripts/train/train.py --task edit \
        --data_config configs/edit.yaml --init_from Alpha-VLLM/Lumina-DiMOO \
        --output_dir outputs/co2jump-edit --batch_size 8 --max_seq_len 4096 \
        --lr 2e-5 --min_lr 2e-5 --wd 0.1 --dropout 0.05 --clip_grad 4 \
        --data_parallel fsdp --precision bf16 --grad_precision fp32

Training sequence (one record of the pre-tokenized corpus):

    <user> prompt [BOI] source-image [EOI] </user>
    [BOT] thinking </thinking> <pad…>  [BOA] answer </answer> <pad…>  [BOI] target-image [EOI]

Text and image targets are masked with a *shared* timestep (cosine), and with
probability 0.3 one modality is masked heavily while the other stays visible
(asymmetric masking), which teaches the model cross-modal denoising.
"""

import math
import os
import pickle
import random
import sys
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from co2jump.model import LLaDAForMultiModalGeneration  # noqa: E402
from xllmx.data.item_processor import ItemProcessorBase  # noqa: E402
from xllmx.solvers.finetune import FinetuneSolverBase  # noqa: E402

MASK, PAD, NEWLINE = 126336, 126339, 126084
BOI, EOI, BOT, BOA = 126349, 126350, 126352, 126354
MAX_TEXT_ID, MAX_IMAGE_ID = 126355, 126356 + 8192 - 1


@dataclass(frozen=True)
class TaskFormat:
    instruction_max_len: int
    thinking_len: int
    answer_len: int
    strip_answer_tag: bool  # puzzle answers are stored as "<answer> … </answer>"


TASK_FORMATS = {
    "edit": TaskFormat(instruction_max_len=1024, thinking_len=512, answer_len=512, strip_answer_tag=False),
    "maze": TaskFormat(instruction_max_len=4096, thinking_len=512, answer_len=512, strip_answer_tag=True),
    "nonogram": TaskFormat(instruction_max_len=256, thinking_len=512, answer_len=256, strip_answer_tag=True),
}


def add_break_line(sequence, H, W, new_number=0):
    out = []
    for i in range(H):
        out.extend(sequence[i * W:(i + 1) * W] + [new_number])
    return out


def mask_codes(codes, mask=False, mask_ratio=None):
    """Mask a fraction of ``codes``; returns (masked codes, labels with -100 on visible tokens)."""
    if mask_ratio is None:
        r = random.uniform(0, 1)
        if len(codes) <= 5 and not mask:
            mask_ratio = 1.0
        else:
            mask_ratio = r + 0.05 if r < 0.05 else r  # linear schedule
    elif len(codes) <= 5 and not mask:
        mask_ratio = 1.0
    num_to_mask = int(len(codes) * mask_ratio)
    indices = random.sample(range(len(codes)), max(num_to_mask, 0))
    masked, labels = codes[:], [-100] * len(codes)
    for i in indices:
        labels[i] = codes[i]
        masked[i] = MASK
    return masked, labels


def _check_range(tokens, hi, what):
    if tokens and (max(tokens) > hi or min(tokens) < 0):
        print(f"[warn] {what} tokens out of range [0, {hi}] — clamping")
        return [min(max(t, 0), hi) for t in tokens]
    return tokens


class JointItemProcessor(ItemProcessorBase):
    def __init__(self, tokenizer, max_len, task="edit", use_shared_timestep=True, use_asymmetric_masking=True):
        super().__init__()
        self.tokenizer, self.max_len, self.fmt = tokenizer, max_len, TASK_FORMATS[task]
        self.use_shared_timestep = use_shared_timestep
        self.use_asymmetric_masking = use_asymmetric_masking

    def _tok(self, text, max_length):
        return self.tokenizer(text, truncation=True, max_length=max_length, padding=False,
                              return_tensors="pt").input_ids[0].tolist()

    @staticmethod
    def _load_image(path):
        with open(path, "rb") as f:
            pkl = pickle.load(f)
        assert pkl["height"] % 16 == 0 and pkl["width"] % 16 == 0
        # NB: the pre-tokenizer stores (w, h) as (height, width); this swap restores (h, w).
        return pkl["input_ids"], pkl["width"] // 16, pkl["height"] // 16

    def _process_image_only(self, item: dict):
        """Records without text targets fall back to plain image-to-image editing (as in Lumina-DiMOO)."""
        if np.random.rand() < 0.1:
            instruction = self._tok("<system>" + item["system_prompt"] + "</system><user><uncondition></user>", 1024)
        else:
            instruction = self._tok("<system>" + item["system_prompt"] + "</system><user>" + item["user_prompt"] + "</user>", 1024)
            src, h, w = self._load_image(item["user_image"])
            instruction = instruction[:-1] + [BOI] + add_break_line(src, h, w, new_number=NEWLINE) + [EOI] + instruction[-1:]
        tgt, h, w = self._load_image(item["answer_image"])
        shared = math.cos(random.uniform(0, 1) * math.pi / 2) if self.use_shared_timestep else None
        image_tokens, image_labels = mask_codes(tgt, mask_ratio=shared)
        tokens = instruction + [BOA, BOI] + add_break_line(image_tokens, h, w, new_number=NEWLINE) + [EOI, BOA + 1]
        labels = [-100] * (len(instruction) + 2) + add_break_line(image_labels, h, w, new_number=-100) + [-100, -100]
        return (tokens, labels, shared) if self.use_shared_timestep else (tokens, labels)

    def process_item(self, item: dict, training_mode=False):
        if not (item["user_image"] and item["answer_image"] and item["answer_text"] and item["answer_thinking"]):
            return self._process_image_only(item)
        fmt = self.fmt
        # ---- instruction (10% unconditional for classifier-free guidance) ----------------
        if np.random.rand() < 0.1:
            instruction = _check_range(self._tok("<user><uncondition></user>", fmt.instruction_max_len), MAX_TEXT_ID, "instruction")
        else:
            instruction = _check_range(self._tok("<user>" + item["user_prompt"] + "</user>", fmt.instruction_max_len), MAX_TEXT_ID, "instruction")
            src, h, w = self._load_image(item["user_image"])
            src = add_break_line(_check_range(src, MAX_IMAGE_ID, "source image"), h, w, new_number=NEWLINE)
            instruction = instruction[:-1] + [BOI] + src + [EOI] + instruction[-1:]
        instruction_label = [-100] * len(instruction)

        # ---- shared timestep + asymmetric masking ------------------------------------------
        tgt, h, w = self._load_image(item["answer_image"])
        tgt = _check_range(tgt, MAX_IMAGE_ID, "target image")
        shared = text_ratio = image_ratio = None
        if self.use_shared_timestep:
            shared = math.cos(random.uniform(0, 1) * math.pi / 2)
            text_ratio = image_ratio = shared
            if self.use_asymmetric_masking and random.random() < 0.3:
                heavy, light = random.uniform(0.8, 1.0), random.uniform(0.0, 0.3)
                text_ratio, image_ratio = (heavy, light) if random.random() < 0.5 else (light, heavy)

        image_tokens, image_labels = mask_codes(tgt, mask_ratio=image_ratio)
        image_tokens = add_break_line(image_tokens, h, w, new_number=NEWLINE)
        image_labels = add_break_line(image_labels, h, w, new_number=-100)

        thinking = [t for t in self._tok(item["answer_thinking"] + "</thinking>", fmt.thinking_len) if 0 <= t <= MAX_TEXT_ID]
        thinking, thinking_label = mask_codes(thinking, mask_ratio=text_ratio)
        answer_text = item["answer_text"].replace("<answer>", "") if fmt.strip_answer_tag else item["answer_text"] + "</answer>"
        answer = [t for t in self._tok(answer_text, fmt.answer_len) if 0 <= t <= MAX_TEXT_ID]
        answer, answer_label = mask_codes(answer, mask_ratio=text_ratio)

        pad_think, pad_think_label = mask_codes([PAD] * max(fmt.thinking_len - len(thinking), 0), mask=True, mask_ratio=text_ratio)
        pad_ans, pad_ans_label = mask_codes([PAD] * max(fmt.answer_len - len(answer), 0), mask=True, mask_ratio=text_ratio)

        tokens = instruction + [BOT] + thinking + pad_think + [BOA] + answer + pad_ans + [BOI] + image_tokens + [EOI]
        labels = (instruction_label + [-100] + thinking_label + pad_think_label + [-100] + answer_label
                  + pad_ans_label + [-100] + image_labels + [-100])
        return (tokens, labels, shared) if self.use_shared_timestep else (tokens, labels)

    def predict_item_token_length(self, item: dict) -> int:
        if "token" in item:
            return len(item["token"])
        if "len" in item:
            return item["len"]
        raise ValueError("record has neither 'token' nor 'len'")


class Solver(FinetuneSolverBase):
    @classmethod
    def get_args_parser(cls):
        parser = super().get_args_parser()
        parser.add_argument("--task", choices=list(TASK_FORMATS), default="edit", help="training data format")
        parser.add_argument("--max_seq_len", default=4096, type=int, help="max token length")
        parser.add_argument("--dropout", type=float, default=0.05)
        # Training objective switches. Defaults = paper setting (shared timestep + asymmetric masking).
        parser.add_argument("--no_shared_timestep", action="store_false", dest="use_shared_timestep",
                            help="mask text and image with independent timesteps")
        parser.add_argument("--no_asymmetric_masking", action="store_false", dest="use_asymmetric_masking",
                            help="disable asymmetric (heavy/light) cross-modal masking")
        # Experimental extras explored during the project (off in the paper).
        parser.add_argument("--grad_balance", action="store_true", dest="use_grad_balance",
                            help="[experimental] modality-balanced loss normalization")
        parser.add_argument("--infonce", action="store_true", dest="use_infonce",
                            help="[experimental] InfoNCE cross-modal consistency term")
        return parser

    def _model_func(self, init_from: str):
        tokenizer = AutoTokenizer.from_pretrained(init_from, trust_remote_code=True)
        model = LLaDAForMultiModalGeneration.from_pretrained(init_from, torch_dtype=torch.bfloat16, device_map="cpu")
        model.model.set_activation_checkpointing("whole_layer")
        return model, tokenizer

    def _item_processor_func(self, tokenizer=None, max_len=None) -> ItemProcessorBase:
        return JointItemProcessor(
            tokenizer, max_len, task=self.args.task,
            use_shared_timestep=self.args.use_shared_timestep,
            use_asymmetric_masking=self.args.use_asymmetric_masking,
        )

    def _make_and_save_starting_point(self, save_path: str) -> None:
        raise NotImplementedError("Pass --init_from (e.g. Alpha-VLLM/Lumina-DiMOO or a CO₂Jump checkpoint).")


if __name__ == "__main__":
    args = Solver.get_args_parser().parse_args()
    Solver(args).run()
