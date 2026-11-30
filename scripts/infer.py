#!/usr/bin/env python
"""Concurrent image editing + understanding (or maze / nonogram solving) with CO₂Jump.

Examples
--------
# Edit an image; the model also writes a grounded scene graph and a reasoning trace.
python scripts/infer.py --task edit --image examples/edit/hiker.jpg \
    --prompt "Add a person walking along the dirt path, facing toward the ocean, wearing a backpack and casual hiking clothes." \
    --save_gif

# Maze / nonogram with your own trained checkpoint (puzzle prompts are long → --prompt_file)
python scripts/infer.py --task maze --checkpoint outputs/train/maze/iter20000 \
    --image examples/maze/maze_000236.png --prompt_file examples/maze/maze_000236.txt

# Ablations: plain parallel decoding (no coupling, no remasking)
python scripts/infer.py --task edit --image ... --prompt ... --no_coupling --no_self_correction
"""

import argparse
import dataclasses
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from co2jump import TASKS, CO2JumpPipeline  # noqa: E402

DEFAULT_CHECKPOINT = "lmquan/SC-CMJP-Edit"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="local folder or 🤗 Hub id")
    p.add_argument("--vqvae", default=None, help="folder/id with a `vqvae/` subfolder (default: from checkpoint)")
    p.add_argument("--task", default="edit", choices=list(TASKS))
    p.add_argument("--image", required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="editing instruction, or the puzzle prompt for maze/nonogram")
    src.add_argument("--prompt_file", help="read the prompt from a text file")
    p.add_argument("--output_dir", default="outputs/infer")
    p.add_argument("--name", default=None, help="output file stem (default: image file name)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--save_gif", action="store_true", help="save the joint denoising trajectory as GIF (+ MP4 if ffmpeg is installed)")
    p.add_argument("--save_trajectory_data", action="store_true", help="also save raw per-step states (re-render with scripts/render_trajectory.py)")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    # Sampler overrides (defaults come from the task preset; see co2jump/tasks.py)
    g = p.add_argument_group("sampler overrides")
    g.add_argument("--steps", type=int, dest="num_steps")
    g.add_argument("--schedule", choices=["cosine", "linear", "sqrt", "cosine_square"])
    g.add_argument("--cfg_image", type=float)
    g.add_argument("--cfg_image_uncond", type=float)
    g.add_argument("--cfg_text", type=float)
    g.add_argument("--text_temperature", type=float)
    g.add_argument("--image_temperature", type=float)
    g.add_argument("--remasking_ratio_text", type=float)
    g.add_argument("--remasking_ratio_image", type=float)
    g.add_argument("--correction_start", type=float)
    g.add_argument("--correction_end", type=float)
    g.add_argument("--no_coupling", action="store_false", dest="coupling", default=None)
    g.add_argument("--no_self_correction", action="store_false", dest="self_correction", default=None)
    args = p.parse_args()
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            args.prompt = f.read().strip()

    fields = {f.name for f in dataclasses.fields(TASKS[args.task].sampler)}
    overrides = {k: v for k, v in vars(args).items() if k in fields and v is not None}
    config = dataclasses.replace(TASKS[args.task].sampler, **overrides)
    print(f"[CO₂Jump] task={args.task}  sampler={json.dumps(dataclasses.asdict(config))}")

    pipe = CO2JumpPipeline.from_pretrained(args.checkpoint, vqvae=args.vqvae, torch_dtype=getattr(torch, args.dtype))
    t0 = time.time()
    out = pipe(args.image, args.prompt, task=args.task, config=config, seed=args.seed,
               height=args.height, width=args.width, record_trajectory=args.save_gif or args.save_trajectory_data)
    name = args.name or os.path.splitext(os.path.basename(args.image))[0]
    out.save(args.output_dir, name=name, save_trajectory_data=args.save_trajectory_data)

    print(f"\n✔ done in {time.time() - t0:.1f}s → {os.path.abspath(args.output_dir)}/{name}.*")
    print("\n── thinking " + "─" * 60 + f"\n{out.thinking.strip()}")
    print("\n── answer " + "─" * 62 + f"\n{out.answer.strip()}")
    if args.task == "edit":
        b = out.boxes
        print(f"\n── grounding: {len(b['source'])} source / {len(b['target'])} target boxes "
              f"→ {name}_grounding.png")


if __name__ == "__main__":
    main()
