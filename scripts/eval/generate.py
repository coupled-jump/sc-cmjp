#!/usr/bin/env python
"""Generate CO₂Jump outputs on a benchmark (resumable, shardable across GPUs).

ImgEdit-Bench (single-turn):
    python scripts/eval/generate.py --task edit \
        --benchmark data/ImgEdit/Benchmark/singleturn/singleturn.json \
        --image_root data/ImgEdit/Benchmark/singleturn --output_dir outputs/eval/edit

JMaze-Test500 / JNono-Test500:
    python scripts/eval/generate.py --task maze \
        --benchmark data/JFull-1.4M/Maze-3to22-Test500/maze_records.jsonl \
        --image_root data/JFull-1.4M/Maze-3to22-Test500/images --output_dir outputs/eval/maze

Every sample writes ``{key}.png`` (generated image) and ``{key}.txt`` (thinking +
answer); both are consumed by the judges in scripts/eval/. Use
``scripts/eval/generate_multigpu.sh`` to run one shard per GPU.
"""

import argparse
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tqdm import tqdm  # noqa: E402

from co2jump import TASKS, CO2JumpPipeline  # noqa: E402


def load_benchmark(path, task):
    """Return a list of (key, image_relpath, prompt)."""
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8-sig") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        out = []
        for r in recs:
            key = os.path.splitext(os.path.basename(r["image_path"]))[0].replace("_input", "")
            out.append((key, r["image_path"], r["prompt"]))
        return out
    with open(path) as f:  # ImgEdit-Bench: {key: {"id": rel_path, "prompt": ..., "edit_type": ...}}
        bench = json.load(f)
    return [(str(k), v["id"], v["prompt"]) for k, v in bench.items()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--checkpoint", default="lmquan/SC-CMJP-Edit")
    p.add_argument("--vqvae", default=None)
    p.add_argument("--benchmark", required=True, help="ImgEdit-Bench .json or JMaze/JNono .jsonl")
    p.add_argument("--image_root", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=None, help="override the task's default number of steps")
    p.add_argument("--save_gif", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="debug: only run the first N samples of this shard")
    args = p.parse_args()

    samples = load_benchmark(args.benchmark, args.task)
    samples = [s for i, s in enumerate(samples) if i % args.num_shards == args.shard]
    if args.limit:
        samples = samples[: args.limit]
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[shard {args.shard}/{args.num_shards}] {len(samples)} samples → {args.output_dir}")

    config = TASKS[args.task].sampler
    if args.steps:
        config = dataclasses.replace(config, num_steps=args.steps)
    pipe = CO2JumpPipeline.from_pretrained(args.checkpoint, vqvae=args.vqvae)

    for key, rel, prompt in tqdm(samples, desc=f"{args.task} shard {args.shard}"):
        if os.path.exists(os.path.join(args.output_dir, f"{key}.png")):
            continue
        image_path = os.path.join(args.image_root, rel)
        if not os.path.exists(image_path):
            print(f"[skip] missing input {image_path}")
            continue
        out = pipe(image_path, prompt, task=args.task, config=config, seed=args.seed,
                   record_trajectory=args.save_gif, progress=False)
        out.save(args.output_dir, name=key)


if __name__ == "__main__":
    main()
