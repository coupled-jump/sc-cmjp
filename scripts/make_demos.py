#!/usr/bin/env python
"""Batch-generate demos (GIF / MP4 trajectories + raw states) from a JSON spec.

    python scripts/make_demos.py --spec examples/demos.json --output_dir outputs/demos [--shard 0 --num_shards 8]

Spec::

    {"checkpoints": {"edit": "lmquan/SC-CMJP-Edit", "maze": "outputs/train/maze/iter20000"},
     "examples": [{"name": "hiker", "task": "edit", "image": "edit/hiker.jpg",
                   "prompt": "Add a person ...", "steps": 256},
                  {"name": "maze_000236", "task": "maze", "image": "maze/maze_000236.png",
                   "prompt_file": "maze/maze_000236.txt"}]}

Paths are relative to the spec file. Each example writes ``<output_dir>/<name>/`` with the usual
outputs plus ``<name>_trajectory/`` (re-render with scripts/render_trajectory.py).
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from co2jump import CO2JumpPipeline  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--vqvae", default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    spec = json.load(open(args.spec))
    root = os.path.dirname(os.path.abspath(args.spec))
    rel = lambda x: x if os.path.isabs(x) else os.path.join(root, x)
    todo = sorted(spec["examples"][args.shard::args.num_shards], key=lambda e: e["task"])  # one model swap per task
    pipe, loaded = None, None
    for ex in todo:
        out_dir = os.path.join(args.output_dir, ex["name"])
        if os.path.exists(os.path.join(out_dir, f"{ex['name']}_trajectory", "meta.json")):
            print(f"[skip] {ex['name']}")
            continue
        ckpt = spec["checkpoints"][ex["task"]]
        ckpt = rel(ckpt) if os.path.exists(rel(ckpt)) else ckpt
        if ckpt != loaded:
            pipe = None
            pipe = CO2JumpPipeline.from_pretrained(ckpt, vqvae=args.vqvae)
            loaded = ckpt
        prompt = ex.get("prompt") or open(rel(ex["prompt_file"]), encoding="utf-8").read().strip()
        overrides = {"num_steps": ex["steps"]} if "steps" in ex else {}
        t = time.time()
        res = pipe(rel(ex["image"]), prompt, task=ex["task"], seed=ex.get("seed", args.seed),
                   record_trajectory=True, **overrides)
        res.save(out_dir, name=ex["name"], save_trajectory_data=True)
        print(f"[done] {ex['name']} ({ex['task']}) in {time.time() - t:.0f}s → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
