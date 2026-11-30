#!/usr/bin/env python
"""Re-render a saved trajectory (``<name>_trajectory/`` from ``--save_trajectory_data``) as GIF / MP4.

No GPU or model needed, only the tokenizer:

    python scripts/render_trajectory.py outputs/demos/hiker/hiker_trajectory --out assets/hiker
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from co2jump.viz import Trajectory, TrajectoryRenderer, save_gif, save_mp4  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trajectory_dir")
    p.add_argument("--out", required=True, help="output path stem (writes <out>.gif / <out>.mp4)")
    p.add_argument("--tokenizer", default="Alpha-VLLM/Lumina-DiMOO")
    p.add_argument("--max_frames", type=int, default=72)
    p.add_argument("--gif_width", type=int, default=1280)
    p.add_argument("--gif_colors", type=int, default=160)
    p.add_argument("--no_gif", action="store_true")
    p.add_argument("--no_mp4", action="store_true")
    p.add_argument("--poster", action="store_true", help="also save the final grounding frame as <out>.jpg")
    args = p.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    traj, source, _ = Trajectory.load(args.trajectory_dir)
    frames, durs = TrajectoryRenderer(traj, source, tok).frames(max_frames=args.max_frames)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if not args.no_gif:
        save_gif(frames, args.out + ".gif", durs, width=args.gif_width, colors=args.gif_colors)
    if not args.no_mp4:
        save_mp4(frames, args.out + ".mp4", durs)
    if args.poster:
        frames[-1].convert("RGB").save(args.out + ".jpg", quality=88)
    print(f"{len(frames)} frames → {args.out}.*")


if __name__ == "__main__":
    main()
