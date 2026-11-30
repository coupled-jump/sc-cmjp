#!/usr/bin/env python
"""Pre-tokenize a joint corpus (JEdit-1M / JMaze-200K / JNono-200K) into VQ codes.

Each input record ``{image_path, edit_path, prompt, answer_text, answer_thinking}``
becomes two pickled VQ sequences (source / target) plus one training record:

    {"system_prompt": "", "user_prompt": ..., "user_image": ".../files/{i}_0.pkl",
     "answer_text": ..., "answer_image": ".../files/{i}_1.pkl", "answer_thinking": ..., "id": i, "len": ...}

Run one shard per GPU (see scripts/data/prepare.sh), then merge with concat_records.py.
Resumable: re-running a shard continues after the last finished record.
"""

import argparse
import json
import math
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from co2jump.image_utils import generate_crop_size_list, var_center_crop  # noqa: E402

IMAGE_OFFSET = 126356  # VQ code c → token id c + IMAGE_OFFSET


def whiten_transparency(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    rgba = np.array(img.convert("RGBA"))
    if not (rgba[:, :, 3] < 255).any():
        return img.convert("RGB")
    alpha = rgba[:, :, 3:4] / 255.0
    return Image.fromarray(((1 - alpha) * 255 + alpha * rgba[:, :, :3]).astype("uint8"), "RGB")


class VQEncoder:
    def __init__(self, vae_path: str, device: str):
        from diffusers import VQModel
        from diffusers.image_processor import VaeImageProcessor

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.vq = VQModel.from_pretrained(vae_path, subfolder="vqvae").to(self.device).eval()
        self.proc = VaeImageProcessor(vae_scale_factor=2 ** (len(self.vq.config.block_out_channels) - 1), do_normalize=False)

    @torch.no_grad()
    def __call__(self, img: Image.Image):
        x = self.proc.preprocess(whiten_transparency(img)).to(self.device)
        lat = self.vq.encode(x).latents
        b, _, h, w = lat.shape
        codes = self.vq.quantize(lat)[2][2].reshape(b, h, w).flatten().tolist()
        # Stored as "height"=w, "width"=h (PIL size order); the trainer swaps them back.
        return {"input_ids": [c + IMAGE_OFFSET for c in codes], "length": len(codes), "height": img.size[0], "width": img.size[1]}


def read_records(path):
    if path.endswith(".jsonl"):
        out = []
        with open(path, encoding="utf-8-sig") as f:
            for n, line in enumerate(f, 1):
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"[skip] line {n}: {e}")
        return out
    with open(path) as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jsonl", required=True, help="records (.jsonl or .json)")
    p.add_argument("--image_root", required=True, help="folder that image_path / edit_path are relative to")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--vae", default="Alpha-VLLM/Lumina-DiMOO", help="folder / hub id with a vqvae/ subfolder")
    p.add_argument("--target_size", type=int, default=512)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    records = read_records(args.jsonl)
    files_dir = os.path.join(args.out_dir, "files")
    os.makedirs(files_dir, exist_ok=True)
    per_shard = math.ceil(len(records) / args.num_shards)
    start, end = per_shard * args.shard, min(per_shard * (args.shard + 1), len(records))
    progress = os.path.join(args.out_dir, f"{args.shard}-of-{args.num_shards}-progress.txt")
    if os.path.exists(progress):
        last = open(progress).read().strip()
        if last == "finished":
            print("shard already finished"); return
        start = int(last) + 1
    print(f"[shard {args.shard}/{args.num_shards}] records {start}..{end - 1} of {len(records)}")

    encode = VQEncoder(args.vae, args.device)
    crops = generate_crop_size_list((args.target_size // 32) ** 2, 32)
    record_file = os.path.join(args.out_dir, f"{args.shard}-of-{args.num_shards}-record.jsonl")
    for i in range(start, end):
        r = records[i]
        try:
            src = var_center_crop(Image.open(os.path.join(args.image_root, r["image_path"])), crop_size_list=crops)
            tgt = var_center_crop(Image.open(os.path.join(args.image_root, r["edit_path"])), crop_size_list=crops)
            enc = [encode(src), encode(tgt)]
            paths = [os.path.join(files_dir, f"{i}_{j}.pkl") for j in (0, 1)]
            for path, e in zip(paths, enc):
                with open(path, "wb") as f:
                    pickle.dump(e, f)
            rec = {
                "system_prompt": "", "user_prompt": r["prompt"], "user_image": paths[0],
                "answer_text": r["answer_text"], "answer_image": paths[1],
                "answer_thinking": r.get("answer_thinking", ""), "id": i, "len": len(enc[0]["input_ids"]),
            }
            with open(record_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:  # corrupt / missing image → skip the record
            print(f"[skip] record {i}: {e}")
        with open(progress, "w") as f:
            f.write("finished" if i == end - 1 else str(i))


if __name__ == "__main__":
    main()
