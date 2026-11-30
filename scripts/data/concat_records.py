#!/usr/bin/env python
"""Merge the per-shard ``*-record.jsonl`` files from pretokenize.py into one training index.

VQ-code paths (``user_image`` / ``answer_image``) are made absolute, so training works
from any directory. Relative paths are resolved against ``--path_root`` (default: cwd).
"""

import argparse
import json
import os
import re


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--record_dir", required=True)
    p.add_argument("--save_path", default=None, help="default: <record_dir>/all_records.json")
    p.add_argument("--path_root", default=".", help="folder that relative .pkl paths in the records start from")
    args = p.parse_args()

    root = os.path.abspath(args.path_root)
    pat = re.compile(r"(\d+)-of-\d+-record\.jsonl$")
    shards = sorted((f for f in os.listdir(args.record_dir) if pat.match(f)), key=lambda f: int(pat.match(f).group(1)))
    records = []
    for name in shards:
        with open(os.path.join(args.record_dir, name), encoding="utf-8") as f:
            lines = f.readlines()
        for n, line in enumerate(lines):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                if n != len(lines) - 1:  # a half-written last line means the shard is still running
                    print(f"[warn] bad line {n} in {name}")
                continue
            for k in ("user_image", "answer_image"):
                if r.get(k) and not os.path.isabs(r[k]):
                    r[k] = os.path.normpath(os.path.join(root, r[k]))
            records.append(r)
    missing = [k for k in ("user_image", "answer_image") if records and not os.path.exists(records[0][k])]
    if missing:
        print(f"[warn] {records[0][missing[0]]} does not exist; check --path_root")
    save = args.save_path or os.path.join(args.record_dir, "all_records.json")
    with open(save, "w") as f:
        json.dump(records, f, ensure_ascii=False)
    print(f"{len(records)} records from {len(shards)} shards → {save}")


if __name__ == "__main__":
    main()
