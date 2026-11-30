#!/usr/bin/env python
"""ImgEdit-Bench editing score with a Gemini judge (the paper's "ImgEditBench" column).

    export GOOGLE_API_KEY=...
    python scripts/eval/judge_imgedit.py --result_dir outputs/eval/edit \
        --benchmark data/ImgEdit/Benchmark/singleturn/singleturn.json \
        --image_root data/ImgEdit/Benchmark/singleturn

Writes result.json (raw judgements), average_score.json (per sample),
typescore.json (per edit type) and overall_score.json into --result_dir.
Judge prompts: ImgEdit (Apache-2.0), scripts/eval/assets/imgedit_judge_prompts.json.
"""

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image
from tqdm import tqdm

DEFAULT_PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "imgedit_judge_prompts.json")


def judge_one(client, model, prompts, key, item, result_dir, image_root):
    from google.genai import types

    original = Image.open(os.path.join(image_root, item["id"]))
    edited = Image.open(os.path.join(result_dir, f"{key}.png"))
    prompt = prompts[item["edit_type"]].replace("<edit_prompt>", item["prompt"])
    resp = client.models.generate_content(
        model=model,
        contents=[prompt, original, edited],
        config=types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level="low")),
    )
    return key, resp.text


def average_scores(text: str):
    """Average the 1-5 sub-scores in one judgement (ImgEdit protocol)."""
    scores = []
    for line in text.splitlines():
        parts = line.replace("**", "").strip().split(": ")
        if len(parts) == 2 and parts[1].split(" (")[0].isdigit():
            scores.append(int(parts[1].split(" (")[0]))
    return round(sum(scores) / len(scores), 2) if scores else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result_dir", required=True)
    p.add_argument("--benchmark", required=True)
    p.add_argument("--image_root", required=True)
    p.add_argument("--prompts", default=DEFAULT_PROMPTS)
    p.add_argument("--model", default="gemini-3-flash-preview")
    p.add_argument("--num_threads", type=int, default=8)
    p.add_argument("--max_retries", type=int, default=10)
    args = p.parse_args()

    from google import genai

    api_key = os.environ.get("GOOGLE_API_KEY")
    assert api_key, "Please set the GOOGLE_API_KEY environment variable"
    client = genai.Client(api_key=api_key)
    with open(args.benchmark) as f:
        bench = json.load(f)
    with open(args.prompts) as f:
        prompts = json.load(f)

    results_path = os.path.join(args.result_dir, "result.json")
    results = json.load(open(results_path)) if os.path.exists(results_path) else {}
    pending = [(k, v) for k, v in bench.items() if k not in results and os.path.exists(os.path.join(args.result_dir, f"{k}.png"))]
    retries = defaultdict(int)
    while pending:
        batch, pending = pending, []
        with ThreadPoolExecutor(args.num_threads) as ex:
            futs = {ex.submit(judge_one, client, args.model, prompts, k, v, args.result_dir, args.image_root): (k, v) for k, v in batch}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="judging"):
                k, v = futs[fut]
                try:
                    results[k] = fut.result()[1]
                except Exception as e:  # rate limits etc. → back off and retry
                    retries[k] += 1
                    if retries[k] <= args.max_retries:
                        time.sleep(min(2 ** retries[k], 60))
                        pending.append((k, v))
                    else:
                        print(f"[give up] {k}: {e}")
        json.dump(results, open(results_path, "w"), indent=2)

    per_sample = {k: s for k, t in results.items() if isinstance(t, str) and (s := average_scores(t)) is not None}
    by_type = defaultdict(list)
    for k, s in per_sample.items():
        by_type[bench[k]["edit_type"]].append(s)
    type_scores = {t: round(sum(v) / len(v), 2) for t, v in by_type.items()}
    overall = round(sum(type_scores.values()) / len(type_scores), 2) if type_scores else 0.0
    for name, obj in [("average_score", per_sample), ("typescore", type_scores), ("overall_score", {"overall": overall})]:
        json.dump(obj, open(os.path.join(args.result_dir, f"{name}.json"), "w"), indent=2)
    print(json.dumps(type_scores, indent=2), f"\nImgEdit-Bench overall: {overall}  ({len(per_sample)} samples)")


if __name__ == "__main__":
    main()
