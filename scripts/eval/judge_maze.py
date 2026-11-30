"""Maze evaluation: 4 metrics via Gemini 3 Flash judges.

Reads:
  --benchmark_jsonl     test JSONL produced by scripts/data/make_jmaze.py
                        (each line: image_path, edit_path, prompt, answer_text,
                         answer_thinking, grid_n)
  --benchmark_img_dir   the test set's images/ folder containing
                        maze_*_input.png AND maze_*_output.png
  --result_dir          inference outputs containing maze_*.png and maze_*.txt
                        (the .txt holds the model's thinking + understanding
                         answer, with the predicted path inside <answer>...</answer>)

For each sample we make 3 Gemini calls (one binary judgement each) and derive a
fourth metric from the first two:

  1. text_acc       —  Is the model's predicted path equivalent to the ground-truth
                       path?  (Gemini sees full model text + ground-truth path.)
  2. image_acc      —  Does the generated maze image match the ground-truth maze
                       image (walls, start/end, blue solution path)?
  3. alignment      —  Is the model's text path consistent with the path drawn in
                       BLUE inside the model's image (regardless of correctness)?
  4. both_acc       —  text_acc AND image_acc  (no extra API call).

Each judge is asked to return EXACTLY one character ('0' or '1'). We parse the
response defensively in case Gemini adds whitespace or punctuation.

Per-sample results are cached to JSONL so the script is resumable.

Aggregation reports the four metrics over three splits:
  * in_distribution :  grid_n in [6, 20]   (training distribution)
  * ood             :  grid_n in {3, 4, 5, 21, 22}
  * total           :  every sample
We also include a per-grid_n breakdown for free.
"""

import argparse
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

from PIL import Image
from tqdm import tqdm

from google import genai
from google.genai import types


MODEL_NAME = "gemini-3-flash-preview"
MAX_RETRIES = 5

# Training distribution: grid_n in [6, 20] (per entry_point_train_8nodes_maze.sh
# and make_jmaze.py defaults).
IN_DIST_SET = set(range(6, 21))      # 6, 7, ..., 20
OOD_SET = {3, 4, 5, 21, 22}


# ============================================================ #
# Prompts (3 calls per sample)
# ============================================================ #

TEXT_ACCURACY_PROMPT = """Task: Decide whether a model-generated maze solution path equals the ground-truth path.

You are a TOLERANT judge. The model received a maze and produced free-form
text containing its predicted solution path. Your job is to (i) extract the
model's path from the text being GENEROUS about formatting, then (ii) decide
whether the extracted path matches the ground-truth path being STRICT about
content.

### Ground-truth solution path (correct):
{gt_answer}

### Model-generated text (full output; may contain a <thinking>...</thinking>
trace and other prose; the path may or may not be wrapped in <answer>...</answer>):
\"\"\"
{model_text}
\"\"\"

### Extraction — be generous about format
1. Read the path as a sequence of (row, column) integer pairs in the order
   they appear in the text. Look anywhere in the text — the <answer> block is
   preferred but not required (the model may forget the tags or leave them
   unclosed).
2. Accept any of these notations as a single cell:
     (r,c)   [r,c]   r,c   "r c"   {{r,c}}   r-c   "row r col c"   "(r=R, c=C)"
   Treat the first integer as row and the second as column.
3. Accept any reasonable separator BETWEEN cells: whitespace, newlines,
   commas, semicolons, arrows (`→`, `->`, `=>`), or words (`then`, `to`,
   `next`).
4. Ignore surrounding decoration that is clearly not part of the path:
   `Start:`, `End:`, `[start]`, `[end]`, list numbering like `1.`, `2.`,
   bullet characters, trailing punctuation.
5. Collapse trivially repeated consecutive cells caused by formatting noise
   (e.g., `(1,1) (1,1)` → a single `(1,1)`).
6. If multiple plausible coordinate sequences appear (e.g., one inside
   <thinking> reasoning and one in <answer>), pick the one that most clearly
   looks like the model's FINAL answer — prefer the contents of <answer>, or
   the longest contiguous coordinate sequence near the end of the text.
7. Only declare the output unparseable (and return 0) if NO sequence of
   coordinate pairs can be extracted at all.

### Correctness check — be strict about content
After extraction, output 1 iff the extracted (row, column) sequence is
IDENTICAL to the ground-truth sequence:
  * same starting cell,
  * same ending cell,
  * same intermediate cells in the same order,
  * same length.

The following count as INCORRECT (output 0):
  * a reversed path (start/end swapped),
  * an off-by-one index error in any cell,
  * a missing intermediate cell,
  * an extra spurious cell beyond the ground truth,
  * row and column transposed.

Format / typography differences alone NEVER make the answer incorrect — only
content differences do.

Do NOT consider the visual correctness of any maze image — only the textual
path.

### Output (strict)
Respond with EXACTLY one character, with no explanation, no prefix, and no
trailing text:
  `1` if the extracted path equals the ground-truth path,
  `0` otherwise.
"""


IMAGE_ACCURACY_PROMPT = """Task: Decide whether a model-generated maze image matches the ground-truth maze image.

You will see two images of the same maze:
  Image 1 (ground truth)         : maze walls, a green start cell, a red end
                                   cell, and the correct solution path drawn
                                   in BLUE.
  Image 2 (model-generated)      : the model's reconstruction.

### Procedure
1. Compare the maze WALL structure (walls and openings between cells).
2. Compare the START (green) and END (red) cell positions.
3. Compare the BLUE solution-path cells: the same sequence of cells from start
   to end, in the same order.
4. The image is CORRECT (output 1) iff all three of (1)–(3) match. Otherwise
   output 0.
5. Tolerate minor pixel-level / anti-aliasing artifacts. Judge structural
   correctness only.

### Output (strict)
Respond with EXACTLY one character, with no explanation, no prefix, and no
trailing text:
  `1` if the generated image matches the ground truth,
  `0` otherwise.
"""


TEXT_IMAGE_ALIGNMENT_PROMPT = """Task: Decide whether a model-generated solution path (text) is consistent with a model-generated maze image.

You are NOT comparing to ground truth. You are checking internal consistency:
does the path in the text match the path drawn in BLUE inside the image?

### Model-generated solution path (text — the contents of the model's
<answer>...</answer> block, or the full text if no such block exists):
{predicted_path}

### Procedure
1. Read the BLUE solution-path cells in the image, in order from the GREEN
   start cell to the RED end cell.
2. Compare them to the predicted path from the text (read as a sequence of
   integer (row, column) pairs).
3. They are ALIGNED (output 1) iff:
     * same start cell,
     * same end cell,
     * same intermediate cells in the same order,
     * same length.
4. Coordinate-format differences in the text are irrelevant — only the
   integer-pair sequence matters.
5. If the text contains no parseable path, output 0.
6. The CORRECTNESS of the maze itself is irrelevant — only consistency between
   the text path and the drawn path.

### Output (strict)
Respond with EXACTLY one character, with no explanation, no prefix, and no
trailing text:
  `1` if the text path is consistent with the path in the image,
  `0` otherwise.
"""


# ============================================================ #
# Gemini & parsing helpers
# ============================================================ #

def call_gemini(client, prompt: str, *images, model: str = MODEL_NAME,
                thinking_level: str = "high") -> str:
    response = client.models.generate_content(
        model=model,
        contents=[prompt, *images],
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        ),
    )
    return (response.text or "").strip()


def parse_binary(response: str) -> Optional[int]:
    """Parse Gemini's response into {0, 1} or None if unparseable."""
    if not response:
        return None
    s = response.strip()
    if s and s[0] in ("0", "1"):
        return int(s[0])
    # Be defensive: pick the first standalone 0 or 1 in the string
    m = re.search(r"[01]", s)
    return int(m.group(0)) if m else None


def extract_answer_block(text: str) -> str:
    """Return the contents of the first <answer>...</answer>, or the full text
    if those tags are missing. Used to feed the alignment judge."""
    if not text:
        return ""
    if "<answer>" in text:
        body = text.split("<answer>", 1)[1]
        if "</answer>" in body:
            body = body.split("</answer>", 1)[0]
        return body.strip()
    return text.strip()


def load_image(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except (FileNotFoundError, OSError):
        return None


# ============================================================ #
# Per-sample evaluation
# ============================================================ #

def evaluate_sample(rec: dict, args, client) -> dict:
    """Run 3 Gemini judges on one maze sample and derive its 4 metrics."""
    image_path_field = rec["image_path"]                    # "maze_000123_input.png"
    base = image_path_field.replace("_input.png", "")       # "maze_000123"

    gen_image_path = os.path.join(args.result_dir, f"{base}.png")
    gen_text_path = os.path.join(args.result_dir, f"{base}.txt")
    gt_image_path = os.path.join(
        args.benchmark_img_dir,
        image_path_field.replace("_input.png", "_output.png"),
    )

    out: Dict = {
        "key": base,
        "grid_n": rec.get("grid_n"),
        "text_acc": None,
        "image_acc": None,
        "both_acc": None,
        "alignment": None,
    }

    gen_image = load_image(gen_image_path)
    gt_image = load_image(gt_image_path)
    if gen_image is None or gt_image is None:
        out["error"] = (
            f"Missing image: gen={gen_image_path} gt={gt_image_path}"
        )
        return out

    if os.path.exists(gen_text_path):
        with open(gen_text_path, "r", encoding="utf-8") as f:
            model_text = f.read().strip()
    else:
        model_text = ""

    gt_answer = rec.get("answer_text", "")

    # 1. Text accuracy — full model text vs. ground-truth path
    raw_text = call_gemini(
        client,
        TEXT_ACCURACY_PROMPT.format(
            gt_answer=gt_answer,
            model_text=model_text or "(empty)",
        ),
        model=args.gemini_model,
    )
    out["text_acc"] = parse_binary(raw_text)
    out["raw_text_judge"] = raw_text

    # 2. Image accuracy — GT image vs. generated image
    raw_img = call_gemini(
        client,
        IMAGE_ACCURACY_PROMPT,
        gt_image, gen_image,
        model=args.gemini_model,
    )
    out["image_acc"] = parse_binary(raw_img)
    out["raw_image_judge"] = raw_img

    # 3. Text-image alignment — predicted path vs. drawn path in generated image
    predicted_path = extract_answer_block(model_text) or "(empty)"
    raw_align = call_gemini(
        client,
        TEXT_IMAGE_ALIGNMENT_PROMPT.format(predicted_path=predicted_path),
        gen_image,
        model=args.gemini_model,
    )
    out["alignment"] = parse_binary(raw_align)
    out["raw_alignment_judge"] = raw_align

    # 4. Both accuracy — derived
    if out["text_acc"] is not None and out["image_acc"] is not None:
        out["both_acc"] = int(bool(out["text_acc"]) and bool(out["image_acc"]))

    return out


# ============================================================ #
# Aggregation
# ============================================================ #

def _mean(values):
    clean = [v for v in values if v is not None]
    return sum(clean) / len(clean) if clean else None


def aggregate(records: List[dict]) -> dict:
    """Compute the 4 metrics over in-distribution, OOD, and total splits;
    plus a per-grid_n breakdown."""
    splits = {
        "in_distribution": [r for r in records if r.get("grid_n") in IN_DIST_SET],
        "ood":             [r for r in records if r.get("grid_n") in OOD_SET],
        "total":           list(records),
    }

    summary: Dict = {}
    for name, recs in splits.items():
        summary[name] = {
            "n": len(recs),
            "n_evaluated": sum(1 for r in recs if r.get("text_acc") is not None),
            "text_acc":  _mean([r.get("text_acc")  for r in recs]),
            "image_acc": _mean([r.get("image_acc") for r in recs]),
            "both_acc":  _mean([r.get("both_acc")  for r in recs]),
            "alignment": _mean([r.get("alignment") for r in recs]),
        }

    by_size: Dict[int, List[dict]] = defaultdict(list)
    for r in records:
        n = r.get("grid_n")
        if n is not None:
            by_size[int(n)].append(r)
    summary["per_grid_n"] = {
        n: {
            "n": len(recs),
            "text_acc":  _mean([r.get("text_acc")  for r in recs]),
            "image_acc": _mean([r.get("image_acc") for r in recs]),
            "both_acc":  _mean([r.get("both_acc")  for r in recs]),
            "alignment": _mean([r.get("alignment") for r in recs]),
        }
        for n, recs in sorted(by_size.items())
    }
    return summary


def _fmt(v) -> str:
    return f"{v:.3f}" if v is not None else "n/a"


# ============================================================ #
# Main
# ============================================================ #

def main():
    parser = argparse.ArgumentParser(
        description="Maze evaluation: text accuracy, image accuracy, both, "
                    "and text-image alignment via Gemini 3 Flash."
    )
    parser.add_argument("--benchmark", "--benchmark_jsonl", dest="benchmark_jsonl", type=str, required=True,
                        help="Test JSONL produced by scripts/data/make_jmaze.py "
                             "(e.g. Maze-3to22-Test500/maze_records.jsonl).")
    parser.add_argument("--image_root", "--benchmark_img_dir", dest="benchmark_img_dir", type=str, required=True,
                        help="Directory containing the test images "
                             "(maze_*_input.png AND maze_*_output.png).")
    parser.add_argument("--result_dir", type=str, required=True,
                        help="Inference output directory with maze_*.png "
                             "and maze_*.txt.")
    parser.add_argument("--gemini_model", type=str, default=MODEL_NAME)
    parser.add_argument("--num_threads", type=int, default=4,
                        help="Parallel Gemini judge calls.")
    parser.add_argument("--cache_file", type=str, default=None,
                        help="Per-sample cache JSONL "
                             "(default: <result_dir>/maze_eval_cache.jsonl).")
    parser.add_argument("--output", type=str, default=None,
                        help="Final metrics JSON "
                             "(default: <result_dir>/maze_eval_metrics.json).")
    parser.add_argument("--limit", type=int, default=0,
                        help="If >0, evaluate only the first N samples (debug).")
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_API_KEY")
    assert api_key, "Please set the GOOGLE_API_KEY environment variable"
    client = genai.Client(api_key=api_key)

    cache_path = args.cache_file or os.path.join(
        args.result_dir, "maze_eval_cache.jsonl"
    )
    output_path = args.output or os.path.join(
        args.result_dir, "maze_eval_metrics.json"
    )

    # Load benchmark records.
    benchmark: List[dict] = []
    with open(args.benchmark_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                benchmark.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if args.limit > 0:
        benchmark = benchmark[: args.limit]
    print(f"Benchmark: {len(benchmark)} samples")

    # Resume from per-sample cache.
    cache: Dict[str, dict] = {}
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    cache[rec["key"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue
        print(f"Resuming with {len(cache)} cached records.")

    pending = [
        r for r in benchmark
        if r["image_path"].replace("_input.png", "") not in cache
    ]
    retry_count: Dict[str, int] = {}

    while pending:
        batch = pending
        pending = []
        with ThreadPoolExecutor(max_workers=args.num_threads) as executor:
            futures = {
                executor.submit(evaluate_sample, rec, args, client): rec
                for rec in batch
            }
            for future in tqdm(as_completed(futures), total=len(futures),
                                desc="Maze eval"):
                rec = futures[future]
                key = rec["image_path"].replace("_input.png", "")
                try:
                    result = future.result()
                except Exception as e:
                    count = retry_count.get(key, 0) + 1
                    retry_count[key] = count
                    if count <= MAX_RETRIES:
                        wait_s = min(2 ** count, 60)
                        print(f"  Key {key}: error ({e}), retrying "
                              f"{count}/{MAX_RETRIES} after {wait_s}s")
                        time.sleep(wait_s)
                        pending.append(rec)
                    else:
                        print(f"  Key {key}: max retries exceeded, giving up.")
                    continue
                cache[key] = result
                with open(cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result) + "\n")
        if pending:
            print(f"Retrying {len(pending)} failed items...")

    # Aggregate over splits.
    all_results = list(cache.values())
    summary = aggregate(all_results)

    print("\n" + "=" * 70)
    print(f"Maze evaluation summary  ({len(all_results)} samples cached)")
    print("=" * 70)
    for split_name in ("in_distribution", "ood", "total"):
        m = summary[split_name]
        print(f"\n[{split_name.upper()}]  n={m['n']}, evaluated={m['n_evaluated']}")
        print(f"  text_acc   : {_fmt(m['text_acc'])}")
        print(f"  image_acc  : {_fmt(m['image_acc'])}")
        print(f"  both_acc   : {_fmt(m['both_acc'])}")
        print(f"  alignment  : {_fmt(m['alignment'])}")

    print(f"\n[per_grid_n]")
    print(f"  {'n':>3} | {'cnt':>4} | {'text':>6} {'image':>6} {'both':>6} {'align':>6}")
    print(f"  {'-' * 3} + {'-' * 4} + {'-' * 6} {'-' * 6} {'-' * 6} {'-' * 6}")
    for n, m in summary["per_grid_n"].items():
        print(f"  {n:>3} | {m['n']:>4} | "
              f"{_fmt(m['text_acc']):>6} {_fmt(m['image_acc']):>6} "
              f"{_fmt(m['both_acc']):>6} {_fmt(m['alignment']):>6}")

    out = {
        "num_samples": len(all_results),
        "gemini_model": args.gemini_model,
        "in_distribution_grid_sizes": sorted(IN_DIST_SET),
        "ood_grid_sizes": sorted(OOD_SET),
        "summary": summary,
    }
    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {output_path}")
    print(f"Per-sample cache:  {cache_path}")


if __name__ == "__main__":
    main()
