"""Nonogram evaluation: 4 metrics via Gemini 3 Flash judges.

Reads:
  --benchmark_jsonl     test JSONL produced by scripts/data/make_jnono.py
                        (each line: image_path, edit_path, prompt, answer_text,
                         answer_thinking)
  --benchmark_img_dir   the test set's images/ folder containing
                        nono_*_input.png AND nono_*_output.png
  --result_dir          inference outputs containing nono_*.png and nono_*.txt
                        (the .txt holds the model's thinking + understanding
                         answer, with the per-row filled cells inside
                         <answer>...</answer>)

For each sample we make 3 Gemini calls (one binary judgement each) and derive a
fourth metric from the first two:

  1. text_acc       —  Is the model's predicted per-row filled-cell solution
                       equivalent to the ground-truth solution?
                       (Gemini sees full model text + ground-truth answer.)
  2. image_acc      —  Does the generated nonogram image match the ground-truth
                       image (clue numbers + filled cells)?
  3. alignment      —  Are the cells declared filled in the model's text the
                       same cells drawn black in the model's image (regardless
                       of correctness)?
  4. both_acc       —  text_acc AND image_acc  (no extra API call).

Each judge is asked to return EXACTLY one character ('0' or '1'). We parse the
response defensively in case Gemini adds whitespace or punctuation.

Per-sample results are cached to JSONL so the script is resumable.

Aggregation reports the four metrics over three splits:
  * in_distribution :  grid_n in --in_dist_min..--in_dist_max
  * ood             :  every other grid_n
  * total           :  every sample
We also include a per-grid_n breakdown for free. Sizes are read from the
`<size> N </size>` block in each prompt.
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

_SIZE_RE = re.compile(r"<size>\s*(\d+)\s*</size>")


def parse_grid_n(rec: dict) -> Optional[int]:
    """Read grid size from rec['grid_n'] if present, else from the prompt's
    `<size> N </size>` block (make_jnono.py records don't store grid_n
    directly)."""
    if rec.get("grid_n") is not None:
        try:
            return int(rec["grid_n"])
        except (TypeError, ValueError):
            pass
    m = _SIZE_RE.search(rec.get("prompt", "") or "")
    return int(m.group(1)) if m else None


# ============================================================ #
# Prompts (3 calls per sample)
# ============================================================ #

TEXT_ACCURACY_PROMPT = """Task: Decide whether a model-generated nonogram solution equals the ground-truth solution.

You are a TOLERANT judge. The model received a nonogram puzzle and produced
free-form text containing its solution: which cells are filled in each row.
Your job is to (i) extract the per-row filled-cell sets from the text being
GENEROUS about formatting, then (ii) decide whether they match the
ground-truth solution being STRICT about content.

### Ground-truth solution (correct):
{gt_answer}

### Model-generated text (full output; may contain a <thinking>...</thinking>
trace and other prose; the answer may or may not be wrapped in <answer>...</answer>):
\"\"\"
{model_text}
\"\"\"

### Extraction — be generous about format
1. The solution describes filled cells in each row of an NxN grid. Read it as
   a mapping  row_index -> SET of filled column indices (0-indexed).
2. Each row's filled cells may be written in any of these notations:
     row 0: (0-1)(3)               ← inclusive ranges in parens
     row 0: 0-1, 3                 ← comma-separated
     row 0: [0,1] [3]              ← brackets
     row 0: 0 1 3                  ← whitespace-separated indices
     row 0: cols 0,1,3
     row 0: ()                     ← empty (no filled cells in this row)
3. Treat single indices and ranges equivalently: `(0-1)(3)` = columns {{0, 1, 3}}.
4. Look anywhere in the text — the <answer> block is preferred but not
   required (the model may forget the tags or leave them unclosed).
5. Ignore decoration that's clearly not part of the answer: `Solution:`,
   list numbering like `1.`, bullets, trailing punctuation.
6. If multiple plausible solutions appear (e.g., one in <thinking> reasoning
   and one in <answer>), pick the one that most clearly looks like the FINAL
   answer — prefer the contents of <answer>, or the longest / most-complete
   per-row mapping near the end of the text.
7. Only declare the output unparseable (and return 0) if NO per-row mapping
   can be extracted at all.

### Correctness check — be strict about content
After extraction, output 1 iff for EVERY row index, the extracted set of
filled column indices is IDENTICAL to the ground-truth set:
  * same number of rows,
  * for every row, same set of filled columns (exact integer indices).

The following count as INCORRECT (output 0):
  * any row whose filled-set differs from GT (extra or missing cells),
  * an off-by-one column index in any cell,
  * a row-shift error (correct cells but in the wrong row),
  * row and column transposed.

Format / typography differences alone NEVER make the answer incorrect — only
content differences do.

Do NOT consider the visual correctness of any nonogram image — only the
textual solution.

### Output (strict)
Respond with EXACTLY one character, with no explanation, no prefix, and no
trailing text:
  `1` if the extracted solution equals the ground-truth solution,
  `0` otherwise.
"""


IMAGE_ACCURACY_PROMPT = """Task: Decide whether a model-generated nonogram image matches the ground-truth nonogram image.

You will see two images of the same nonogram puzzle:
  Image 1 (ground truth)         : NxN grid with row clue numbers along the
                                   left margin, column clue numbers along the
                                   top margin, and the correct cells filled
                                   BLACK.
  Image 2 (model-generated)      : the model's reconstruction.

### Procedure
1. Compare the row and column CLUE NUMBERS — they should be identical (the
   puzzle structure must match).
2. Compare which CELLS in the play area are filled BLACK. The same cells
   must be black; the same cells must remain white.
3. The image is CORRECT (output 1) iff both (1) and (2) match. Otherwise
   output 0.
4. Tolerate minor pixel-level / anti-aliasing artifacts. Judge structural
   correctness only.

### Output (strict)
Respond with EXACTLY one character, with no explanation, no prefix, and no
trailing text:
  `1` if the generated image matches the ground truth,
  `0` otherwise.
"""


TEXT_IMAGE_ALIGNMENT_PROMPT = """Task: Decide whether a model-generated nonogram solution (text) is consistent with a model-generated nonogram image.

You are NOT comparing to ground truth. You are checking internal consistency:
do the cells declared filled in the text match the cells actually drawn BLACK
in the image?

### Model-generated solution (text — the contents of the model's
<answer>...</answer> block, or the full text if no such block exists):
{predicted_path}

### Procedure
1. Read which cells in the play area are filled BLACK in the image, organized
   as a per-row set of column indices (0-indexed).
2. Compare them to the predicted solution from the text (read as a per-row
   set of column indices).
3. They are ALIGNED (output 1) iff for every row, the set of filled columns
   in the image equals the set declared in the text:
     * same row count,
     * for every row, same set of column indices.
4. Coordinate-format differences in the text are irrelevant — only the
   per-row filled-cell sets matter.
5. If the text contains no parseable solution, output 0.
6. The CORRECTNESS of the puzzle (whether it satisfies the clues) is
   irrelevant — only consistency between the text and the image.

### Output (strict)
Respond with EXACTLY one character, with no explanation, no prefix, and no
trailing text:
  `1` if the text solution is consistent with the image,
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
    """Run 3 Gemini judges on one nonogram sample and derive its 4 metrics."""
    image_path_field = rec["image_path"]                    # "nono_000123_input.png"
    base = image_path_field.replace("_input.png", "")       # "nono_000123"

    gen_image_path = os.path.join(args.result_dir, f"{base}.png")
    gen_text_path = os.path.join(args.result_dir, f"{base}.txt")
    gt_image_path = os.path.join(
        args.benchmark_img_dir,
        image_path_field.replace("_input.png", "_output.png"),
    )

    out: Dict = {
        "key": base,
        "grid_n": parse_grid_n(rec),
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

    # 1. Text accuracy — full model text vs. ground-truth solution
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

    # 3. Text-image alignment — predicted solution vs. cells drawn in generated image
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


def aggregate(records: List[dict], in_dist_set: set) -> dict:
    """Compute the 4 metrics over in-distribution, OOD, and total splits;
    plus a per-grid_n breakdown."""
    splits = {
        "in_distribution": [r for r in records if r.get("grid_n") in in_dist_set],
        "ood":             [r for r in records
                            if r.get("grid_n") is not None
                            and r.get("grid_n") not in in_dist_set],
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
        description="Nonogram evaluation: text accuracy, image accuracy, both, "
                    "and text-image alignment via Gemini 3 Flash."
    )
    parser.add_argument("--benchmark", "--benchmark_jsonl", dest="benchmark_jsonl", type=str, required=True,
                        help="Test JSONL produced by scripts/data/make_jnono.py "
                             "(e.g. Nonogram-Test/nonogram_records.jsonl).")
    parser.add_argument("--image_root", "--benchmark_img_dir", dest="benchmark_img_dir", type=str, required=True,
                        help="Directory containing the test images "
                             "(nono_*_input.png AND nono_*_output.png).")
    parser.add_argument("--result_dir", type=str, required=True,
                        help="Inference output directory with nono_*.png "
                             "and nono_*.txt.")
    parser.add_argument("--gemini_model", type=str, default=MODEL_NAME)
    parser.add_argument("--num_threads", type=int, default=4,
                        help="Parallel Gemini judge calls.")
    parser.add_argument("--cache_file", type=str, default=None,
                        help="Per-sample cache JSONL "
                             "(default: <result_dir>/nonogram_eval_cache.jsonl).")
    parser.add_argument("--output", type=str, default=None,
                        help="Final metrics JSON "
                             "(default: <result_dir>/nonogram_eval_metrics.json).")
    parser.add_argument("--limit", type=int, default=0,
                        help="If >0, evaluate only the first N samples (debug).")
    parser.add_argument("--in_dist_min", type=int, default=5,
                        help="Smallest grid_n considered in-distribution "
                             "(matches make_jnono.py --min_n default).")
    parser.add_argument("--in_dist_max", type=int, default=25,
                        help="Largest grid_n considered in-distribution "
                             "(matches make_jnono.py --max_n default).")
    args = parser.parse_args()

    in_dist_set = set(range(args.in_dist_min, args.in_dist_max + 1))

    api_key = os.environ.get("GOOGLE_API_KEY")
    assert api_key, "Please set the GOOGLE_API_KEY environment variable"
    client = genai.Client(api_key=api_key)

    cache_path = args.cache_file or os.path.join(
        args.result_dir, "nonogram_eval_cache.jsonl"
    )
    output_path = args.output or os.path.join(
        args.result_dir, "nonogram_eval_metrics.json"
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
                                desc="Nonogram eval"):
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
    summary = aggregate(all_results, in_dist_set)

    print("\n" + "=" * 70)
    print(f"Nonogram evaluation summary  ({len(all_results)} samples cached)")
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
        "in_distribution_grid_sizes": sorted(in_dist_set),
        "summary": summary,
    }
    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {output_path}")
    print(f"Per-sample cache:  {cache_path}")


if __name__ == "__main__":
    main()
