"""Toy maze dataset for concurrent understanding + generation experiments.

Each sample produces:
  - input image  : maze walls + green start + red end (no solution drawn)
  - output image : same maze + solution path drawn in blue
  - text answer  : start, end, and the solution path coordinates

Record schema mirrors the JEdit-1M records so downstream training code can be
reused unchanged:
    {image_path, edit_path, prompt, answer_text, answer_thinking}

`prompt` and `answer_thinking` are intentionally empty for now — the thinking
trace will be added later via a Gemini reasoning pass.

"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import (
    FIRST_COMPLETED, ThreadPoolExecutor, wait,
)


def _fingerprint(prompt: str) -> str:
    """Stable short hash of a maze prompt — uniquely identifies the maze
    (the prompt encodes adjacency list + start + end, which fully describes
    the puzzle). Used for cross-split dedup so test set ⟂ train set."""
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()

# Avoid the filename / package name collision: drop our own directory from
# sys.path so `import maze_dataset` resolves to the installed package.
_SELF_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SELF_DIR]

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from maze_dataset import (  # noqa: E402
    MazeDataset, MazeDatasetConfig,
    SolvedMaze, TargetedLatticeMaze,
)
from maze_dataset.generation import LatticeMazeGenerators  # noqa: E402

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402


GEMINI_MODEL = "gemini-3-flash-preview"


# THINKING_PROMPT_TEMPLATE = """Task: Synthesize a step-by-step reasoning trace for a maze-solving problem.

# ### Inputs:
# 1. Input maze image: walls, a green start cell, and a red end cell. No path drawn.
# 2. Output maze image: the same maze with the correct solution path drawn in blue.
# 3. Maze structure as text (adjacency list + start + end):
# {prompt}
# 4. Ground-truth solution path:
# {answer}

# ### Objective:
# Write a natural reasoning trace that walks through HOW to go from the start cell to the end cell.
# - Briefly describe the maze (grid size, start position, end position).
# - Step through the path one move at a time, stating the direction (up/down/left/right) and which wall-opening you take from the adjacency list.
# - Note any dead-end avoidance or branching choice the solver must make.
# - Write in natural prose, as a chain of thought. No bullet list.
# - Keep it under 200 words.

# ### Output format (strict — respond with exactly this tag and nothing else):
# <think>
# [Your reasoning trace]
# </think>
# """

THINKING_PROMPT_TEMPLATE = """Task: Synthesize a parallel-reasoning trace for a maze-solving problem.

### Inputs:
1. Input maze image: walls, a green start cell, and a red end cell. No path drawn.
2. Output maze image: the same maze with the correct solution path drawn in blue.
3. Maze structure as text (adjacency list + start + end):
{prompt}
4. Ground-truth solution path:
{answer}

### Objective:
Write a natural reasoning trace that reflects a global-to-local refinement process, illustrating how the maze is solved simultaneously rather than purely sequentially.
- Briefly describe the maze boundaries (grid size, start position, end position).
- Identify the global structure first: note major bottlenecks, large dead-end regions to mask out, or key anchor points/corridors between the start and end.
- Describe the path formation as a concurrent process—e.g., establishing a bridge through a central corridor while simultaneously connecting the start and end regions to that main artery, verifying local wall-openings via the adjacency list.
- Write in natural prose, as a holistic chain of thought. No bullet lists.
- Keep it under 350 words.

### Output format (strict — respond with exactly this tag and nothing else):
<think>
[Your reasoning trace]
</think>
"""

def render_input(solved: SolvedMaze) -> np.ndarray:
    """Render the maze with green start + red end but WITHOUT the blue path."""
    targeted = TargetedLatticeMaze(
        connection_list=solved.connection_list,
        start_pos=solved.start_pos,
        end_pos=solved.end_pos,
    )
    return targeted.as_pixels()


def upscale(arr: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbor upscale so saved PNGs are visible (raw maze pixels are tiny)."""
    if factor <= 1:
        return arr
    h, w = arr.shape[:2]
    img = Image.fromarray(arr)
    return np.array(img.resize((w * factor, h * factor), resample=Image.NEAREST))


def build_adjlist_str(solved: SolvedMaze) -> str:
    """Iterate the maze's connection_list and emit "(r,c) <-> (r,c) ; ..." form.

    connection_list shape is (2, grid_n, grid_n):
      [0, r, c] → cell (r,c) connects DOWN to (r+1, c)
      [1, r, c] → cell (r,c) connects RIGHT to (r, c+1)
    """
    cl = solved.connection_list
    grid_n = cl.shape[1]
    edges = []
    for r in range(grid_n):
        for c in range(grid_n):
            if bool(cl[0, r, c]):
                edges.append(f"({r},{c}) <-> ({r+1},{c})")
            if bool(cl[1, r, c]):
                edges.append(f"({r},{c}) <-> ({r},{c+1})")
    return " ; ".join(edges)


def call_gemini_thinking(client, prompt_text: str, input_img: Image.Image,
                         output_img: Image.Image, model: str = GEMINI_MODEL) -> str:
    """Call Gemini 3 Flash with the two maze images and a text prompt."""
    response = client.models.generate_content(
        model=model,
        contents=[prompt_text, input_img, output_img],
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level="high"),
        ),
    )
    return response.text


def _strip_think_tags(text: str) -> str:
    """Extract the content inside <think>...</think>, tolerating missing tags."""
    if "<think>" in text:
        text = text.split("<think>", 1)[1]
    if "</think>" in text:
        text = text.split("</think>", 1)[0]
    return text.strip()


def _is_quota_error(exc: Exception) -> bool:
    """True if the exception looks like a 429 quota / rate-limit error."""
    msg = str(exc)
    if "429" in msg:
        return True
    lower = msg.lower()
    return ("quota" in lower
            or "rate limit" in lower
            or "resource_exhausted" in lower
            or "resourceexhausted" in lower)


def get_thinking_trace(client, prompt: str, answer: str,
                       input_img_path: str, output_img_path: str,
                       model: str, max_quota_retries: int = 5,
                       initial_backoff: float = 2.0) -> str:
    """Call Gemini and return the thinking trace, or "" on any failure.

    On 429 (quota / rate limit) we sleep with exponential backoff and retry
    so the sample isn't wasted — these errors mean "come back later", not
    "this sample is bad". All other errors discard the sample (caller
    generates a fresh maze instead). Loads the PIL images from disk inside
    the worker so we don't keep them in memory across a whole batch.
    """
    try:
        input_img = Image.open(input_img_path).convert("RGB")
        output_img = Image.open(output_img_path).convert("RGB")
        prompt_text = THINKING_PROMPT_TEMPLATE.format(prompt=prompt, answer=answer)
    except Exception as e:
        print(f"  Image/prompt prep error (discarding sample): {e}")
        return ""

    backoff = initial_backoff
    for attempt in range(max_quota_retries):
        try:
            raw = call_gemini_thinking(client, prompt_text, input_img, output_img, model=model)
            return _strip_think_tags(raw)
        except Exception as e:
            if _is_quota_error(e) and attempt < max_quota_retries - 1:
                print(f"  Gemini 429 quota, sleeping {backoff:.0f}s before retry "
                      f"(attempt {attempt + 1}/{max_quota_retries})")
                time.sleep(backoff)
                backoff = min(backoff * 2, 600.0)
                continue
            print(f"  Gemini error (discarding sample): {e}")
            return ""
    return ""


def build_prompt_and_answer(solved: SolvedMaze) -> tuple:
    """Returns (prompt, answer).

    prompt: <adjlist_start> ... <adjlist_end> <origin_start> (r,c) <origin_end>
            <target_start> (r,c) <target_end>
    answer: <answer> (r,c) (r,c) ... (r,c) </answer>     (the solution path)
    """
    sr, sc = [int(v) for v in solved.start_pos.tolist()]
    er, ec = [int(v) for v in solved.end_pos.tolist()]
    path = [tuple(int(v) for v in pt) for pt in solved.solution.tolist()]

    adj_str = build_adjlist_str(solved)
    prompt = (
        f"<adjlist_start> {adj_str} <adjlist_end> "
        f"<origin_start> ({sr},{sc}) <origin_end> "
        f"<target_start> ({er},{ec}) <target_end>"
    )
    path_str = " ".join(f"({r},{c})" for r, c in path)
    answer = f"<answer> {path_str} </answer>"
    return prompt, answer


def main():
    parser = argparse.ArgumentParser(
        description="Generate a small maze dataset for concurrent understanding+generation"
    )
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Total mazes to generate (e.g. 100000)")
    parser.add_argument("--min_n", type=int, default=6,
                        help="Smallest maze side (inclusive)")
    parser.add_argument("--max_n", type=int, default=20,
                        help="Largest maze side (inclusive)")
    parser.add_argument("--output_dir", type=str, default="./MDMs_maze",
                        help="Output directory for images and records JSONL")
    parser.add_argument("--upscale", type=int, default=48,
                        help="Nearest-neighbor upscale factor for the saved PNGs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--add_thinking_trace", action="store_true", default=True,
                        help="Call Gemini 3 Flash to add a reasoning trace to each record")
    parser.add_argument("--no_thinking_trace", dest="add_thinking_trace",
                        action="store_false",
                        help="Skip the Gemini thinking-trace step")
    parser.add_argument("--gemini_model", type=str, default=GEMINI_MODEL)
    parser.add_argument("--num_threads", type=int, default=4,
                        help="Parallel Gemini calls for the thinking-trace step")
    parser.add_argument("--min_trace_len", type=int, default=200,
                        help="Minimum length of a valid thinking trace; shorter traces are discarded.")
    parser.add_argument("--max_trace_len", type=int, default=2000,
                        help="Maximum length of a valid thinking trace; longer traces are discarded.")
    parser.add_argument("--overgenerate_factor", type=float, default=1.3,
                        help="Per round, generate this x remaining mazes upfront to "
                             "account for samples Gemini will discard.")
    parser.add_argument("--gen_chunk_size", type=int, default=200,
                        help="Phase 1 generates mazes in chunks of this size. Each "
                             "chunk uses a single grid_n (sampled uniformly from "
                             "[min_n, max_n]) so over many chunks all sizes are well "
                             "represented.")
    parser.add_argument("--call_timeout", type=int, default=5,
                        help="Max seconds to wait for any in-flight API future to "
                             "complete before abandoning the stuck ones and "
                             "recreating the executor.")
    parser.add_argument("--exclude_jsonl", type=str, default=None,
                        help="Optional path to another maze JSONL whose mazes "
                             "should be excluded from this run. Use this when "
                             "generating a test set: pass the train JSONL here "
                             "to guarantee zero overlap. The current --output_dir's "
                             "JSONL is always self-deduped on resume.")
    parser.add_argument("--max_gen_per_round", type=int, default=400,
                        help="Hard cap on Phase 1 batch size (Gemini path). "
                             "Without this, very large targets (e.g. 100k) "
                             "would generate 100k+ mazes upfront in a single "
                             "round and throw away most of them if the API "
                             "stalls. Smaller cap = more rounds, but each "
                             "round's work is bounded so a stall costs less.")
    parser.add_argument("--samples_per_size", type=int, default=0,
                        help="If >0, generate exactly this many mazes per "
                             "grid size; total = (max_n - min_n + 1) * "
                             "samples_per_size, and --num_samples is ignored. "
                             "Use this for balanced test sets (e.g. --min_n 3 "
                             "--max_n 24 --samples_per_size 23 → 22*23 = 506 "
                             "mazes, evenly distributed). Currently fast-path "
                             "only — for thinking traces, run a separate Gemini "
                             "pass on the same --output_dir afterwards.")
    args = parser.parse_args()
    assert args.min_n <= args.max_n, "--min_n must be <= --max_n"
    if args.samples_per_size > 0 and args.add_thinking_trace:
        raise SystemExit(
            "--samples_per_size is fast-path only. Generate the dataset first "
            "with --no_thinking_trace, then re-run on the same --output_dir "
            "WITHOUT --samples_per_size and WITH --add_thinking_trace to "
            "fill in the Gemini traces."
        )

    images_dir = os.path.join(args.output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    jsonl_path = os.path.join(args.output_dir, "maze_records.jsonl")

    def _to_output(rec):
        """Strip private / scratch fields before writing to JSONL."""
        return {k: v for k, v in rec.items()
                if not k.startswith("_") and k != "idx"}

    # Cross-split + within-run dedup. The set is populated below from
    # --exclude_jsonl (e.g. the train JSONL when generating a test split)
    # and from any existing records in this run's own JSONL (resume-safe).
    seen_fps: set = set()
    if args.exclude_jsonl:
        if not os.path.exists(args.exclude_jsonl):
            raise FileNotFoundError(
                f"--exclude_jsonl path not found: {args.exclude_jsonl}"
            )
        with open(args.exclude_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p = rec.get("prompt")
                if p:
                    seen_fps.add(_fingerprint(p))
        print(f"Loaded {len(seen_fps)} fingerprints from "
              f"{args.exclude_jsonl} to exclude.")

    def generate_stub_batch(count: int, start_idx: int, batch_seed: int,
                            fixed_n: int = None):
        """Generate `count` fresh mazes starting at filename idx `start_idx`.

        Each maze in the batch independently samples its own `grid_n` from
        [min_n, max_n] for maximum size diversity (mirrors make_jnono.py).
        We still issue ONE MazeDataset call per (size, batch) by grouping
        same-size requests, since the maze-dataset library is happiest
        generating many mazes of one size at a time.

        If `fixed_n` is given, every maze in the batch uses that grid size
        (used by the balanced --samples_per_size path).

        Mazes whose fingerprint is already in `seen_fps` (e.g. duplicates of
        the train set, or duplicates we already produced in this run) are
        dropped and their slot stays empty — the caller's outer loop will
        request another batch to make up the deficit. Returned list omits
        the dropped slots.
        """
        rng = np.random.default_rng(batch_seed)
        # Per-maze size assignment (preserves output ordering).
        if fixed_n is not None:
            sizes = [fixed_n] * count
        else:
            sizes = [int(rng.integers(args.min_n, args.max_n + 1))
                     for _ in range(count)]
        # Group local indices by size.
        by_size: dict = {}
        for local_i, n in enumerate(sizes):
            by_size.setdefault(n, []).append(local_i)

        stubs: list = [None] * count
        for grid_n, local_indices in by_size.items():
            cfg = MazeDatasetConfig(
                name=f"maze_n{grid_n}_s{batch_seed}",
                grid_n=grid_n,
                n_mazes=len(local_indices),
                maze_ctor=LatticeMazeGenerators.gen_dfs,
                seed=batch_seed * 1009 + grid_n,
            )
            try:
                ds = MazeDataset.from_config(
                    cfg, load_local=False, save_local=False, verbose=False,
                )
            except TypeError:
                ds = MazeDataset.from_config(cfg)

            for local_i, solved in zip(local_indices, ds):
                prompt, answer = build_prompt_and_answer(solved)
                fp = _fingerprint(prompt)
                if fp in seen_fps:
                    continue  # collision with exclude set or earlier in run
                seen_fps.add(fp)

                idx = start_idx + local_i
                input_px = upscale(render_input(solved), args.upscale)
                output_px = upscale(solved.as_pixels(), args.upscale)
                input_fname = f"maze_{idx:06d}_input.png"
                output_fname = f"maze_{idx:06d}_output.png"
                input_path = os.path.join(images_dir, input_fname)
                output_path = os.path.join(images_dir, output_fname)
                Image.fromarray(input_px).resize((512, 512)).save(input_path)
                Image.fromarray(output_px).resize((512, 512)).save(output_path)

                stubs[local_i] = {
                    "idx": idx,
                    "grid_n": grid_n,
                    "image_path": input_fname,
                    "edit_path": output_fname,
                    "prompt": prompt,
                    "answer_text": answer,
                    "answer_thinking": "",
                    "_input_path": input_path,
                    "_output_path": output_path,
                }
        return [s for s in stubs if s is not None]

    # Resume: count valid records already in the JSONL and find the next free
    # filename index. A record counts as "valid" iff its thinking trace is
    # longer than --min_trace_len characters; anything shorter is treated as
    # a failed Gemini call and does NOT consume a sample slot. Also tally the
    # per-grid_n distribution so balanced mode can compute its deficit.
    valid_count = 0
    successful_records = []
    len_trace = []
    existing_per_size: dict = {}
    if os.path.exists(jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Add to dedup set so resume doesn't regenerate existing mazes.
                p = rec.get("prompt")
                if p:
                    seen_fps.add(_fingerprint(p))
                gn = rec.get("grid_n")
                if isinstance(gn, int):
                    existing_per_size[gn] = existing_per_size.get(gn, 0) + 1
                trace = rec.get("answer_thinking", "")
                cjk_ratio = sum('\u4e00' <= c <= '\u9fff' for c in trace) / max(len(trace), 1)
                len_trace.append(len(trace))
                if (args.min_trace_len < len(trace) < args.max_trace_len
                        and cjk_ratio < 0.2):
                    valid_count += 1
                    successful_records.append(rec)
        print(f"Resuming: {valid_count} valid records already in JSONL "
              f"({len(seen_fps)} total fingerprints in dedup set).")

    # Advance the filename index past any existing maze_*.png on disk, so we
    # never overwrite previous attempts (failed or valid).
    existing_idxs = [
        int(re.match(r".*maze_(\d+)_input\.png", p).group(1))
        for p in glob.glob(os.path.join(images_dir, "maze_*_input.png"))
    ]
    next_idx = max(existing_idxs) + 1 if existing_idxs else 0

    if args.samples_per_size > 0:
        sizes_in_set = list(range(args.min_n, args.max_n + 1))
        target = args.samples_per_size * len(sizes_in_set)
    else:
        target = args.num_samples
    if valid_count >= target:
        print(f"Already at target ({valid_count} >= {target}). Nothing to do.")
        with open(jsonl_path.replace(".jsonl", "_successful.jsonl"), "w", encoding="utf-8") as fout:
            for rec in successful_records[:target]:
                fout.write(json.dumps(_to_output(rec)) + "\n")
        return

    # Fast path: no Gemini, no filtering. Each chunk produces `gen_chunk_size`
    # mazes with per-maze size sampling — the chunk just exists to amortize
    # MazeDataset library overhead.
    if not args.add_thinking_trace:
        # ---- Balanced mode: per-size deficit, exact counts per size ----
        if args.samples_per_size > 0:
            deficit = {}
            for n in range(args.min_n, args.max_n + 1):
                d = args.samples_per_size - existing_per_size.get(n, 0)
                if d > 0:
                    deficit[n] = d
            total_needed = sum(deficit.values())
            print(f"\nBalanced mode: {args.samples_per_size}/size x "
                  f"{args.max_n - args.min_n + 1} sizes "
                  f"= {target} target ({total_needed} more needed). "
                  f"Per-size deficit: {deficit}")
            with open(jsonl_path, "a", encoding="utf-8") as fout:
                pbar = tqdm(total=total_needed, desc="Balanced gen",
                            file=sys.stdout, mininterval=1.0)
                try:
                    for n, needed in deficit.items():
                        while needed > 0:
                            this_count = min(args.gen_chunk_size, needed)
                            stubs = generate_stub_batch(
                                this_count, next_idx,
                                batch_seed=args.seed + next_idx,
                                fixed_n=n,
                            )
                            next_idx += len(stubs)
                            for rec in stubs:
                                if needed <= 0:
                                    break
                                fout.write(json.dumps(_to_output(rec)) + "\n")
                                needed -= 1
                                pbar.update(1)
                            fout.flush()
                finally:
                    pbar.close()
            print(f"\nDone. Balanced test set written.")
            print(f"  Images:  {images_dir}")
            print(f"  Records: {jsonl_path}")
            return

        # ---- Uniform-random mode (the original behavior) ----
        remaining = target - valid_count
        print(f"\nGenerating {remaining} mazes (no thinking trace), "
              f"sizes {args.min_n}..{args.max_n}, chunked by {args.gen_chunk_size}.")
        with open(jsonl_path, "a", encoding="utf-8") as fout:
            written = 0
            pbar = tqdm(total=remaining, desc="Generating",
                        file=sys.stdout, mininterval=1.0)
            try:
                while written < remaining:
                    this_count = min(args.gen_chunk_size, remaining - written)
                    stubs = generate_stub_batch(
                        this_count, next_idx,
                        batch_seed=args.seed + next_idx,
                    )
                    next_idx += this_count
                    for rec in stubs:
                        fout.write(json.dumps(_to_output(rec)) + "\n")
                        written += 1
                        pbar.update(1)
                    fout.flush()
            finally:
                pbar.close()
        print(f"\nWrote {remaining} records (no thinking trace).")
        print(f"  Images:  {images_dir}")
        print(f"  Records: {jsonl_path}")
        return

    # Gemini path: generate + filter in batches until we reach `target` valid
    api_key = os.environ.get("GOOGLE_API_KEY")
    assert api_key, "Please set the GOOGLE_API_KEY environment variable"
    client = genai.Client(api_key=api_key)

    def _job(rec):
        trace = get_thinking_trace(
            client,
            prompt=rec["prompt"],
            answer=rec["answer_text"],
            input_img_path=rec["_input_path"],
            output_img_path=rec["_output_path"],
            model=args.gemini_model,
        )
        return rec, trace

    # Strict two-phase per round: first generate ALL needed mazes upfront
    # (writing every image to disk), then call Gemini in parallel for the
    # whole batch. If short on valid samples after the API phase, do another
    # round generating only the deficit. This decouples slow maze generation
    # (large grid_n, e.g. 20x20) from Gemini API latency — neither phase
    # blocks within the other.
    pbar = tqdm(total=target, initial=valid_count, desc="Valid samples",
                file=sys.stdout, mininterval=1.0, disable=False)
    with open(jsonl_path, "a", encoding="utf-8") as fout:
        while valid_count < target:
            remaining = target - valid_count
            gen_count = max(int(remaining * args.overgenerate_factor),
                            args.num_threads * 2)
            # Cap each round so a single API stall can't waste an enormous
            # batch of pre-generated mazes. Many small rounds > one giant one.
            gen_count = min(gen_count, args.max_gen_per_round)
            print(f"\nPhase 1: generating {gen_count} mazes "
                  f"(idx {next_idx}..{next_idx + gen_count - 1}) in chunks "
                  f"of {args.gen_chunk_size}...")
            stubs = []
            chunk_idx = next_idx
            gen_pbar = tqdm(total=gen_count, desc="Phase 1: gen+save",
                            file=sys.stdout, mininterval=1.0, disable=False)
            try:
                while chunk_idx < next_idx + gen_count:
                    this_count = min(args.gen_chunk_size,
                                     next_idx + gen_count - chunk_idx)
                    chunk_stubs = generate_stub_batch(
                        this_count, chunk_idx,
                        batch_seed=args.seed + chunk_idx,
                    )
                    stubs.extend(chunk_stubs)
                    chunk_idx += this_count
                    gen_pbar.update(this_count)
            finally:
                gen_pbar.close()
            next_idx += gen_count

            print(f"Phase 2: calling Gemini on {len(stubs)} stubs "
                  f"({args.num_threads} threads)...")
            executor = ThreadPoolExecutor(max_workers=args.num_threads)
            api_pbar = tqdm(total=len(stubs), desc="Phase 2: API",
                            file=sys.stdout, mininterval=1.0, disable=False)
            try:
                pending = {executor.submit(_job, rec) for rec in stubs}
                # If no future progresses in call_timeout seconds we assume
                # they're stuck and abandon them.
                while pending and valid_count < target:
                    done, pending = wait(
                        pending,
                        timeout=args.call_timeout,
                        return_when=FIRST_COMPLETED,
                    )
                    if not done:
                        print(f"  Stall: no completions in "
                              f"{args.call_timeout}s, abandoning "
                              f"{len(pending)} stuck futures.")
                        break
                    for future in done:
                        api_pbar.update(1)
                        try:
                            rec, trace = future.result()
                        except Exception as e:
                            print(f"  Gemini error: {e}, discarding sample")
                            continue
                        rec["answer_thinking"] = trace
                        cjk_ratio = sum('\u4e00' <= c <= '\u9fff' for c in trace) / max(len(trace), 1)
                        if (args.min_trace_len < len(trace) < args.max_trace_len
                                and cjk_ratio < 0.2):
                            fout.write(json.dumps(_to_output(rec)) + "\n")
                            fout.flush()
                            os.fsync(fout.fileno())
                            valid_count += 1
                            pbar.update(1)
                        # else: discard — image stays on disk as orphan.
            finally:
                api_pbar.close()
                executor.shutdown(wait=False, cancel_futures=True)
    pbar.close()

    print(f"\nDone. {valid_count} valid samples.")
    print(f"  Images:  {images_dir}")
    print(f"  Records: {jsonl_path}")


if __name__ == "__main__":
    main()
