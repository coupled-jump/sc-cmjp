"""Nonogram (Picross) dataset for concurrent understanding + generation.

Each sample produces:
  - input image  : empty NxN grid with row/col clue numbers in the margins
  - output image : the same grid with cells filled to satisfy the clues
                   (revealing a pixel-art picture)
  - prompt       : <size> N </size>
                   <rows_start> 2,1 ; 1,1,1 ; ... <rows_end>
                   <cols_start> 3 ; 2,1 ; ...     <cols_end>
  - answer       : <answer> row 0: (0-1)(3) ; row 1: (0)(2)(4) ; ... </answer>

Record schema mirrors make_jmaze.py, so the same pre-tokenization + training
pipeline is reused unchanged:
    {image_path, edit_path, prompt, answer_text, answer_thinking}

`answer_thinking` is filled later by Gemini 3 Flash (same flow as
make_jmaze.py); pass --add_thinking_trace to enable it. By default the
fast path generates the dataset without traces — the trace pass can be run
afterwards on the JSONL.

Difficulty is controlled by --min_n / --max_n (5..50). Patterns are a mix
of random-density, blob, and primitive-shape generators to avoid pure noise.
"""

import argparse
import glob
import hashlib
import json
import os
import re
from concurrent.futures import (
    FIRST_COMPLETED, ThreadPoolExecutor, wait,
)


def _fingerprint(prompt: str) -> str:
    """Stable short hash of a nonogram prompt — uniquely identifies the
    PUZZLE (prompt = size + row clues + col clues). Used for cross-split
    dedup so a generated test puzzle cannot collide with anything in train.

    Two patterns with identical clues hash to the same fingerprint, which is
    correct: from the model's perspective they're the same puzzle (same input)
    and using one in test after seeing the other in train would be unfair.
    """
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


_SIZE_RE = re.compile(r"<size>\s*(\d+)\s*</size>")


def _parse_size_from_prompt(prompt: str):
    m = _SIZE_RE.search(prompt or "")
    return int(m.group(1)) if m else None

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from google import genai
from google.genai import types


GEMINI_MODEL = "gemini-3-flash-preview"


THINKING_PROMPT_TEMPLATE = """Task: Synthesize a parallel-reasoning trace for a nonogram (picross) puzzle.

### Inputs:
1. Source image: empty NxN grid with row clue numbers along the left margin and column clue numbers along the top margin.
2. Target image: the same grid with cells filled to satisfy every clue, revealing a pixel-art picture.
3. Puzzle structure as text (size + row clues + column clues):
{prompt}
4. Ground-truth solution (filled cell ranges per row):
{answer}

### Objective:
Write a holistic reasoning trace that reflects parallel constraint propagation,
NOT row-by-row sequential solving.
- Briefly describe the puzzle (grid size, rough shape of the revealed picture).
- Identify the most globally-constraining lines first: rows or columns where
  the sum of clues plus required gaps equals N (full-line forces), or lines
  whose single largest clue produces "definite-fill" cells via the
  left-most / right-most overlap argument.
- Describe how column constraints and row constraints tighten each other
  concurrently: a forced fill produced by a row clue confirms a position in
  some column's clue list, which can in turn unlock more rows.
- Avoid sequential "first solve row 0, then row 1" prose. Emphasize the
  bidirectional, global interplay between row and column constraints.
- Write in natural prose, no bullet lists. Keep it under 250 words.

### Output format (strict — respond with exactly this tag and nothing else):
<think>
[Your reasoning trace]
</think>
"""


# ---------------------------------------------------------------------------
# Pattern generators
# ---------------------------------------------------------------------------
# Generators are biased toward producing MULTI-RUN rows/columns (i.e. line
# clues like [3,2,4] rather than single [9]). Pure connected blobs collapse
# to single-clue lines, so they are deweighted in the mix.

def gen_random_dense(n, rng):
    """Higher-density random fills — naturally has many runs per line."""
    density = float(rng.uniform(0.4, 0.6))
    return rng.random((n, n)) < density


def gen_blob(n, rng):
    """Plant a few seeds, grow them via random-walk to a target fill ratio."""
    grid = np.zeros((n, n), dtype=bool)
    num_seeds = max(1, int(rng.integers(1, max(2, n // 3 + 1))))
    for _ in range(num_seeds):
        grid[int(rng.integers(n)), int(rng.integers(n))] = True
    target = int(n * n * float(rng.uniform(0.3, 0.55)))
    max_iters = target * 8 + 50
    iters = 0
    while int(grid.sum()) < target and iters < max_iters:
        iters += 1
        rs, cs = np.where(grid)
        if len(rs) == 0:
            grid[int(rng.integers(n)), int(rng.integers(n))] = True
            continue
        idx = int(rng.integers(len(rs)))
        r, c = int(rs[idx]), int(cs[idx])
        dr, dc = [(-1, 0), (1, 0), (0, -1), (0, 1)][int(rng.integers(4))]
        nr, nc = r + dr, c + dc
        if 0 <= nr < n and 0 <= nc < n:
            grid[nr, nc] = True
    return grid


def gen_multi_blob(n, rng):
    """Several scattered, independently-grown blobs → multiple runs per row."""
    grid = np.zeros((n, n), dtype=bool)
    num_components = max(2, int(rng.integers(2, max(3, n // 3 + 1))))
    per_target = max(3, int(n * n * float(rng.uniform(0.25, 0.5)) / num_components))
    for _ in range(num_components):
        local = np.zeros((n, n), dtype=bool)
        local[int(rng.integers(n)), int(rng.integers(n))] = True
        max_iters = per_target * 6 + 20
        iters = 0
        while int(local.sum()) < per_target and iters < max_iters:
            iters += 1
            rs, cs = np.where(local)
            if len(rs) == 0:
                break
            idx = int(rng.integers(len(rs)))
            r, c = int(rs[idx]), int(cs[idx])
            dr, dc = [(-1, 0), (1, 0), (0, -1), (0, 1)][int(rng.integers(4))]
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                local[nr, nc] = True
        grid |= local
    return grid


def gen_smoothed_noise(n, rng):
    """Bicubic-upscale of coarse noise → multi-component irregular shapes."""
    coarse_n = max(3, int(n * float(rng.uniform(0.18, 0.45))))
    coarse = (rng.random((coarse_n, coarse_n)) * 255).astype(np.uint8)
    img = Image.fromarray(coarse, mode="L").resize((n, n), resample=Image.BICUBIC)
    arr = np.array(img) / 255.0
    threshold = float(rng.uniform(0.42, 0.58))
    return arr > threshold


def gen_dotted(n, rng):
    """Sparse multi-cell clusters scattered everywhere — many short runs."""
    grid = np.zeros((n, n), dtype=bool)
    num_clusters = max(3, int(n * n * float(rng.uniform(0.05, 0.14))))
    for _ in range(num_clusters):
        cr, cc = int(rng.integers(n)), int(rng.integers(n))
        sz = int(rng.integers(1, 3))
        for dr in range(-sz, sz + 1):
            for dc in range(-sz, sz + 1):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < n and 0 <= nc < n and (abs(dr) + abs(dc) <= sz):
                    grid[nr, nc] = True
    return grid


def gen_glyph(n, rng):
    """Render a random ASCII letter/digit — naturally has internal holes/breaks.

    Returns None for n<8 (too small to render a recognizable glyph).
    """
    if n < 8:
        return None
    chars = list("ABEFGHKMNPRSTUVWXYZ234678&%@#?+")
    char = str(rng.choice(chars))
    hi = n * 6
    img = Image.new("L", (hi, hi), 0)
    d = ImageDraw.Draw(img)
    fsize = int(hi * 0.85)
    font = get_font(fsize)
    try:
        bbox = d.textbbox((0, 0), char, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = (hi - w) // 2 - bbox[0]
        y = (hi - h) // 2 - bbox[1]
    except AttributeError:
        x = y = 0
    d.text((x, y), char, fill=255, font=font)
    img_small = img.resize((n, n), resample=Image.LANCZOS)
    arr = np.array(img_small) > 100
    return arr


def gen_shape(n, rng):
    """Random primitive shape (rect, ellipse, plus, diamond, frame, triangle)."""
    if n < 3:
        # Too small for a meaningful shape — just fill the whole region.
        return np.ones((n, n), dtype=bool)
    kind = str(rng.choice(["rect", "ellipse", "plus", "diamond", "frame", "triangle"]))

    margin_lo = max(0, n // 8)
    r0 = int(rng.integers(0, max(1, margin_lo + 1)))
    c0 = int(rng.integers(0, max(1, margin_lo + 1)))
    r1 = int(rng.integers(max(r0 + 2, n - max(1, margin_lo)), n))
    c1 = int(rng.integers(max(c0 + 2, n - max(1, margin_lo)), n))
    r1 = min(n - 1, max(r1, r0 + 2))
    c1 = min(n - 1, max(c1, c0 + 2))

    rs, cs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    if kind == "rect":
        grid = (rs >= r0) & (rs <= r1) & (cs >= c0) & (cs <= c1)
    elif kind == "ellipse":
        cy, cx = (r0 + r1) / 2.0, (c0 + c1) / 2.0
        ry, rx = max(1.0, (r1 - r0) / 2.0), max(1.0, (c1 - c0) / 2.0)
        grid = ((rs - cy) ** 2 / ry ** 2 + (cs - cx) ** 2 / rx ** 2) <= 1.0
    elif kind == "plus":
        cy, cx = (r0 + r1) // 2, (c0 + c1) // 2
        thick = max(1, (r1 - r0) // 4)
        h_arm = (rs >= cy - thick) & (rs <= cy + thick) & (cs >= c0) & (cs <= c1)
        v_arm = (cs >= cx - thick) & (cs <= cx + thick) & (rs >= r0) & (rs <= r1)
        grid = h_arm | v_arm
    elif kind == "diamond":
        cy, cx = (r0 + r1) / 2.0, (c0 + c1) / 2.0
        d = max(1.0, min(r1 - r0, c1 - c0) / 2.0)
        grid = (np.abs(rs - cy) + np.abs(cs - cx)) <= d
    elif kind == "frame":
        outer = (rs >= r0) & (rs <= r1) & (cs >= c0) & (cs <= c1)
        thick = max(1, min(r1 - r0, c1 - c0) // 5)
        inner = ((rs >= r0 + thick) & (rs <= r1 - thick) &
                 (cs >= c0 + thick) & (cs <= c1 - thick))
        grid = outer & ~inner
    else:  # triangle
        h = r1 - r0
        w = c1 - c0
        cx = (c0 + c1) / 2.0
        progress = np.clip((rs - r0) / max(1.0, h), 0.0, 1.0)
        half_w = progress * (w / 2.0)
        grid = (rs >= r0) & (rs <= r1) & (np.abs(cs - cx) <= half_w)
    return grid.astype(bool)


def gen_multi_shape(n, rng):
    """2-4 disjoint primitive sub-shapes overlaid in different sub-regions."""
    grid = np.zeros((n, n), dtype=bool)
    num = int(rng.integers(2, max(3, n // 5 + 2)))
    for _ in range(num):
        # Sub-shapes need at least 3 cells per side to render a meaningful primitive.
        lo, hi = 3, max(4, n // 2 + 1)
        sub_size = int(rng.integers(lo, hi))
        sub_size = min(sub_size, n - 1)
        if sub_size < 3:
            continue
        r0 = int(rng.integers(0, n - sub_size + 1))
        c0 = int(rng.integers(0, n - sub_size + 1))
        sub = gen_shape(sub_size, rng)
        grid[r0:r0 + sub_size, c0:c0 + sub_size] |= sub
    return grid


def avg_clue_count(grid):
    """Average number of clues per line (rows + cols). >1 means multi-run."""
    n = grid.shape[0]
    total = 0
    for r in range(n):
        total += len(line_clues(grid[r]))
    for c in range(n):
        total += len(line_clues(grid[:, c]))
    return total / (2 * n)


def gen_pattern(n, rng):
    """Pick a random generator and reject trivial / too-simple patterns.

    Bias the mix toward generators that yield multiple runs per line, and
    enforce a minimum average-clue-count threshold (looser for tiny grids).
    """
    if n <= 7:
        min_avg = 1.1
    elif n <= 15:
        min_avg = 1.5
    elif n <= 30:
        min_avg = 2.0
    else:
        min_avg = 2.5

    GENS = [
        ("random_dense", 0.18),
        ("multi_blob",   0.18),
        ("smoothed",     0.18),
        ("dotted",       0.10),
        ("glyph",        0.12),
        ("multi_shape",  0.12),
        ("blob",         0.06),
        ("shape",        0.06),
    ]
    kinds = [k for k, _ in GENS]
    probs = np.array([p for _, p in GENS], dtype=float)
    probs = probs / probs.sum()

    last = None
    for _ in range(20):
        kind = str(rng.choice(kinds, p=probs))
        if kind == "random_dense":
            grid = gen_random_dense(n, rng)
        elif kind == "multi_blob":
            grid = gen_multi_blob(n, rng)
        elif kind == "smoothed":
            grid = gen_smoothed_noise(n, rng)
        elif kind == "dotted":
            grid = gen_dotted(n, rng)
        elif kind == "glyph":
            grid = gen_glyph(n, rng)
            if grid is None:
                continue
        elif kind == "multi_shape":
            grid = gen_multi_shape(n, rng)
        elif kind == "blob":
            grid = gen_blob(n, rng)
        else:
            grid = gen_shape(n, rng)

        s = int(grid.sum())
        last = grid
        if s >= n and s <= n * n - n and avg_clue_count(grid) >= min_avg:
            return grid
    return last


# ---------------------------------------------------------------------------
# Clues + answer text
# ---------------------------------------------------------------------------

def line_clues(line):
    """Run-length encoding of True runs. Empty lines return [0]."""
    runs, cur = [], 0
    for v in line:
        if v:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    return runs if runs else [0]


def line_ranges_str(line):
    """E.g. [T,T,F,T,F,T,T,T] -> '(0-1)(3)(5-7)'. All-False -> '()'."""
    parts, i, n = [], 0, len(line)
    while i < n:
        if line[i]:
            j = i
            while j < n and line[j]:
                j += 1
            parts.append(f"({i}-{j-1})" if j - i > 1 else f"({i})")
            i = j
        else:
            i += 1
    return "".join(parts) if parts else "()"


def build_prompt_and_answer(grid):
    n = grid.shape[0]
    rows = " ; ".join(",".join(str(c) for c in line_clues(grid[r])) for r in range(n))
    cols = " ; ".join(",".join(str(c) for c in line_clues(grid[:, c])) for c in range(n))
    prompt = (
        f"<size> {n} </size> "
        f"<rows_start> {rows} <rows_end> "
        f"<cols_start> {cols} <cols_end>"
    )
    answer_lines = [f"row {r}: {line_ranges_str(grid[r])}" for r in range(n)]
    answer = f"<answer> {' ; '.join(answer_lines)} </answer>"
    return prompt, answer


# ---------------------------------------------------------------------------
# Image rendering
# ---------------------------------------------------------------------------

_FONT_CACHE = {}

def get_font(size):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            f = ImageFont.truetype(name, size)
            _FONT_CACHE[size] = f
            return f
        except (OSError, IOError):
            continue
    _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def render_nonogram(grid, *, fill, image_size=512):
    """Render either source (fill=False) or target (fill=True) as a clean
    nonogram puzzle: clue cells with light-gray background, full grid borders,
    thicker separator between clue area and play area, every-5 thicker grid
    lines. Clue text is drawn one number per cell (right/bottom-justified to
    the play area) so it stays aligned regardless of clue list length.
    """
    n = grid.shape[0]
    row_clues_list = [line_clues(grid[r]) for r in range(n)]
    col_clues_list = [line_clues(grid[:, c]) for c in range(n)]
    max_rc = max(len(c) for c in row_clues_list)
    max_cc = max(len(c) for c in col_clues_list)

    total_cols = max_rc + n
    total_rows = max_cc + n

    pad = max(2, int(image_size * 0.03))
    available = image_size - 2 * pad
    cell = max(2, available // max(total_cols, total_rows))
    layout_w = total_cols * cell
    layout_h = total_rows * cell
    off_x = (image_size - layout_w) // 2
    off_y = (image_size - layout_h) // 2

    grid_left = off_x + max_rc * cell
    grid_top = off_y + max_cc * cell
    grid_right = grid_left + n * cell
    grid_bottom = grid_top + n * cell
    layout_left = off_x
    layout_top = off_y
    layout_right = off_x + layout_w
    layout_bottom = off_y + layout_h

    img = Image.new("RGB", (image_size, image_size), "white")
    draw = ImageDraw.Draw(img)

    # 1. Backgrounds for clue cells + corner
    clue_bg = (235, 235, 235)
    corner_bg = (215, 215, 215)
    draw.rectangle([grid_left, layout_top, layout_right, grid_top], fill=clue_bg)
    draw.rectangle([layout_left, grid_top, grid_left, layout_bottom], fill=clue_bg)
    draw.rectangle([layout_left, layout_top, grid_left, grid_top], fill=corner_bg)

    # 2. Filled play-area cells (target only)
    if fill:
        for r in range(n):
            for c in range(n):
                if grid[r, c]:
                    x0 = grid_left + c * cell
                    y0 = grid_top + r * cell
                    draw.rectangle([x0, y0, x0 + cell, y0 + cell], fill="black")

    # 3. Thin gray cell borders for ALL clue + grid cells
    thin_color = (180, 180, 180)
    for i in range(total_cols + 1):
        x = off_x + i * cell
        draw.line([(x, layout_top), (x, layout_bottom)], fill=thin_color, width=1)
    for j in range(total_rows + 1):
        y = off_y + j * cell
        draw.line([(layout_left, y), (layout_right, y)], fill=thin_color, width=1)
    # Repaint the corner so its internal lines disappear.
    draw.rectangle([layout_left, layout_top, grid_left, grid_top], fill=corner_bg)

    # 4. Thicker every-5 separators inside the play area
    thick_w = max(2, cell // 8)
    for k in range(0, n + 1, 5):
        y = grid_top + k * cell
        x = grid_left + k * cell
        draw.line([(grid_left, y), (grid_right, y)], fill="black", width=thick_w)
        draw.line([(x, grid_top), (x, grid_bottom)], fill="black", width=thick_w)

    # 5. Outer border for the whole layout + thick clue/grid divider
    border_w = max(2, cell // 8)
    draw.rectangle(
        [layout_left, layout_top, layout_right - 1, layout_bottom - 1],
        outline="black", width=border_w,
    )
    draw.line([(grid_left, layout_top), (grid_left, layout_bottom)],
              fill="black", width=border_w)
    draw.line([(layout_left, grid_top), (layout_right, grid_top)],
              fill="black", width=border_w)

    # 6. Clue text — one number per cell, right/bottom-justified to the grid
    font_size = max(6, int(cell * 0.65))
    font = get_font(font_size)

    def draw_centered(text, c_idx, r_idx):
        x0 = off_x + c_idx * cell
        y0 = off_y + r_idx * cell
        try:
            tw = int(draw.textlength(text, font=font))
        except AttributeError:
            tw = len(text) * font_size // 2
        tx = x0 + (cell - tw) // 2
        ty = y0 + (cell - font_size) // 2
        draw.text((tx, ty), text, fill="black", font=font)

    for r in range(n):
        clues = row_clues_list[r]
        for i, clue in enumerate(reversed(clues)):
            draw_centered(str(clue), max_rc - 1 - i, max_cc + r)

    for c in range(n):
        clues = col_clues_list[c]
        for i, clue in enumerate(reversed(clues)):
            draw_centered(str(clue), max_rc + c, max_cc - 1 - i)

    return img


# ---------------------------------------------------------------------------
# Gemini thinking trace
# ---------------------------------------------------------------------------

def call_gemini_thinking(client, prompt_text, input_img, output_img, model=GEMINI_MODEL):
    response = client.models.generate_content(
        model=model,
        contents=[prompt_text, input_img, output_img],
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level="high"),
        ),
    )
    return response.text


def _strip_think_tags(text):
    if "<think>" in text:
        text = text.split("<think>", 1)[1]
    if "</think>" in text:
        text = text.split("</think>", 1)[0]
    return text.strip()


def get_thinking_trace(client, prompt, answer, input_img_path, output_img_path, model):
    try:
        input_img = Image.open(input_img_path).convert("RGB")
        output_img = Image.open(output_img_path).convert("RGB")
        prompt_text = THINKING_PROMPT_TEMPLATE.format(prompt=prompt, answer=answer)
        raw = call_gemini_thinking(client, prompt_text, input_img, output_img, model=model)
        return _strip_think_tags(raw)
    except Exception as e:
        print(f"  Gemini error (discarding sample): {e}")
        return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate a nonogram (picross) dataset for concurrent understanding+generation"
    )
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of samples to produce (e.g. 100000)")
    parser.add_argument("--min_n", type=int, default=5,
                        help="Smallest grid side")
    parser.add_argument("--max_n", type=int, default=25,
                        help="Largest grid side")
    parser.add_argument("--image_size", type=int, default=512,
                        help="Output PNG size (square)")
    parser.add_argument("--output_dir", type=str, default="./Nonogram_Dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--add_thinking_trace", action="store_true", default=False,
                        help="Also call Gemini 3 Flash to add a reasoning trace")
    parser.add_argument("--gemini_model", type=str, default=GEMINI_MODEL)
    parser.add_argument("--num_threads", type=int, default=4,
                        help="Parallel Gemini calls during the thinking-trace step")
    parser.add_argument("--min_trace_len", type=int, default=250)
    parser.add_argument("--max_trace_len", type=int, default=1500)
    parser.add_argument("--overgenerate_factor", type=float, default=1.3,
                        help="Per-batch over-generation factor for Gemini path")
    parser.add_argument("--max_batch_size", type=int, default=200)
    parser.add_argument("--call_timeout", type=int, default=5)
    parser.add_argument("--samples_per_size", type=int, default=0,
                        help="If >0, generate exactly this many samples per "
                             "grid size; total = (max_n - min_n + 1) * "
                             "samples_per_size, and --num_samples is ignored. "
                             "Use this for balanced test sets (e.g. --min_n 5 "
                             "--max_n 25 --samples_per_size 20 → 21*20 = 420 "
                             "samples, 20 of each size). Currently fast-path "
                             "only — combine with --add_thinking_trace by "
                             "running the Gemini pass separately afterwards.")
    parser.add_argument("--exclude_jsonl", type=str, default=None,
                        help="Optional JSONL whose nonograms (prompt-level) "
                             "must be excluded from this run. Pass the train "
                             "JSONL when generating a test set to guarantee "
                             "zero overlap.")
    args = parser.parse_args()

    assert args.min_n >= 2 and args.max_n >= args.min_n
    if args.samples_per_size > 0 and args.add_thinking_trace:
        raise SystemExit(
            "--samples_per_size is fast-path only. Generate the dataset first "
            "without --add_thinking_trace, then re-run on the same --output_dir "
            "with --add_thinking_trace to fill in the Gemini traces."
        )

    images_dir = os.path.join(args.output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    jsonl_path = os.path.join(args.output_dir, "nonogram_records.jsonl")

    def _to_output(rec):
        return {k: v for k, v in rec.items() if not k.startswith("_")}

    # Cross-split + within-run dedup. Populated below from --exclude_jsonl
    # and from this run's own JSONL (resume-safe). Every newly generated
    # puzzle is added to the set so we don't repeat ourselves.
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

    def generate_stub_batch(count, start_idx, batch_seed, fixed_n=None):
        """Generate up to `count` nonograms, save PNGs, return stub records.

        Each puzzle's fingerprint is checked against `seen_fps` BEFORE saving
        images, so duplicates don't leave orphan PNGs. The returned list may
        be shorter than `count` when dedup drops some.

        If `fixed_n` is set, all puzzles in the batch use that grid size;
        otherwise size is sampled uniformly per puzzle from [min_n, max_n].
        """
        rng = np.random.default_rng(batch_seed)
        stubs = []
        next_local = 0
        for _ in range(count):
            n = (fixed_n if fixed_n is not None
                 else int(rng.integers(args.min_n, args.max_n + 1)))
            grid = gen_pattern(n, rng)
            prompt, answer = build_prompt_and_answer(grid)
            fp = _fingerprint(prompt)
            if fp in seen_fps:
                continue
            seen_fps.add(fp)

            input_img = render_nonogram(grid, fill=False, image_size=args.image_size)
            output_img = render_nonogram(grid, fill=True, image_size=args.image_size)

            idx = start_idx + next_local
            next_local += 1
            input_fname = f"nono_{idx:06d}_input.png"
            output_fname = f"nono_{idx:06d}_output.png"
            input_path = os.path.join(images_dir, input_fname)
            output_path = os.path.join(images_dir, output_fname)
            input_img.save(input_path, optimize=True)
            output_img.save(output_path, optimize=True)

            stubs.append({
                "image_path": input_fname,
                "edit_path": output_fname,
                "prompt": prompt,
                "answer_text": answer,
                "answer_thinking": "",
                "_input_path": input_path,
                "_output_path": output_path,
                "_idx": idx,
            })
        return stubs

    # ------------------------------------------------------------------
    # Resume: count valid records already on disk + populate dedup set
    # + count per-size for balanced mode
    # ------------------------------------------------------------------
    valid_count = 0
    existing_per_size: dict = {}
    if os.path.exists(jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p = rec.get("prompt")
                if p:
                    seen_fps.add(_fingerprint(p))
                    n = _parse_size_from_prompt(p)
                    if n is not None:
                        existing_per_size[n] = existing_per_size.get(n, 0) + 1
                if not args.add_thinking_trace:
                    valid_count += 1
                else:
                    trace = rec.get("answer_thinking", "")
                    cjk = sum('一' <= c <= '鿿' for c in trace) / max(len(trace), 1)
                    if (args.min_trace_len < len(trace) < args.max_trace_len
                            and cjk < 0.2):
                        valid_count += 1
        print(f"Resuming: {valid_count} valid records already in JSONL "
              f"({len(seen_fps)} fingerprints in dedup set).")

    existing_idxs = []
    for p in glob.glob(os.path.join(images_dir, "nono_*_input.png")):
        m = re.match(r".*nono_(\d+)_input\.png$", p)
        if m:
            existing_idxs.append(int(m.group(1)))
    next_idx = max(existing_idxs) + 1 if existing_idxs else 0

    if args.samples_per_size > 0:
        sizes_in_test = list(range(args.min_n, args.max_n + 1))
        target = args.samples_per_size * len(sizes_in_test)
    else:
        target = args.num_samples
    if valid_count >= target:
        print(f"Already at target ({valid_count} >= {target}). Nothing to do.")
        return

    # ------------------------------------------------------------------
    # Fast path: no Gemini, no filtering
    # ------------------------------------------------------------------
    if not args.add_thinking_trace:
        # ---- Balanced mode: per-size deficit, exact counts per size ----
        if args.samples_per_size > 0:
            deficit = {}
            for n in range(args.min_n, args.max_n + 1):
                d = args.samples_per_size - existing_per_size.get(n, 0)
                if d > 0:
                    deficit[n] = d
            total_needed = sum(deficit.values())
            print(f"Balanced mode: {args.samples_per_size}/size x "
                  f"{args.max_n - args.min_n + 1} sizes "
                  f"= {target} target ({total_needed} more needed). "
                  f"Per-size deficit: {deficit}")
            with open(jsonl_path, "a", encoding="utf-8") as fout:
                pbar = tqdm(total=total_needed, desc="Balanced gen")
                for n, needed in deficit.items():
                    while needed > 0:
                        batch = min(args.max_batch_size, max(needed, 32))
                        stubs = generate_stub_batch(
                            batch, next_idx, args.seed + next_idx, fixed_n=n,
                        )
                        next_idx += len(stubs)
                        for rec in stubs:
                            if needed <= 0:
                                break
                            fout.write(json.dumps(_to_output(rec)) + "\n")
                            needed -= 1
                            pbar.update(1)
                        fout.flush()
                pbar.close()
            print(f"\nDone. Balanced test set written.")
            print(f"  Images:  {images_dir}")
            print(f"  Records: {jsonl_path}")
            return

        # ---- Uniform-random mode (the original behavior) ----
        remaining = target - valid_count
        print(f"Generating {remaining} samples (no thinking trace) -> {args.output_dir}")
        with open(jsonl_path, "a", encoding="utf-8") as fout:
            pbar = tqdm(total=remaining)
            written = 0
            while written < remaining:
                batch = min(args.max_batch_size, remaining - written)
                stubs = generate_stub_batch(batch, next_idx, args.seed + next_idx)
                next_idx += len(stubs)
                for rec in stubs:
                    fout.write(json.dumps(_to_output(rec)) + "\n")
                    written += 1
                    pbar.update(1)
                fout.flush()
            pbar.close()
        print(f"\nDone. Wrote {remaining} records.")
        print(f"  Images:  {images_dir}")
        print(f"  Records: {jsonl_path}")
        return

    # ------------------------------------------------------------------
    # Gemini path: generate + filter in batches until we reach `target`
    # ------------------------------------------------------------------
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

    pbar = tqdm(total=target, initial=valid_count, desc="Valid samples")
    with open(jsonl_path, "a", encoding="utf-8") as fout:
        while valid_count < target:
            remaining = target - valid_count
            batch_size = max(int(remaining * args.overgenerate_factor),
                             args.num_threads * 2)
            batch_size = min(batch_size, args.max_batch_size)

            print(f"\nGenerating batch of {batch_size} nonograms "
                  f"(idx start {next_idx})...")
            stubs = generate_stub_batch(batch_size, next_idx, args.seed + next_idx)
            # Advance only by actual saves (dedup may drop some).
            next_idx += len(stubs)

            executor = ThreadPoolExecutor(max_workers=args.num_threads)
            try:
                pending = {executor.submit(_job, rec) for rec in stubs}
                while pending and valid_count < target:
                    done, pending = wait(
                        pending, timeout=args.call_timeout,
                        return_when=FIRST_COMPLETED,
                    )
                    if not done:
                        print(f"  Stall detected: no completions in "
                              f"{args.call_timeout}s, abandoning "
                              f"{len(pending)} stuck futures.")
                        break
                    for future in done:
                        try:
                            rec, trace = future.result()
                        except Exception as e:
                            print(f"  Gemini error: {e}, discarding")
                            continue
                        rec["answer_thinking"] = trace
                        cjk = sum('一' <= c <= '鿿' for c in trace) / max(len(trace), 1)
                        if (args.min_trace_len < len(trace) < args.max_trace_len
                                and cjk < 0.2):
                            fout.write(json.dumps(_to_output(rec)) + "\n")
                            fout.flush()
                            os.fsync(fout.fileno())
                            valid_count += 1
                            pbar.update(1)
                        # else: discard — orphan PNGs stay on disk
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
    pbar.close()

    print(f"\nDone. {valid_count} valid samples.")
    print(f"  Images:  {images_dir}")
    print(f"  Records: {jsonl_path}")


if __name__ == "__main__":
    main()
