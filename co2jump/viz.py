"""Visualization: grounding boxes from the model's own text, and joint text + image trajectories.

Trajectory frames follow the paper/poster legend:

    ▮ grey block   masked token          [green]  revealed at this step (birth jump)
    [pink]         remasked at this step (death jump, self-correction)
"""

from __future__ import annotations

import colorsys
import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# "category (attr, attr) [idx]: [x1, y1, x2, y2]" on a 0-1000 canvas (JEdit-1M format)
_BOX_RE = re.compile(
    r"^\s*(?P<name>[^\[\]\n():]+?)\s*(?:\((?P<attrs>[^)\n]*)\))?\s*\[(?P<idx>\d+)\]\s*:\s*"
    r"\[\s*(?P<x1>-?\d+)\s*,\s*(?P<y1>-?\d+)\s*,\s*(?P<x2>-?\d+)\s*,\s*(?P<y2>-?\d+)\s*\]",
    re.MULTILINE,
)

MASK_TOKEN_ID = 126336
SPECIAL_TEXT_IDS = {126352, 126353, 126354, 126355, 126081, 126080, 126339}  # BOT/EOT/BOA/EOA/EOS/BOS/PAD

# Poster palette
INK, INK2, MUTED, LINE, BG, CARD = (24, 32, 47), (74, 85, 104), (107, 117, 133), (219, 225, 234), (237, 240, 245), (255, 255, 255)
MASK_GREY = (201, 207, 216)
BIRTH, BIRTH_BG, BIRTH_FG = (17, 165, 133), (226, 247, 240), (6, 94, 74)
DEATH, DEATH_BG = (194, 24, 91), (251, 228, 238)
TXT, TXT_T, IMG = (232, 105, 46), (253, 239, 230), (42, 120, 214)

_FONT_DIR = Path(__file__).resolve().parent / "fonts"
_FONT_FILES = {
    "mono": "DejaVuSansMono.ttf", "mono_bold": "DejaVuSansMono-Bold.ttf",
    "bold": "Lato-Bold.ttf", "black": "Lato-Black.ttf", "italic": "Lato-Italic.ttf",
}


@lru_cache(maxsize=64)
def font(kind: str, size: int):
    """Bundled fonts (Lato, DejaVu Sans Mono) with a Pillow fallback."""
    try:
        return ImageFont.truetype(str(_FONT_DIR / _FONT_FILES[kind]), size)
    except (OSError, KeyError):
        try:
            return ImageFont.load_default(size)
        except TypeError:  # Pillow < 10.1
            return ImageFont.load_default()


# --------------------------------------------------------------------------- scene graphs + boxes
@dataclass
class Box:
    name: str
    attributes: str
    index: int
    xyxy: tuple  # normalized to [0, 1000]

    @property
    def label(self) -> str:
        return f"{self.name} [{self.index}]"


def parse_scene_graph(answer: str) -> Dict[str, List[Box]]:
    """Parse ``SOURCE IMAGE ANALYSIS`` / ``TARGET IMAGE ANALYSIS`` sections into boxes."""
    sections = {"source": "", "target": ""}
    up = answer.upper()
    s, t = up.find("SOURCE IMAGE ANALYSIS"), up.find("TARGET IMAGE ANALYSIS")
    if s >= 0:
        sections["source"] = answer[s:t if t > s else len(answer)]
    if t >= 0:
        sections["target"] = answer[t:]
    out = {}
    for key, text in sections.items():
        out[key] = [
            Box(m["name"].strip(), (m["attrs"] or "").strip(), int(m["idx"]),
                tuple(max(0, min(1000, int(m[k]))) for k in ("x1", "y1", "x2", "y2")))
            for m in _BOX_RE.finditer(text)
        ]
    return out


def box_color(name: str):
    h = int(hashlib.md5(name.strip().lower().encode()).hexdigest()[:6], 16) / 0xFFFFFF
    r, g, b = colorsys.hsv_to_rgb(h, 0.78, 0.92)
    return int(r * 255), int(g * 255), int(b * 255)


def _is_full_frame(b: Box) -> bool:
    x1, y1, x2, y2 = b.xyxy
    return (x2 - x1) * (y2 - y1) > 0.9 * 1000 * 1000


def draw_boxes(image: Image.Image, boxes: List[Box], skip_full_frame: bool = True, highlight=()) -> Image.Image:
    """Overlay boxes (0-1000 coordinates) on a copy of ``image``; ``highlight`` boxes are drawn bolder, last."""
    img = image.convert("RGB").copy()
    W, H = img.size
    draw = ImageDraw.Draw(img)
    lw = max(2, W // 200)
    f = font("bold", max(11, W // 34))
    hl = {(b.name, b.xyxy) for b in highlight}
    for b in sorted(boxes, key=lambda b: (b.name, b.xyxy) in hl):
        if skip_full_frame and _is_full_frame(b):
            continue  # backgrounds like "sky [0]: [0, 0, 1000, 1000]" add clutter
        x1, y1, x2, y2 = (b.xyxy[0] * W / 1000, b.xyxy[1] * H / 1000, b.xyxy[2] * W / 1000, b.xyxy[3] * H / 1000)
        c = box_color(b.name)
        draw.rectangle([x1, y1, x2, y2], outline=c, width=lw * 3 if (b.name, b.xyxy) in hl else lw)
        tw, th = draw.textbbox((0, 0), b.name, font=f)[2:]
        ty = y1 - th - 4 if y1 - th - 4 >= 0 else y1 + lw
        draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 4], fill=c)
        draw.text((x1 + 4, ty), b.name, fill="white", font=f)
    return img


def concat_horizontal(images: List[Image.Image], pad: int = 8, bg: str = "white") -> Image.Image:
    h = max(i.height for i in images)
    w = sum(i.width for i in images) + pad * (len(images) - 1)
    canvas, x = Image.new("RGB", (w, h), bg), 0
    for i in images:
        canvas.paste(i, (x, 0))
        x += i.width + pad
    return canvas


# --------------------------------------------------------------------------- trajectories
@dataclass
class Trajectory:
    """Per-step joint state recorded during sampling (enough to re-render any visualization)."""

    task: str
    prompt: str
    num_steps: int
    thinking_len: int  # text region = thinking | EOT BOA | answer
    answer_offset: int
    answer_len: int
    correction_window: tuple = (0.0, 0.0)  # (start, end) as fractions of the trajectory
    steps: List[int] = field(default_factory=list)
    text_ids: List[np.ndarray] = field(default_factory=list)  # [T] int32 per step
    image_masked: List[np.ndarray] = field(default_factory=list)  # [N] bool per step
    images: List[Image.Image] = field(default_factory=list, repr=False)  # decoded image per step
    grid: tuple = (32, 32)  # VQ grid (rows, cols)

    def append(self, step: int, text_ids, image_masked, image: Image.Image) -> None:
        self.steps.append(int(step))
        self.text_ids.append(np.asarray(text_ids, dtype=np.int32))
        self.image_masked.append(np.asarray(image_masked, dtype=bool))
        self.images.append(image)

    # ---- persistence: <dir>/trajectory.npz + meta.json + frames/step_XXXX.jpg -----------------
    def save(self, out_dir: str, source: Optional[Image.Image] = None, extra: Optional[dict] = None) -> None:
        os.makedirs(os.path.join(out_dir, "frames"), exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "trajectory.npz"), steps=np.asarray(self.steps),
                            text_ids=np.stack(self.text_ids), image_masked=np.stack(self.image_masked))
        meta = {k: v for k, v in asdict(self).items() if k not in ("steps", "text_ids", "image_masked", "images")}
        meta.update(extra or {})
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        for s, im in zip(self.steps, self.images):
            im.save(os.path.join(out_dir, "frames", f"step_{s:04d}.jpg"), quality=92)
        if source is not None:
            source.save(os.path.join(out_dir, "source.png"))

    @classmethod
    def load(cls, out_dir: str):
        meta = json.load(open(os.path.join(out_dir, "meta.json")))
        data = np.load(os.path.join(out_dir, "trajectory.npz"))
        fields = {f for f in cls.__dataclass_fields__}
        traj = cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in meta.items() if k in fields})
        for i, s in enumerate(data["steps"].tolist()):
            traj.append(s, data["text_ids"][i], data["image_masked"][i],
                        Image.open(os.path.join(out_dir, "frames", f"step_{s:04d}.jpg")).convert("RGB"))
        src = os.path.join(out_dir, "source.png")
        return traj, (Image.open(src).convert("RGB") if os.path.exists(src) else None), meta


class _Pieces:
    """Cached single-token decoding."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.cache: Dict[int, str] = {}

    def __call__(self, t: int) -> str:
        if t not in self.cache:
            if t in SPECIAL_TEXT_IDS:
                self.cache[t] = ""
            elif self.tok is None:
                self.cache[t] = f" {t}"
            else:
                self.cache[t] = self.tok.decode([int(t)], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return self.cache[t]


# token states for one rendered frame
PLAIN, MASKED, NEW, DEAD, REWRITTEN = 0, 1, 2, 3, 4


def _token_states(cur: np.ndarray, prev: Optional[np.ndarray]) -> np.ndarray:
    m = cur == MASK_TOKEN_ID
    st = np.where(m, MASKED, PLAIN)
    if prev is None:
        return st
    pm = prev == MASK_TOKEN_ID
    st[(~m) & pm] = NEW
    st[(~m) & (~pm) & (prev != cur)] = REWRITTEN
    st[m & (~pm)] = DEAD
    return st


def _layout_tokens(ids, states, prev, pieces, f, x0, y0, width, lh, cw, line_colors=None, draw=None):
    """Flow tokens into a column; returns the bottom y. Draws only when ``draw`` is given."""
    x, y = x0, y0
    line_idx = 0
    for k, t in enumerate(ids):
        st = states[k]
        if st in (MASKED, DEAD):
            txt = pieces(prev[k]) if st == DEAD else ""
            w = max(cw, int(f.getlength(txt.replace("\n", " ").strip()) + 4)) if st == DEAD else cw
            if x + w > x0 + width:
                x, y = x0, y + lh
            if draw is not None:
                if st == MASKED:
                    draw.rounded_rectangle([x + 1.5, y + lh * 0.2, x + w - 1.5, y + lh * 0.88], radius=2, fill=MASK_GREY)
                else:
                    draw.rounded_rectangle([x, y + 1, x + w, y + lh], radius=3, fill=DEATH_BG, outline=DEATH, width=2)
                    draw.text((x + 2, y + 1), txt.replace("\n", " ").strip(), font=f, fill=DEATH)
            x += w
            continue
        piece = pieces(int(t))
        if not piece:
            continue
        parts = piece.split("\n")
        for j, part in enumerate(parts):
            if j > 0:
                x, y = x0, y + lh
                line_idx += 1
            if not part:
                continue
            w = f.getlength(part)
            if x + w > x0 + width and x > x0:
                x, y = x0, y + lh
                part = part.lstrip()
                w = f.getlength(part)
            if draw is not None:
                color = INK
                if line_colors is not None and line_idx in line_colors:
                    color = line_colors[line_idx]
                if st in (NEW, REWRITTEN):
                    draw.rounded_rectangle([x - 1, y + 1, x + w + 1, y + lh], radius=3, fill=BIRTH_BG,
                                           outline=DEATH if st == REWRITTEN else BIRTH, width=2 if st == REWRITTEN else 1)
                    color = BIRTH_FG
                draw.text((x, y + 1), part, font=f, fill=color)
            x += w
    return y + lh


def _final_line_colors(ids: Sequence[int], pieces) -> Dict[int, tuple]:
    """Answer lines that are scene-graph boxes get their box colour (grounding frame)."""
    text = "".join(pieces(int(t)) for t in ids if t != MASK_TOKEN_ID)
    colors = {}
    for i, line in enumerate(text.split("\n")):
        m = _BOX_RE.match(line)
        if m:
            b = Box(m["name"].strip(), "", 0, tuple(int(m[k]) for k in ("x1", "y1", "x2", "y2")))
            if not _is_full_frame(b):
                colors[i] = box_color(b.name)
    return colors


def _rounded(img: Image.Image, r: int) -> Image.Image:
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, img.width - 1, img.height - 1], radius=r, fill=255)
    out = Image.new("RGBA", img.size)
    out.paste(img.convert("RGB"), (0, 0), mask)
    return out


def _pill(draw, xy, text, f, fg=INK, bg=(255, 255, 255)):
    x, y = xy
    tw, th = draw.textbbox((0, 0), text, font=f)[2:]
    draw.rounded_rectangle([x, y, x + tw + 22, y + th + 12], radius=(th + 12) // 2, fill=bg)
    draw.text((x + 11, y + 4), text, font=f, fill=fg)


def _wrap(draw, text, f, width, max_lines=2):
    words, lines, cur = text.split(), [], ""
    for w in words:
        cand = (cur + " " + w).strip()
        if draw.textlength(cand, font=f) <= width:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".,; ") + " …"
    return lines


PUZZLE_TITLES = {
    "maze": "Find the path from the green start to the red goal: write it as (r,c) steps and draw it in blue.",
    "nonogram": "Fill the grid so every row and column matches its clues: list the filled cells and paint them.",
}


class TrajectoryRenderer:
    """Renders ``input | thinking + answer | output`` frames in the poster style."""

    def __init__(self, traj: Trajectory, source: Image.Image, tokenizer=None, title: Optional[str] = None,
                 img_size: int = 512, text_width: int = 1040):
        self.t, self.src = traj, source.convert("RGB").resize((img_size, img_size))
        self.pieces = _Pieces(tokenizer)
        self.S, self.TW, self.pad = img_size, text_width, 22
        self.header_h, self.footer_h = 92, 58
        self.W = self.pad * 4 + self.S * 2 + self.TW
        self.H = self.pad * 2 + self.header_h + self.S + self.footer_h
        self.title = title if title is not None else PUZZLE_TITLES.get(traj.task, traj.prompt)
        self.col_w = (self.TW - 3 * 18) // 2
        self.font_size = self._fit_font()

    # ---- text columns ----------------------------------------------------------------------
    def _split(self, ids):
        a0 = self.t.answer_offset
        return ids[: self.t.thinking_len], ids[a0: a0 + self.t.answer_len]

    def _fit_font(self):
        final = self.t.text_ids[-1]
        avail = self.S - 2 * 16 - 26
        for size in range(15, 7, -1):
            f = font("mono", size)
            lh, cw = int(size * 1.32), int(f.getlength("M"))
            ok = True
            for part in self._split(final):
                st = _token_states(part, None)
                if _layout_tokens(part, st, part, self.pieces, f, 0, 0, self.col_w, lh, cw) > avail:
                    ok = False
            if ok:
                return size
        return 8

    def _text_panel(self, ids, prev, grounding=False):
        panel = Image.new("RGB", (self.TW, self.S), CARD)
        d = ImageDraw.Draw(panel)
        f = font("mono", self.font_size)
        lh, cw = int(self.font_size * 1.32), int(f.getlength("M"))
        hf = font("black", 15)
        for c, (label, part, prev_part) in enumerate(zip(("THINKING", "ANSWER"), self._split(ids),
                                                          self._split(prev) if prev is not None else (None, None))):
            x0 = 18 + c * (self.col_w + 18)
            d.text((x0, 12), label, font=hf, fill=TXT)
            st = _token_states(part, prev_part)
            colors = _final_line_colors(part, self.pieces) if (grounding and c == 1) else None
            _layout_tokens(part, st, prev_part if prev_part is not None else part, self.pieces, f, x0, 38,
                           self.col_w, lh, cw, line_colors=colors, draw=d)
        d.line([(self.TW // 2, 14), (self.TW // 2, self.S - 14)], fill=LINE, width=2)
        return panel

    # ---- image panel -----------------------------------------------------------------------
    def _image_panel(self, i, prev_i):
        img = self.t.images[i].convert("RGB").resize((self.S, self.S))
        if prev_i is None:
            return img
        dead = self.t.image_masked[i] & ~self.t.image_masked[prev_i]
        if dead.any():
            gh, gw = self.t.grid
            ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            ph, pw = self.S / gh, self.S / gw
            for k in np.flatnonzero(dead):
                r, c = divmod(int(k), gw)
                d.rectangle([c * pw, r * ph, (c + 1) * pw - 1, (r + 1) * ph - 1], fill=DEATH + (150,), outline=DEATH + (255,))
            img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
        return img

    # ---- full frame ------------------------------------------------------------------------
    def frame(self, i: int, prev_i: Optional[int], grounding: bool = False, boxes=None) -> Image.Image:
        t, S, P = self.t, self.S, self.pad
        canvas = Image.new("RGB", (self.W, self.H), BG)
        d = ImageDraw.Draw(canvas)
        # header: prompt + brand
        brand_f, brand_sub = font("black", 34), font("black", 22)
        bx = self.W - P - 150
        d.text((bx, P + 18), "CO", font=brand_f, fill=INK)
        cw = d.textlength("CO", font=brand_f)
        d.text((bx + cw + 1, P + 36), "2", font=brand_sub, fill=TXT)
        d.text((bx + cw + 16, P + 18), "Jump", font=brand_f, fill=INK)
        lab_f, pr_f = font("black", 22), font("italic", 25)
        lines = _wrap(d, self.title, pr_f, bx - P - 140)
        y = P + (self.header_h - 34 * len(lines)) // 2 - 4
        d.text((P, y + 1), "Prompt" if t.task == "edit" else t.task.capitalize(), font=lab_f, fill=TXT)
        for k, line in enumerate(lines):
            d.text((P + 118, y + k * 34), line, font=pr_f, fill=INK)
        top = P + self.header_h
        # panels
        src = self.src if not grounding or not boxes else draw_boxes(self.src, boxes["source"])
        out = self._image_panel(i, prev_i)
        if grounding and boxes:
            static = {(b.name, b.xyxy) for b in boxes["source"]}
            changed = [b for b in boxes["target"] if (b.name, b.xyxy) not in static]  # added / moved / edited
            out = draw_boxes(out, boxes["target"], highlight=changed)
        xs = [P, P * 2 + S, P * 3 + S + self.TW]
        for x, im in ((xs[0], src), (xs[2], out)):
            r = _rounded(im, 18)
            canvas.paste(r, (x, top), r)
        tp = _rounded(self._text_panel(t.text_ids[i], t.text_ids[prev_i] if prev_i is not None else None, grounding), 18)
        canvas.paste(tp, (xs[1], top), tp)
        pf = font("black", 19)
        py = top + S - 48 if t.task == "edit" else top + 12  # puzzles keep clues visible at the bottom
        _pill(d, (xs[0] + 12, py), "input", pf)
        step = t.steps[i]
        label = ("grounding: boxes from the model's own text" if grounding else
                 "final" if step >= t.num_steps else f"step {step}/{t.num_steps}")
        _pill(d, (xs[2] + 12, py), label if not grounding else "output + boxes from text", pf)
        # footer: legend + progress bar with the self-correction window
        fy = top + S + 18
        lf = font("bold", 19)
        x = P
        d.rounded_rectangle([x, fy + 6, x + 12, fy + 24], radius=2, fill=MASK_GREY)
        d.text((x + 20, fy + 3), "masked", font=lf, fill=INK2)
        x += 20 + d.textlength("masked", font=lf) + 26
        for name, fg, bg, ol in (("revealed", BIRTH_FG, BIRTH_BG, BIRTH), ("remasked (self-correction)", DEATH, DEATH_BG, DEATH)):
            w = d.textlength(name, font=lf)
            d.rounded_rectangle([x, fy + 1, x + w + 14, fy + 29], radius=5, fill=bg, outline=ol, width=2)
            d.text((x + 7, fy + 3), name, font=lf, fill=fg)
            x += w + 14 + 26
        bar0, bar1 = x + 30, self.W - P - 150
        by = fy + 9
        d.rounded_rectangle([bar0, by, bar1, by + 12], radius=6, fill=LINE)
        cs, ce = t.correction_window
        if ce > cs:
            w0, w1 = bar0 + (bar1 - bar0) * cs, bar0 + (bar1 - bar0) * ce
            d.rounded_rectangle([w0, by, w1, by + 12], radius=6, fill=DEATH_BG, outline=(231, 169, 195))
        prog = bar0 + (bar1 - bar0) * min(1.0, step / max(1, t.num_steps))
        d.rounded_rectangle([bar0, by, max(bar0 + 12, prog), by + 12], radius=6, fill=IMG)
        d.ellipse([prog - 9, by - 3, prog + 9, by + 15], fill=CARD, outline=IMG, width=3)
        d.text((bar1 + 16, fy + 1), f"{step:>3}/{t.num_steps}", font=font("bold", 21), fill=INK)
        if ce > cs:
            d.text((bar0 + (bar1 - bar0) * (cs + ce) / 2 - 70, by + 16), "self-correction window", font=font("bold", 13), fill=DEATH)
        return canvas

    def frames(self, max_frames: int = 72):
        """Frames + per-frame durations (ms); edit trajectories end on a grounding frame."""
        n = len(self.t.steps)
        stride = max(1, int(np.ceil((n - 1) / max_frames)))
        idx = list(range(0, n, stride))
        if idx[-1] != n - 1:
            idx.append(n - 1)
        frames, durs, prev = [], [], None
        for i in idx:
            frames.append(self.frame(i, prev))
            durs.append(90)
            prev = i
        frames.append(self.frame(n - 1, None))  # clean final state
        durs.append(1400)
        if self.t.task == "edit":
            text = "".join(self.pieces(int(x)) for x in self._split(self.t.text_ids[-1])[1] if x != MASK_TOKEN_ID)
            boxes = parse_scene_graph(text)
            if boxes["source"] or boxes["target"]:
                frames.append(self.frame(n - 1, None, grounding=True, boxes=boxes))
                durs.append(4000)
        durs[0] = 700
        return frames, durs


def save_gif(frames: List[Image.Image], path: str, durations=None, width: Optional[int] = None, colors: int = 160) -> None:
    if not frames:
        return
    if width:
        frames = [f.resize((width, round(f.height * width / f.width)), Image.LANCZOS) for f in frames]
    durations = durations or [90] * len(frames)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=colors, dither=Image.NONE) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=list(durations), loop=0, optimize=True, disposal=1)


def save_mp4(frames: List[Image.Image], path: str, durations=None, fps: int = 25, crf: int = 22, width: Optional[int] = None) -> bool:
    """H.264 MP4 via ffmpeg (if installed). Returns False when ffmpeg is unavailable."""
    if not frames or shutil.which("ffmpeg") is None:
        return False
    if width:
        frames = [f.resize((width, round(f.height * width / f.width)), Image.LANCZOS) for f in frames]
    W, H = frames[0].size
    W2, H2 = W - W % 2, H - H % 2
    durations = durations or [1000 / fps] * len(frames)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W2}x{H2}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    acc = 0.0
    for f, d in zip(frames, durations):
        acc += d * fps / 1000.0
        reps, acc = int(acc), acc - int(acc)
        buf = f.convert("RGB").crop((0, 0, W2, H2)).tobytes()
        for _ in range(reps):
            proc.stdin.write(buf)
    proc.stdin.close()
    return proc.wait() == 0
