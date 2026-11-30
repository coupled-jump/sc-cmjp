"""Visualization: grounding boxes from the model's own text, and trajectory GIFs."""

from __future__ import annotations

import colorsys
import hashlib
import re
import textwrap
from dataclasses import dataclass
from typing import Dict, List, Optional

from PIL import Image, ImageDraw, ImageFont

# "category (attr, attr) [idx]: [x1, y1, x2, y2]" on a 0-1000 canvas (JEdit-1M format)
_BOX_RE = re.compile(
    r"^\s*(?P<name>[^\[\]\n():]+?)\s*(?:\((?P<attrs>[^)\n]*)\))?\s*\[(?P<idx>\d+)\]\s*:\s*"
    r"\[\s*(?P<x1>-?\d+)\s*,\s*(?P<y1>-?\d+)\s*,\s*(?P<x2>-?\d+)\s*,\s*(?P<y2>-?\d+)\s*\]",
    re.MULTILINE,
)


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


def _color(name: str):
    h = int(hashlib.md5(name.encode()).hexdigest()[:6], 16) / 0xFFFFFF
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
    return int(r * 255), int(g * 255), int(b * 255)


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_boxes(image: Image.Image, boxes: List[Box], skip_full_frame: bool = True) -> Image.Image:
    """Overlay boxes (0-1000 coordinates) on a copy of ``image``."""
    img = image.convert("RGB").copy()
    W, H = img.size
    draw = ImageDraw.Draw(img)
    lw = max(2, W // 170)
    font = _font(max(11, W // 36))
    for b in boxes:
        x1, y1, x2, y2 = (b.xyxy[0] * W / 1000, b.xyxy[1] * H / 1000, b.xyxy[2] * W / 1000, b.xyxy[3] * H / 1000)
        if skip_full_frame and (x2 - x1) * (y2 - y1) > 0.9 * W * H:
            continue  # backgrounds like "sky [0]: [0, 0, 1000, 1000]" add clutter
        c = _color(b.name)
        draw.rectangle([x1, y1, x2, y2], outline=c, width=lw)
        tw, th = draw.textbbox((0, 0), b.label, font=font)[2:]
        ty = y1 - th - 2 if y1 - th - 2 >= 0 else y1 + lw
        draw.rectangle([x1, ty, x1 + tw + 6, ty + th + 2], fill=c)
        draw.text((x1 + 3, ty), b.label, fill="white", font=font)
    return img


def concat_horizontal(images: List[Image.Image], pad: int = 8, bg: str = "white") -> Image.Image:
    h = max(i.height for i in images)
    w = sum(i.width for i in images) + pad * (len(images) - 1)
    canvas, x = Image.new("RGB", (w, h), bg), 0
    for i in images:
        canvas.paste(i, (x, 0))
        x += i.width + pad
    return canvas


def render_text_panel(text: str, step: int, width: int, height: int, font_size: int = 12, margin: int = 16) -> Image.Image:
    """White panel with the (partially masked) text state of one denoising step."""
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    cols = max(20, int((width - 2 * margin) / (font_size * 0.6)))
    lines = []
    for line in (f"Step: {step}\n\n" + text.replace("\n\n", "\n")).splitlines():
        lines.extend(textwrap.wrap(line, width=cols, break_long_words=True, replace_whitespace=False) or [""])
    draw.multiline_text((margin, margin), "\n".join(lines), fill="black", font=font, spacing=2)
    return img


def save_gif(frames: List[Image.Image], path: str, fps: int = 12, max_frames: int = 96, hold_last: int = 12) -> None:
    """Save a trajectory GIF (subsampled to ``max_frames``; the final frame is held)."""
    if not frames:
        return
    stride = max(1, len(frames) // max_frames)
    frames = frames[::stride] + ([frames[-1]] if stride > 1 else [])
    frames = frames + [frames[-1]] * hold_last
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / max(1, fps)), loop=0)
