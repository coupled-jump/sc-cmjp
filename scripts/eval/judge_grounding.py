"""Understanding-side evaluation via mAP on scene-graph extraction.

Pipeline:
  Step 1. For each benchmark sample, Gemini 3 Flash reads the original source
          image plus the model's generated edited image and produces a
          ground-truth scene graph with SOURCE and TARGET sections, using the
          same prompt style used to build JEdit-1M (scene-graph extraction).

  Step 2. For each sample, Gemini 3 Flash parses the model's generated text
          file (thinking trace + free-form understanding) into structured
          SOURCE / TARGET scene graphs. The model's text may not follow the
          expected format, so Gemini normalizes it.

  Step 3. Bounding boxes are matched by category name only (attributes are
          dynamic across models and hard to align). We report
          precision / recall / F1 at several IoU thresholds and their mean
          (an mAP-style summary).
"""

import argparse
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from google import genai
from google.genai import types

MODEL_NAME = "gemini-3-flash-preview"
MAX_RETRIES = 10


# ============================================================ #
# Prompts
# ============================================================ #

GROUND_TRUTH_PROMPT_TEMPLATE = """Task: Pixel-Aligned Scene Graph Extraction for Image Editing Pairs.

### Objective:
Analyze the transition from the Source Image to the Target Image. You must extract a high-fidelity grounding dataset that maps how visual tokens change in response to the Editing Prompt. Focus on maintaining spatial "anchors" for static regions while precisely detailing the "delta" in edited regions.

### Inputs:
1. Source Image: (The original state)
2. Target Image: (The modified state)
3. Editing Prompt: "{prompt}"

### Strict Constraints:
- **THINKING BEFORE ANSWERING:** In your <think> tags, you MUST explicitly compare the two images. List:
    1. Static entities (Background/Context).
    2. Transformed entities (Attribute/State changes).
    3. New or Deleted entities (Structural changes).
- **FIDELITY OVER INTENT:** Describe what is visually rendered in the Target Image. If the prompt asks for a "red car" but the Target Image contains a "pink car," you MUST label it as "pink car."
- **COMPLETENESS:** Annotate the main subject, all objects involved in the edit, and key background anchors (e.g., floor, sky, walls) to provide global context.
- **COORDINATES:** Use normalized integer bounding boxes [x1, y1, x2, y2] on a [0-1000] scale. Bounding boxes must be tight.
- **IDENTITY CONSISTENCY:** For any entity present in both images, the 'category_name' and '[index]' MUST be identical.
- **PER-CATEGORY INDEXING:** Every new object category MUST start its index at [0]. For example, the first 'car' is 'car [0]', and the first 'person' is 'person [0]'. Do NOT use a single global incrementing index for the whole scene.
- **STRUCTURAL LOGIC:** If an object is deleted in the Target, do not list it in the TARGET IMAGE ANALYSIS. If an object is added, list it only in the TARGET section.

### Prohibited Actions:
- **DO NOT** use generic placeholder strings (e.g., "category_name", "attribute_list").
- **DO NOT** include the brackets around the category name or attributes in the final answer; only the index should remain in brackets as per format.

### Output Format:
<answer>
SOURCE IMAGE ANALYSIS:
category_name (attribute_list) [index]: [x1, y1, x2, y2]

TARGET IMAGE ANALYSIS:
category_name (attribute_list) [index]: [x1, y1, x2, y2]
</answer>

### Reference Example:
<answer>
SOURCE IMAGE ANALYSIS:
mountain (snowy, jagged) [0]: [0, 50, 1000, 450]
person (black hoodie, walking) [0]: [420, 550, 580, 910]
person (blue jeans, standing) [1]: [600, 550, 700, 910]

TARGET IMAGE ANALYSIS:
mountain (snowy, jagged) [0]: [0, 50, 1000, 450]
person (yellow raincoat, walking) [0]: [420, 550, 580, 910]
person (blue jeans, standing) [1]: [600, 550, 700, 910]
</answer>
"""


PARSING_PROMPT_TEMPLATE = """Task: Extract a structured scene graph from a model-generated text output.

### Context:
The text below was produced by an image-editing model that predicts BOTH the
source and edited image scene graphs alongside a free-form reasoning trace.
The output may be noisy, repetitive, or not follow the expected format. Your
job is to extract ONLY the final SOURCE and TARGET image scene graphs from the
text and normalize them into the strict format below. You are not analyzing
images — you are a text parser.

### Canonical Category Vocabulary:
The ground-truth scene graph for this same sample uses the following canonical
category names. When the model refers to an object using a different but
clearly equivalent term (synonym, substring, morphological variant, spelling
difference), you MUST NORMALIZE the model's term to the canonical term from
this list. This ensures the downstream category matching does not fail due to
vocabulary mismatch alone. Only keep the model's original term if it does not
correspond to any canonical category above a reasonable semantic threshold.

Canonical categories: {categories}

### Example Mappings (illustrative, not exhaustive):
  "tortoise shell" → "shell"      (if "shell" is canonical)
  "automobile" / "vehicle" → "car"  (if "car" is canonical)
  "man" / "woman" / "people" → "person"  (if "person" is canonical)
  "foliage" / "leaves" → "tree"   (if "tree" is canonical)
  "sky area" → "sky"              (if "sky" is canonical)
Always prefer the canonical term when the mapping is semantically clear.

### Strict Rules:
- Extract ONLY what the model actually claimed in the text. DO NOT invent new
  objects, bounding boxes, or attributes.
- For EACH object the model lists, check whether its category name maps to one
  of the canonical categories. If yes, use the canonical category. If no,
  keep the model's own term (lowercased).
- If the text contains no parseable objects for a section, leave that section
  empty (keep the header line).
- Use normalized integer bounding boxes [x1, y1, x2, y2] on a [0-1000] scale.
  If the model provided floats, round to integers. If the model provided
  coordinates in another range, keep them as-is (do not rescale).
- Category names should be lowercase and singular where natural.
- Each category's indices MUST restart at [0] per section and increment per
  instance in that category.
- If an object appears only in SOURCE or only in TARGET in the model's text,
  include it only in that section.
- Ignore the model's thinking trace, reasoning, or any other text that is not
  part of the explicit SOURCE/TARGET scene-graph listings.

### Model-Generated Text:
\"\"\"
{text}
\"\"\"

### Output Format (strict — nothing outside the <answer> tags):
<answer>
SOURCE IMAGE ANALYSIS:
category_name (attribute_list) [index]: [x1, y1, x2, y2]

TARGET IMAGE ANALYSIS:
category_name (attribute_list) [index]: [x1, y1, x2, y2]
</answer>
"""


# ============================================================ #
# Gemini helpers
# ============================================================ #


def load_image(image_path: str):
    try:
        return Image.open(image_path).convert("RGB")
    except FileNotFoundError:
        return None


def call_gemini(
    client,
    prompt_text: str,
    *image_args,
    model: str = MODEL_NAME,
    thinking_level: str = "high",
) -> str:
    response = client.models.generate_content(
        model=model,
        contents=[prompt_text, *image_args],
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        ),
    )
    return response.text


# ============================================================ #
# Scene-graph parser
# ============================================================ #

# Matches lines of the form:
#   category_name (attributes) [index]: [x1, y1, x2, y2]
# or:
#   category_name [index]: [x1, y1, x2, y2]
_LINE_RE = re.compile(
    r"^\s*([^\(\[\n:]+?)\s*(?:\(([^)]*)\))?\s*\[(\d+)\]\s*:\s*"
    r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]",
    re.MULTILINE,
)


def _extract_answer_block(text: str) -> str:
    if "<answer>" in text:
        text = text.split("<answer>", 1)[1]
    if "</answer>" in text:
        text = text.split("</answer>", 1)[0]
    return text


def parse_scene_graph(answer_text: str) -> Dict[str, List[dict]]:
    """Parse SOURCE / TARGET sections into {'source': [...], 'target': [...]}.

    Each item is {'category': str, 'index': int, 'bbox': [x1,y1,x2,y2]}.
    Attributes are discarded — we evaluate on category+bbox only.
    """
    answer_text = _extract_answer_block(answer_text)
    result = {"source": [], "target": []}

    src_split = re.split(
        r"SOURCE\s+IMAGE\s+ANALYSIS\s*:",
        answer_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(src_split) <= 1:
        return result

    remainder = src_split[1]
    tgt_split = re.split(
        r"TARGET\s+IMAGE\s+ANALYSIS\s*:",
        remainder,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    source_text = tgt_split[0]
    target_text = tgt_split[1] if len(tgt_split) > 1 else ""

    for section_name, section_text in (
        ("source", source_text),
        ("target", target_text),
    ):
        for m in _LINE_RE.finditer(section_text):
            category = m.group(1).strip().lower()
            try:
                index = int(m.group(3))
                bbox = [int(m.group(i)) for i in (4, 5, 6, 7)]
            except ValueError:
                continue
            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                continue
            bbox = [max(0, min(1000, v)) for v in bbox]
            result[section_name].append(
                {
                    "category": category,
                    "index": index,
                    "bbox": bbox,
                }
            )
    return result


# ============================================================ #
# Per-sample processing
# ============================================================ #


def process_single_item(key: str, item: dict, client, args) -> dict:
    origin_img_path = os.path.join(args.origin_img_root, item["id"])
    result_img_path = os.path.join(
        args.edit_folder.replace("_2turns_run2", ""), f"{key}.png"
    )
    text_path = os.path.join(args.edit_folder, f"{key}.txt")

    origin_img = load_image(origin_img_path)
    if origin_img is None:
        raise ValueError(f"Missing source image: {origin_img_path}")
    result_img = load_image(result_img_path)
    if result_img is None:
        raise ValueError(f"Missing result image: {result_img_path}")
    # Missing text is NOT an error — treat it as an empty prediction so the
    # sample still contributes (as 0) to the mean metrics.
    if os.path.exists(text_path):
        with open(text_path, "r", encoding="utf-8") as f:
            model_text = f.read().strip()
    else:
        model_text = ""

    edit_prompt = item.get("prompt", "")

    # Step 1 — ground-truth scene graphs from the actual images
    gt_prompt = GROUND_TRUTH_PROMPT_TEMPLATE.format(prompt=edit_prompt)
    gt_answer = call_gemini(
        client, gt_prompt, origin_img, result_img, model=args.gemini_model
    )
    gt_scene = parse_scene_graph(gt_answer)

    # Collect canonical category vocabulary from the GT (union over SOURCE+TARGET).
    # This vocabulary is fed into the parsing step so Gemini can normalize the
    # model's category terms to match the GT, eliminating false mismatches caused
    # purely by vocabulary differences (e.g. "tortoise shell" vs "shell").
    canonical_categories = sorted(
        {
            obj["category"]
            for section in ("source", "target")
            for obj in gt_scene[section]
        }
    )
    categories_str = (
        ", ".join(canonical_categories) if canonical_categories else "(none)"
    )

    # Step 2 — parse the model's text output, normalizing categories to canonical set.
    # If no model text was available, skip the Gemini call and emit an empty scene
    # graph — all GT boxes become FNs, so the sample contributes 0 to the metric.
    if model_text:
        parse_prompt = PARSING_PROMPT_TEMPLATE.format(
            text=model_text, categories=categories_str
        )
        pred_answer = call_gemini(client, parse_prompt, model=args.gemini_model)
        pred_scene = parse_scene_graph(pred_answer)
    else:
        pred_answer = ""
        pred_scene = {"source": [], "target": []}

    return {
        "key": key,
        "prompt": edit_prompt,
        "canonical_categories": canonical_categories,
        "gt_raw": gt_answer,
        "pred_raw": pred_answer,
        "gt_scene": gt_scene,
        "pred_scene": pred_scene,
        "missing_text": model_text == "",
    }


# ============================================================ #
# mAP-style metric
# ============================================================ #


def iou(box_a, box_b) -> float:
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
    area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_predictions(
    preds: List[dict], gts: List[dict], iou_threshold: float
) -> Tuple[int, int, int]:
    """Greedy IoU matching within each category. Returns (tp, fp, fn)."""
    pred_by_cat: Dict[str, List[List[int]]] = defaultdict(list)
    gt_by_cat: Dict[str, List[List[int]]] = defaultdict(list)
    for p in preds:
        pred_by_cat[p["category"]].append(p["bbox"])
    for g in gts:
        gt_by_cat[g["category"]].append(g["bbox"])

    tp = fp = fn = 0
    for cat in set(pred_by_cat) | set(gt_by_cat):
        preds_c = pred_by_cat.get(cat, [])
        gts_c = gt_by_cat.get(cat, [])

        pairs = []
        for i, pb in enumerate(preds_c):
            for j, gb in enumerate(gts_c):
                pairs.append((iou(pb, gb), i, j))
        pairs.sort(reverse=True)

        matched_pred = [False] * len(preds_c)
        matched_gt = [False] * len(gts_c)
        for iou_val, i, j in pairs:
            if iou_val < iou_threshold:
                break
            if matched_pred[i] or matched_gt[j]:
                continue
            matched_pred[i] = True
            matched_gt[j] = True
            tp += 1

        fp += sum(1 for m in matched_pred if not m)
        fn += sum(1 for m in matched_gt if not m)
    return tp, fp, fn


def compute_metrics(
    records: List[dict], iou_thresholds: Tuple[float, ...] = (0.3, 0.5, 0.75)
) -> dict:
    """Aggregate per-section precision/recall/F1 across all samples and IoU thresholds."""
    summary = {}
    for section in ("source", "target"):
        per_thr = {}
        for thr in iou_thresholds:
            total_tp = total_fp = total_fn = 0
            for rec in records:
                preds = rec["pred_scene"].get(section, [])
                gts = rec["gt_scene"].get(section, [])
                tp, fp, fn = match_predictions(preds, gts, thr)
                total_tp += tp
                total_fp += fp
                total_fn += fn
            p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
            r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
            per_thr[f"iou_{thr}"] = {
                "precision": p,
                "recall": r,
                "f1": f1,
                "tp": total_tp,
                "fp": total_fp,
                "fn": total_fn,
            }
        iou_keys = [k for k in per_thr if k.startswith("iou_")]
        per_thr["mean_precision"] = float(
            np.mean([per_thr[k]["precision"] for k in iou_keys])
        )
        per_thr["mean_recall"] = float(
            np.mean([per_thr[k]["recall"] for k in iou_keys])
        )
        per_thr["mean_f1"] = float(np.mean([per_thr[k]["f1"] for k in iou_keys]))
        summary[section] = per_thr

    summary["overall_mean_f1"] = float(
        np.mean(
            [
                summary["source"]["mean_f1"],
                summary["target"]["mean_f1"],
            ]
        )
    )
    return summary


# ============================================================ #
# COCO / ODInW13-style mAP
# ============================================================ #
# Standard: per-category AP at each IoU threshold via 101-point interpolation,
# macro-averaged across categories. mAP@[0.5:0.95] follows COCO convention.
# The model does not emit confidence scores, so we assign score=1.0 uniformly.
# With uniform scores, the PR curve is a single operating point; 101-point
# interpolation still gives a well-defined AP (≈ precision · recall_coverage).


def _compute_ap_single_iou(
    predictions: List[dict], ground_truths: List[dict], iou_threshold: float
) -> float:
    """COCO-style AP at one IoU threshold with 101-point interpolation.

    predictions: [{image_id, bbox, score}]
    ground_truths: [{image_id, bbox}]
    """
    if len(ground_truths) == 0:
        return float("nan")  # undefined for categories with no GT
    if len(predictions) == 0:
        return 0.0

    gt_by_image: Dict = defaultdict(list)
    for idx, g in enumerate(ground_truths):
        gt_by_image[g["image_id"]].append((idx, g["bbox"]))
    gt_matched = [False] * len(ground_truths)

    # Sort predictions by score descending (COCO convention)
    preds_sorted = sorted(predictions, key=lambda p: -p["score"])

    tp = np.zeros(len(preds_sorted), dtype=np.float32)
    fp = np.zeros(len(preds_sorted), dtype=np.float32)

    for i, pred in enumerate(preds_sorted):
        best_iou = 0.0
        best_j = -1
        for gt_idx, gt_bbox in gt_by_image.get(pred["image_id"], []):
            if gt_matched[gt_idx]:
                continue
            v = iou(pred["bbox"], gt_bbox)
            if v > best_iou:
                best_iou = v
                best_j = gt_idx
        if best_iou >= iou_threshold and best_j >= 0:
            tp[i] = 1.0
            gt_matched[best_j] = True
        else:
            fp[i] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / len(ground_truths)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-10)

    # 101-point interpolation over recall ∈ [0, 1] (COCO standard)
    rec_thresholds = np.linspace(0.0, 1.0, 101)
    interp_prec = np.zeros(101, dtype=np.float32)
    for i, r_t in enumerate(rec_thresholds):
        mask = recall >= r_t
        if mask.any():
            interp_prec[i] = precision[mask].max()
    return float(interp_prec.mean())


def _flatten_records(
    records: List[dict], section: str
) -> Tuple[List[dict], List[dict]]:
    """Convert per-sample scene graphs into flat prediction/GT lists keyed by
    image_id = (sample_key, section)."""
    preds: List[dict] = []
    gts: List[dict] = []
    for rec in records:
        image_id = f"{rec['key']}::{section}"
        for p in rec["pred_scene"].get(section, []):
            preds.append(
                {
                    "image_id": image_id,
                    "category": p["category"],
                    "bbox": p["bbox"],
                    "score": 1.0,
                }
            )
        for g in rec["gt_scene"].get(section, []):
            gts.append(
                {
                    "image_id": image_id,
                    "category": g["category"],
                    "bbox": g["bbox"],
                }
            )
    return preds, gts


def compute_coco_map(records: List[dict]) -> dict:
    """COCO / ODInW13-style mAP: per-category AP, macro-averaged over categories,
    at IoU thresholds [0.5:0.05:0.95]. Reports per-section and combined results.
    """
    iou_thresholds = [0.5 + 0.05 * i for i in range(10)]  # 0.50, 0.55, ..., 0.95
    summary: Dict = {}

    for section in ("source", "target"):
        preds_all, gts_all = _flatten_records(records, section)

        categories = sorted(
            set([g["category"] for g in gts_all] + [p["category"] for p in preds_all])
        )

        per_cat_ap: Dict[str, Dict[float, float]] = {}
        for cat in categories:
            preds_c = [p for p in preds_all if p["category"] == cat]
            gts_c = [g for g in gts_all if g["category"] == cat]
            if len(gts_c) == 0:
                continue  # AP undefined; skip (category only in predictions)
            per_cat_ap[cat] = {}
            for thr in iou_thresholds:
                per_cat_ap[cat][thr] = _compute_ap_single_iou(preds_c, gts_c, thr)

        # Macro-average AP across categories at each IoU threshold
        map_at_iou: Dict[float, float] = {}
        for thr in iou_thresholds:
            aps = [
                per_cat_ap[cat][thr]
                for cat in per_cat_ap
                if not np.isnan(per_cat_ap[cat][thr])
            ]
            map_at_iou[thr] = float(np.mean(aps)) if aps else 0.0

        summary[section] = {
            "mAP@0.5:0.95": float(np.mean(list(map_at_iou.values()))),
            "mAP@0.5": map_at_iou[0.5],
            "mAP@0.75": map_at_iou[0.75],
            "mAP_per_iou": {f"{k:.2f}": v for k, v in map_at_iou.items()},
            "AP_per_category": {
                cat: {f"{k:.2f}": v for k, v in ap_dict.items()}
                for cat, ap_dict in per_cat_ap.items()
            },
            "num_categories": len(per_cat_ap),
        }

    summary["overall"] = {
        "mAP@0.5:0.95": float(
            np.mean(
                [
                    summary["source"]["mAP@0.5:0.95"],
                    summary["target"]["mAP@0.5:0.95"],
                ]
            )
        ),
        "mAP@0.5": float(
            np.mean(
                [
                    summary["source"]["mAP@0.5"],
                    summary["target"]["mAP@0.5"],
                ]
            )
        ),
        "mAP@0.75": float(
            np.mean(
                [
                    summary["source"]["mAP@0.75"],
                    summary["target"]["mAP@0.75"],
                ]
            )
        ),
    }
    return summary


# ============================================================ #
# Main
# ============================================================ #


def main():
    parser = argparse.ArgumentParser(
        description="Understanding mAP-style evaluation via Gemini scene-graph extraction"
    )
    parser.add_argument(
        "--result_dir", "--edit_folder",
        dest="edit_folder",
        type=str,
        required=True,
        help="Folder with generated <key>.txt and <key>.png files",
    )
    parser.add_argument(
        "--benchmark", "--benchmark_path",
        dest="benchmark_path",
        type=str,
        required=True,
        help="Benchmark JSON (dict: key -> {id, prompt, edit_type})",
    )
    parser.add_argument(
        "--image_root", "--origin_img_root",
        dest="origin_img_root",
        type=str,
        required=True,
        help="Root directory for original (source) images",
    )
    parser.add_argument(
        "--gemini_model",
        type=str,
        default=MODEL_NAME,
        help="Gemini model for GT extraction and text parsing",
    )
    parser.add_argument(
        "--num_threads", type=int, default=4, help="Number of parallel API threads"
    )
    parser.add_argument(
        "--cache_file",
        type=str,
        default=None,
        help="Path to JSONL cache (default: <edit_folder>/understanding_cache.jsonl)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output metrics JSON (default: <edit_folder>/understanding_metrics.json)",
    )
    parser.add_argument(
        "--iou_thresholds",
        type=str,
        default="0.5,0.7,0.9",
        help="Comma-separated IoU thresholds",
    )
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_API_KEY")
    assert api_key, "Please set the GOOGLE_API_KEY environment variable"
    client = genai.Client(api_key=api_key)

    cache_path = args.cache_file or os.path.join(
        args.edit_folder, "understanding_cache.jsonl"
    )
    output_path = args.output or os.path.join(
        args.edit_folder, "understanding_metrics.json"
    )
    iou_thresholds = tuple(float(x) for x in args.iou_thresholds.split(","))

    with open(args.benchmark_path, "r") as f:
        benchmark = json.load(f)

    # select first 10 samples for testing
    # benchmark = dict(list(benchmark.items())[:32])

    print(f"Benchmark: {len(benchmark)} samples from {args.benchmark_path}")

    # Resume from cache
    existing: Dict[str, dict] = {}
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    existing[rec["key"]] = rec
                except json.JSONDecodeError:
                    continue
        print(f"Resuming with {len(existing)} cached records.")

    pending = [(k, v) for k, v in benchmark.items() if k not in existing]
    records: List[dict] = list(existing.values())
    retry_count: Dict[str, int] = {}

    while pending:
        batch = pending
        pending = []
        with ThreadPoolExecutor(max_workers=args.num_threads) as executor:
            future_to_key = {
                executor.submit(process_single_item, k, v, client, args): (k, v)
                for k, v in batch
            }
            for future in tqdm(
                as_completed(future_to_key),
                total=len(future_to_key),
                desc="Understanding eval",
            ):
                k, v = future_to_key[future]
                try:
                    rec = future.result()
                except Exception as e:
                    count = retry_count.get(k, 0) + 1
                    retry_count[k] = count
                    if count <= MAX_RETRIES:
                        wait = min(2**count, 60)
                        print(
                            f"Key {k}: error ({e}), retrying "
                            f"{count}/{MAX_RETRIES} after {wait}s"
                        )
                        time.sleep(wait)
                        pending.append((k, v))
                    else:
                        print(f"Key {k}: max retries exceeded, giving up")
                    continue
                records.append(rec)
                with open(cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
        if pending:
            print(f"Retrying {len(pending)} failed items...")

    print(f"\nRecords for metric computation: {len(records)}")
    metrics = compute_metrics(records, iou_thresholds=iou_thresholds)
    coco_map = compute_coco_map(records)

    print("\n" + "=" * 60)
    print("P / R / F1 (category-only matching, greedy)")
    print("=" * 60)
    for section in ("source", "target"):
        print(f"\n[{section.upper()}]")
        per_thr = metrics[section]
        for thr in iou_thresholds:
            m = per_thr[f"iou_{thr}"]
            print(
                f"  IoU>={thr:.2f}: P={m['precision']:.3f}  "
                f"R={m['recall']:.3f}  F1={m['f1']:.3f}  "
                f"(TP={m['tp']}, FP={m['fp']}, FN={m['fn']})"
            )
        print(
            f"  mean: P={per_thr['mean_precision']:.3f}  "
            f"R={per_thr['mean_recall']:.3f}  "
            f"F1={per_thr['mean_f1']:.3f}"
        )
    print(
        f"\nOverall mean F1 (avg of SOURCE/TARGET): "
        f"{metrics['overall_mean_f1']:.3f}"
    )

    print("\n" + "=" * 60)
    print("COCO / ODInW13-style mAP (101-pt interp, macro-avg over categories)")
    print("=" * 60)
    for section in ("source", "target"):
        s = coco_map[section]
        print(f"\n[{section.upper()}]  (categories: {s['num_categories']})")
        print(f"  mAP@0.5:0.95 : {s['mAP@0.5:0.95']:.3f}")
        print(f"  mAP@0.5      : {s['mAP@0.5']:.3f}")
        print(f"  mAP@0.75     : {s['mAP@0.75']:.3f}")
    o = coco_map["overall"]
    print(f"\n[OVERALL]  (avg of SOURCE/TARGET)")
    print(f"  mAP@0.5:0.95 : {o['mAP@0.5:0.95']:.3f}")
    print(f"  mAP@0.5      : {o['mAP@0.5']:.3f}")
    print(f"  mAP@0.75     : {o['mAP@0.75']:.3f}")

    result = {
        "num_samples": len(records),
        "gemini_model": args.gemini_model,
        "iou_thresholds": list(iou_thresholds),
        "metrics": metrics,
        "coco_map": coco_map,
    }
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
