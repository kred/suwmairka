#!/usr/bin/env python3
"""Guided, imaging-first silkscreen hints (optional local VLM helper).

Processing is deterministic and uses Python imaging libraries:
  1. Re-compute the board homography from each reconstruction report and
     rectify every source view at 24 px/mm (OpenCV/Pillow).
  2. Build cleaned/enhanced and edge-map views with ``suwmairka.imaging`` and
     save an analysis sheet; prepare OCR tiles from either the standard Pillow
     tile enhancement or the pre-enhanced board.
  3. Ask the local VLM to transcribe only clearly visible labels in each tile.
  4. Parse with the hint boundary, reconcile labels across the two independent
     tile layouts of each view, and take the union across views.  Labels seen in
     only one layout of one view remain unconfirmed candidates.

Multiple photos/angles of the same calibrated board are supported by repeating
``--image`` and ``--report`` in matching order; each view keeps the same
two-layout verification and the union can recover labels hidden in one view.
Hints never enter geometry or exports.

Run in the project-local optional MLX environment, e.g.:
  HF_HOME=$PWD/.tmp/tools/hf-cache .tmp/tools/mlx-vlm-env/bin/python scripts/guided_hints.py \
    --image fixtures/real/IMG_20261225_104626330_HDR.jpg \
    --report outputs/benchmark/real_photo/report.json \
    --out outputs/guided_hints \
    --model mlx-community/Qwen3-VL-4B-Instruct-4bit --revision 2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b

Multi-view example:
  ... scripts/guided_hints.py --image view1.jpg --report view1/report.json \
      --image view2.jpg --report view2/report.json --out outputs/guided_hints_multi
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from suwmairka.geometry import solve_board_dimensions
from suwmairka.hints import (
    HintResult,
    auto_ocr_layouts,
    build_hint_artifact,
    hint_key,
    parse_label_hints,
    plan_ocr_tiles,
    prepare_ocr_tile,
    reconcile_views,
    write_hint_artifact,
)
from suwmairka.imaging import edge_map_rgb, enhance_board_image, render_analysis_sheet
from suwmairka.models import Measurement
from suwmairka.rectify import rectify_image

TILE_PROMPT = (
    "This is a rectified top-down view of a printed circuit board (cropped section). "
    "Read ONLY the silkscreen labels printed on the board: reference designators (such as R11, C24, U3, J4, LED2, B+, B-) "
    "and board text/size markings (such as PCB-REV A or 100 x 65 mm). Return a JSON array of those labels, nothing else. "
    "Do not guess, do not extrapolate numbering, do not repeat labels. If none are readable, return []."
)
CLOSEUP_PROMPT = (
    "This is a close-up crop of silkscreen text on a printed circuit board. "
    "Read ONLY the reference designators clearly printed in this crop (letters and digits like R12, R13, Q6, C24, LED2, B+, B-). "
    "Return a JSON array of the labels, nothing else. Do not guess unclear characters or extrapolate numbering; if a glyph is ambiguous, omit that label."
)
DESIGNATOR_RE = re.compile(r"^[A-Z]{1,4}\d{1,2}[+-]?$")


def parse_valid_json_labels(text: str) -> tuple[list[str], bool]:
    clean = re.sub(r"```(?:json)?", "", text or "").strip().strip("` \n")
    try:
        start, end = clean.find("["), clean.rfind("]")
        if start == -1 or end <= start:
            return [], False
        arr = json.loads(clean[start : end + 1])
        if not isinstance(arr, list) or not all(isinstance(x, str) for x in arr):
            return [], False
    except (json.JSONDecodeError, ValueError):
        return [], False
    return parse_label_hints(json.dumps(arr)), True


def render_overlay(rectified_rgb: np.ndarray, confirmed: list[str], unconfirmed: list[str], model: str, path: Path, subtitle: str = "") -> None:
    base = Image.fromarray(rectified_rgb).convert("RGB")
    target_w = 1320
    if base.width != target_w:
        base = base.resize((target_w, int(round(base.height * target_w / base.width))), Image.Resampling.LANCZOS)
    header_h = 150
    canvas = Image.new("RGB", (target_w, base.height + header_h), (10, 17, 28))
    canvas.paste(base, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    font = None
    for candidate in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(candidate).is_file():
            try:
                font = ImageFont.truetype(candidate, 18); break
            except OSError:
                pass
    small = ImageFont.truetype(candidate, 15) if font is not None and Path(candidate).is_file() else font
    draw.text((16, 10), "GUIDED SILKSCREEN HINTS  (hints only, not used for geometry; confirm before use)", fill=(255, 220, 120), font=font)
    line2 = "Model: " + model + "  |  two independent tile layouts per view; only labels confirmed across layouts are confirmed" + (f"  |  {subtitle}" if subtitle else "")
    draw.text((16, 40), line2[:150], fill=(150, 180, 210), font=small)
    line = "Confirmed: " + (", ".join(confirmed) if confirmed else "(none)")
    max_chars = 140
    y = 68
    for i in range(0, len(line), max_chars):
        draw.text((16, y), line[i : i + max_chars], fill=(170, 245, 215), font=font); y += 24
        if y > header_h - 28: break
    draw.text((16, header_h - 24), "Unconfirmed single-layout candidates (not exported as hints): " + (", ".join(unconfirmed) if unconfirmed else "(none)"), fill=(160, 170, 185), font=small)
    canvas.save(path)


def _load_view(image_path: Path, report_path: Path, ppm: float, out: Path, index: int, multi: bool) -> dict:
    with Image.open(image_path) as im:
        image = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    report = json.loads(report_path.read_text())
    corners = np.asarray(report["board"]["corners_px"], dtype=float)
    ms = [Measurement(m["label"], tuple(m["p1"]), tuple(m["p2"]), float(m["length_mm"])) for m in report["measurements"]]
    cal, H = solve_board_dimensions(corners, ms)
    rect = rectify_image(image, H, cal.width_mm, cal.height_mm, px_per_mm=ppm)
    raw = rect.image_rgb
    enhanced, enhancement_metrics = enhance_board_image(raw)
    edges, edge_metrics = edge_map_rgb(enhanced)
    prefix = f"view{index}_" if multi else ""
    rect_path = out / f"{prefix}rectified_for_hints.png"
    Image.fromarray(raw).convert("RGB").save(rect_path)
    sheet_path = out / f"{prefix}analysis_sheet.jpg"
    render_analysis_sheet(
        [
            ("1. Rectified raw — geometry reference", raw),
            ("2. Enhanced — white balance + CLAHE + unsharp", enhanced),
            ("3. Edges — Canny luminance + saturation", edges),
        ],
        sheet_path,
    )
    return {
        "name": f"view_{index}",
        "image_path": str(image_path),
        "report_path": str(report_path),
        "image_rgb": image,
        "H_img_to_board": H,
        "raw": raw,
        "enhanced": enhanced,
        "edges": edges,
        "enhancement_metrics": enhancement_metrics,
        "edge_metrics": edge_metrics,
        "rectified_file": rect_path.name,
        "analysis_sheet": sheet_path.name,
        "width_mm": float(cal.width_mm),
        "height_mm": float(cal.height_mm),
    }


def _connector_boxes_for_view(hints_data: dict, view: dict) -> list[list[float]]:
    """Return normalized 0..1000 connector bboxes from a view-hints artifact."""
    if not isinstance(hints_data, dict):
        return []
    entries = hints_data.get("views")
    if not isinstance(entries, dict) or not entries:
        return []
    want = Path(str(view.get("image_path") or "")).name
    entry = entries.get(want)
    if not isinstance(entry, dict):
        for key, val in entries.items():
            if Path(str(key)).name == want or str(key) == str(view.get("name")):
                entry = val if isinstance(val, dict) else None
                break
    if not isinstance(entry, dict) and len(entries) == 1 and not want:
        only = next(iter(entries.values()))
        entry = only if isinstance(only, dict) else None
    if not isinstance(entry, dict):
        return []
    boxes: list[list[float]] = []
    for item in entry.get("connectors") or []:
        if not isinstance(item, dict):
            continue
        raw = item.get("bbox_norm") or item.get("bbox")
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            continue
        try:
            vals = [float(v) for v in raw]
        except (TypeError, ValueError):
            continue
        if max(vals) <= 1.5:
            vals = [v * 1000.0 for v in vals]
        x0, x1 = sorted((max(0.0, min(1000.0, vals[0])), max(0.0, min(1000.0, vals[2]))))
        y0, y1 = sorted((max(0.0, min(1000.0, vals[1])), max(0.0, min(1000.0, vals[3]))))
        if x1 - x0 < 5 or y1 - y0 < 5:
            continue
        if (x1 - x0) * (y1 - y0) > 0.82 * 1_000_000:
            continue
        boxes.append([x0, y0, x1, y1])
    return boxes


def _blank_exclude_boxes(image_rgb: np.ndarray, boxes: list[list[float]] | None) -> np.ndarray:
    """Fill known connector regions with median solder-mask colour."""
    if not boxes:
        return image_rgb
    img = np.array(image_rgb, dtype=np.uint8, copy=True)
    if img.ndim != 3 or img.shape[0] < 2 or img.shape[1] < 2:
        return img
    h, w = img.shape[:2]
    median = np.median(img.reshape(-1, 3), axis=0).astype(np.uint8)
    for box in boxes:
        x0, y0, x1, y1 = (float(v) for v in box)
        if max(x0, y0, x1, y1) <= 1.5:
            x0, y0, x1, y1 = x0 * 1000.0, y0 * 1000.0, x1 * 1000.0, y1 * 1000.0
        px0 = max(0, min(w - 1, int(round(x0 / 1000.0 * w))))
        py0 = max(0, min(h - 1, int(round(y0 / 1000.0 * h))))
        px1 = max(px0 + 1, min(w, int(round(x1 / 1000.0 * w))))
        py1 = max(py0 + 1, min(h, int(round(y1 / 1000.0 * h))))
        img[py0:py1, px0:px1] = median
    return img


def _tile_image(
    view: dict,
    box: list[int],
    preprocess: str,
    target_width: int = 1100,
    exclude_boxes: list[list[float]] | None = None,
) -> Image.Image:
    source = view["enhanced"] if preprocess == "enhanced" else view["raw"]
    if exclude_boxes:
        source = _blank_exclude_boxes(source, exclude_boxes)
    if preprocess == "enhanced":
        return prepare_ocr_tile(Image.fromarray(source), box, target_width=target_width, postprocess=False)
    return prepare_ocr_tile(Image.fromarray(source), box, target_width=target_width)


def _parse_grounding(text: str, suspect_keys: set[str]) -> dict[str, list[int]]:
    """Parse normalized label boxes tolerantly from JSON-ish or flat-line grounding output.

    VLM grounding occasionally emits quoted numbers, a comma inside a quoted coordinate
    pair, or missing braces.  Each ``"label": "..."`` chunk is therefore scanned for the
    first four numeric tokens; plain ``LABEL x0 y0 x1 y1`` lines are also accepted.
    """
    boxes: dict[str, list[int]] = {}
    text = text or ""

    def add(raw_label: str, vals: list[float]) -> None:
        k = hint_key(raw_label)
        if k not in suspect_keys or k in boxes or len(vals) < 4:
            return
        x0, y0, x1, y1 = (float(v) for v in vals[:4])
        if not (0.0 <= x0 < x1 <= 1000.0 and 0.0 <= y0 < y1 <= 1000.0):
            return
        boxes[k] = [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]

    label_matches = list(re.finditer(r'"label"\s*:\s*"([^"]+)"', text))
    for i, m in enumerate(label_matches):
        seg_end = label_matches[i + 1].start() if i + 1 < len(label_matches) else len(text)
        segment = text[m.end():seg_end]
        nums = re.findall(r"-?\d+(?:\.\d+)?", segment)
        if len(nums) >= 4:
            add(m.group(1), [float(x) for x in nums[:4]])
    line_pat = re.compile(r"^\s*([A-Za-z]{1,4}\d{1,2}[+-]?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$")
    for line in text.splitlines():
        m = line_pat.match(line)
        if m:
            add(m.group(1), [float(m.group(i)) for i in range(2, 6)])
    return boxes


def _designator_edit_distance(a: str, b: str) -> int:
    a, b = hint_key(a), hint_key(b)
    if abs(len(a) - len(b)) > 1:
        return 99
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nd = [i]
        for j, cb in enumerate(b, 1):
            nd.append(min(dp[j] + 1, nd[j - 1] + 1, dp[j - 1] + (ca != cb)))
        dp = nd
    return dp[-1]


def _label_conflicts(confirmed: list[str], unconfirmed: list[str]) -> list[dict[str, str]]:
    """Find one-edit same-prefix designator pairs across confirmed/unconfirmed lists.

    These are visually ambiguous families (for example R13 vs R15) and should
    be surfaced to the human reviewer instead of silently resolved.
    """
    conflicts: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for c in confirmed:
        ck = hint_key(c)
        if not DESIGNATOR_RE.match(ck):
            continue
        for u in unconfirmed:
            uk = hint_key(u)
            if not DESIGNATOR_RE.match(uk) or ck[:1] != uk[:1]:
                continue
            if len(ck) == len(uk) and _designator_edit_distance(c, u) <= 1:
                pair = tuple(sorted((c, u)))
                if pair not in seen:
                    seen.add(pair)
                    conflicts.append({"confirmed": c, "unconfirmed": u, "reason": "one-edit designator family"})
    return conflicts


def _recover_targeted(unconfirmed_designators: list[str], confirmed: list[str], crop_results: list[dict]) -> tuple[list[str], list[str]]:
    """Apply conservative promotion rules for unconfirmed designators.

    * An unconfirmed label is promoted only when its own grounded close-up crop
      contains that label.
    * A confirmed designator that is a one-edit, same-prefix neighbour of an
      unconfirmed designator may reveal the unconfirmed label in its own
      verified close-up crop (for example R12 crop reading R12 + R13).
    * Labels that merely appear next to a requested suspect are not promoted.
    """
    unconfirmed_keys = {hint_key(x) for x in unconfirmed_designators}
    neighbors: list[str] = []
    for label in confirmed:
        k = hint_key(label)
        if k in unconfirmed_keys or not DESIGNATOR_RE.match(k):
            continue
        if any(hint_key(u)[:1] == k[:1] and _designator_edit_distance(u, label) <= 1 for u in unconfirmed_designators):
            neighbors.append(label)
    neighbor_keys = {hint_key(x) for x in neighbors}
    recovered_keys: set[str] = set()
    for crop in crop_results:
        sk = hint_key(str(crop.get("suspect", "")))
        crop_keys = {hint_key(x) for x in crop.get("labels", [])}
        if sk in unconfirmed_keys:
            if sk in crop_keys:
                recovered_keys.add(sk)
        elif sk in neighbor_keys:
            recovered_keys.update(crop_keys & unconfirmed_keys)
    recovered: list[str] = []
    seen: set[str] = set()
    for label in unconfirmed_designators:
        k = hint_key(label)
        if k in recovered_keys and k not in seen:
            seen.add(k)
            recovered.append(label)
    return recovered, neighbors


def _targeted_refine_view(
    view: dict,
    unconfirmed: list[str],
    confirmed: list[str],
    args,
    model,
    processor,
    config,
    generate,
    apply_chat_template,
    out: Path,
    filename_prefix: str,
) -> dict:
    """Targeted high-resolution grounding + close-up verification of unconfirmed designators."""
    suspect_candidates: list[str] = []
    suspect_kind: dict[str, str] = {}
    seen: set[str] = set()
    all_unconfirmed_designators = [x for x in unconfirmed if DESIGNATOR_RE.match(hint_key(x))]
    # Single global cap: prioritise unconfirmed designators first, then fill
    # remaining slots with one-edit confirmed neighbours.
    cap = max(0, int(args.max_refine_labels))
    unconfirmed_designators = all_unconfirmed_designators[:cap]
    confirmed_keys = {hint_key(x) for x in confirmed}
    confirmed_neighbors: list[str] = []
    for label in unconfirmed_designators:
        k = hint_key(label)
        if k not in seen:
            seen.add(k)
            suspect_candidates.append(label)
            suspect_kind[k] = "unconfirmed"
    for label in confirmed:
        k = hint_key(label)
        if k in seen or k in confirmed_keys and not DESIGNATOR_RE.match(k):
            continue
        if not DESIGNATOR_RE.match(k):
            continue
        near = any(
            hint_key(u)[:1] == k[:1] and _designator_edit_distance(u, label) <= 1
            for u in unconfirmed_designators
        )
        if near:
            confirmed_neighbors.append(label)
            if len(suspect_candidates) < cap:
                suspect_candidates.append(label)
                suspect_kind[k] = "confirmed_neighbor"
    unconfirmed_keys = {hint_key(x) for x in unconfirmed_designators}
    unconfirmed_display = {hint_key(x): x for x in unconfirmed_designators}
    report: dict = {
        "enabled": True,
        "detail_px_per_mm": args.detail_px_per_mm,
        "suspects": suspect_candidates,
        "confirmed_neighbors": confirmed_neighbors,
        "grounding_seconds": 0.0,
        "grounding_text": "",
        "boxes_normalized_0_1000": {},
        "crops": [],
        "target_labels": [],
        "recovered": [],
        "extra_calls": 0,
        "extra_seconds": 0.0,
        "peak_memory_gb": 0.0,
    }
    if not suspect_candidates:
        return report
    detail_rgb = rectify_image(
        view["image_rgb"], view["H_img_to_board"], view["width_mm"], view["height_mm"], px_per_mm=args.detail_px_per_mm
    ).image_rgb
    Hh, Ww = detail_rgb.shape[:2]
    detail_path = out / f"{filename_prefix}detail_rectified.png"
    Image.fromarray(detail_rgb).convert("RGB").save(detail_path)
    detail_model_img = Image.open(detail_path).convert("RGB")
    suspect_keys = {hint_key(x) for x in suspect_candidates}
    ground_prompt = (
        "Locate the following silkscreen labels on this PCB image if clearly visible: "
        + ", ".join(suspect_candidates)
        + ". For each visible label output one line: \"LABEL x0 y0 x1 y1\" where x0 y0 x1 y1 are normalized 0-1000 integer coordinates. "
        "Also acceptable is a JSON array of {\"label\":\"...\",\"bbox\":[x0,y0,x1,y1]}. "
        "Do not invent labels or extrapolate numbering. Omit labels that are not clearly visible."
    )
    formatted = apply_chat_template(processor, config, ground_prompt, num_images=1)
    t = time.perf_counter()
    gen = generate(model, processor, formatted, image=[detail_model_img], max_tokens=300, temperature=0.0, verbose=False)
    g_s = time.perf_counter() - t
    report["grounding_seconds"] = round(g_s, 3)
    report["grounding_text"] = gen.text[:1200]
    report["extra_calls"] += 1
    report["extra_seconds"] += round(g_s, 3)
    report["peak_memory_gb"] = max(report["peak_memory_gb"], float(getattr(gen, "peak_memory", 0.0) or 0.0))
    boxes = _parse_grounding(gen.text, suspect_keys)
    report["boxes_normalized_0_1000"] = {k: boxes[k] for k in boxes}
    target_keys: list[str] = []
    recovered_keys: set[str] = set()
    for label in suspect_candidates:
        k = hint_key(label)
        if k not in boxes:
            continue
        x0n, y0n, x1n, y1n = boxes[k]
        bx0, bx1 = x0n / 1000.0 * Ww, x1n / 1000.0 * Ww
        by0, by1 = y0n / 1000.0 * Hh, y1n / 1000.0 * Hh
        cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        bw, bh = bx1 - bx0, by1 - by0
        half_w = max(140.0, min(190.0, bw * 1.3))
        half_h = max(85.0, min(115.0, bh * 2.0))
        cx0 = int(max(0, round(cx - half_w)))
        cx1 = int(min(Ww, round(cx + half_w)))
        cy0 = int(max(0, round(cy - half_h)))
        cy1 = int(min(Hh, round(cy + half_h)))
        if cx1 - cx0 < 24 or cy1 - cy0 < 24:
            continue
        crop = Image.fromarray(detail_rgb).convert("RGB").crop((cx0, cy0, cx1, cy1))
        scale = 1100.0 / crop.width
        crop = crop.resize((1100, max(1, int(round(crop.height * scale)))), Image.Resampling.LANCZOS)
        crop = ImageEnhance.Contrast(crop).enhance(1.35)
        crop = crop.filter(ImageFilter.UnsharpMask(radius=1.5, percent=90, threshold=2))
        crop_file = out / f"{filename_prefix}targeted_{k}.jpg"
        crop.save(crop_file, quality=93)
        model_crop = Image.open(crop_file).convert("RGB")
        formatted = apply_chat_template(processor, config, CLOSEUP_PROMPT, num_images=1)
        t = time.perf_counter()
        cgen = generate(model, processor, formatted, image=[model_crop], max_tokens=96, temperature=0.0, verbose=False)
        c_s = time.perf_counter() - t
        labels, valid = parse_valid_json_labels(cgen.text)
        report["crops"].append({
            "suspect": label, "crop_box_px": [cx0, cy0, cx1, cy1], "crop_file": crop_file.name,
            "response": cgen.text, "labels": labels, "valid_json": valid, "seconds": round(c_s, 3),
        })
        report["extra_calls"] += 1
        report["extra_seconds"] += round(c_s, 3)
        report["peak_memory_gb"] = max(report["peak_memory_gb"], float(getattr(cgen, "peak_memory", 0.0) or 0.0))
        crop_keys = {hint_key(lab) for lab in labels}
        for lk in crop_keys:
            if lk in suspect_keys and lk not in target_keys:
                target_keys.append(lk)
    report["target_labels"] = target_keys
    recovered_labels, neighbors = _recover_targeted(unconfirmed_designators, confirmed, report["crops"])
    report["recovered"] = recovered_labels
    report["confirmed_neighbors"] = neighbors
    report["extra_seconds"] = round(report["extra_seconds"], 3)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, action="append", required=True, help="Source photo (repeat for multiple views)")
    ap.add_argument("--report", type=Path, action="append", required=True, help="report.json for the matching --image (same order)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3-VL-4B-Instruct-4bit")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--layouts", nargs="*", default=None,
                    help="Tile layouts: wide, narrow, tall. Default: choose two from the board aspect ratio")
    ap.add_argument("--view-hints", type=Path, default=None,
                    help="Optional view_hints.json whose connector boxes are blanked out before OCR")
    ap.add_argument("--preprocess", choices=["standard", "enhanced"], default="standard",
                    help="standard: Pillow tile contrast/sharpening (default); enhanced: white balance + CLAHE + unsharp board, upscale only")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--rectified-px-per-mm", type=float, default=24.0)
    ap.add_argument("--refine-unconfirmed", action=argparse.BooleanOptionalAction, default=True,
                    help="High-resolution grounding + close-up verification for unconfirmed designators")
    ap.add_argument("--detail-px-per-mm", type=float, default=48.0, help="Resolution for targeted refinement crops")
    ap.add_argument("--max-refine-labels", type=int, default=8, help="Maximum unconfirmed + confirmed-neighbour designators to refine")
    ap.add_argument("--expected", type=Path, default=None, help="Optional JSON list of expected labels for metrics")
    args = ap.parse_args()
    if len(args.image) != len(args.report):
        ap.error("--image and --report must be given in matching pairs (same count and order)")
    if args.layouts is not None and len(args.layouts) < 1:
        ap.error("at least one tile layout is required")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    multi = len(args.image) > 1
    views = [_load_view(img, rep, args.rectified_px_per_mm, out, i + 1, multi) for i, (img, rep) in enumerate(zip(args.image, args.report))]
    view_hints: dict = {}
    view_hints_path = args.view_hints
    if view_hints_path is None:
        for candidate in (out / "llm_view_hints.json", out.parent / "llm_view_hints.json"):
            if candidate.is_file():
                view_hints_path = candidate
                break
    if view_hints_path is not None:
        try:
            view_hints = json.loads(view_hints_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"warning: could not read --view-hints {view_hints_path}: {exc}", file=sys.stderr)
            view_hints = {}

    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    t0 = time.time()
    model, processor = load(args.model, revision=args.revision)
    config = load_config(args.model, revision=args.revision)
    load_s = time.time() - t0

    tile_runs: list[dict] = []
    view_layouts: dict[str, dict[str, list[str]]] = {}
    all_valid = True
    peak_mem = 0.0
    for v in views:
        vname = v["name"]
        view_layouts[vname] = {}
        prefix = f"{vname}_" if multi else ""
        layouts = list(args.layouts) if args.layouts is not None else auto_ocr_layouts(
            v["raw"].shape[1], v["raw"].shape[0]
        )
        exclude_boxes = _connector_boxes_for_view(view_hints, v)
        for layout in layouts:
            labels_this: list[str] = []
            tiles = plan_ocr_tiles(v["raw"].shape[1], v["raw"].shape[0], layout)
            for tile in tiles:
                tile_img = _tile_image(v, tile["box"], args.preprocess, exclude_boxes=exclude_boxes)
                tile_path = out / f"{prefix}tile_{layout}_{tile['index']}.jpg"
                tile_img.save(tile_path, quality=93)
                # Feed the exact saved JPEG artifact to the model so runs are reproducible from disk.
                model_tile = Image.open(tile_path).convert("RGB")
                formatted = apply_chat_template(processor, config, TILE_PROMPT, num_images=1)
                t = time.perf_counter()
                gen = generate(model, processor, formatted, image=[model_tile], max_tokens=args.max_tokens, temperature=0.0, verbose=False)
                gen_s = time.perf_counter() - t
                labels, valid = parse_valid_json_labels(gen.text)
                all_valid &= valid
                labels_this.extend(labels)
                peak_mem = max(peak_mem, float(getattr(gen, "peak_memory", 0.0) or 0.0))
                tile_runs.append({
                    "view": vname, "layout": layout, "tile_index": tile["index"], "tile_box_px": tile["box"], "tile_file": tile_path.name,
                    "response": gen.text, "labels": labels, "valid_json": valid, "generation_seconds": round(gen_s, 3),
                    "generation_tokens": int(getattr(gen, "generation_tokens", 0) or 0), "finish_reason": getattr(gen, "finish_reason", None),
                })
            view_layouts[vname][layout] = labels_this

    confirmed, unconfirmed, per_view_confirmed = reconcile_views(view_layouts)
    unconfirmed_before = list(unconfirmed)
    targeted_reports: list[dict] = []
    extra_calls = 0
    extra_seconds = 0.0
    extra_peak = 0.0
    recovered_all: list[str] = []
    if args.refine_unconfirmed:
        for i, v in enumerate(views):
            vname = v["name"]
            confirmed_keys_view = {hint_key(x) for x in per_view_confirmed[vname]}
            view_unconfirmed: list[str] = []
            seen_view: set[str] = set()
            for labels in view_layouts[vname].values():
                for lab in labels:
                    k = hint_key(lab)
                    if k and k not in confirmed_keys_view and k not in seen_view:
                        seen_view.add(k)
                        view_unconfirmed.append(lab)
            prefix = f"{vname}_" if multi else ""
            rep = _targeted_refine_view(
                v, view_unconfirmed, per_view_confirmed[vname], args, model, processor, config, generate, apply_chat_template, out, prefix
            )
            rep["view"] = vname
            targeted_reports.append(rep)
            extra_calls += int(rep.get("extra_calls", 0))
            extra_seconds += float(rep.get("extra_seconds", 0.0))
            extra_peak = max(extra_peak, float(rep.get("peak_memory_gb", 0.0) or 0.0))
            reached = {hint_key(x) for x in rep.get("recovered", [])}
            if reached:
                for lab in rep.get("recovered", []):
                    if hint_key(lab) not in {hint_key(x) for x in per_view_confirmed[vname]}:
                        per_view_confirmed[vname].append(lab)
                    if hint_key(lab) not in {hint_key(x) for x in confirmed}:
                        confirmed.append(lab)
                        recovered_all.append(lab)
                unconfirmed = [u for u in unconfirmed if hint_key(u) not in reached]
    else:
        targeted_reports = [{"view": v["name"], "enabled": False} for v in views]
    peak_mem = max(peak_mem, extra_peak)
    warnings = []
    for vname, layouts in view_layouts.items():
        if len(layouts) < 2:
            warnings.append(f"{vname}: fewer than two tile layouts: no labels can be confirmed in this view")
    if not all_valid:
        warnings.append("at least one VLM tile response was not a valid JSON string array")
    truncated = [r for r in tile_runs if str(r.get("finish_reason") or "").lower() == "length"]
    if truncated:
        warnings.append(f"{len(truncated)} tile response(s) hit the max-token limit; rerun with a larger --max-tokens if labels were cut off")
    conflicts = _label_conflicts(confirmed, unconfirmed)
    if conflicts:
        warnings.append(
            "ambiguous one-edit designator families need human confirmation: "
            + ", ".join(f"{c['confirmed']}/{c['unconfirmed']}" for c in conflicts)
        )
    if not confirmed:
        warnings.append("no silkscreen labels were confirmed across layouts")

    result = HintResult(
        labels=confirmed,
        raw_response=json.dumps({"views": view_layouts, "confirmed": confirmed, "unconfirmed": unconfirmed, "recovered": recovered_all}),
        model=args.model,
        revision=args.revision,
        latency_s=round(sum(r["generation_seconds"] for r in tile_runs) + extra_seconds, 3),
        peak_memory_gb=peak_mem,
        warnings=warnings,
    )
    mode = "two_layout_consensus" if not multi else "multi_view_two_layout_consensus"
    guided = {
        "mode": mode,
        "stages": ["tile_ocr_consensus", "targeted_grounding_closeup"] if args.refine_unconfirmed else ["tile_ocr_consensus"],
        "max_tokens": int(args.max_tokens),
        "label_conflicts": conflicts,
        "layouts": list(dict.fromkeys(
            layout for vname_layouts in view_layouts.values() for layout in vname_layouts
        )),
        "preprocess": args.preprocess,
        "unconfirmed_candidates": unconfirmed,
        "views": [
            {"name": v["name"], "layouts": list(view_layouts[v["name"]].keys()), "confirmed": per_view_confirmed[v["name"]]}
            for v in views
        ],
        "targeted_refinement": {
            "enabled": bool(args.refine_unconfirmed),
            "detail_px_per_mm": args.detail_px_per_mm if args.refine_unconfirmed else None,
            "unconfirmed_before": unconfirmed_before,
            "recovered": recovered_all,
            "unconfirmed_after": unconfirmed,
            "extra_calls": extra_calls,
            "extra_seconds": round(extra_seconds, 3),
        },
    }
    artifact = build_hint_artifact(result, source_image=str(args.image[0]), prompt=TILE_PROMPT, guided=guided)
    artifact["load_seconds"] = round(load_s, 3)
    json_path, txt_path = write_hint_artifact(artifact, out)
    single_layouts = view_layouts[views[0]["name"]] if not multi else {
        f"{vname}:{layout}": labels for vname, layouts in view_layouts.items() for layout, labels in layouts.items()
    }
    details = {
        "model": args.model, "revision": args.revision, "prompt": TILE_PROMPT, "preprocess": args.preprocess,
        "prompts": {"tile": TILE_PROMPT, "refinement_grounding_instruction": "LABEL x0 y0 x1 y1 normalized 0-1000 per suspect (crop-selection only; never exported)", "refinement_closeup": CLOSEUP_PROMPT},
        "stages": ["tile_ocr_consensus", "targeted_grounding_closeup"] if args.refine_unconfirmed else ["tile_ocr_consensus"],
        "label_conflicts": conflicts,
        "max_tokens": int(args.max_tokens),
        "multi_view": multi,
        "rectified_size_px": [int(views[0]["raw"].shape[1]), int(views[0]["raw"].shape[0])],
        "rectified_px_per_mm": args.rectified_px_per_mm,
        "views": [
            {
                "name": v["name"], "image": v["image_path"], "report": v["report_path"],
                "width_mm": round(v["width_mm"], 4), "height_mm": round(v["height_mm"], 4),
                "rectified_size_px": [int(v["raw"].shape[1]), int(v["raw"].shape[0])],
                "rectified_file": v["rectified_file"], "analysis_sheet": v["analysis_sheet"],
                "enhancement": v["enhancement_metrics"], "edges": v["edge_metrics"],
                "layouts": {k: labels for k, labels in view_layouts[v["name"]].items()},
                "confirmed": per_view_confirmed[v["name"]],
                "targeted_refinement": next((r for r in targeted_reports if r.get("view") == v["name"]), None),
            }
            for v in views
        ],
        "layouts": single_layouts,
        "confirmed": confirmed, "unconfirmed": unconfirmed, "all_valid_json": all_valid, "tiles": tile_runs,
        "targeted_refinement": {
            "enabled": bool(args.refine_unconfirmed),
            "unconfirmed_before": unconfirmed_before,
            "recovered": recovered_all,
            "unconfirmed_after": unconfirmed,
            "extra_calls": extra_calls,
            "extra_seconds": round(extra_seconds, 3),
        },
    }
    (out / "guided_hints_details.json").write_text(json.dumps(details, indent=2) + "\n")
    for i, v in enumerate(views):
        overlay_path = out / ("hints_overlay.png" if i == 0 else f"hints_overlay_{v['name']}.png")
        extra = f"preprocess={args.preprocess}" + (f"; view {v['name']} of {len(views)}" if multi else "")
        render_overlay(v["raw"], confirmed, unconfirmed, args.model, overlay_path, subtitle=extra)

    summary: dict[str, object] = {
        "out": str(json_path), "confirmed_labels": confirmed, "unconfirmed_candidates": unconfirmed,
        "layout_labels": single_layouts, "all_valid_json": all_valid, "preprocess": args.preprocess,
        "stages": ["tile_ocr_consensus", "targeted_grounding_closeup"] if args.refine_unconfirmed else ["tile_ocr_consensus"],
        "label_conflicts": conflicts, "truncated_responses": len(truncated),
        "views": len(views), "view_confirmed": per_view_confirmed,
        "targeted_refinement": {
            "enabled": bool(args.refine_unconfirmed),
            "unconfirmed_before": unconfirmed_before,
            "recovered": recovered_all,
            "unconfirmed_after": unconfirmed,
            "extra_calls": extra_calls,
            "extra_seconds": round(extra_seconds, 2),
        },
        "total_generation_seconds": round(result.latency_s, 2), "load_seconds": round(load_s, 2), "peak_memory_gb": peak_mem,
        "warnings": warnings,
    }
    if args.expected:
        expected = json.loads(args.expected.read_text())
        exp = {hint_key(x) for x in expected}
        got = {hint_key(x) for x in confirmed}
        matched = sorted(exp & got); missing = sorted(exp - got); extra = sorted(got - exp)
        summary["metrics"] = {
            "expected": sorted(exp), "matched": matched, "missing": missing, "extra": extra,
            "recall": len(matched) / len(exp) if exp else 0.0,
            "precision": len(matched) / len(got) if got else 0.0,
            "confirmed_count": len(got),
        }
        (out / "metrics.json").write_text(json.dumps(summary["metrics"], indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
