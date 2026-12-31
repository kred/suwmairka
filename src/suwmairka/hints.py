"""Boundary validation for optional semantic hints.

A language model may propose silkscreen label strings for a human to review.
It must never contribute corners, measurements, holes, dimensions or
calibration.  This module keeps hints in a separate artifact contract and
never imports any ML runtime; ``scripts/guided_hints.py`` runs the optional
local VLM in a separate environment and calls ``build_hint_artifact`` here.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter

SCHEMA = "suwmairka.silkscreen_hints.v1"
DEFAULT_MODEL = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
OCR_PROMPT = (
    "Read all visible silkscreen text printed on this PCB. "
    "Return only a JSON array of the text strings you can read."
)
FORBIDDEN_GEOMETRY_KEYS = {
    "board", "corners_px", "measurements", "calibration", "holes", "width_mm", "height_mm",
    "homography", "edge_support", "dxf", "svg",
}


@dataclass
class HintResult:
    """Raw output from an optional local VLM OCR call."""

    labels: list[str]
    raw_response: str
    model: str
    revision: str | None = None
    latency_s: float | None = None
    peak_memory_gb: float | None = None
    warnings: list[str] = field(default_factory=list)


def canonical_label(text: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", str(text).upper())


def hint_key(text: str) -> str:
    """Comparison key for reconciliation: keeps polarity labels (B+, B-, LED+, LED-) distinct."""
    raw = re.sub(r"\s+", "", str(text).upper())
    suffix = raw[-1] if raw[-1:] in ("+", "-") else ""
    cleaned = re.sub(r"[^A-Z0-9]", "", raw[:-1] if suffix else raw)
    if suffix and cleaned:
        return cleaned + suffix
    return cleaned


def auto_ocr_layouts(width: int, height: int) -> list[str]:
    """Pick two independent tile layouts from the board's aspect ratio."""
    width = int(width); height = int(height)
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    return ["tall", "wide"] if height > width * 1.15 else ["wide", "narrow"]


def plan_ocr_tiles(width: int, height: int, layout: str = "wide") -> list[dict[str, Any]]:
    """Plan overlapping OCR tiles over a rectified board image.

    ``wide`` uses three broad vertical slices; ``narrow`` uses four narrower
    slices.  ``tall`` switches axes for portrait/square boards and stacks three
    horizontal slices down the image.  Every layout covers the whole board.
    Running two layouts and intersecting label sets lets Python reject
    single-layout misreads/hallucinations while retaining a high-recall union
    as *unconfirmed* candidates.
    """
    width = int(width); height = int(height)
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if layout in ("wide", "narrow"):
        if layout == "wide":
            tile_w = max(32, int(round(width * 560 / 1320)))
            starts = [0, int(round(width * 360 / 1320)), width - tile_w]
        else:
            tile_w = max(32, int(round(width * 460 / 1320)))
            starts = [0, int(round(width * 300 / 1320)), int(round(width * 600 / 1320)), width - tile_w]
        tile_w = min(width, tile_w)
        uniq_starts = sorted({max(0, min(width - tile_w, s)) for s in starts})
        return [
            {"layout": layout, "index": i, "box": [s, 0, s + tile_w, height]}
            for i, s in enumerate(uniq_starts)
        ]
    if layout == "tall":
        tile_h = max(32, int(round(height * 560 / 1320)))
        starts = [0, int(round(height * 360 / 1320)), height - tile_h]
        tile_h = min(height, tile_h)
        uniq_starts = sorted({max(0, min(height - tile_h, s)) for s in starts})
        return [
            {"layout": layout, "index": i, "box": [0, s, width, s + tile_h]}
            for i, s in enumerate(uniq_starts)
        ]
    raise ValueError("layout must be 'wide', 'narrow' or 'tall'")


def prepare_ocr_tile(
    image: Image.Image | Any,
    box: list[int] | tuple[int, int, int, int],
    target_width: int = 1100,
    *,
    postprocess: bool = True,
    max_height: int = 1600,
) -> Image.Image:
    """Crop a rectified tile with Pillow, upscale it, and optionally enhance legibility.

    ``postprocess=False`` is used when the caller already supplied an enhanced
    board image (white balance + CLAHE + unsharp), avoiding double sharpening.
    Tall (portrait) crops are capped at ``max_height`` to bound memory and
    keep the tile within practical VLM input sizes.
    """
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image).convert("RGB")
    elif image.mode != "RGB":
        image = image.convert("RGB")
    x0, y0, x1, y1 = (int(v) for v in box)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"degenerate OCR tile box: {list(box)} — x1 must be > x0 and y1 > y0")
    crop = image.crop((x0, y0, x1, y1))
    scale = target_width / float(crop.width)
    if max_height and crop.height * scale > max_height:
        scale = max_height / float(crop.height)
    size = (max(1, int(round(crop.width * scale))), max(1, int(round(crop.height * scale))))
    if size != crop.size:
        crop = crop.resize(size, Image.Resampling.LANCZOS)
    if not postprocess:
        return crop
    crop = ImageEnhance.Contrast(crop).enhance(1.25)
    crop = ImageEnhance.Sharpness(crop).enhance(1.5)
    crop = crop.filter(ImageFilter.UnsharpMask(radius=2, percent=80, threshold=2))
    return crop


def reconcile_layouts(layout_results: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    """Intersect label sets across independent tile layouts.

    Returns (confirmed, unconfirmed): confirmed labels appear in every layout;
    unconfirmed labels appear in at least one layout but not all.  At least two
    layouts are required for confirmation.
    """
    nonempty = {name: [str(x) for x in labels] for name, labels in layout_results.items()}
    if not nonempty:
        return [], []
    key_sets = {name: {hint_key(x) for x in labels if hint_key(x)} for name, labels in nonempty.items()}
    confirmed_keys = set.intersection(*key_sets.values()) if len(key_sets) >= 2 else set()
    union_keys: list[str] = []
    seen_union: set[str] = set()
    for labels in nonempty.values():
        for lab in labels:
            k = hint_key(lab)
            if k and k not in seen_union:
                seen_union.add(k); union_keys.append(k)
    # Prefer the most frequently emitted spelling for each key.
    display: dict[str, str] = {}
    counts: dict[str, dict[str, int]] = {}
    for labels in nonempty.values():
        for lab in labels:
            k = hint_key(lab)
            if not k:
                continue
            counts.setdefault(k, {})
            counts[k][lab] = counts[k].get(lab, 0) + 1
    for k, variants in counts.items():
        display[k] = sorted(variants.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    confirmed = [display[k] for k in union_keys if k in confirmed_keys]
    unconfirmed = [display[k] for k in union_keys if k not in confirmed_keys]
    return confirmed, unconfirmed


def reconcile_views(view_layouts: dict[str, dict[str, list[str]]]) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Multi-view reconciliation: each view uses two-layout consensus, then views union.

    ``view_layouts`` maps view name -> {layout name -> labels}.  A label is
    confirmed when at least one view confirms it across its own independent
    layouts (two-layout consensus within that view).  This keeps the existing
    single-view behaviour, lets a second camera angle contribute labels hidden
    in the first view, and never confirms a label seen only in one layout.
    Returns (confirmed, unconfirmed, per_view_confirmed).
    """
    if not view_layouts:
        return [], [], {}
    confirmed: list[str] = []
    seen_confirmed: set[str] = set()
    per_view: dict[str, list[str]] = {}
    raw_unconfirmed: list[str] = []
    for view, layouts in view_layouts.items():
        c_view, u_view = reconcile_layouts(layouts)
        per_view[view] = c_view
        for label in c_view:
            k = hint_key(label)
            if k and k not in seen_confirmed:
                seen_confirmed.add(k)
                confirmed.append(label)
        raw_unconfirmed.extend(u_view)
    unconfirmed: list[str] = []
    seen_unconfirmed = set(seen_confirmed)
    for label in raw_unconfirmed:
        k = hint_key(label)
        if k and k not in seen_unconfirmed:
            seen_unconfirmed.add(k)
            unconfirmed.append(label)
    return confirmed, unconfirmed, per_view


def parse_label_hints(raw_text: str, *, max_labels: int = 80, max_chars: int = 80) -> list[str]:
    """Extract a bounded, de-duplicated list of silkscreen label strings.

    Accepts a JSON array (optionally fenced) or single-quoted Python-style
    lists.  Non-string entries with a ``text``/``label`` field are accepted;
    anything else is ignored.  No coordinates or numeric geometry are kept.
    """
    text = re.sub(r"```(?:json)?", "", raw_text or "").strip()

    def _try_json(blob: str) -> tuple[bool, Any]:
        try:
            return True, json.loads(blob)
        except (json.JSONDecodeError, ValueError):
            return False, None

    items: list[Any] = []
    saw_json = False
    parsed_obj: Any = None

    # Prefer a complete JSON document (array or object wrapper such as
    # {"labels": [...]} / {"label": "..."}) so metadata keys are never treated
    # as labels.  Otherwise try the widest bracketed/braced JSON span.
    ok, whole = _try_json(text)
    if ok:
        saw_json = True
        parsed_obj = whole
    else:
        for open_ch, close_ch in (("[", "]"), ("{", "}")):
            start, end = text.find(open_ch), text.rfind(close_ch)
            if start != -1 and end > start:
                ok, candidate = _try_json(text[start : end + 1])
                if ok:
                    saw_json = True
                    parsed_obj = candidate
                    break
    if isinstance(parsed_obj, list):
        items = parsed_obj
    elif isinstance(parsed_obj, dict):
        for key in ("labels", "texts", "items", "results"):
            value = parsed_obj.get(key)
            if isinstance(value, list):
                items = value
                break
        else:
            single = parsed_obj.get("label", parsed_obj.get("text"))
            if isinstance(single, str):
                items = [single]
    if not saw_json:
        # Fallback for single-quoted / slightly malformed list output: quoted strings only.
        items = re.findall(r"[\"']([^\"'\n]{1,120})[\"']", text)

    labels: list[str] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            item = item.get("text", item.get("label"))
        if not isinstance(item, str):
            continue
        if "\n" in item or "\r" in item:
            # Multi-line blobs are not single silkscreen labels.
            continue
        value = " ".join(item.replace("\x00", " ").split()).strip()
        if not value or len(value) > max_chars:
            continue
        # Keep text only: reject control characters and pure coordinate/number blobs.
        if any(ord(ch) < 32 for ch in value):
            continue
        # Keep polarity/designator punctuation meaningful (B- and B+ are different labels);
        # de-duplicate only by case and whitespace-normalised text.
        key = value.casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        labels.append(value)
        if len(labels) >= max_labels:
            break
    return labels


def _contains_forbidden_key(value: Any) -> bool:
    if isinstance(value, dict):
        return any(str(k) in FORBIDDEN_GEOMETRY_KEYS or _contains_forbidden_key(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_forbidden_key(v) for v in value)
    return False


def build_hint_artifact(
    result: HintResult,
    *,
    source_image: str,
    prompt: str = OCR_PROMPT,
    guided: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the standalone hints artifact. It contains no geometric payload."""
    # Re-validate labels at the boundary so callers cannot bypass parsing.
    labels = parse_label_hints(json.dumps(result.labels))
    artifact: dict[str, Any] = {
        "schema": SCHEMA,
        "hints_only": True,
        "used_for_geometry": False,
        "human_confirmation_required": True,
        "source_image": str(source_image),
        "prompt": prompt,
        "model": result.model,
        "revision": result.revision,
        "latency_s": result.latency_s,
        "peak_memory_gb": result.peak_memory_gb,
        "labels": labels,
        "raw_response": result.raw_response,
        "warnings": list(result.warnings)
        + ([] if labels else ["no readable silkscreen labels were extracted; treat as no hint, not as a measurement"]),
    }
    if guided is not None:
        # Only hints metadata is accepted here (no coordinates/geometry).
        allowed_guided = {"mode", "stages", "max_tokens", "label_conflicts", "layouts", "preprocess", "unconfirmed_candidates", "views", "targeted_refinement"}
        extra = set(guided) - allowed_guided
        if extra:
            raise ValueError(f"unsupported guided hint fields: {sorted(extra)}")
        if _contains_forbidden_key(guided):
            raise ValueError("guided hint metadata must not contain geometry keys")
        artifact["guided"] = guided
    forbidden = FORBIDDEN_GEOMETRY_KEYS & set(artifact)
    if forbidden:  # pragma: no cover - defensive contract check
        raise ValueError(f"hint artifact must not contain geometry keys: {sorted(forbidden)}")
    return artifact


def write_hint_artifact(artifact: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    """Write hints.json and a plain-text label list; returns both paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "hints.json"
    txt_path = out / "labels.txt"
    json_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    txt_path.write_text("\n".join(artifact.get("labels", [])) + ("\n" if artifact.get("labels") else ""), encoding="utf-8")
    return json_path, txt_path


def hints_to_dict(result: HintResult) -> dict[str, Any]:
    return asdict(result)
