"""Deterministic image preparation for reconstruction and LLM analysis.

Uses Pillow and OpenCV only (no learned model):

* Geometry-correction metadata: reports the EXIF normalization, homography
  rectification and quarter-turn applied, plus residual skew of long straight
  edges on the rectified board.
* Clean-up / colour / sharpening: percentile white balance, CLAHE on
  luminance, mild saturation and an unsharp mask produce the enhanced image
  used in previews, artifacts and LLM input. The rectified image remains the
  geometric reference.
* Edge detection: Canny edges on the enhanced image, saved as an artifact and
  used for the rectangularity diagnostic.
* Analysis sheet: labelled contact sheet of the raw, enhanced and edge views.

Functions are pure (numpy in, numpy/metadata out) except the PIL text-drawing
helpers for contact sheets.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10
    except TypeError:  # pragma: no cover - Pillow < 10
        return ImageFont.load_default()


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def geometric_correction_info(
    corners_px: np.ndarray,
    rectified_size_px: tuple[int, int],
    px_per_mm: tuple[float, float],
    *,
    rotate_deg: int = 0,
) -> dict[str, Any]:
    """Describe the EXIF + perspective/rotation correction applied before analysis.

    ``source_rotation_applied_deg`` is the top-edge angle folded into [-45, 45]
    (kept for backwards compatibility).  Because perspective makes the four
    source sides non-parallel, ``side_angles_deg`` and ``source_axis_spread_deg``
    are also reported.  ``output_quarter_turn_deg`` records an explicit rigid
    orientation choice applied *after* the solved homography; the rectified
    axes are orthogonal by construction either way.
    """
    corners = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    tl, tr, br, bl = corners
    side_names = ("top", "right", "bottom", "left")
    raw_side_angles: list[float] = []
    side_angles: dict[str, float] = {}
    for i, name in enumerate(side_names):
        a, b = corners[i], corners[(i + 1) % 4]
        deg = float(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
        folded = _fold_axis_angle(deg)
        # Normalise -0.0 to 0.0 for stable JSON.
        folded = 0.0 if abs(folded) < 1e-12 else folded
        side_angles[name] = round(folded, 3)
        raw_side_angles.append(folded)
    rotation_deg = side_angles["top"]
    top = tr - tl
    left = bl - tl
    top_len = float(np.linalg.norm(top))
    bottom_len = float(np.linalg.norm(br - bl))
    left_len = float(np.linalg.norm(left))
    right_len = float(np.linalg.norm(tr - br))
    perspective_ratio = max(
        max(top_len, bottom_len) / max(1e-9, min(top_len, bottom_len)),
        max(left_len, right_len) / max(1e-9, min(left_len, right_len)),
    )
    quarter_turn = int(rotate_deg) % 360
    return {
        "exif_orientation_normalized": True,
        "geometry_correction": "homography_perspective_rectify",
        "straightening_method": "projective homography to orthogonal board axes"
        + (f" + {quarter_turn} deg clockwise output quarter-turn" if quarter_turn else ""),
        "source_rotation_applied_deg": round(rotation_deg, 3),
        "side_angles_deg": side_angles,
        "source_axis_spread_deg": round(max(raw_side_angles) - min(raw_side_angles), 3),
        "source_perspective_ratio": round(float(perspective_ratio), 3),
        "output_quarter_turn_deg": quarter_turn,
        "rectified_size_px": [int(rectified_size_px[0]), int(rectified_size_px[1])],
        "rectified_px_per_mm": [round(float(px_per_mm[0]), 4), round(float(px_per_mm[1]), 4)],
        "rotation_corrected": True,
        "axes_orthogonal_after_rectification": True,
    }


def enhance_board_image(
    image_rgb: np.ndarray,
    *,
    white_balance: bool = True,
    clahe_clip: float = 2.0,
    clahe_tiles: int = 8,
    saturation: float = 1.08,
    sharpen_radius: float = 1.4,
    sharpen_percent: int = 110,
    sharpen_threshold: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Clean up colour/exposure and sharpen a rectified board image with Pillow/OpenCV."""
    rgb = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    before_luma = _luma(rgb.astype(np.float32))
    before_std = float(np.std(before_luma))
    before_sharp = float(cv2.Laplacian(before_luma, cv2.CV_32F).var())

    work = rgb.astype(np.float32)
    gains = [1.0, 1.0, 1.0]
    if white_balance:
        # Mild white-patch balance: estimate the illuminant from the upper
        # brightness percentiles (excluding clipped pixels), blend half-way.
        flat = rgb.reshape(-1, 3).astype(np.float32)
        non_clipped = flat[flat.max(axis=1) < 250.0]
        sample = non_clipped if len(non_clipped) > 100 else flat
        p95 = np.percentile(sample, 95, axis=0)
        target = float(np.mean(p95))
        raw_gains = np.clip(target / np.maximum(p95, 1.0), 0.85, 1.20)
        gains_arr = 1.0 + 0.5 * (raw_gains - 1.0)
        work = work * gains_arr[None, None, :]
        gains = [round(float(g), 4) for g in gains_arr]
    work = np.clip(work, 0.0, 255.0).astype(np.uint8)

    # CLAHE on luminance in LAB keeps hue while lifting shadows/green-board contrast.
    if clahe_clip > 0:
        lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(int(clahe_tiles), int(clahe_tiles)))
        lab[..., 0] = clahe.apply(lab[..., 0])
        work = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    pil = Image.fromarray(work).convert("RGB")
    if abs(saturation - 1.0) > 1e-6:
        pil = ImageEnhance.Color(pil).enhance(float(saturation))
    if sharpen_percent > 0:
        pil = pil.filter(
            ImageFilter.UnsharpMask(radius=float(sharpen_radius), percent=int(sharpen_percent), threshold=int(sharpen_threshold))
        )
    enhanced = np.asarray(pil, dtype=np.uint8)
    after_luma = _luma(enhanced.astype(np.float32))
    metrics = {
        "white_balance_gains": gains,
        "clahe_clip": float(clahe_clip),
        "clahe_tiles": int(clahe_tiles),
        "saturation": float(saturation),
        "unsharp": {"radius": float(sharpen_radius), "percent": int(sharpen_percent), "threshold": int(sharpen_threshold)},
        "luma_mean_before": round(float(np.mean(before_luma)), 1),
        "luma_mean_after": round(float(np.mean(after_luma)), 1),
        "luma_std_before": round(before_std, 1),
        "luma_std_after": round(float(np.std(after_luma)), 1),
        "sharpness_laplacian_before": round(before_sharp, 1),
        "sharpness_laplacian_after": round(float(cv2.Laplacian(after_luma, cv2.CV_32F).var()), 1),
        "clipped_fraction_after": round(float(np.mean(after_luma >= 250.0)), 4),
    }
    return enhanced, metrics


def edge_map_rgb(image_rgb: np.ndarray, *, low: int | None = None, high: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Canny edges on luminance/saturation; returns white edges on a dark background."""
    rgb = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Combine luminance and saturation edges so pale silkscreen and coloured pads both contribute.
    blur_g = cv2.GaussianBlur(gray, (3, 3), 0)
    blur_s = cv2.GaussianBlur(hsv[..., 1], (3, 3), 0)
    med = float(np.median(blur_g))
    lo = int(low if low is not None else max(20, min(80, 0.66 * med)))
    hi = int(high if high is not None else max(lo + 30, min(180, 1.33 * med)))
    e_gray = cv2.Canny(blur_g, lo, hi)
    e_sat = cv2.Canny(blur_s, max(15, lo // 2), max(40, hi // 2))
    edges = cv2.bitwise_or(e_gray, e_sat)
    # Drop single-pixel speckle while keeping thin silkscreen strokes.
    edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    rgb_edges = np.zeros((*edges.shape, 3), dtype=np.uint8)
    rgb_edges[edges > 0] = (235, 248, 255)
    info = {
        "method": "canny_luma_plus_saturation",
        "canny_low": lo,
        "canny_high": hi,
        "edge_density": round(float(np.mean(edges > 0)), 4),
        "edge_pixels": int(np.count_nonzero(edges)),
    }
    return rgb_edges, info


def measure_rectangularity(edge_rgb: np.ndarray, *, max_angle_deg: float = 12.0, min_line_px: int | None = None) -> dict[str, Any]:
    """Measure residual skew of long straight edges in the rectified board frame.

    Buried in a projective frame, rectangular parts and board edges should be
    horizontal/vertical after homography rectification.  Hough segments are
    folded to 90-degree symmetry; the length-weighted dominant residual angle is
    reported as ``skew_deg``.
    """
    arr = np.asarray(edge_rgb, dtype=np.uint8)[..., :3]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    # HoughLinesP expects edge=255 on black; our map is bright edges on near-black.
    binary = (gray > 80).astype(np.uint8) * 255
    # Run on a canonical longest-side resolution so pixel-based Hough thresholds
    # and minimum line lengths are comparable at 4, 10, 20 and 30 px/mm.
    canonical_long = 1000
    scale = canonical_long / float(max(h, w))
    if abs(scale - 1.0) > 0.02:
        cw = max(8, int(round(w * scale)))
        ch = max(8, int(round(h * scale)))
        if scale < 1.0:
            binary = cv2.resize(binary, (cw, ch), interpolation=cv2.INTER_AREA)
            binary = (binary >= 48).astype(np.uint8) * 255
        else:
            binary = cv2.resize(binary, (cw, ch), interpolation=cv2.INTER_NEAREST)
        h, w = ch, cw
    if min_line_px is None:
        min_line_px = max(24, int(round(min(h, w) * 0.12)))
    lines = cv2.HoughLinesP(binary, 1, np.pi / 360, threshold=36, minLineLength=min_line_px, maxLineGap=4)
    if lines is None:
        return {"line_count": 0, "skew_deg": None, "aligned_fraction_within_1deg": None, "long_line_px": 0}
    segments = np.asarray(lines, dtype=np.float64).reshape(-1, 4)
    if len(segments) == 0:
        return {"line_count": 0, "skew_deg": None, "aligned_fraction_within_1deg": None, "long_line_px": 0}
    angles: list[float] = []
    weights: list[float] = []
    for x1, y1, x2, y2 in segments:
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = math.hypot(dx, dy)
        if length < min_line_px:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        # Fold to [-45, 45] relative to nearest horizontal/vertical axis.
        while angle >= 45.0:
            angle -= 90.0
        while angle < -45.0:
            angle += 90.0
        if abs(angle) <= max_angle_deg:
            angles.append(angle)
            weights.append(length)
    if not angles:
        return {"line_count": 0, "skew_deg": None, "aligned_fraction_within_1deg": None, "long_line_px": 0}
    a = np.asarray(angles, dtype=np.float64)
    wts = np.asarray(weights, dtype=np.float64)
    # Weighted circular mean over 4*angle (90-degree periodic):
    rad = np.deg2rad(4.0 * a)
    mean = math.atan2(float(np.sum(wts * np.sin(rad))), float(np.sum(wts * np.cos(rad)))) / 4.0
    mean_deg = math.degrees(mean)
    within_1 = float(np.sum(wts[np.abs(a) <= 1.0]) / max(1e-9, float(np.sum(wts))))
    return {
        "line_count": int(len(a)),
        "skew_deg": round(float(mean_deg), 3),
        "aligned_fraction_within_1deg": round(within_1, 3),
        "long_line_px": int(round(float(np.max(wts)))),
    }


def render_analysis_sheet(
    panels: list[tuple[str, np.ndarray]],
    path: str | Path | None = None,
    *,
    target_width: int = 1400,
) -> Image.Image:
    """Build a labelled vertical contact sheet of processed views (raw/enhanced/edges)."""
    if not panels:
        raise ValueError("analysis sheet needs at least one panel")
    prepared: list[tuple[str, Image.Image]] = []
    for name, arr in panels:
        im = Image.fromarray(np.asarray(arr, dtype=np.uint8)).convert("RGB")
        if im.width != target_width:
            scale = target_width / float(im.width)
            im = im.resize((target_width, max(1, int(round(im.height * scale)))), Image.Resampling.LANCZOS)
        prepared.append((name, im))
    label_h = 30
    pad = 8
    total_h = pad + sum(label_h + im.height + pad for _, im in prepared)
    sheet = Image.new("RGB", (target_width, total_h), (10, 17, 28))
    draw = ImageDraw.Draw(sheet)
    font = _font(16)
    y = pad
    for name, im in prepared:
        draw.text((12, y + 4), name, fill=(232, 242, 255), font=font)
        y += label_h
        sheet.paste(im, (0, y))
        y += im.height + pad
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out, quality=92)
    return sheet


def _fold_axis_angle(deg: float) -> float:
    """Fold an edge direction into [-45, 45] degrees from the nearest axis."""
    while deg > 45.0:
        deg -= 90.0
    while deg < -45.0:
        deg += 90.0
    return deg


def _fmt_angle(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f} deg"


def render_straightening_proof(
    photo_rgb: np.ndarray,
    corners_px: np.ndarray,
    rectified_rgb: np.ndarray,
    geometry_info: dict[str, Any],
    rectangularity: dict[str, Any],
    width_mm: float,
    height_mm: float,
    path: str | Path | None = None,
    *,
    target_width: int = 1680,
) -> Image.Image:
    """Render a before/after proof that perspective + rotation became axis-aligned 90° axes.

    Left: source photo with the fitted board quad and per-side source angles.
    Right: rectified board with a calibrated millimetre grid, origin arrows and
    horizontal/vertical/90° reference marks.  The footer records rotation,
    perspective ratio, output size and measured residual edge skew.
    """
    corners = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    header_h = 78
    label_h = 30
    panel_top = header_h + label_h
    panel_h = 510
    gap = 18
    margin = 16
    panel_w = (target_width - 2 * margin - gap) // 2
    footer_h = 64
    total_h = panel_top + panel_h + gap + footer_h
    canvas = Image.new("RGB", (target_width, total_h), (9, 15, 25))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(24)
    label_font = _font(17)
    small_font = _font(14)
    tiny_font = _font(12)
    draw.text((margin, 12), "STRAIGHTENING PROOF  —  source rotation/perspective removed to axis-aligned 90 deg board", fill=(236, 246, 255), font=title_font)
    draw.text(
        (margin, 46),
        "Left: source photo + fitted board quad.  Right: rectified raw board + calibrated mm grid.  Geometry is deterministic (no LLM).",
        fill=(150, 175, 205),
        font=small_font,
    )
    # --- left: source photo with quad --------------------------------------
    src = Image.fromarray(np.asarray(photo_rgb, dtype=np.uint8)[..., :3]).convert("RGB")
    ss = min(panel_w / src.width, panel_h / src.height)
    sw, sh = max(1, int(round(src.width * ss))), max(1, int(round(src.height * ss)))
    src_small = src.resize((sw, sh), Image.Resampling.LANCZOS).convert("RGBA")
    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    q = [(float(x) * ss, float(y) * ss) for x, y in corners]
    od.line(q + [q[0]], fill=(0, 255, 180, 255), width=4)
    for i, (x, y) in enumerate(q):
        od.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(255, 230, 60, 255), outline=(0, 0, 0, 255), width=2)
        od.text((x + 9, max(2, y - 18)), ("TL", "TR", "BR", "BL")[i], fill=(255, 230, 60, 255), font=label_font)
    # per-side angle labels at midpoints
    side_angles = geometry_info.get("side_angles_deg") or {}
    side_names = ("top", "right", "bottom", "left")
    for i, name in enumerate(side_names):
        if name not in side_angles:
            continue
        a, b = q[i], q[(i + 1) % 4]
        mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        txt = f"{name} {float(side_angles[name]):+.1f} deg"
        tw = int(od.textlength(txt, font=tiny_font))
        tx, ty = min(max(4, int(mx - tw / 2)), max(4, sw - tw - 4)), min(max(4, int(my - 8)), sh - 18)
        od.rectangle([tx - 3, ty - 1, tx + tw + 3, ty + 15], fill=(8, 14, 24, 205))
        od.text((tx, ty), txt, fill=(255, 190, 120, 255), font=tiny_font)
    src_panel = Image.alpha_composite(src_small, ov).convert("RGB")
    sx0 = margin + (panel_w - sw) // 2
    canvas.paste(src_panel, (sx0, panel_top + (panel_h - sh) // 2))
    draw.text((margin, header_h + 2), "1) SOURCE — tilted + perspective (fitted quad on board edges)", fill=(255, 196, 128), font=label_font)

    # --- right: rectified image with mm grid + 90 deg references -----------
    rect = Image.fromarray(np.asarray(rectified_rgb, dtype=np.uint8)[..., :3]).convert("RGB")
    rs = min(panel_w / rect.width, panel_h / rect.height)
    rw, rh = max(1, int(round(rect.width * rs))), max(1, int(round(rect.height * rs)))
    rect_small = rect.resize((rw, rh), Image.Resampling.LANCZOS).convert("RGBA")
    gv = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    gd = ImageDraw.Draw(gv)
    # Grid spacing: 10 mm when few lines fit, otherwise 20/25 mm.
    grid_mm = 10.0
    while width_mm / grid_mm > 14 or height_mm / grid_mm > 10:
        grid_mm *= 2.0
    x_mm = 0.0
    while x_mm <= width_mm + 1e-6:
        px = int(round(x_mm / width_mm * rw))
        major = abs((x_mm / grid_mm) - round(x_mm / grid_mm)) < 1e-6
        gd.line([(px, 0), (px, rh)], fill=(70, 230, 255, 150 if major else 65), width=2 if major else 1)
        if major:
            gd.text((px + 3, 3), f"{x_mm:.0f}", fill=(190, 245, 255, 230), font=tiny_font)
        x_mm += grid_mm / 2.0
    y_mm = 0.0
    while y_mm <= height_mm + 1e-6:
        py = int(round(y_mm / height_mm * rh))
        major = abs((y_mm / grid_mm) - round(y_mm / grid_mm)) < 1e-6
        gd.line([(0, py), (rw, py)], fill=(70, 230, 255, 150 if major else 65), width=2 if major else 1)
        if major:
            gd.text((3, py + 2), f"{y_mm:.0f}", fill=(190, 245, 255, 230), font=tiny_font)
        y_mm += grid_mm / 2.0
    # origin and x/y arrows
    gd.line([(8, rh - 8), (58, rh - 8)], fill=(255, 225, 70, 255), width=3)
    gd.polygon([(58, rh - 8), (48, rh - 13), (48, rh - 3)], fill=(255, 225, 70, 255))
    gd.text((60, rh - 20), "+x", fill=(255, 225, 70, 255), font=small_font)
    gd.line([(8, rh - 8), (8, rh - 58)], fill=(255, 225, 70, 255), width=3)
    gd.polygon([(8, rh - 58), (3, rh - 48), (13, rh - 48)], fill=(255, 225, 70, 255))
    gd.text((14, rh - 58), "+y", fill=(255, 225, 70, 255), font=small_font)
    # 90-degree corner bracket at TL
    gd.rectangle([2, 2, rw - 3, rh - 3], outline=(120, 255, 160, 190), width=2)
    gd.line([(rw - 44, 10), (rw - 10, 10), (rw - 10, 44)], fill=(120, 255, 160, 255), width=3)
    rect_panel = Image.alpha_composite(rect_small, gv).convert("RGB")
    rx0 = margin + panel_w + gap + (panel_w - rw) // 2
    canvas.paste(rect_panel, (rx0, panel_top + (panel_h - rh) // 2))
    draw.text((margin + panel_w + gap, header_h + 2), "2) RECTIFIED — axis-aligned 90 deg rectangle + calibrated mm grid", fill=(130, 255, 190), font=label_font)

    # --- footer metrics -----------------------------------------------------
    fy = panel_top + panel_h + 12
    draw.rectangle([margin, fy, target_width - margin, fy + footer_h - 6], fill=(13, 23, 38), outline=(40, 66, 96))
    px_size = geometry_info.get("rectified_size_px") or [rect.width, rect.height]
    ppm = geometry_info.get("rectified_px_per_mm") or [0.0, 0.0]
    rot = geometry_info.get("source_rotation_applied_deg")
    spread = geometry_info.get("source_axis_spread_deg")
    persp = geometry_info.get("source_perspective_ratio")
    qrot = geometry_info.get("output_quarter_turn_deg", 0)
    skew = rectangularity.get("skew_deg")
    aligned = rectangularity.get("aligned_fraction_within_1deg")
    line1 = (
        f"Board {width_mm:.2f} x {height_mm:.2f} mm   |   rectified {int(px_size[0])} x {int(px_size[1])} px @ "
        f"{float(ppm[0]):.1f} px/mm   |   output quarter-turn: {int(qrot)} deg"
    )
    line2 = (
        f"Source top-edge angle {_fmt_angle(rot)}   |   axis spread {_fmt_angle(spread)}   |   perspective ratio {float(persp):.3f}"
        f"   |   residual edge skew {_fmt_angle(skew)}"
        + (f" ({float(aligned) * 100:.0f}% long edges within 1 deg)" if aligned is not None else "")
    )
    draw.text((margin + 12, fy + 8), line1, fill=(232, 242, 255), font=small_font)
    draw.text((margin + 12, fy + 30), line2, fill=(165, 190, 218), font=small_font)
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out, quality=93)
    return canvas


def render_hole_candidate_sheet(
    image_rgb: np.ndarray,
    scale_x: float,
    scale_y: float,
    candidates: list[dict[str, Any]],
    path: str | Path | None = None,
    *,
    cols: int = 5,
    cell_w: int = 240,
    cell_h: int = 212,
) -> Image.Image:
    """Contact sheet of every hole candidate crop with measured circle + evidence labels.

    Accepted candidates get a green header/circle; review candidates get amber.
    Crops are enlarged around the fitted circle so a human can immediately judge
    whether a candidate is a real drilled hole, pad, LED, component or lettering.
    """
    rgb = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    H, W = rgb.shape[:2]
    n = max(1, len(candidates))
    cols = max(1, min(int(cols), n))
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (10, 17, 28))
    draw = ImageDraw.Draw(sheet)
    font = _font(13)
    small = _font(11)
    if not candidates:
        draw.text((14, 18), "No hole candidates detected", fill=(220, 230, 245), font=font)
    for i, cand in enumerate(candidates):
        cx = float(cand["x_mm"]) * scale_x
        cy = float(cand["y_mm"]) * scale_y
        r = 0.5 * float(cand["diameter_mm"]) * scale_x
        half = max(26, int(round(r * 3.2)), int(round(0.11 * max(W, H))))
        x0 = int(max(0, min(W - 2 * half, round(cx - half))))
        y0 = int(max(0, min(H - 2 * half, round(cy - half))))
        crop = Image.fromarray(rgb[y0:y0 + 2 * half, x0:x0 + 2 * half]).resize(
            (cell_w - 10, cell_h - 58), Image.Resampling.LANCZOS
        )
        cd = ImageDraw.Draw(crop)
        sx = crop.width / float(2 * half)
        sy = crop.height / float(2 * half)
        px, py = (cx - x0) * sx, (cy - y0) * sy
        rr = r * 0.5 * (sx + sy)
        accepted = bool(cand.get("accepted", True))
        color = (80, 255, 140) if accepted else (255, 185, 70)
        cd.ellipse([px - rr, py - rr, px + rr, py + rr], outline=color, width=2)
        cd.line([(px - 6, py), (px + 6, py)], fill=(255, 255, 0), width=1)
        cd.line([(px, py - 6), (px, py + 6)], fill=(255, 255, 0), width=1)
        gx, gy = (i % cols) * cell_w + 5, (i // cols) * cell_h + 4
        sheet.paste(crop, (gx, gy + 26))
        ev = cand.get("evidence") or {}
        status = "ACCEPTED" if accepted else "REVIEW"
        draw.text((gx + 2, gy), f"{cand.get('id', 'H')}  {status}", fill=color, font=font)
        meta1 = f"({float(cand['x_mm']):.1f}, {float(cand['y_mm']):.1f}) mm  D={float(cand['diameter_mm']):.2f}  ring={float(ev.get('ring_contrast', 0.0)):.0f}"
        corner = cand.get("corner_distance_mm")
        meta2 = f"conf={float(cand.get('confidence', 0.0)):.2f}  corner={float(corner):.1f} mm" if corner is not None else f"conf={float(cand.get('confidence', 0.0)):.2f}"
        if ev.get("centre_search_used"):
            meta2 += "  centre-search"
        draw.text((gx + 2, gy + cell_h - 28), meta1, fill=(215, 228, 245), font=small)
        draw.text((gx + 2, gy + cell_h - 14), meta2, fill=(150, 175, 205), font=small)
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out, quality=93)
    return sheet
