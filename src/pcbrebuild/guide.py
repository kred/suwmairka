"""Python-imaging measurement guide: capture checks, endpoint zooms and span suggestions.

The guide is deterministic (Pillow + OpenCV).  It inspects image quality, board
coverage, edge support and perspective, then proposes the minimum caliper spans
(plus optional checks) as photo-pixel endpoints and renders annotated overlays
and zoomed endpoint crops to help the user place calipers / draw spans.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

from .geometry import order_quad, signed_area
from .outline import BoardDetectionError, assess_edge_support, detect_board_quad

GUIDE_SCHEMA = "pcbrebuild.measurement_guide.v1"


def _load_font(size: int) -> ImageFont.ImageFont:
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


def _image_quality(image_rgb: np.ndarray, corners: np.ndarray | None) -> dict[str, Any]:
    """Quality metrics with Pillow; exposure is measured inside the board quad if known."""
    pil = Image.fromarray(image_rgb).convert("RGB")
    gray = pil.convert("L")
    resized = gray.copy()
    resized.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32)
    sharpness = float(cv2.Laplacian(arr, cv2.CV_32F).var()) if arr.size else 0.0
    if corners is not None:
        mask = Image.new("L", pil.size, 0)
        ImageDraw.Draw(mask).polygon([tuple(map(float, p)) for p in corners], fill=255)
        region = np.asarray(gray, dtype=np.float32)[np.asarray(mask) > 0]
        source = "board_quad"
    else:
        region = np.asarray(gray, dtype=np.float32).ravel()
        source = "whole_image"
    if region.size == 0:
        region = np.asarray(gray, dtype=np.float32).ravel()
        source = "whole_image"
    stats = ImageStat.Stat(gray)
    return {
        "width_px": int(pil.width),
        "height_px": int(pil.height),
        "megapixels": round(pil.width * pil.height / 1e6, 2),
        "sharpness_laplacian_var": round(sharpness, 2),
        "contrast_stddev": round(float(stats.stddev[0]), 2),
        "exposure_source": source,
        "dark_pixel_fraction": round(float(np.mean(region < 8.0)), 4),
        "highlight_clipped_fraction": round(float(np.mean(region > 247.0)), 4),
        "region_mean_luma": round(float(np.mean(region)), 1),
    }


def analyze_guide(
    image_rgb: np.ndarray,
    corners: np.ndarray | None = None,
    *,
    automatic_min_support: float = 0.45,
) -> dict[str, Any]:
    """Build a measurement guide payload (pure analysis; no files written)."""
    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
        raise ValueError("image_rgb must be RGB")
    image_rgb = image_rgb[..., :3]
    H, W = image_rgb.shape[:2]
    advice: list[dict[str, str]] = []
    auto_error: str | None = None
    if corners is not None:
        quad = order_quad(np.asarray(corners, dtype=np.float64).reshape(4, 2))
        corner_source = "manual"
    else:
        try:
            quad = detect_board_quad(image_rgb)
            corner_source = "auto"
        except BoardDetectionError as exc:
            quad = None
            corner_source = "none"
            auto_error = str(exc)

    board_info: dict[str, Any] = {"found": quad is not None, "source": corner_source}
    edge_support: list[dict[str, Any]] = []
    suggested: list[dict[str, Any]] = []
    quality = _image_quality(image_rgb, quad)

    if quad is None:
        advice.append({"code": "no_outline", "severity": "warn", "message": "Board outline was not detected automatically. Place the four corners manually around the nominal PCB rectangle (TL, TR, BR, BL), or retake with the whole board on a plain contrasting background."})
    else:
        corners_list = [[round(float(x), 2), round(float(y), 2)] for x, y in quad]
        edge_support = assess_edge_support(image_rgb, quad)
        area = abs(signed_area(quad))
        coverage = float(area / float(W * H))
        edge_lengths = [float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4)]
        margin_px = float(min(quad[:, 0].min(), quad[:, 1].min(), W - 1 - quad[:, 0].max(), H - 1 - quad[:, 1].max()))
        ratios = {
            "top_vs_bottom": max(edge_lengths[0], edge_lengths[2]) / max(1e-9, min(edge_lengths[0], edge_lengths[2])),
            "left_vs_right": max(edge_lengths[3], edge_lengths[1]) / max(1e-9, min(edge_lengths[3], edge_lengths[1])),
        }
        perspective_ratio = float(max(ratios.values()))
        board_info.update({
            "corners_px": corners_list,
            "coverage": round(coverage, 4),
            "edge_lengths_px": [round(v, 1) for v in edge_lengths],
            "longest_edge_px": round(max(edge_lengths), 1),
            "min_margin_px": round(margin_px, 1),
            "perspective_ratio": round(perspective_ratio, 3),
            "edge_ratio_top_bottom": round(ratios["top_vs_bottom"], 3),
            "edge_ratio_left_right": round(ratios["left_vs_right"], 3),
        })
        # Minimum two independent spans: adjacent edges from the top-left corner.
        p_tl, p_tr, p_br, p_bl = (quad[0], quad[1], quad[2], quad[3])
        pt = lambda p: [round(float(p[0]), 2), round(float(p[1]), 2)]
        suggested = [
            {
                "id": "edge_a", "role": "required", "axis": "width",
                "label": "Edge A (TL → TR)",
                "p1": pt(p_tl), "p2": pt(p_tr),
                "instruction": "Measure this span with calipers (e.g. outer board width/longer edge) and draw it from TL to TR.",
            },
            {
                "id": "edge_b", "role": "required", "axis": "height",
                "label": "Edge B (TL → BL)",
                "p1": pt(p_tl), "p2": pt(p_bl),
                "instruction": "Measure this independent span with calipers (e.g. outer board height/shorter edge) and draw it from TL to BL.",
            },
            {
                "id": "diagonal_check", "role": "optional", "axis": "diagonal",
                "label": "Diagonal check (TL → BR, optional)",
                "p1": pt(p_tl), "p2": pt(p_br),
                "instruction": "Optional third caliper reading across the diagonal; the solver reports a residual if it disagrees with the two primary spans.",
            },
        ]

        weak = [str(e["side"]) for e in edge_support if float(e["support"]) < automatic_min_support]
        if weak:
            advice.append({"code": "weak_edges", "severity": "warn", "message": "Weak image-edge contrast on " + ", ".join(weak) + ". Verify those corners or fit the nominal rectangle to the visible edge lines."})
        if coverage < 0.18:
            advice.append({"code": "board_too_small", "severity": "warn", "message": f"Board covers only {coverage:.0%} of the photo. Move closer or crop so the board fills more of the frame (aim for >35%)."})
        if float(max(edge_lengths)) < 800:
            advice.append({"code": "low_resolution", "severity": "warn", "message": f"Board is only about {max(edge_lengths):.0f} px on its longest side. Move closer or use a higher-resolution photo (aim for at least 1200 px)."})
        if margin_px < 0.015 * min(W, H):
            advice.append({"code": "tight_frame", "severity": "warn", "message": "Board corners are close to the frame border. Leave a small margin so no board edge is clipped."})
        if perspective_ratio > 1.25:
            advice.append({"code": "strong_perspective", "severity": "warn", "message": f"Opposite board sides differ by {perspective_ratio:.2f}× in pixel length (strong perspective). Shoot more directly overhead; edge-fitted corners and both spans are essential."})
        if quality["highlight_clipped_fraction"] > 0.05:
            advice.append({"code": "glare", "severity": "warn", "message": f"Bright clipped pixels cover {quality['highlight_clipped_fraction']:.0%} of the board area. Reduce glare/overexposure with diffuse light or a slight angle change."})
        if quality["dark_pixel_fraction"] > 0.45:
            advice.append({"code": "underexposed", "severity": "warn", "message": "Much of the board area is very dark; increase lighting and avoid deep shadows over edges/holes."})
    if quality["sharpness_laplacian_var"] < 40.0:
        advice.append({"code": "soft_image", "severity": "warn", "message": f"Image looks soft (sharpness index {quality['sharpness_laplacian_var']:.1f}); hold the camera steady and refocus."})
    if not advice:
        advice.append({"code": "ready", "severity": "info", "message": "Photo looks suitable. Measure the two required edges, draw them over the photo, enter the caliper readings and reconstruct."})

    return {
        "schema": GUIDE_SCHEMA,
        "image": {"width": int(W), "height": int(H)},
        "board": board_info,
        "edge_support": edge_support,
        "quality": quality,
        "suggested_spans": suggested,
        "advice": advice,
        "auto_detection_error": auto_error,
    }


def _arrow(draw: ImageDraw.ImageDraw, a: tuple[float, float], b: tuple[float, float], color: tuple[int, int, int], width: int = 3) -> None:
    draw.line([a, b], fill=color, width=width)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    size = 12
    for tip, direction in ((a, ang + math.pi), (b, ang)):
        p1 = (tip[0] + size * math.cos(direction + 0.45), tip[1] + size * math.sin(direction + 0.45))
        p2 = (tip[0] + size * math.cos(direction - 0.45), tip[1] + size * math.sin(direction - 0.45))
        draw.polygon([tip, p1, p2], fill=color)


def render_guide_overlay(image_rgb: np.ndarray, guide: dict[str, Any], path: str | Path) -> Path:
    """Render the annotated measurement guide with Pillow."""
    pil = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8)).convert("RGB")
    W0, H0 = pil.size
    target_w = min(1400, W0)
    scale = target_w / float(W0)
    base = pil.resize((target_w, max(1, int(round(H0 * scale)))), Image.Resampling.LANCZOS)
    header_h = 74
    canvas = Image.new("RGB", (target_w, base.height + header_h), (10, 17, 28))
    canvas.paste(base, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(19); small = _load_font(14); tiny = _load_font(13)
    board = guide.get("board", {})
    supporting = len(guide.get("suggested_spans", []))
    if board.get("found"):
        title = f"Measurement guide — board {board.get('coverage', 0) * 100:.0f}% of frame, {board.get('longest_edge_px', 0):.0f} px longest edge, corners: {board.get('source')}"
    else:
        title = "Measurement guide — board outline not found; place corners manually"
    draw.text((16, 10), title, fill=(235, 244, 255), font=font)
    first_advice = (guide.get("advice") or [{}])[0]
    draw.text((16, 40), f"Suggested spans: {supporting}  |  Check: {first_advice.get('message', '')[:140]}", fill=(150, 200, 225) if first_advice.get("severity") != "warn" else (255, 205, 120), font=small)
    if board.get("found"):
        corners = np.asarray(board["corners_px"], dtype=float) * scale
        corners[:, 1] += header_h
        support_by_side = {str(e["side"]).split()[0]: float(e["support"]) for e in guide.get("edge_support", [])}
        side_keys = ["top", "right", "bottom", "left"]
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            color = (52, 211, 153) if support_by_side.get(side_keys[i], 0.0) >= 0.45 else (251, 146, 60)
            draw.line([tuple(a), tuple(b)], fill=color, width=4)
        # offset suggested spans slightly inward so labels/arrows are visible over edges
        for k, span in enumerate(guide.get("suggested_spans", [])):
            a = np.asarray(span["p1"], dtype=float) * scale; b = np.asarray(span["p2"], dtype=float) * scale
            a[1] += header_h; b[1] += header_h
            color = (56, 189, 248) if span.get("role") == "required" else (167, 139, 250)
            if span.get("role") == "required":
                vec = b - a; L = float(np.linalg.norm(vec))
                if L > 1:
                    n = np.array([-vec[1], vec[0]]) / L
                    mid = (a + b) / 2
                    # Move the span toward image centre for readability.
                    centre = np.array([target_w / 2.0, header_h + base.height / 2.0])
                    if np.dot(centre - mid, n) < 0:
                        n = -n
                    off = n * 9.0
                    _arrow(draw, (a[0] + off[0], a[1] + off[1]), (b[0] + off[0], b[1] + off[1]), color, 3)
                    pos = ((a[0] + b[0]) / 2 + off[0] * 2.2, (a[1] + b[1]) / 2 + off[1] * 2.2)
                else:
                    pos = (a[0], a[1])
                label = ("1 Edge A (TL→TR)" if span.get("id") == "edge_a" else "2 Edge B (TL→BL)")
                tw = draw.textlength(label, font=small)
                px = min(max(6.0, pos[0] - tw / 2), target_w - tw - 8)
                py = min(max(header_h + 4.0, pos[1] - 20), header_h + base.height - 22)
                draw.rounded_rectangle([px - 6, py - 3, px + tw + 6, py + 18], radius=5, fill=(8, 14, 26), outline=color, width=1)
                draw.text((px, py), label, fill=(230, 244, 255), font=small)
            else:
                # dashed optional diagonal
                vec = b - a; L = float(np.linalg.norm(vec)); dash, gap = 12.0, 9.0
                if L > 1:
                    d = vec / L; s = 0.0
                    while s < L:
                        e = min(L, s + dash)
                        draw.line([tuple(a + d * s), tuple(a + d * e)], fill=color, width=2)
                        s += dash + gap
        for i, c in enumerate(corners):
            r = 7
            draw.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(255, 255, 255), outline=(251, 191, 36), width=3)
            draw.text((c[0] + 10, c[1] - 22), ["TL", "TR", "BR", "BL"][i], fill=(255, 221, 120), font=small)
    canvas.save(Path(path), quality=92)
    return Path(path)


def render_endpoint_sheet(image_rgb: np.ndarray, guide: dict[str, Any], path: str | Path) -> Path:
    """Pillow contact sheet with zoomed crops around suggested endpoints."""
    board = guide.get("board", {})
    pil = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8)).convert("RGB")
    W, H = pil.size
    font = _load_font(16); small = _load_font(13)
    if not board.get("found"):
        canvas = Image.new("RGB", (660, 160), (10, 17, 28)); d = ImageDraw.Draw(canvas)
        d.text((16, 20), "No board outline available — place corners first.", fill=(255, 220, 120), font=font)
        canvas.save(Path(path), quality=92); return Path(path)
    corners = np.asarray(board["corners_px"], dtype=float)
    half = float(np.clip(min(W, H) * 0.085, 65.0, 240.0))
    cell_w, img_h, cap_h, pad = 330, 260, 34, 8
    canvas = Image.new("RGB", (2 * cell_w + 3 * pad, 2 * (img_h + cap_h) + 3 * pad), (10, 17, 28))
    draw = ImageDraw.Draw(canvas)
    labels = [("TL", "Edge A + B start"), ("TR", "Edge A end"), ("BL", "Edge B end"), ("BR", "optional diagonal end")]
    for i, (name, caption) in enumerate(labels):
        cx, cy = corners[i]
        x0, y0 = int(round(cx - half)), int(round(cy - half))
        x1, y1 = int(round(cx + half)), int(round(cy + half))
        # pad beyond borders with dark background
        crop = Image.new("RGB", (2 * int(half), 2 * int(half)), (6, 10, 18))
        sx0, sy0 = max(0, x0), max(0, y0); sx1, sy1 = min(W, x1), min(H, y1)
        if sx1 > sx0 and sy1 > sy0:
            crop.paste(pil.crop((sx0, sy0, sx1, sy1)), (sx0 - x0, sy0 - y0))
        crop = ImageOps.fit(crop, (cell_w - 16, img_h), Image.Resampling.LANCZOS)
        col, row = i % 2, i // 2
        bx = pad + col * (cell_w + pad); by = pad + row * (img_h + cap_h + pad)
        draw.rectangle([bx, by, bx + cell_w, by + cap_h + img_h + 8], fill=(16, 27, 45), outline=(45, 65, 90))
        draw.text((bx + 8, by + 7), f"{name}  ({cx:.0f}, {cy:.0f})  {caption}", fill=(230, 244, 255), font=small)
        canvas.paste(crop, (bx + 8, by + cap_h))
        # crosshair at mapped corner
        mx = bx + 8 + (cx - x0) / (2 * half) * crop.width
        my = by + cap_h + (cy - y0) / (2 * half) * crop.height
        draw.line([(mx - 9, my), (mx + 9, my)], fill=(255, 0, 255), width=2)
        draw.line([(mx, my - 9), (mx, my + 9)], fill=(255, 0, 255), width=2)
    canvas.save(Path(path), quality=92)
    return Path(path)


def write_guide(image_rgb: np.ndarray, guide: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "guide.json").write_text(json.dumps(guide, indent=2) + "\n", encoding="utf-8")
    overlay = render_guide_overlay(image_rgb, guide, out / "guide_overlay.jpg")
    endpoints = render_endpoint_sheet(image_rgb, guide, out / "guide_endpoints.jpg")
    return {"guide": str(out / "guide.json"), "overlay": str(overlay), "endpoints": str(endpoints)}
