"""End-to-end reconstruction pipeline and artifact writing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps

from .export import export_dxf, export_obj, export_svg, render_photo_preview, render_proposal_svg, render_rectified_preview
from .features import HoleParams, detect_holes
from .geometry import is_convex_quad, order_quad, signed_area, solve_board_dimensions
from .imaging import (
    edge_map_rgb,
    enhance_board_image,
    geometric_correction_info,
    measure_rectangularity,
    render_analysis_sheet,
    render_hole_candidate_sheet,
    render_straightening_proof,
)
from .models import Board, Measurement, Reconstruction
from .outline import assess_edge_support, border_uniformity, detect_board_quad, uniform_border_color
from .planes import detect_planes
from .rectify import quarter_turn_homography, rectify_image
from .shape import detect_board_polygon, rectangle_outline

PIPELINE_VERSION = "0.2.0"
DEFAULT_PX_PER_MM = 20.0
HOLE_DETECTION_PX_PER_MM = 10.0


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Load a photo, apply EXIF orientation, and return uint8 RGB."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        return np.asarray(img, dtype=np.uint8).copy()


def save_image_rgb(image_rgb: np.ndarray, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image_rgb).save(out)
    return out


def reconstruct(
    image_rgb: np.ndarray,
    measurements: Iterable[Measurement],
    *,
    corners: np.ndarray | None = None,
    px_per_mm: float = DEFAULT_PX_PER_MM,
    rotate_deg: int = 0,
    shape_mode: str = "auto",
    hole_params: HoleParams | None = None,
    detect_holes_enabled: bool = True,
    out_dir: str | Path | None = None,
    write_debug: bool = True,
) -> Reconstruction:
    """Run the full photo -> calibrated geometry -> SVG/DXF pipeline.

    ``corners`` may be supplied in photo pixels ordered TL, TR, BR, BL; valid
    convex clockwise corners are preserved as given (so callers can choose the
    board orientation).  If omitted, the board is detected automatically.
    ``rotate_deg`` (0/90/180/270, clockwise) applies a rigid quarter-turn to the
    rectified board coordinate frame after the perspective homography; holes,
    exports, previews and the proof image all share the rotated frame.

    ``shape_mode`` controls the board outline:
    ``"auto"`` (default) traces the real cut shape of a green PCB from the
    rectified image when it is non-rectangular, otherwise keeps the envelope
    rectangle; ``"rectangle"`` always keeps the calibrated W x H envelope;
    ``"polygon"`` requests green-solder-mask tracing with rectangle fallback.

    Hole detection is always performed on a canonical 10 px/mm rectification of
    that same frame so results are stable when preview resolution changes.
    """
    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
        raise ValueError("image must be RGB with shape (H, W, 3)")
    image_rgb = image_rgb[..., :3]
    measurements = list(measurements)
    if shape_mode not in {"auto", "rectangle", "polygon"}:
        raise ValueError("shape_mode must be 'auto', 'rectangle' or 'polygon'")

    if corners is not None:
        supplied = np.asarray(corners, dtype=np.float64).reshape(4, 2)
        # Respect explicitly ordered TL,TR,BR,BL clockwise input; only repair
        # shuffled/clockwise-invalid corners with order_quad.
        if is_convex_quad(supplied) and signed_area(supplied) > 0:
            corners_arr = supplied
        else:
            corners_arr = order_quad(supplied)
        corner_source = "manual"
    else:
        corners_arr = detect_board_quad(image_rgb)
        corner_source = "auto"

    calibration, H_img_to_board = solve_board_dimensions(corners_arr, measurements)
    edge_support = assess_edge_support(image_rgb, corners_arr)
    H_rect_frame, rect_width_mm, rect_height_mm = quarter_turn_homography(
        H_img_to_board, calibration.width_mm, calibration.height_mm, rotate_deg
    )
    rect = rectify_image(image_rgb, H_rect_frame, rect_width_mm, rect_height_mm, px_per_mm=px_per_mm)
    # Image-preparation stage: rectified raw image stays the geometric
    # reference; cleanup/enhancement/edge diagnostics feed previews, artifacts
    # and optional LLM guidance.
    enhanced_rgb, enhancement_metrics = enhance_board_image(rect.image_rgb)
    edge_rgb, edge_metrics = edge_map_rgb(enhanced_rgb)
    # Hole detection and residual-edge diagnostics use a canonical 10 px/mm
    # rectification of the same board frame, so results do not drift when the
    # output preview resolution changes.
    mean_scale = 0.5 * (rect.scale_x + rect.scale_y)
    canonical_rect = rect if abs(mean_scale - HOLE_DETECTION_PX_PER_MM) < 0.25 else rectify_image(
        image_rgb, H_rect_frame, rect_width_mm, rect_height_mm, px_per_mm=HOLE_DETECTION_PX_PER_MM
    )
    if canonical_rect is rect:
        canonical_enhanced = enhanced_rgb
    else:
        canonical_enhanced, _ = enhance_board_image(canonical_rect.image_rgb)
    canonical_edges, _ = edge_map_rgb(canonical_enhanced)
    rectangularity = measure_rectangularity(canonical_edges)
    # Non-rectangular board shape tracing (deterministic green-solder-mask
    # segmentation + morphology + convex hull, in millimetres inside the
    # calibrated envelope).  Always evaluated at canonical 20 px/mm so shape
    # vertices are invariant to the output preview resolution.
    shape_rect = rect if abs(mean_scale - 20.0) < 0.25 else rectify_image(
        image_rgb, H_rect_frame, rect_width_mm, rect_height_mm, px_per_mm=20.0
    )
    shape_result = None
    if shape_mode in {"auto", "polygon"}:
        shape_result = detect_board_polygon(
            shape_rect.image_rgb, rect_width_mm, rect_height_mm, shape_rect.scale_x, shape_rect.scale_y
        )
    outline_mm = rectangle_outline(rect_width_mm, rect_height_mm)
    outline_kind = "rectangle"
    outline_source = "envelope"
    outline_area = rect_width_mm * rect_height_mm
    outline_area_ratio = 1.0
    if shape_result is not None and not shape_result["is_rectangular"]:
        outline_mm = shape_result["polygon_mm"]
        outline_kind = "polygon"
        outline_source = "auto_green_mask" if shape_mode == "auto" else "requested_green_mask"
        outline_area = float(shape_result["area_mm2"])
        outline_area_ratio = float(shape_result["area_ratio"])
    shape_info: dict[str, Any] = {
        "mode": shape_mode,
        "outline_kind": outline_kind,
        "outline_source": outline_source,
        "method": shape_result["method"] if shape_result is not None else None,
        "vertex_count": len(outline_mm),
        "concave_count": int(shape_result.get("concave_count", 0)) if shape_result is not None else 0,
        "fused": bool(shape_result.get("fused", False)) if shape_result is not None else False,
        "partner_alignment": shape_result.get("partner_alignment") if shape_result is not None else None,
        "area_mm2": round(float(outline_area), 3),
        "area_ratio": round(float(outline_area_ratio), 4),
        "green_fraction": shape_result["green_fraction"] if shape_result is not None else None,
        "detected_non_rectangular": bool(shape_result is not None and not shape_result["is_rectangular"]),
        "note": (
            "detailed contour traced from green solder mask (keeps genuine notches/cut-outs); top+bottom masks fused in the project flow"
            if outline_kind == "polygon"
            else ("green-solder-mask tracing unavailable; rectangular envelope used" if shape_mode == "polygon" and shape_result is None
                  else "rectangular envelope")
        ),
    }
    image_processing: dict[str, Any] = {
        "geometry": geometric_correction_info(
            corners_arr,
            (rect.image_rgb.shape[1], rect.image_rgb.shape[0]),
            (rect.scale_x, rect.scale_y),
            rotate_deg=rotate_deg,
        ),
        "enhancement": enhancement_metrics,
        "edges": edge_metrics,
        "rectangularity": rectangularity,
        "shape": shape_info,
    }
    bright_background = None
    cluttered_scene = False
    if detect_holes_enabled:
        border_color = uniform_border_color(image_rgb)
        if border_color is not None and float(np.mean(border_color)) >= 225.0:
            bright_background = tuple(float(v) for v in border_color)
        border_close_fraction, _ = border_uniformity(image_rgb)
        cluttered_scene = border_close_fraction < 0.50
    if detect_holes_enabled:
        holes = detect_holes(
            canonical_rect,
            hole_params,
            bright_background_rgb=bright_background,
            cluttered_scene=cluttered_scene,
        )
    else:
        holes = []
    hole_candidates: list[dict[str, Any]] = [dict(h.to_dict(), accepted=True) for h in holes]
    warnings: list[str] = list(calibration.warnings)
    if shape_mode == "polygon" and shape_result is None:
        warnings.append("real board shape tracing was requested but green-solder-mask segmentation was unavailable; using the rectangular envelope")
    if detect_holes_enabled and holes and cluttered_scene:
        # Cluttered scene (no coherent backdrop on the frame border): export a
        # precision-first mounting-hole shortlist, but retain every candidate
        # for UI review.  Mounting holes sit close to board corners; requiring
        # both high ring contrast and corner proximity avoids auto-accepting
        # bright SMD pads/LEDs in the middle of the board.  Interior holes
        # remain available for one-click acceptance in the review table.
        contrasts = [float(h.evidence.get("ring_contrast", 0.0)) for h in holes]
        max_contrast = max(contrasts)
        if max_contrast > 0:
            corner_radius_mm = 8.0
            corner_hits: dict[str, float] = {}
            for h in holes:
                nearest_corner = min(
                    float(np.hypot(h.x_mm - cx, h.y_mm - cy))
                    for cx in (0.0, float(rect_width_mm))
                    for cy in (0.0, float(rect_height_mm))
                )
                corner_hits[h.id] = nearest_corner
            accepted_ids = {
                h.id
                for h, c in zip(holes, contrasts)
                if c >= 0.50 * max_contrast
                and float(h.confidence) >= 0.80
                and corner_hits[h.id] <= corner_radius_mm
            }
            shortlisted = [h for h in holes if h.id in accepted_ids]
            for cand in hole_candidates:
                cand["accepted"] = cand["id"] in accepted_ids
                cand["corner_distance_mm"] = round(corner_hits[cand["id"]], 2)
            if shortlisted:
                warnings.append(
                    f"cluttered background: {len(shortlisted)} corner-proximate high-contrast mounting-hole candidate(s) auto-selected; "
                    f"{len(hole_candidates) - len(shortlisted)} other candidate(s) retained for review"
                )
            else:
                warnings.append(
                    f"cluttered background: no mounting-hole candidate met the absolute contrast/corner shortlist; "
                    f"all {len(hole_candidates)} candidate(s) retained for review"
                )
            holes = shortlisted

    weak_sides = [str(e["side"]) for e in edge_support if float(e["support"]) < 0.45]
    if weak_sides:
        warnings.append(
            "weak image-edge contrast along " + ", ".join(weak_sides) + " - corner placement there may be "
            "uncertain (cut/rounded/occluded edge or low contrast); verify the corners or fit the nominal rectangle to the visible edge lines"
        )
    skew_deg = rectangularity.get("skew_deg")
    if skew_deg is not None and abs(float(skew_deg)) > 0.75 and int(rectangularity.get("line_count") or 0) >= 4:
        warnings.append(
            f"residual edge skew {float(skew_deg):+.2f} deg exceeds 0.75 deg on long rectified edges; "
            "verify corner placement or fit the nominal rectangle to the visible edge lines"
        )
    if detect_holes_enabled and not holes:
        warnings.append("no holes detected; check hole radius limits and focus/exposure")
    if not detect_holes_enabled:
        warnings.append("hole detection disabled; DXF/SVG contain only the board outline")

    # Enclosure-oriented part planes (deterministic CV candidates; editable in
    # the Planes scope and exported in JSON/OBJ/DXF-compatible coordinates).
    planes = detect_planes(
        shape_rect.image_rgb,
        rect_width_mm,
        rect_height_mm,
        shape_rect.scale_x,
        shape_rect.scale_y,
        outline_mm=outline_mm if outline_kind == "polygon" else None,
        holes=[h.to_dict() for h in holes],
    )
    board = Board(
        width_mm=rect_width_mm,
        height_mm=rect_height_mm,
        corners_px=[(float(x), float(y)) for x, y in corners_arr],
        corners_source=corner_source,
        rectified_px_per_mm=(rect.scale_x, rect.scale_y),
        edge_support=edge_support,
        outline_mm=[[float(x), float(y)] for x, y in outline_mm],
        outline_kind=outline_kind,
        outline_source=outline_source,
        outline_area_mm2=float(outline_area),
        outline_area_ratio=float(outline_area_ratio),
    )
    result = Reconstruction(
        board=board,
        holes=holes,
        measurements=measurements,
        calibration=calibration,
        warnings=warnings,
        pipeline_version=PIPELINE_VERSION,
        hole_candidates=hole_candidates,
        image_processing=image_processing,
        planes=planes,
    )
    if out_dir is not None:
        write_artifacts(
            result,
            image_rgb,
            rect.image_rgb,
            rect,
            H_rect_frame,
            out_dir,
            write_debug=write_debug,
            enhanced_rgb=enhanced_rgb,
            edge_rgb=edge_rgb,
        )
    return result


def write_artifacts(
    result: Reconstruction,
    photo_rgb: np.ndarray,
    rectified_rgb: np.ndarray,
    rect: Any,
    H_img_to_board: np.ndarray,
    out_dir: str | Path,
    *,
    write_debug: bool = True,
    enhanced_rgb: np.ndarray | None = None,
    edge_rgb: np.ndarray | None = None,
) -> dict[str, str]:
    """Write SVGs, DXF, report JSON, rectified/enhanced/edge images and previews."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = result.to_report()
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    export_svg(result, out / "outline.svg")
    export_dxf(result, out / "board.dxf")
    export_obj(report, out / "enclosure.obj")
    render_proposal_svg(report, out / "proposal_preview.svg")
    save_image_rgb(rectified_rgb, out / "rectified.png")
    if enhanced_rgb is None:
        enhanced_rgb, _ = enhance_board_image(rectified_rgb)
    if edge_rgb is None:
        edge_rgb, _ = edge_map_rgb(enhanced_rgb)
    save_image_rgb(enhanced_rgb, out / "rectified_enhanced.png")
    save_image_rgb(edge_rgb, out / "rectified_edges.png")
    render_analysis_sheet(
        [
            ("1. Rectified raw — geometric / measurement reference", rectified_rgb),
            ("2. Enhanced — white balance + CLAHE + unsharp", enhanced_rgb),
            ("3. Edges — Canny luminance + saturation", edge_rgb),
        ],
        out / "analysis_sheet.jpg",
    )
    board = report["board"]
    proc = report.get("image_processing", {})
    render_straightening_proof(
        photo_rgb,
        np.asarray(board["corners_px"], dtype=np.float64),
        rectified_rgb,
        proc.get("geometry", {}),
        proc.get("rectangularity", {}),
        float(board["width_mm"]),
        float(board["height_mm"]),
        out / "straightening_proof.jpg",
    )
    candidates = report.get("hole_candidates")
    if candidates is None:
        candidates = [dict(h, accepted=True) for h in report.get("holes", [])]
    render_hole_candidate_sheet(
        enhanced_rgb, float(rect.scale_x), float(rect.scale_y), list(candidates), out / "hole_candidates_sheet.jpg"
    )
    files = {
        "report": str(out / "report.json"),
        "svg": str(out / "outline.svg"),
        "dxf": str(out / "board.dxf"),
        "obj": str(out / "enclosure.obj"),
        "rectified": str(out / "rectified.png"),
        "rectified_enhanced": str(out / "rectified_enhanced.png"),
        "rectified_edges": str(out / "rectified_edges.png"),
        "analysis_sheet": str(out / "analysis_sheet.jpg"),
        "proposal_svg": str(out / "proposal_preview.svg"),
        "straightening_proof": str(out / "straightening_proof.jpg"),
        "hole_candidates_sheet": str(out / "hole_candidates_sheet.jpg"),
    }
    if write_debug:
        # Review preview uses the cleaned/enhanced image; raw stays in rectified.png.
        render_rectified_preview(enhanced_rgb, rect, result, out / "preview_rectified.png")
        render_photo_preview(photo_rgb, result, H_img_to_board, out / "preview_photo.png")
        files["preview_rectified"] = str(out / "preview_rectified.png")
        files["preview_photo"] = str(out / "preview_photo.png")
    return files
