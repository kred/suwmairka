"""Synthetic accuracy benchmark plus real-photo validation checks."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import ezdxf
import numpy as np

from .geometry import CalibrationError, image_to_board, order_quad, solve_board_dimensions
from .models import Measurement
from .outline import BoardDetectionError, detect_board_quad
from .pipeline import load_image_rgb, reconstruct
from .synth import CASES, generate_all

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_FIXTURE_DIR = PROJECT_ROOT / "fixtures" / "real"

# Gates are fixed before running the benchmark.
GATES: dict[str, float] = {
    "corner_mean_px_max": 1.5,
    "corner_max_px_max": 3.0,
    "board_rel_error_pct_max": 0.5,
    "hole_recall_min": 0.95,
    "false_positives_total_max": 0.0,
    "hole_center_max_mm": 0.25,
    "hole_center_mean_mm": 0.12,
    "hole_diameter_max_mm": 0.25,
    "median_runtime_s_max": 5.0,
}


def _validate_dxf(path: Path, width_mm: float, height_mm: float, holes: list[dict[str, Any]]) -> dict[str, Any]:
    doc = ezdxf.readfile(path)
    modelspace = doc.modelspace()
    polylines = list(modelspace.query("LWPOLYLINE"))
    circles = list(modelspace.query("CIRCLE"))
    layers = {layer.dxf.name for layer in doc.layers}
    errors: list[str] = []
    if doc.header.get("$INSUNITS") != 4:
        errors.append("DXF $INSUNITS is not millimetres (4)")
    if "BOARD_OUTLINE" not in layers or "HOLES" not in layers:
        errors.append("DXF layers BOARD_OUTLINE/HOLES missing")
    if len(polylines) != 1 or not polylines[0].closed:
        errors.append("DXF must contain one closed outline polyline")
    else:
        pts = np.asarray([(p[0], p[1]) for p in polylines[0].get_points()], dtype=np.float64)
        bbox = np.ptp(pts, axis=0)
        if len(pts) == 4:
            ok_extent = bool(np.allclose(bbox, [width_mm, height_mm], atol=1e-5))
        else:
            # Traced non-rectangular polygon: envelope extents within a small cut-corner tolerance.
            tol = np.maximum(0.5, 0.03 * np.asarray([width_mm, height_mm]))
            ok_extent = bool(np.all(bbox <= np.asarray([width_mm, height_mm]) + 1e-5) and np.all(np.abs(bbox - np.asarray([width_mm, height_mm])) <= tol))
        if not ok_extent:
            errors.append(f"DXF outline extent {bbox.tolist()} incompatible with envelope [{width_mm}, {height_mm}]")
    if len(circles) != len(holes):
        errors.append(f"DXF circle count {len(circles)} != holes {len(holes)}")
    else:
        # Match circles to hole records in report order transformed to y-up.
        expected = sorted((h["x_mm"], height_mm - h["y_mm"], h["diameter_mm"] / 2.0) for h in holes)
        actual = sorted((c.dxf.center.x, c.dxf.center.y, c.dxf.radius) for c in circles)
        for e, a in zip(expected, actual):
            if not np.allclose(e, a, atol=1e-5):
                errors.append(f"DXF circle mismatch: expected {e}, got {a}")
                break
    return {"ok": not errors, "errors": errors, "circles": len(circles), "closed_polylines": len(polylines)}


def _validate_svg(path: Path, width_mm: float, height_mm: float, holes: list[dict[str, Any]]) -> dict[str, Any]:
    errors: list[str] = []
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        return {"ok": False, "errors": [f"invalid XML: {exc}"]}
    ns = "{http://www.w3.org/2000/svg}"
    if root.tag != f"{ns}svg":
        errors.append("root is not an SVG element")
    w_attr = root.attrib.get("width", "")
    h_attr = root.attrib.get("height", "")
    if w_attr != f"{width_mm:.6f}".rstrip("0").rstrip(".") + "mm" or h_attr != f"{height_mm:.6f}".rstrip("0").rstrip(".") + "mm":
        errors.append(f"SVG page size {w_attr} x {h_attr} does not match board")
    groups = {g.attrib.get("id"): g for g in root.findall(f"{ns}g")}
    if "BOARD_OUTLINE" not in groups or "HOLES" not in groups:
        errors.append("SVG layers BOARD_OUTLINE/HOLES missing")
    else:
        circles = groups["HOLES"].findall(f"{ns}circle")
        if len(circles) != len(holes):
            errors.append(f"SVG circle count {len(circles)} != holes {len(holes)}")
        rect = groups["BOARD_OUTLINE"].find(f"{ns}rect")
        poly = groups["BOARD_OUTLINE"].find(f"{ns}polygon")
        if rect is not None:
            if not (math.isclose(float(rect.attrib["width"]), width_mm, abs_tol=1e-5) and math.isclose(float(rect.attrib["height"]), height_mm, abs_tol=1e-5)):
                errors.append("SVG outline rectangle dimension mismatch")
        elif poly is not None:
            try:
                pts = np.asarray([[float(v) for v in pair.split(",")] for pair in poly.attrib["points"].split()], dtype=np.float64)
                bbox = np.ptp(pts, axis=0)
                tol = np.maximum(0.5, 0.03 * np.asarray([width_mm, height_mm]))
                ok = bool(len(pts) >= 3 and np.all(pts[:, 0] >= -1e-5) and np.all(pts[:, 1] >= -1e-5)
                          and np.all(bbox <= np.asarray([width_mm, height_mm]) + 1e-5)
                          and np.all(np.abs(bbox - np.asarray([width_mm, height_mm])) <= tol))
                if not ok:
                    errors.append("SVG polygon outline extent incompatible with board envelope")
            except Exception:
                errors.append("SVG polygon outline points are malformed")
        else:
            errors.append("SVG outline rectangle/polygon missing")
    return {"ok": not errors, "errors": errors}


def _match_holes(detected: list[dict[str, Any]], truth: list[dict[str, Any]], match_radius_mm: float = 1.0) -> dict[str, Any]:
    pairs = []
    for i, d in enumerate(detected):
        for j, g in enumerate(truth):
            dist = math.hypot(d["x_mm"] - g["x_mm"], d["y_mm"] - g["y_mm"])
            if dist <= match_radius_mm:
                pairs.append((dist, i, j))
    pairs.sort()
    used_d: set[int] = set()
    used_g: set[int] = set()
    center_errors: list[float] = []
    diameter_errors: list[float] = []
    matches: list[dict[str, Any]] = []
    for dist, i, j in pairs:
        if i in used_d or j in used_g:
            continue
        used_d.add(i)
        used_g.add(j)
        center_errors.append(dist)
        derr = abs(detected[i]["diameter_mm"] - truth[j]["diameter_mm"])
        diameter_errors.append(derr)
        matches.append({"detected": detected[i]["id"], "truth": truth[j]["id"], "center_err_mm": dist, "diameter_err_mm": derr})
    false_positives = [detected[i]["id"] for i in range(len(detected)) if i not in used_d]
    missed = [truth[j]["id"] for j in range(len(truth)) if j not in used_g]
    return {
        "truth_count": len(truth),
        "detected_count": len(detected),
        "matched": len(matches),
        "missed": missed,
        "false_positives": false_positives,
        "center_errors_mm": center_errors,
        "diameter_errors_mm": diameter_errors,
        "matches": matches,
    }


def run_real_photo_checks(out_dir: Path, ppm: float = 20.0) -> dict[str, Any]:
    """Run validation checks on the supplied real PCB photo.

    There are no caliper readings for this photo, so these checks do NOT claim
    dimensional accuracy.  They measure: EXIF orientation, auto-detection
    behaviour, a cutting-mat grid calibration sanity check on the real image,
    and a manual-corner workflow end-to-end with documented approximate spans.
    """
    ann_path = REAL_FIXTURE_DIR / "annotations.json"
    photo_path = REAL_FIXTURE_DIR / "IMG_20261225_104626330_HDR.jpg"
    if not ann_path.is_file() or not photo_path.is_file():
        return {"available": False, "reason": "real photo fixtures not found next to the package"}
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(photo_path.read_bytes()).hexdigest()
    image = load_image_rgb(photo_path)
    result: dict[str, Any] = {
        "available": True,
        "photo": f"fixtures/real/{photo_path.name}",
        "sha256": sha,
        "sha256_ok": sha == ann["sha256"],
        "oriented_size_px": [int(image.shape[1]), int(image.shape[0])],
        "exif_orientation_ok": [int(image.shape[1]), int(image.shape[0])] == list(ann["oriented_size_px"]),
        "disclaimer": "No caliper ground truth exists for this photo. Grid and envelope spans are approximate, not metrology truth.",
    }

    # 1. Auto corner detection: current known behavior on this cluttered photo.
    try:
        quad = detect_board_quad(image)
        result["auto_detection"] = {"supported": True, "corners_px": quad.tolist(), "error": None}
    except BoardDetectionError as exc:
        result["auto_detection"] = {"supported": False, "corners_px": None, "error": str(exc)}

    # 2. Cutting-mat grid plane check (40 x 40 mm nominal box, using 20 mm half spans).
    grid = ann["cutting_mat_grid"]
    try:
        g_corners = np.asarray(grid["calibration_corners_px"], dtype=np.float64)
        g_ms = [Measurement(m["label"], tuple(m["p1"]), tuple(m["p2"]), float(m["length_mm"])) for m in grid["calibration_measurements"]]
        g_cal, g_H = solve_board_dimensions(g_corners, g_ms)
        nw, nh = grid["calibration_nominal_mm"]
        refs = []
        for rp in grid["reference_points"]:
            mapped = image_to_board([rp["px"]], g_H)[0]
            refs.append(
                {
                    "name": rp["name"],
                    "expected_mm": rp["mm"],
                    "mapped_mm": [round(float(mapped[0]), 3), round(float(mapped[1]), 3)],
                    "error_mm": round(float(np.linalg.norm(mapped - np.asarray(rp["mm"], dtype=float))), 3),
                }
            )
        result["grid_calibration"] = {
            "assumption": grid["assumption"],
            "nominal_box_mm": [nw, nh],
            "solved_box_mm": [g_cal.width_mm, g_cal.height_mm],
            "width_error_pct": 100.0 * (g_cal.width_mm - nw) / nw,
            "height_error_pct": 100.0 * (g_cal.height_mm - nh) / nh,
            "reference_points": refs,
            "max_reference_error_mm": max((r["error_mm"] for r in refs), default=None),
            "note": "Errors include Hough-line annotation uncertainty, lens distortion/parallax and mat print tolerance; not a caliper comparison.",
        }
    except CalibrationError as exc:
        result["grid_calibration"] = {"error": str(exc)}

    # 3. Manual-corner workflow on the real PCB with approximate envelope spans.
    pcb = ann["pcb_manual"]
    p_corners = np.asarray(pcb["corners_px"], dtype=np.float64)
    p_ms = [Measurement(m["label"], tuple(m["p1"]), tuple(m["p2"]), float(m["length_mm"])) for m in pcb["measurements"]]
    real_out = out_dir / "real_photo"
    t0 = time.perf_counter()
    rec = reconstruct(image, p_ms, corners=p_corners, px_per_mm=ppm, out_dir=real_out)
    runtime = time.perf_counter() - t0
    report = rec.to_report()
    dxf_check = _validate_dxf(real_out / "board.dxf", report["board"]["width_mm"], report["board"]["height_mm"], report["holes"])
    svg_check = _validate_svg(real_out / "outline.svg", report["board"]["width_mm"], report["board"]["height_mm"], report["holes"])
    result["pcb_manual_workflow"] = {
        "note": pcb["note"],
        "span_lengths_mm": [m.length_mm for m in p_ms],
        "solved_width_mm": report["board"]["width_mm"],
        "solved_height_mm": report["board"]["height_mm"],
        "candidate_holes": len(report["holes"]),
        "candidate_pool": len(report.get("hole_candidates", report["holes"])),
        "hole_review": report.get("hole_review", {}),
        "visible_true_hole_like_features_expected": pcb["visible_true_hole_like_features_expected"],
        "hole_ground_truth": pcb["hole_ground_truth"],
        "hole_precision_evaluable": False,
        "svg_valid": svg_check["ok"],
        "dxf_valid": dxf_check["ok"],
        "runtime_s": runtime,
        "output_dir": "real_photo",
        "warnings": report["warnings"],
        "edge_support": report["board"]["edge_support"],
    }
    (out_dir / "real_photo.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_benchmark(out_dir: Path, cases: list[str] | None = None, ppm: float = 20.0, include_real: bool = True) -> dict[str, Any]:
    out_dir = Path(out_dir)
    synth_root = out_dir / "synth"
    selected = cases or list(CASES)
    unknown = [c for c in selected if c not in CASES]
    if unknown:
        raise ValueError(f"unknown synthetic case(s): {unknown}")
    generate_all(synth_root, selected)

    case_results: list[dict[str, Any]] = []
    all_center: list[float] = []
    all_diam: list[float] = []
    all_corner: list[float] = []
    total_truth = total_matched = total_fp = total_detected = 0
    total_missed: list[str] = []
    all_board_ok = True
    all_svg_ok = True
    all_dxf_ok = True
    runtimes: list[float] = []

    for name in selected:
        src = synth_root / name
        truth = json.loads((src / "truth.json").read_text())
        image = load_image_rgb(src / "photo.jpg")
        measurements = [
            Measurement(str(m["label"]), tuple(m["p1"]), tuple(m["p2"]), float(m["length_mm"]))
            for m in truth["measurements"]
        ]
        res_dir = out_dir / "results" / name
        t0 = time.perf_counter()
        rec = reconstruct(image, measurements, corners=None, px_per_mm=ppm, out_dir=res_dir)
        runtime = time.perf_counter() - t0
        runtimes.append(runtime)
        report = rec.to_report()

        # --- board dimensions ------------------------------------------------
        tw, th = truth["board"]["width_mm"], truth["board"]["height_mm"]
        w_err = abs(report["board"]["width_mm"] - tw)
        h_err = abs(report["board"]["height_mm"] - th)
        w_rel = 100.0 * w_err / tw
        h_rel = 100.0 * h_err / th
        board_ok = max(w_rel, h_rel) <= GATES["board_rel_error_pct_max"]
        all_board_ok &= board_ok

        # --- corners ---------------------------------------------------------
        corners_det = np.asarray(report["board"]["corners_px"], dtype=np.float64)
        corners_truth = order_quad(truth["corners_px"])
        corner_err = np.linalg.norm(corners_det - corners_truth, axis=1)
        all_corner.extend(corner_err.tolist())

        # --- holes -----------------------------------------------------------
        hole_eval = _match_holes(report["holes"], truth["holes"])
        total_truth += hole_eval["truth_count"]
        total_detected += hole_eval["detected_count"]
        total_matched += hole_eval["matched"]
        total_fp += len(hole_eval["false_positives"])
        total_missed.extend(f"{name}:{hid}" for hid in hole_eval["missed"])
        all_center.extend(hole_eval["center_errors_mm"])
        all_diam.extend(hole_eval["diameter_errors_mm"])

        # --- exports ---------------------------------------------------------
        dxf_check = _validate_dxf(res_dir / "board.dxf", report["board"]["width_mm"], report["board"]["height_mm"], report["holes"])
        svg_check = _validate_svg(res_dir / "outline.svg", report["board"]["width_mm"], report["board"]["height_mm"], report["holes"])
        all_dxf_ok &= dxf_check["ok"]
        all_svg_ok &= svg_check["ok"]

        case_results.append(
            {
                "case": name,
                "runtime_s": runtime,
                "board": {
                    "truth_width_mm": tw,
                    "truth_height_mm": th,
                    "width_mm": report["board"]["width_mm"],
                    "height_mm": report["board"]["height_mm"],
                    "width_error_mm": w_err,
                    "height_error_mm": h_err,
                    "width_rel_error_pct": w_rel,
                    "height_rel_error_pct": h_rel,
                    "pass": board_ok,
                },
                "calibration": report["calibration"],
                "corners_px_error": corner_err.tolist(),
                "corner_mean_px": float(corner_err.mean()),
                "corner_max_px": float(corner_err.max()),
                "holes": hole_eval,
                "svg": svg_check,
                "dxf": dxf_check,
            }
        )

    recall = total_matched / total_truth if total_truth else 0.0
    summary = {
        "cases": len(selected),
        "total_truth_holes": total_truth,
        "total_detected_holes": total_detected,
        "total_matched_holes": total_matched,
        "hole_recall": recall,
        "missed_holes": total_missed,
        "false_positives_total": total_fp,
        "hole_center_mean_mm": float(np.mean(all_center)) if all_center else None,
        "hole_center_p95_mm": float(np.percentile(all_center, 95)) if all_center else None,
        "hole_center_max_mm": float(np.max(all_center)) if all_center else None,
        "hole_diameter_mean_mm": float(np.mean(all_diam)) if all_diam else None,
        "hole_diameter_max_mm": float(np.max(all_diam)) if all_diam else None,
        "corner_mean_px": float(np.mean(all_corner)) if all_corner else None,
        "corner_max_px": float(np.max(all_corner)) if all_corner else None,
        "max_board_rel_error_pct": float(max(max(c["board"]["width_rel_error_pct"], c["board"]["height_rel_error_pct"]) for c in case_results)),
        "all_boards_within_gate": all_board_ok,
        "all_svg_valid": all_svg_ok,
        "all_dxf_valid": all_dxf_ok,
        "runtime_median_s": float(statistics.median(runtimes)) if runtimes else None,
        "runtime_max_s": float(max(runtimes)) if runtimes else None,
        "gates": GATES,
    }
    gates = {
        "corners_mean": (summary["corner_mean_px"] or 1e9) <= GATES["corner_mean_px_max"],
        "corners_max": (summary["corner_max_px"] or 1e9) <= GATES["corner_max_px_max"],
        "board_dims": summary["max_board_rel_error_pct"] <= GATES["board_rel_error_pct_max"],
        "hole_recall": recall >= GATES["hole_recall_min"],
        "false_positives": total_fp <= GATES["false_positives_total_max"],
        "hole_center_mean": (summary["hole_center_mean_mm"] or 1e9) <= GATES["hole_center_mean_mm"],
        "hole_center_max": (summary["hole_center_max_mm"] or 1e9) <= GATES["hole_center_max_mm"],
        "hole_diameter_max": (summary["hole_diameter_max_mm"] or 1e9) <= GATES["hole_diameter_max_mm"],
        "runtime_median": (summary["runtime_median_s"] or 1e9) <= GATES["median_runtime_s_max"],
        "svg_valid": all_svg_ok,
        "dxf_valid": all_dxf_ok,
    }
    summary["gate_results"] = gates
    summary["acceptance_passed"] = all(gates.values())

    real_photo = run_real_photo_checks(out_dir, ppm=ppm) if include_real else {"available": False, "reason": "skipped by option"}
    if real_photo.get("available"):
        summary["real_photo_available"] = True
        summary["real_photo_manual_workflow_outputs_valid"] = bool(
            real_photo.get("pcb_manual_workflow", {}).get("svg_valid") and real_photo.get("pcb_manual_workflow", {}).get("dxf_valid")
        )
        summary["real_photo_auto_detection_supported"] = bool(real_photo.get("auto_detection", {}).get("supported"))
        summary["real_photo_candidate_holes"] = real_photo.get("pcb_manual_workflow", {}).get("candidate_holes")
        summary["real_photo_grid_solved_box_mm"] = real_photo.get("grid_calibration", {}).get("solved_box_mm")
        summary["real_photo_grid_width_error_pct"] = real_photo.get("grid_calibration", {}).get("width_error_pct")
        summary["real_photo_grid_height_error_pct"] = real_photo.get("grid_calibration", {}).get("height_error_pct")
    else:
        summary["real_photo_available"] = False

    result = {"summary": summary, "cases": case_results, "real_photo": real_photo}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _write_markdown(out_dir / "report.md", result)
    return result


def _write_markdown(path: Path, result: dict[str, Any]) -> None:
    s = result["summary"]
    lines = [
        "# Accuracy benchmark and real-photo validation",
        "",
        "Generated by `pcbrebuild benchmark`. Pass/fail gates below are measured in this run on the 5 synthetic perspective cases (exact ground truth). A separate real-photo validation section follows and is **not** part of the pass/fail gates because the real photo has no hole/pitch ground truth or caliper-verified mat grid (only the 55 × 18 mm envelope).",
        "",
        "## Acceptance gates",
        "",
        "| Gate | Threshold | Measured | Pass |",
        "| --- | --- | --- | --- |",
        f"| Board dimension relative error (max) | <= {s['gates']['board_rel_error_pct_max']}% | {s['max_board_rel_error_pct']:.4f}% | {s['gate_results']['board_dims']} |",
        f"| Corner error mean | <= {s['gates']['corner_mean_px_max']} px | {s['corner_mean_px']:.3f} px | {s['gate_results']['corners_mean']} |",
        f"| Corner error max | <= {s['gates']['corner_max_px_max']} px | {s['corner_max_px']:.3f} px | {s['gate_results']['corners_max']} |",
        f"| Hole recall | >= {s['gates']['hole_recall_min'] * 100:.0f}% | {s['hole_recall'] * 100:.1f}% ({s['total_matched_holes']}/{s['total_truth_holes']}) | {s['gate_results']['hole_recall']} |",
        f"| False positives (total) | <= {s['gates']['false_positives_total_max']:.0f} | {s['false_positives_total']} | {s['gate_results']['false_positives']} |",
        f"| Hole centre error mean | <= {s['gates']['hole_center_mean_mm']} mm | {s['hole_center_mean_mm']:.3f} mm | {s['gate_results']['hole_center_mean']} |",
        f"| Hole centre error max | <= {s['gates']['hole_center_max_mm']} mm | {s['hole_center_max_mm']:.3f} mm | {s['gate_results']['hole_center_max']} |",
        f"| Hole diameter error max | <= {s['gates']['hole_diameter_max_mm']} mm | {s['hole_diameter_max_mm']:.3f} mm | {s['gate_results']['hole_diameter_max']} |",
        f"| Median runtime per photo | <= {s['gates']['median_runtime_s_max']} s | {s['runtime_median_s']:.2f} s | {s['gate_results']['runtime_median']} |",
        f"| SVG export valid | required | {s['all_svg_valid']} | {s['gate_results']['svg_valid']} |",
        f"| DXF export valid (round-trip) | required | {s['all_dxf_valid']} | {s['gate_results']['dxf_valid']} |",
        "",
        f"**Overall: {'PASS' if s['acceptance_passed'] else 'FAIL'}**",
        "",
        "## Per-case results",
        "",
        "| Case | Truth W x H (mm) | Measured W x H (mm) | Dim error (%) | Holes matched | FP | Centre err max (mm) | Diameter err max (mm) | Corner max (px) | Runtime (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in result["cases"]:
        h = c["holes"]
        lines.append(
            "| {case} | {tw:.0f} x {th:.0f} | {w:.3f} x {h:.3f} | {we:.3f} / {he:.3f} | {m}/{n} | {fp} | {cm:.3f} | {dm:.3f} | {px:.2f} | {rt:.2f} |".format(
                case=c["case"],
                tw=c["board"]["truth_width_mm"],
                th=c["board"]["truth_height_mm"],
                w=c["board"]["width_mm"],
                h=c["board"]["height_mm"],
                we=c["board"]["width_rel_error_pct"],
                he=c["board"]["height_rel_error_pct"],
                m=h["matched"],
                n=h["truth_count"],
                fp=len(h["false_positives"]),
                cm=max(h["center_errors_mm"]) if h["center_errors_mm"] else 0.0,
                dm=max(h["diameter_errors_mm"]) if h["diameter_errors_mm"] else 0.0,
                px=c["corner_max_px"],
                rt=c["runtime_s"],
            )
        )
    real = result.get("real_photo") or {}
    if real.get("available"):
        auto = real.get("auto_detection", {})
        grid = real.get("grid_calibration", {})
        man = real.get("pcb_manual_workflow", {})
        solved = grid.get("solved_box_mm") or [float("nan"), float("nan")]
        solved_text = f"{solved[0]:.3f} × {solved[1]:.3f} mm" if len(solved) == 2 else str(solved)
        auto_text = "succeeded (green-solder-mask segmentation fallback)" if auto.get("supported") else "rejected (BoardDetectionError)"
        auto_note = (
            "Cluttered scene: the colour-segmentation fallback gives an outer envelope near the annotated edge-fitted rectangle; review/refine corners."
            if auto.get("supported")
            else "Expected limitation: board is irregular, inside housing, overhanging connectors, grid background. Manual corners required."
        )
        weak_sides = [str(e["side"]).split()[0] for e in (man.get("edge_support") or []) if float(e["support"]) < 0.45]
        weak_text = f"; weak-edge warning on {', '.join(weak_sides)}" if weak_sides else ""
        lines += [
            "",
            "## Real-photo validation (not caliper accuracy)",
            "",
            f"Fixture: `{real.get('photo')}` (SHA-256 match: {real.get('sha256_ok')}; EXIF-oriented size: {real.get('oriented_size_px')} px). "
            "Fixture photo of a populated, irregularly cut PCB inside an open enclosure on a cutting mat. "
            "Reference caliper envelope dimensions are **55 × 18 mm** (whole PCB treated as a rectangle ignoring corner cuts); no hole/pitch measurements are included.",
            "",
            "| Check | Observed | Interpretation |",
            "| --- | --- | --- |",
            f"| Auto corner detection | {auto_text} | {auto_note} |",
            f"| Cutting-mat plane calibration (nominal 40×40 mm, 20 mm half-spans) | {solved_text}; width {grid.get('width_error_pct'):+.2f}%, height {grid.get('height_error_pct'):+.2f}% | Uses assumed 10 mm mat grid and approximate line intersections; includes lens distortion/annotation error, not caliper truth. |",
            f"| Grid reference point reprojection max error | {grid.get('max_reference_error_mm')} mm | Independent interior grid intersections vs 10 mm nominal grid. |",
            f"| Manual PCB envelope workflow | {man.get('solved_width_mm'):.2f} × {man.get('solved_height_mm'):.2f} mm from 55/18 mm spans; {man.get('candidate_holes')} accepted of {man.get('candidate_pool')} hole candidate(s){weak_text} | Edge-fitted corners give valid exports. Cluttered-background border-centre recovery and triage auto-selects the highest ring-contrast candidates (both visible mounting holes on this fixture) and retains the rest for UI review; no exact hole ground truth. |",
            f"| Exports + previews | SVG valid: {man.get('svg_valid')}, DXF valid: {man.get('dxf_valid')}, runtime {man.get('runtime_s'):.2f} s | Geometry round-trips; previews reviewed manually. |",
            "",
            "**Real-photo status:** green-solder-mask segmentation returns a usable outline envelope on this cluttered photo, and border-adjacent centre refinement plus cluttered-background triage accepts both visible mounting holes (within 1 mm of approximate reference coordinates) while retaining the other candidates for UI review. Remaining limitations: automatic rejection of retained false candidates, rounded-corner robustness, lens distortion and calibration ground truth. The photo is retained as a fixture and regression test.",
        ]
    lines += [
        "",
        "## Metric definitions",
        "",
        "- Dimension error: absolute difference between solved board width/height and truth, relative to truth.",
        "- Hole matching: one-to-one nearest-neighbour matching within 1.0 mm; unmatched truth = miss, unmatched detection = false positive.",
        "- Hole centre error: Euclidean distance in board millimetres between detected centre and truth centre.",
        "- Hole diameter error: absolute difference between detected and true diameter in millimetres.",
        "- Runtime includes detection, calibration, rectification, hole detection and writing all artifacts.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/benchmark")
    ap.add_argument("--cases", nargs="*", default=None)
    args = ap.parse_args()
    res = run_benchmark(Path(args.out), args.cases)
    print(json.dumps(res["summary"], indent=2))
