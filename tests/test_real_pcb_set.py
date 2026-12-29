"""Validation against downloaded real PCB product photos.

Committed files are Public Domain, CC0 or CC BY 2.0 (see
fixtures/validation/real_pcbs/ATTRIBUTION.md). CC BY-SA photos are local-only
under .tmp and are intentionally not required by these tests.

Only the Compute Module 4 (CM4) entry has independent physical ground truth:
manufacturer dimensions 55 x 40 mm and four M2.5 holes inset 3.5 mm (hole
pitches 48 mm horizontal and 33 mm vertical). The other images test loading
and outline-detection behavior on known failure modes.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pcbrebuild.geometry import solve_board_dimensions
from pcbrebuild.models import Measurement
from pcbrebuild.outline import BoardDetectionError, detect_board_quad
from pcbrebuild.pipeline import load_image_rgb, reconstruct

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "fixtures" / "validation" / "real_pcbs"
MANIFEST = json.loads((FIXTURE_DIR / "manifest.json").read_text())
COMMITTED = [e for e in MANIFEST["entries"] if e["committed"]]


def _cm4_entry() -> dict:
    return next(e for e in MANIFEST["entries"] if e["id"] == "cm4_compute_module_4_top")


def test_committed_external_set_hashes_and_licenses() -> None:
    assert len(COMMITTED) == 10
    allowed = {"Public domain", "CC0", "CC BY 2.0"}
    for e in COMMITTED:
        path = ROOT / e["file"]
        assert path.is_file(), f"missing committed validation image {e['file']}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == e["sha256"], e["id"]
        assert e["license"] in allowed, (e["id"], e["license"])
        assert e["source_page"].startswith("https://commons.wikimedia.org/")
    # No share-alike image silently slipped into the committed set.
    assert not any("SA" in e["license"] for e in COMMITTED)
    # All CC BY-SA entries in the manifest must be marked local-only.
    for e in MANIFEST["entries"]:
        if "SA" in e["license"]:
            assert e["committed"] is False


@pytest.mark.parametrize("entry", COMMITTED, ids=[e["id"] for e in COMMITTED])
def test_committed_real_pcb_images_auto_detection_is_safe(entry: dict) -> None:
    image = load_image_rgb(ROOT / entry["file"])
    assert image.ndim == 3 and image.shape[2] == 3
    try:
        quad = detect_board_quad(image)
    except BoardDetectionError as exc:
        assert "manual corners" in str(exc).lower() or "corner-placement" in str(exc).lower()
        return
    # If a quad is returned it must be finite, ordered, inside the frame and non-degenerate.
    assert quad.shape == (4, 2) and np.all(np.isfinite(quad))
    h, w = image.shape[:2]
    assert np.all(quad[:, 0] >= -1) and np.all(quad[:, 0] <= w) and np.all(quad[:, 1] >= -1) and np.all(quad[:, 1] <= h)
    x, y = quad[:, 0], quad[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    assert area > 0.04 * w * h


def _cm4_result(tmp_path: Path):
    e = _cm4_entry()
    gv = e["geometry_validation"]
    image = load_image_rgb(ROOT / e["file"])
    corners = np.asarray(gv["true_rectangle_corners_px"], dtype=float)
    ms = [Measurement(m["label"], tuple(m["p1"]), tuple(m["p2"]), float(m["length_mm"])) for m in gv["measurements"]]
    rec = reconstruct(image, ms, corners=corners, px_per_mm=10.0, out_dir=tmp_path / "cm4")
    return e, gv, rec


def _hole_matches(report: dict, truth: list[dict], tol_mm: float = 2.0):
    pairs = []
    for i, d in enumerate(report["holes"]):
        for j, g in enumerate(truth):
            dist = math.hypot(d["x_mm"] - g["x_mm"], d["y_mm"] - g["y_mm"])
            if dist <= tol_mm:
                pairs.append((dist, i, j))
    pairs.sort()
    used_d, used_g, centres, diameters = set(), set(), [], []
    for dist, i, j in pairs:
        if i in used_d or j in used_g:
            continue
        used_d.add(i)
        used_g.add(j)
        centres.append(dist)
        diameters.append(abs(report["holes"][i]["diameter_mm"] - truth[j]["diameter_mm"]))
    return centres, diameters


def test_cm4_real_photo_hole_pitch_calibration_and_mounting_holes(tmp_path: Path) -> None:
    e, gv, rec = _cm4_result(tmp_path)
    exp_w, exp_h = gv["expected_board_mm"]
    # Real-photo independent dimension check: hole-centre pitches 48/33 mm recover 55 x 40 mm within 0.5%.
    assert abs(rec.board.width_mm - exp_w) / exp_w <= 0.005, rec.board.width_mm
    assert abs(rec.board.height_mm - exp_h) / exp_h <= 0.005, rec.board.height_mm
    report = rec.to_report()
    # True edge-aligned corners lie on real high-contrast board boundaries on all four sides.
    assert min(e["support"] for e in report["board"]["edge_support"]) >= 0.9, report["board"]["edge_support"]
    centres, diameters = _hole_matches(report, gv["expected_holes_mm"], tol_mm=2.0)
    # All four true corner mounting holes are found on the studio-white-background board.
    assert len(centres) == 4, f"expected all four true CM4 mounting holes, matched {len(centres)}"
    assert max(centres) < 0.25, centres
    assert min(diameters) <= 0.4
    evidence = report["holes"][0].get("evidence", {})
    assert evidence.get("label") == "table_show_through" and evidence.get("background_match_fraction", 0) >= 0.9
    for name in ("outline.svg", "board.dxf", "report.json", "rectified.png", "preview_rectified.png", "preview_photo.png"):
        assert (tmp_path / "cm4" / name).is_file()
    assert (tmp_path / "cm4" / "rectified.png").is_file()
    assert len(report["holes"]) == 4


def test_cm4_auto_detection_background_fallback_handles_rounded_corners() -> None:
    """Uniform studio background mask recovers true outer edges despite rounded corners/highlight."""
    from pcbrebuild.outline import _uniform_background_quad

    e = _cm4_entry(); gv = e["geometry_validation"]
    image = load_image_rgb(ROOT / e["file"])
    bg_quad = _uniform_background_quad(image)
    assert bg_quad is not None
    auto_q = detect_board_quad(image)
    assert np.allclose(auto_q, bg_quad, atol=0.5)
    ms = [Measurement(m["label"], tuple(m["p1"]), tuple(m["p2"]), float(m["length_mm"])) for m in gv["measurements"]]
    auto_cal, _ = solve_board_dimensions(auto_q, ms)
    exp_w, exp_h = gv["expected_board_mm"]
    # The flat-background envelope meets the 0.5% gate on rounded/highlight
    # edges where gradient-only corners under-estimated width by 2.72%.
    assert abs(auto_cal.width_mm - exp_w) / exp_w <= 0.005, auto_cal.width_mm
    assert abs(auto_cal.height_mm - exp_h) / exp_h <= 0.005, auto_cal.height_mm


def test_cm4_populated_board_hole_gate(tmp_path: Path) -> None:
    """Bright-backdrop mode keeps only the four clear through-holes on populated CM4."""
    e, gv, rec = _cm4_result(tmp_path)
    report = rec.to_report()
    truth = gv["expected_holes_mm"]
    pairs = []
    for i, d in enumerate(report["holes"]):
        for j, g in enumerate(truth):
            dist = math.hypot(d["x_mm"] - g["x_mm"], d["y_mm"] - g["y_mm"])
            if dist <= 2.0:
                pairs.append((dist, i, j))
    pairs.sort()
    used_d, used_g = set(), set()
    for _, i, j in pairs:
        if i not in used_d and j not in used_g:
            used_d.add(i); used_g.add(j)
    recall = len(used_g) / len(truth)
    precision = len(used_g) / len(report["holes"]) if report["holes"] else 0.0
    assert recall >= 0.95, f"recall {recall:.2f} ({len(used_g)}/{len(truth)})"
    assert precision >= 0.80, f"precision {precision:.2f} ({len(used_g)}/{len(report['holes'])})"
    # Auto-detected corners use the same bright-backdrop through-hole mode.
    image = load_image_rgb(ROOT / e["file"])
    ms = [Measurement(m["label"], tuple(m["p1"]), tuple(m["p2"]), float(m["length_mm"])) for m in gv["measurements"]]
    auto_report = reconstruct(image, ms, corners=None, px_per_mm=10.0).to_report()
    assert len(auto_report["holes"]) == 4
    assert {h["evidence"]["label"] for h in auto_report["holes"]} == {"table_show_through"}
