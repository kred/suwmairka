from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from pcbrebuild.guide import GUIDE_SCHEMA, analyze_guide, write_guide
from pcbrebuild.pipeline import load_image_rgb

ROOT = Path(__file__).resolve().parents[1]


def test_guide_on_synthetic_photo_suggests_required_spans(standard_image, standard_truth, tmp_path: Path) -> None:
    guide = analyze_guide(standard_image)
    assert guide["schema"] == GUIDE_SCHEMA
    assert guide["board"]["found"] is True
    assert guide["board"]["source"] == "auto"
    assert 0.30 <= guide["board"]["coverage"] <= 0.45
    assert guide["board"]["perspective_ratio"] < 1.3
    required = [s for s in guide["suggested_spans"] if s["role"] == "required"]
    optional = [s for s in guide["suggested_spans"] if s["role"] == "optional"]
    assert len(required) == 2 and len(optional) == 1
    truth = np.asarray(standard_truth["corners_px"], dtype=float)
    # Suggested required spans are the adjacent edges TL→TR and TL→BL; optional is the diagonal TL→BR.
    assert required[0]["id"] == "edge_a" and required[0]["axis"] == "width"
    assert np.allclose(required[0]["p1"], truth[0], atol=1.5) and np.allclose(required[0]["p2"], truth[1], atol=1.5)
    assert required[1]["id"] == "edge_b" and required[1]["axis"] == "height"
    assert np.allclose(required[1]["p1"], truth[0], atol=1.5) and np.allclose(required[1]["p2"], truth[3], atol=1.5)
    assert optional[0]["id"] == "diagonal_check" and np.allclose(optional[0]["p2"], truth[2], atol=1.5)
    assert min(e["support"] for e in guide["edge_support"]) >= 0.9
    assert guide["quality"]["sharpness_laplacian_var"] > 40
    assert [a["code"] for a in guide["advice"]] == ["ready"]

    files = write_guide(standard_image, guide, tmp_path / "guide")
    for key in ("guide", "overlay", "endpoints"):
        assert Path(files[key]).is_file(), key
    assert json.loads(Path(files["guide"]).read_text())["schema"] == GUIDE_SCHEMA
    with Image.open(files["overlay"]) as im:
        assert im.width <= 1400 and im.height > 500
    with Image.open(files["endpoints"]) as im:
        assert im.width > 500 and im.height > 500


def test_guide_on_real_user_photo_reports_capture_problems(tmp_path: Path) -> None:
    ann = json.loads((ROOT / "fixtures/real/annotations.json").read_text())["pcb_manual"]
    image = load_image_rgb(ROOT / "fixtures/real/IMG_20261225_104626330_HDR.jpg")
    guide = analyze_guide(image, np.asarray(ann["corners_px"], dtype=float))
    assert guide["board"]["found"] is True and guide["board"]["source"] == "manual"
    assert guide["board"]["coverage"] < 0.15
    codes = {a["code"] for a in guide["advice"]}
    assert "board_too_small" in codes
    assert "weak_edges" in codes
    by_side = {e["side"].split()[0]: e["support"] for e in guide["edge_support"]}
    assert by_side["right"] < 0.5 and by_side["bottom"] >= 0.6
    assert guide["board"]["perspective_ratio"] < 1.2
    # Spans use the edge-fitted nominal rectangle, not guessed lengths.
    assert guide["suggested_spans"][0]["p1"] == ann["measurements"][0]["p1"]
    assert guide["suggested_spans"][0]["p2"] == ann["measurements"][0]["p2"]
    files = write_guide(image, guide, tmp_path / "real_guide")
    with Image.open(files["endpoints"]) as im:
        assert im.width > 500
    with Image.open(files["overlay"]) as im:
        assert im.width <= 1400


def test_guide_auto_detects_user_board_via_green_segmentation() -> None:
    image = load_image_rgb(ROOT / "fixtures/real/IMG_20261225_104626330_HDR.jpg")
    guide = analyze_guide(image)
    assert guide["board"]["found"] is True and guide["board"]["source"] == "auto"
    assert 0.04 <= guide["board"]["coverage"] <= 0.20
    assert len(guide["suggested_spans"]) == 3
    codes = {a["code"] for a in guide["advice"]}
    assert "board_too_small" in codes
    assert "weak_edges" in codes


def test_guide_handles_blank_image_without_crashing(tmp_path: Path) -> None:
    blank = np.full((300, 420, 3), 128, dtype=np.uint8)
    guide = analyze_guide(blank)
    assert guide["board"]["found"] is False
    assert guide["suggested_spans"] == []
    codes = {a["code"] for a in guide["advice"]}
    assert "no_outline" in codes and "soft_image" in codes
    files = write_guide(blank, guide, tmp_path / "blank_guide")
    assert Path(files["overlay"]).is_file() and Path(files["endpoints"]).is_file()


def test_guide_auto_detection_on_real_cm4_is_accurate() -> None:
    image = load_image_rgb(ROOT / "fixtures/validation/real_pcbs/CM_4_TOP_DOWN_ON_WHITE_cropped_.jpg")
    guide = analyze_guide(image)
    assert guide["board"]["found"] is True and guide["board"]["source"] == "auto"
    assert guide["board"]["coverage"] > 0.85
    warning_codes = {a["code"] for a in guide["advice"] if a["severity"] == "warn"}
    assert "weak_edges" not in warning_codes, guide["edge_support"]
    assert "board_too_small" not in warning_codes
