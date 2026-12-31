from __future__ import annotations

import json
from pathlib import Path

from suwmairka.hints import (
    FORBIDDEN_GEOMETRY_KEYS,
    HintResult,
    auto_ocr_layouts,
    build_hint_artifact,
    hint_key,
    parse_label_hints,
    plan_ocr_tiles,
    prepare_ocr_tile,
    reconcile_layouts,
    reconcile_views,
    write_hint_artifact,
)


def test_parse_label_hints_accepts_json_fenced_and_python_lists() -> None:
    assert parse_label_hints('["U1", "J4", "PCB-REV A"]') == ["U1", "J4", "PCB-REV A"]
    assert parse_label_hints('```json\n["U1", "R3", "R3", "U1"]\n```') == ["U1", "R3"]
    assert parse_label_hints("['J3', 'J4', 'U3', 'B-', 'B+']") == ["J3", "J4", "U3", "B-", "B+"]


def test_parse_label_hints_cleans_and_bounds_output() -> None:
    raw = json.dumps(
        [
            {"text": "  U1  "},
            {"label": "U1"},
            {"text": ["not", "a", "label"]},
            123,
            "R1",
            "x" * 81,
            "C16\nC17",
            "LED2",
        ]
    )
    assert parse_label_hints(raw) == ["U1", "R1", "LED2"]
    assert parse_label_hints('["A","B","C","D"]', max_labels=2) == ["A", "B"]
    assert parse_label_hints("no labels here !!!") == []
    assert parse_label_hints("") == []


def test_hint_artifact_is_strictly_non_geometric() -> None:
    result = HintResult(
        labels=["U1", "J4", "PCB-REV A", "U1", "x" * 100],
        raw_response='["U1", "J4", "PCB-REV A"]',
        model="mlx-community/Qwen3-VL-4B-Instruct-4bit",
        revision="4c6d2e",
        latency_s=1.2,
        peak_memory_gb=4.3,
    )
    artifact = build_hint_artifact(result, source_image="photo.jpg")
    assert artifact["schema"] == "suwmairka.silkscreen_hints.v1"
    assert artifact["hints_only"] is True
    assert artifact["used_for_geometry"] is False
    assert artifact["human_confirmation_required"] is True
    assert artifact["labels"] == ["U1", "J4", "PCB-REV A"]
    assert not (FORBIDDEN_GEOMETRY_KEYS & set(artifact))
    # Serialised artifact has no board/hole/corner/measurement payload.
    payload = json.loads(json.dumps(artifact))
    for key in ("board", "holes", "measurements", "calibration", "corners_px", "width_mm", "height_mm"):
        assert key not in payload


def test_hint_artifact_warns_when_no_labels(tmp_path: Path) -> None:
    result = HintResult(labels=[], raw_response="!!!!!", model="test-model")
    artifact = build_hint_artifact(result, source_image="photo.jpg")
    assert artifact["labels"] == []
    assert any("no readable silkscreen labels" in w for w in artifact["warnings"])
    json_path, txt_path = write_hint_artifact(artifact, tmp_path / "hints")
    loaded = json.loads(json_path.read_text())
    assert loaded["labels"] == [] and loaded["used_for_geometry"] is False
    assert txt_path.read_text() == ""


def test_hint_key_keeps_polarity_labels_distinct() -> None:
    assert hint_key("B+") == "B+" and hint_key("B-") == "B-"
    assert hint_key("b +") == "B+" and hint_key("b -") == "B-"
    assert hint_key("LED+") == "LED+" and hint_key("LED-") == "LED-"
    assert hint_key("LED+") != hint_key("LED-")
    assert hint_key("R13") == hint_key("r13") == "R13"
    assert hint_key("PCB-REV A") == hint_key("pcbrev a") == "PCBREVA"
    assert hint_key("") == ""


def test_plan_ocr_tiles_covers_width_for_both_layouts() -> None:
    wide = plan_ocr_tiles(1320, 432, "wide")
    narrow = plan_ocr_tiles(1320, 432, "narrow")
    assert len(wide) == 3 and len(narrow) == 4
    assert [t["box"][0] for t in wide] == [0, 360, 760]
    assert [t["box"][0] for t in narrow] == [0, 300, 600, 860]
    for tiles in (wide, narrow):
        assert tiles[0]["box"][0] == 0 and tiles[-1]["box"][2] == 1320
        assert all(t["box"][2] - t["box"][0] == (560 if tiles is wide else 460) for t in tiles)
        assert all(t["box"][1] == 0 and t["box"][3] == 432 for t in tiles)
    with __import__("pytest").raises(ValueError):
        plan_ocr_tiles(100, 100, "diagonal")


def test_plan_ocr_tiles_tall_layout_and_aspect_selection() -> None:
    tall = plan_ocr_tiles(400, 800, "tall")
    assert len(tall) == 3
    assert all(t["box"][0] == 0 and t["box"][2] == 400 for t in tall)
    assert tall[0]["box"][1] == 0 and tall[-1]["box"][3] == 800
    assert all(t["box"][3] - t["box"][1] == round(800 * 560 / 1320) for t in tall)
    assert auto_ocr_layouts(400, 800) == ["tall", "wide"]
    assert auto_ocr_layouts(1320, 432) == ["wide", "narrow"]


def test_guided_hints_masks_connector_boxes_before_tiling() -> None:
    import numpy as np

    mod = _guided_script_module()
    hints = {
        "views": {
            "board.jpg": {
                "connectors": [
                    {"label": "USB-A", "bbox_norm": [200, 100, 500, 400]},
                ]
            }
        }
    }
    boxes = mod._connector_boxes_for_view(hints, {"name": "view_1", "image_path": "/tmp/board.jpg"})
    assert boxes == [[200.0, 100.0, 500.0, 400.0]]
    assert mod._connector_boxes_for_view(hints, {"name": "view_2", "image_path": "/tmp/other.jpg"}) == []
    img = np.full((100, 100, 3), (30, 120, 65), dtype=np.uint8)
    img[10:40, 20:50] = (190, 190, 195)
    blanked = mod._blank_exclude_boxes(img, boxes)
    assert np.array_equal(blanked[15:35, 25:45], np.broadcast_to(np.array([30, 120, 65], dtype=np.uint8), (20, 20, 3)))
    assert np.array_equal(blanked[60:90, 60:90], img[60:90, 60:90])
    view = {"raw": img, "enhanced": img}
    tile = mod._tile_image(view, [0, 0, 100, 100], "standard", exclude_boxes=boxes)
    assert tile.size[0] == 1100
    arr = np.asarray(tile)
    # Masked connector area no longer contains bright silver pixels.
    assert float(arr[200:300, 300:500].mean()) < 100.0


def test_prepare_ocr_tile_upscales_and_preserves_aspect() -> None:
    image = __import__("PIL.Image", fromlist=["Image"]).new("RGB", (120, 60), (30, 120, 80))
    tile = prepare_ocr_tile(image, [10, 5, 70, 55], target_width=600)
    assert tile.size == (600, 500)
    assert tile.mode == "RGB"
    # postprocess=False skips double contrast/sharpening for pre-enhanced boards.
    plain = prepare_ocr_tile(image, [10, 5, 70, 55], target_width=600, postprocess=False)
    assert plain.size == (600, 500)
    assert not __import__("numpy").array_equal(__import__("numpy").asarray(plain), __import__("numpy").asarray(tile))


def test_prepare_ocr_tile_rejects_degenerate_box_and_caps_tall_crops() -> None:
    image = __import__("PIL.Image", fromlist=["Image"]).new("RGB", (120, 600), (30, 120, 80))
    with __import__("pytest").raises(ValueError):
        prepare_ocr_tile(image, [50, 10, 50, 80])
    # Portrait tile: cap height instead of blowing up to width*10 pixels.
    tile = prepare_ocr_tile(image, [10, 0, 90, 600], target_width=1100, max_height=800)
    assert tile.height == 800
    assert tile.width < 200
    assert tile.width == tile.height * (80 / 600) or abs(tile.width - round(tile.height * 80 / 600)) <= 1


def test_parse_label_hints_accepts_wrapping_json_object() -> None:
    assert parse_label_hints('{"labels": ["U1", "R3"], "model": "x"}') == ["U1", "R3"]
    assert parse_label_hints('{"label": "R13", "board": "Green PCB"}') == ["R13"]
    # Nested metadata arrays must not be mistaken for the labels list.
    assert parse_label_hints('{"labels": ["U1"], "meta": {"ids": [1, 2]}}') == ["U1"]
    assert parse_label_hints('{"notes": ["ignore"], "label": "R13"}') == ["R13"]
    # A valid object with no recognized label key yields nothing, not key names.
    assert parse_label_hints('{"foo": "bar"}') == []
    # Objects wrapped in prose still extract the inner labels only.
    assert parse_label_hints('Here: {"labels": ["U1"], "meta": {"ids": [1, 2]}}') == ["U1"]


def test_reconcile_views_unions_per_view_two_layout_consensus() -> None:
    view_layouts = {
        "view_1": {"wide": ["J3", "U2", "R13", "R15"], "narrow": ["J3", "U2", "R12", "R15"]},
        "view_2": {"wide": ["J3", "C30", "R12", "R1"], "narrow": ["J3", "C30", "R12", "R2"]},
    }
    confirmed, unconfirmed, per_view = reconcile_views(view_layouts)
    # Each view first intersects its own two layouts (view_1: J3,U2,R15; view_2:
    # J3,C30,R12), then the union across views confirms all of them.
    assert confirmed == ["J3", "U2", "R15", "C30", "R12"]
    assert set(per_view["view_1"]) == {"J3", "U2", "R15"}
    assert set(per_view["view_2"]) == {"J3", "C30", "R12"}
    assert set(unconfirmed) == {"R13", "R1", "R2"}
    # union order should preserve first-confirmed display
    single_c, single_u, single_p = reconcile_views({"view_1": {"wide": ["J3", "U2", "R13"], "narrow": ["J3", "u2", "R15"]}})
    assert single_c == ["J3", "U2"] and set(single_u) == {"R13", "R15"} and single_p["view_1"] == single_c
    assert reconcile_views({}) == ([], [], {})


def test_guided_hint_artifact_allows_view_metadata_without_geometry() -> None:
    result = HintResult(labels=["J3", "U2"], raw_response="{}", model="test-model")
    views = [{"name": "view_1", "layouts": ["wide", "narrow"], "confirmed": ["J3", "U2"]}]
    guided = {"mode": "multi_view_two_layout_consensus", "layouts": ["wide", "narrow"], "preprocess": "standard", "unconfirmed_candidates": [], "views": views}
    artifact = build_hint_artifact(result, source_image="photo.jpg", guided=guided)
    assert artifact["guided"]["views"] == views and artifact["used_for_geometry"] is False
    import pytest

    with pytest.raises(ValueError):
        build_hint_artifact(result, source_image="photo.jpg", guided={"mode": "x", "views": [{"holes": [[0, 0]]}]})


def test_reconcile_layouts_intersects_independent_layouts() -> None:
    wide = ["J3", "U2", "R13", "R3", "B+", "B-"]
    narrow = ["J3", "u2", "R15", "R1", "B+", "B-"]
    confirmed, unconfirmed = reconcile_layouts({"wide": wide, "narrow": narrow})
    assert confirmed == ["J3", "U2", "B+", "B-"]
    assert set(unconfirmed) == {"R13", "R3", "R15", "R1"}
    # A single layout can never confirm anything.
    confirmed1, unconfirmed1 = reconcile_layouts({"wide": wide})
    assert confirmed1 == [] and set(unconfirmed1) == set(wide)
    assert reconcile_layouts({}) == ([], [])


def test_guided_hint_artifact_contract_stays_non_geometric() -> None:
    result = HintResult(labels=["J3", "U2", "B+", "B-"], raw_response="{}", model="test-model")
    guided = {"mode": "two_layout_consensus", "layouts": ["wide", "narrow"], "unconfirmed_candidates": ["R13", "R1"]}
    artifact = build_hint_artifact(result, source_image="photo.jpg", guided=guided)
    assert artifact["guided"] == guided
    assert artifact["used_for_geometry"] is False
    assert not (FORBIDDEN_GEOMETRY_KEYS & set(artifact))
    # Geometry keys cannot be smuggled through the guided metadata.
    import pytest

    with pytest.raises(ValueError):
        build_hint_artifact(result, source_image="photo.jpg", guided={"mode": "x", "corners_px": [[0, 0]]})


def test_hint_artifact_writes_label_list(tmp_path: Path) -> None:
    result = HintResult(labels=["J3", "U3", "B-", "B+"], raw_response="", model="test-model")
    artifact = build_hint_artifact(result, source_image="photo.jpg")
    json_path, txt_path = write_hint_artifact(artifact, tmp_path / "hints")
    assert txt_path.read_text().splitlines() == ["J3", "U3", "B-", "B+"]
    assert json.loads(json_path.read_text())["source_image"] == "photo.jpg"


def _guided_script_module():
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / "guided_hints.py"
    spec = importlib.util.spec_from_file_location("guided_hints_script", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_guided_grounding_parser_handles_malformed_and_line_formats() -> None:
    mod = _guided_script_module()
    malformed = (
        '[{"label":"R13","bbox":[298, 422, 344, 478]},'
        '{"label":"R11","bbox":["208", "322", "252", "378"]],'
        '{"label":"R12","bbox":["498", "372", "585, 438"]}]'
    )
    boxes = mod._parse_grounding(malformed, {"R13", "R11", "R12", "R1"})
    assert boxes == {
        "R13": [298, 422, 344, 478],
        "R11": [208, 322, 252, 378],
        "R12": [498, 372, 585, 438],
    }
    lines = "R13 298 422 344 478\nR12 498 372 585 438\nignored 1 2 3 4"
    assert mod._parse_grounding(lines, {"R13", "R12"}) == {
        "R13": [298, 422, 344, 478],
        "R12": [498, 372, 585, 438],
    }
    # Out-of-range boxes or labels not requested are ignored.
    assert mod._parse_grounding('{"label":"R13","bbox":[0,0,1200,400]}', {"R13"}) == {}
    assert mod._parse_grounding(lines, {"R1"}) == {}


def test_targeted_refinement_promotes_only_verified_unconfirmed_labels() -> None:
    mod = _guided_script_module()
    crops = [
        {"suspect": "R13", "labels": ["Q6", "R15"]},   # does not confirm R13 itself
        {"suspect": "R12", "labels": ["R12", "R13"]},  # confirmed neighbour reveals R13
        {"suspect": "R1", "labels": ["R11", "C24", "Q6"]},
    ]
    recovered, neighbors = mod._recover_targeted(["R13", "R1", "C5"], ["R11", "R12", "R15", "Q6"], crops)
    assert recovered == ["R13"]
    assert set(neighbors) == {"R11", "R12", "R15"}
    # Cross-label promotion is not allowed: R15 appearing in R13's crop is not requested
    # and R15 is not the suspect of that crop.
    assert "R15" not in recovered
    # Unconfirmed label confirmed only by its own crop.
    rec2, _ = mod._recover_targeted(["R13", "R1"], ["R12"], [{"suspect": "R1", "labels": ["R1"]}])
    assert rec2 == ["R1"]


def test_guided_label_conflicts_flag_ambiguous_family() -> None:
    mod = _guided_script_module()
    conflicts = mod._label_conflicts(["R13", "R12", "B-"], ["R15", "R1", "9R12R1", "C25"])
    assert {"confirmed": "R13", "unconfirmed": "R15", "reason": "one-edit designator family"} in conflicts
    # R12 vs R1 differs by a single deletion, so either may be promoted, but
    # non-designators and different prefixes must never appear.
    assert all(c["unconfirmed"] in {"R15", "R1"} for c in conflicts)
    assert not any(c["unconfirmed"] in {"9R12R1", "C25"} for c in conflicts)


def test_hint_artifact_accepts_new_stage_metadata_but_rejects_geometry() -> None:
    result = HintResult(labels=["R13"], raw_response="[\"R13\"]", model="m")
    guided = {
        "mode": "two_layout_consensus", "stages": ["tile_ocr_consensus", "targeted_grounding_closeup"],
        "max_tokens": 160, "label_conflicts": [{"confirmed": "R13", "unconfirmed": "R15", "reason": "one-edit designator family"}],
        "layouts": ["wide", "narrow"], "preprocess": "standard", "unconfirmed_candidates": ["R15"],
        "views": [{"name": "view_1", "layouts": ["wide", "narrow"], "confirmed": ["R13"]}],
        "targeted_refinement": {"enabled": True},
    }
    artifact = build_hint_artifact(result, source_image="photo.jpg", guided=guided)
    assert artifact["guided"]["stages"][-1] == "targeted_grounding_closeup"
    assert artifact["used_for_geometry"] is False
    bad = dict(guided, boxes=[[1, 2, 3, 4]])
    import pytest
    with pytest.raises(ValueError):
        build_hint_artifact(result, source_image="photo.jpg", guided=bad)
