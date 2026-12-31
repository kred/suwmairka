"""Pure parser/merge helpers in the optional local-VLM scripts (no ML runtime)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_views_script():
    path = ROOT / "scripts" / "analyze_views_llm.py"
    spec = importlib.util.spec_from_file_location("analyze_views_llm_script", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_parse_view_hint_reads_bounded_connector_height() -> None:
    mod = _load_views_script()
    raw = (
        '{"role":"top","rotation_deg":90,"outline_bbox":[10,20,900,800],'
        '"connectors":['
        '{"label":"USB-A","kind":"connector","bbox":[500,100,900,300],"height_mm":12.5},'
        '{"label":"USB-C","kind":"connector","bbox":[100,100,300,250],"height_mm":900}]}'
    )
    hint = mod.parse_view_hint(raw)
    assert hint["role"] == "top" and hint["rotation_deg"] == 90
    conns = hint["connectors"]
    assert conns[0]["height_mm"] == 12.5
    assert "height_mm" not in conns[1]


def test_merge_hints_keeps_classify_role_and_adds_structure_fields() -> None:
    mod = _load_views_script()
    classify = mod.parse_view_hint('{"role":"top","rotation_deg":0,"outline_candidate":"top"}')
    structure = mod.parse_view_hint(
        '{"outline_bbox":[0,0,1000,500],"outline_points":[[0,0],[1000,0],[1000,500]],'
        '"connectors":[{"label":"USB-A","bbox":[400,100,800,400],"height_mm":11}]}'
    )
    merged = mod.merge_hints(classify, structure)
    assert merged["role"] == "top" and merged["outline_candidate"] == "top"
    assert merged["outline_bbox_norm"] == [0.0, 0.0, 1000.0, 500.0]
    assert len(merged["outline_points"]) == 3
    assert merged["connectors"][0]["height_mm"] == 11.0


def test_merge_hints_keeps_full_schema_when_secondary_lists_are_empty() -> None:
    mod = _load_views_script()
    classify = mod.parse_view_hint(
        '{"role":"top","rotation_deg":90,"outline_candidate":"top","ignored_elements":[],"notes":"top"}'
    )
    structure = mod.parse_view_hint(
        '{"outline_bbox":[100,100,900,900],"outline_points":[[0,0],[1000,0],[1000,1000]],"connectors":[]}'
    )
    merged = mod.merge_hints(mod.merge_hints({}, classify), structure)
    for key in ("role", "rotation_deg", "frame", "outline_candidate",
                "outline_bbox_norm", "outline_points", "connectors",
                "ignored_elements", "notes"):
        assert key in merged, f"merge_hints dropped key {key!r}"
    assert merged["rotation_deg"] == 90
    assert merged["ignored_elements"] == []
    assert merged["outline_points"] == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]


def test_side_verify_parser_and_prompt_profile_selection() -> None:
    mod = _load_views_script()
    assert mod.parse_side_verify('{"role":"front"}') == "front"
    assert mod.parse_side_verify('```json\n{"role": "left"}\n```') == "left"
    assert mod.parse_side_verify("back") == "back"
    assert mod.parse_side_verify('{"role":"top"}') == ""
    assert mod.default_prompt_profile("mlx-community/SmolVLM-500M-Instruct-4bit") == "minimal"
    assert mod.default_prompt_profile("mlx-community/Qwen3-VL-2B-Instruct-4bit") == "minimal"
    assert mod.default_prompt_profile("mlx-community/Qwen3-VL-4B-Instruct-4bit") == "standard"


def test_classify_prompt_requests_height_and_separates_structure() -> None:
    mod = _load_views_script()
    assert "height_mm" in mod.STRUCTURE_PROMPT
    assert "outline_points" not in mod.CLASSIFY_PROMPT
    assert "outline_points" in mod.STRUCTURE_PROMPT
    assert "thin edge" in mod.CLASSIFY_PROMPT.lower()
    assert "two images" not in mod.SIDE_VERIFY_PROMPT.lower()
    assert "Image 1" in mod.SIDE_VERIFY_PROMPT and "Image 2" in mod.SIDE_VERIFY_PROMPT


def test_structure_call_runs_for_project_known_plan_views() -> None:
    """project_role=top must trigger structure call even when VLM says front."""
    mod = _load_views_script()
    cases = [
        ("top", "front", True),
        ("bottom", "front", True),
        ("", "front", False),
        ("", "top", True),
        ("front", "front", False),
        ("front", "top", False),
    ]
    for project_role, vlm_role, expected in cases:
        assert mod.should_run_structure("standard", "structure", project_role, vlm_role) == expected, (
            f"project_role={project_role!r} vlm_role={vlm_role!r}"
        )
    assert mod.should_run_structure("standard", "classify", "", "front") is True
    assert mod.should_run_structure("full", "full", "", "front") is True
