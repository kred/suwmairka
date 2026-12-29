"""Pure helper tests for UI-independent state helpers."""

from __future__ import annotations

from pcbrebuild.qtapp.state import HoleDraft, clamp, dist, fmt


def test_helpers_and_hole_draft_payload() -> None:
    assert clamp(5.0, 0.0, 1.0) == 1.0
    assert dist((0.0, 0.0), (3.0, 4.0)) == 5.0
    assert fmt(2.345, 2) == "2.35"
    h = HoleDraft("H1", 1.234567, 2.345678, 3.0, "manual")
    payload = h.as_payload()
    assert payload == {"id": "H1", "x_mm": 1.234567, "y_mm": 2.345678, "diameter_mm": 3.0}
    assert HoleDraft.from_mapping(payload).source == "detected"
