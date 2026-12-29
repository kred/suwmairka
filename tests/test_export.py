from __future__ import annotations

import xml.etree.ElementTree as ET

import ezdxf
import numpy as np
import pytest

from pcbrebuild.export import export_dxf, export_svg, render_proposal_svg
from pcbrebuild.models import Board, Calibration, Hole, Measurement, Reconstruction

SVG_NS = "{http://www.w3.org/2000/svg}"


def _sample_report() -> dict:
    cal = Calibration(
        width_mm=100.0,
        height_mm=65.0,
        residuals_mm=[0.0, 0.0],
        rms_mm=0.0,
        max_abs_residual_mm=0.0,
        condition_number=1.0,
        rank_indicator=1.0,
        n_measurements=2,
    )
    holes = [
        Hole("H1", 5.25, 5.0, 3.2, 0.99),
        Hole("H2", 94.5, 60.25, 2.0, 0.95),
    ]
    board = Board(100.0, 65.0, [(0, 0), (1, 0), (1, 1), (0, 1)], "manual", (10.0, 10.0))
    ms = [Measurement("w", (0, 0), (1, 0), 100.0), Measurement("h", (0, 0), (0, 1), 65.0)]
    return Reconstruction(board=board, holes=holes, measurements=ms, calibration=cal, warnings=[]).to_report()


def test_svg_has_mm_page_layers_and_circle_geometry(tmp_path) -> None:
    path = export_svg(_sample_report(), tmp_path / "outline.svg")
    root = ET.parse(path).getroot()
    assert root.tag == f"{SVG_NS}svg"
    assert root.attrib["width"] == "100mm"
    assert root.attrib["height"] == "65mm"
    assert root.attrib["viewBox"] == "0 0 100 65"
    groups = {g.attrib["id"]: g for g in root.findall(f"{SVG_NS}g")}
    assert set(groups) == {"BOARD_OUTLINE", "HOLES"}
    rect = groups["BOARD_OUTLINE"].find(f"{SVG_NS}rect")
    assert rect is not None
    assert (float(rect.attrib["width"]), float(rect.attrib["height"])) == (100.0, 65.0)
    circles = groups["HOLES"].findall(f"{SVG_NS}circle")
    assert [(c.attrib["id"], float(c.attrib["cx"]), float(c.attrib["cy"]), float(c.attrib["r"])) for c in circles] == [
        ("H1", 5.25, 5.0, 1.6),
        ("H2", 94.5, 60.25, 1.0),
    ]
    assert "Verify before fabrication" in root.find(f"{SVG_NS}desc").text  # type: ignore[union-attr]


def test_dxf_units_layers_and_y_up_mapping(tmp_path) -> None:
    path = export_dxf(_sample_report(), tmp_path / "board.dxf")
    doc = ezdxf.readfile(path)
    assert doc.header["$INSUNITS"] == 4
    assert doc.units == ezdxf.units.MM
    msp = doc.modelspace()
    lines = list(msp.query("LWPOLYLINE"))
    assert len(lines) == 1 and lines[0].closed
    assert lines[0].dxf.layer == "BOARD_OUTLINE"
    pts = [(p[0], p[1]) for p in lines[0].get_points()]
    assert sorted(pts) == sorted([(0.0, 0.0), (0.0, 65.0), (100.0, 0.0), (100.0, 65.0)])
    circles = sorted(msp.query("CIRCLE"), key=lambda c: c.dxf.center.x)
    assert len(circles) == 2
    # Board (x, y_down) -> DXF (x, H - y_down)
    assert np.allclose([circles[0].dxf.center.x, circles[0].dxf.center.y, circles[0].dxf.radius], [5.25, 60.0, 1.6])
    assert np.allclose([circles[1].dxf.center.x, circles[1].dxf.center.y, circles[1].dxf.radius], [94.5, 4.75, 1.0])
    assert all(c.dxf.layer == "HOLES" for c in circles)


def test_dxf_optional_labels_layer(tmp_path) -> None:
    doc = ezdxf.readfile(export_dxf(_sample_report(), tmp_path / "labeled.dxf", include_labels=True))
    texts = list(doc.modelspace().query("TEXT"))
    assert len(texts) == 2
    assert all(t.dxf.layer == "HOLE_LABELS" for t in texts)
    assert "H1 D3.20" in [t.dxf.text for t in texts]


def test_export_handles_zero_holes(tmp_path) -> None:
    report = _sample_report()
    report["holes"] = []
    svg = ET.parse(export_svg(report, tmp_path / "none.svg")).getroot()
    assert len(svg.find(f"{SVG_NS}g[@id='HOLES']").findall(f"{SVG_NS}circle")) == 0  # type: ignore[union-attr]
    doc = ezdxf.readfile(export_dxf(report, tmp_path / "none.dxf"))
    assert len(list(doc.modelspace().query("CIRCLE"))) == 0
    assert len(list(doc.modelspace().query("LWPOLYLINE"))) == 1


def test_proposal_preview_svg_is_human_readable(tmp_path) -> None:
    path = render_proposal_svg(_sample_report(), tmp_path / "proposal_preview.svg")
    root = ET.parse(path).getroot()
    assert root.tag == f"{SVG_NS}svg"
    assert root.attrib["viewBox"].startswith("-")
    text = path.read_text()
    assert "Proposed PCB" in text and "width 100 mm" in text and "height 65 mm" in text
    assert 'id="proposed-board"' in text
    assert 'id="hole-H1"' in text and 'id="hole-H2"' in text
    assert "H1  Ø3.20" in text and "H2  Ø2.00" in text
    # Empty hole list still renders a valid proposal rectangle.
    report = _sample_report(); report["holes"] = []
    empty = render_proposal_svg(report, tmp_path / "empty.svg").read_text()
    assert "0 hole(s)" in empty and 'id="hole-' not in empty


def test_polygon_outline_exports_and_proposal_preview(tmp_path) -> None:
    report = _sample_report()
    outline = [[5.0, 0.0], [95.0, 0.0], [100.0, 10.0], [100.0, 65.0], [0.0, 65.0], [0.0, 8.0]]
    report["board"].update({
        "outline_kind": "polygon", "outline_source": "auto_green_mask", "outline_mm": outline,
        "outline_area_mm2": 5915.0, "outline_area_ratio": 0.91,
    })
    svg = ET.parse(export_svg(report, tmp_path / "poly.svg")).getroot()
    group = svg.find(f"{SVG_NS}g[@id='BOARD_OUTLINE']")
    poly = group.find(f"{SVG_NS}polygon")
    assert poly is not None and group.find(f"{SVG_NS}rect") is None
    pts = [[float(v) for v in pair.split(",")] for pair in poly.attrib["points"].split()]
    assert pts == outline
    doc = ezdxf.readfile(export_dxf(report, tmp_path / "poly.dxf"))
    lines = list(doc.modelspace().query("LWPOLYLINE"))
    assert len(lines) == 1 and lines[0].closed
    dxf_pts = [(p[0], p[1]) for p in lines[0].get_points()]
    assert sorted(dxf_pts) == sorted([(x, 65.0 - y) for x, y in outline])
    preview = render_proposal_svg(report, tmp_path / "proposal.svg").read_text()
    assert '<polygon id="proposed-board"' in preview
    assert "traced real shape · 6 points · 91.0% of rectangle" in preview
    assert "H1  Ø3.20" in preview
