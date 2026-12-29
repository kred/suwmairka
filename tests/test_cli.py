from __future__ import annotations

import json
from pathlib import Path

import pytest

from pcbrebuild.cli import main, parse_measurement_arg


def test_parse_measurement_arg_variants() -> None:
    m = parse_measurement_arg("width=229.4,308.3,1193.6,154.0,100")
    assert m.label == "width" and m.length_mm == 100.0 and m.p1 == (229.4, 308.3) and m.p2 == (1193.6, 154.0)
    m = parse_measurement_arg("height: 10, 20, 30, 40, 55.5")
    assert m.label == "height" and m.length_mm == 55.5
    m = parse_measurement_arg("1,2,3,4,5", index=3)
    assert m.label == "M3"
    with pytest.raises(ValueError):
        parse_measurement_arg("10,20,30,40")


def test_cli_reconstruct_writes_artifacts(standard_dir: Path, standard_truth: dict, tmp_path: Path, capsys) -> None:
    out = tmp_path / "cli_out"
    argv = ["reconstruct", str(standard_dir / "photo.jpg"), "--out", str(out)]
    for m in standard_truth["measurements"]:
        argv += ["--measure", f"{m['label']}={m['p1'][0]},{m['p1'][1]},{m['p2'][0]},{m['p2'][1]},{m['length_mm']}"]
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert "Board: 100." in text and "x 65." in text
    assert "Holes: 6" in text
    for name in ("outline.svg", "board.dxf", "report.json", "rectified.png"):
        assert (out / name).is_file()
    report = json.loads((out / "report.json").read_text())
    assert len(report["holes"]) == 6


def test_cli_json_mode_and_spec_file(standard_dir: Path, standard_truth: dict, tmp_path: Path, capsys) -> None:
    spec = {
        "image": str(standard_dir / "photo.jpg"),
        "measurements": standard_truth["measurements"],
        "options": {"px_per_mm": 8.0},
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    assert main(["reconstruct", "--spec", str(spec_path), "--out", str(tmp_path / "o"), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["board"]["width_mm"] == pytest.approx(100.0, rel=0.005)
    assert report["board"]["rectified_px_per_mm"][0] == pytest.approx(8.0, abs=0.05)


def test_cli_reports_clear_error_for_one_measurement(standard_dir: Path, standard_truth: dict, tmp_path: Path, capsys) -> None:
    m = standard_truth["measurements"][0]
    code = main([
        "reconstruct", str(standard_dir / "photo.jpg"), "--out", str(tmp_path / "none"),
        "--measure", f"{m['p1'][0]},{m['p1'][1]},{m['p2'][0]},{m['p2'][1]},{m['length_mm']}",
    ])
    assert code == 2
    err = capsys.readouterr().err
    assert "at least two" in err
    assert not (tmp_path / "none").exists()


def test_cli_missing_photo_is_exit_2(tmp_path: Path, capsys) -> None:
    assert main(["reconstruct", str(tmp_path / "nope.jpg"), "--measure", "1,2,3,4,5", "--measure", "1,2,3,5,6"]) == 2
    assert "photo not found" in capsys.readouterr().err


def test_cli_no_holes_and_manual_corners(standard_dir: Path, standard_truth: dict, tmp_path: Path, capsys) -> None:
    corners = ";".join(f"{x},{y}" for x, y in standard_truth["corners_px"])
    argv = ["reconstruct", str(standard_dir / "photo.jpg"), "--out", str(tmp_path / "nh"), "--corners", corners, "--no-holes"]
    for m in standard_truth["measurements"]:
        argv += ["--measure", f"{m['p1'][0]},{m['p1'][1]},{m['p2'][0]},{m['p2'][1]},{m['length_mm']}"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "Holes: 0" in out and "Corners: manual" in out


def test_cli_guide_writes_overlay_and_endpoints(standard_dir: Path, standard_truth: dict, tmp_path: Path, capsys) -> None:
    out = tmp_path / "guide"
    assert main(["guide", str(standard_dir / "photo.jpg"), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Board: auto" in text and "Suggested spans:" in text and "Edge A (TL" in text and "Edge B (TL" in text
    for name in ("guide.json", "guide_overlay.jpg", "guide_endpoints.jpg"):
        assert (out / name).is_file(), name
    data = json.loads((out / "guide.json").read_text())
    assert data["schema"] == "pcbrebuild.measurement_guide.v1"
    required = [s for s in data["suggested_spans"] if s["role"] == "required"]
    assert len(required) == 2
    # Manual corners via the CLI flag override auto detection.
    corners = ";".join(f"{x},{y}" for x, y in standard_truth["corners_px"])
    out2 = tmp_path / "guide_manual"
    assert main(["guide", str(standard_dir / "photo.jpg"), "--out", str(out2), "--corners", corners, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["guide"]["board"]["source"] == "manual"
    assert payload["files"]["overlay"].endswith("guide_overlay.jpg")
    assert main(["guide", str(tmp_path / "missing.jpg"), "--out", str(tmp_path / "x")]) == 2


def test_cli_benchmark_single_case(tmp_path: Path, capsys) -> None:
    assert main(["benchmark", "--out", str(tmp_path / "bench"), "--cases", "standard_100x65"]) == 0
    result = json.loads((tmp_path / "bench" / "benchmark.json").read_text())
    assert result["summary"]["acceptance_passed"] is True
    assert result["summary"]["total_truth_holes"] == 6
    assert (tmp_path / "bench" / "report.md").is_file()


def test_cli_spec_options_apply_rotate_and_reject_malformed_spec(standard_dir: Path, standard_truth: dict, tmp_path: Path, capsys) -> None:
    spec = {
        "image": str(standard_dir / "photo.jpg"),
        "measurements": standard_truth["measurements"],
        "options": {"px_per_mm": 8.0, "rotate_deg": 90},
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    assert main(["reconstruct", "--spec", str(spec_path), "--out", str(tmp_path / "o"), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["image_processing"]["geometry"]["output_quarter_turn_deg"] == 90

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"measurements": []}))
    assert main(["reconstruct", "--spec", str(bad), "--out", str(tmp_path / "badout")]) == 2
    assert "spec" in capsys.readouterr().err.lower()
