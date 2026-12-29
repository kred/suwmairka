"""Command-line interface for PCB Rebuild."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .features import HoleParams
from .geometry import CalibrationError
from .models import Measurement
from .outline import BoardDetectionError, parse_points
from .pipeline import load_image_rgb, reconstruct
from .synth import generate_all

_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def parse_measurement_arg(text: str, index: int = 1) -> Measurement:
    """Parse ``[label=]x1,y1,x2,y2,length_mm``."""
    raw = text.strip()
    label = f"M{index}"
    if "=" in raw:
        prefix, raw = raw.split("=", 1)
        if prefix.strip():
            label = prefix.strip()
    elif ":" in raw and not _NUMBER_RE.match(raw.strip()):
        prefix, raw = raw.split(":", 1)
        if prefix.strip():
            label = prefix.strip()
    values = [float(v) for v in _NUMBER_RE.findall(raw)]
    if len(values) != 5:
        raise ValueError(
            f"could not parse measurement {text!r}; expected [label=]x1,y1,x2,y2,length_mm "
            "(for example 'width=229.4,308.3,1193.6,154.0,100')"
        )
    x1, y1, x2, y2, length = values
    if length <= 0:
        raise ValueError(f"measurement {label!r} length must be positive")
    return Measurement(label=label, p1=(x1, y1), p2=(x2, y2), length_mm=length)


def _load_spec(spec_path: Path) -> tuple[Path, dict[str, Any]]:
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read spec file {spec_path}: {exc}") from exc
    if not isinstance(spec, dict) or not spec.get("image"):
        raise ValueError("spec file must be a JSON object with an 'image' field")
    base = spec_path.parent
    image = Path(str(spec["image"]))
    if not image.is_absolute():
        image = (base / image).resolve()
    return image, spec


def _measurements_from_spec(spec: dict[str, Any]) -> list[Measurement]:
    entries = spec.get("measurements")
    if not isinstance(entries, list):
        raise ValueError("spec 'measurements' must be a list")
    out = []
    for i, m in enumerate(entries, start=1):
        try:
            p1, p2 = m["p1"], m["p2"]
            out.append(
                Measurement(
                    label=str(m.get("label", f"M{i}")),
                    p1=(float(p1[0]), float(p1[1])),
                    p2=(float(p2[0]), float(p2[1])),
                    length_mm=float(m["length_mm"]),
                )
            )
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid measurement #{i} in spec: {exc}") from exc
    return out


def _corners_from_spec(spec: dict[str, Any]) -> np.ndarray | None:
    corners = spec.get("corners_px")
    if corners is None:
        return None
    arr = np.asarray(corners, dtype=np.float64)
    if arr.shape != (4, 2):
        raise ValueError("corners_px must contain four [x, y] points")
    return arr


def _cmd_reconstruct(args: argparse.Namespace) -> int:
    measurements: list[Measurement] = []
    corners = None
    image_path = Path(args.photo).expanduser() if args.photo else None
    options: dict[str, Any] = {}
    if args.spec:
        image_path, spec = _load_spec(Path(args.spec).expanduser())
        measurements.extend(_measurements_from_spec(spec))
        corners = _corners_from_spec(spec)
        options = spec.get("options", {}) or {}
    if args.corners:
        corners = parse_points(args.corners)
    if args.corners_file:
        try:
            data = json.loads(Path(args.corners_file).expanduser().read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not read corners file: {exc}") from exc
        corners = np.asarray(data, dtype=np.float64)
        if corners.shape != (4, 2):
            raise ValueError("corners file must contain four [x, y] pairs")
    if args.measure:
        for i, text in enumerate(args.measure, start=len(measurements) + 1):
            measurements.append(parse_measurement_arg(text, i))
    if image_path is None:
        raise ValueError("provide a photo path or --spec file")
    if not measurements:
        raise ValueError("at least two caliper measurements are required (use --measure, repeatable)")
    if not image_path.exists():
        raise FileNotFoundError(f"photo not found: {image_path}")

    def option_value(cli_value: Any, key: str, default: Any) -> Any:
        return cli_value if cli_value is not None else options.get(key, default)

    image = load_image_rgb(image_path)
    ppm = float(option_value(args.ppm, "px_per_mm", 20.0))
    shape_mode = str(option_value(args.shape_mode, "shape_mode", "auto"))
    if not math.isfinite(ppm) or ppm <= 0:
        raise ValueError("px_per_mm must be a positive finite number")
    if shape_mode not in ("auto", "rectangle", "polygon"):
        raise ValueError("shape mode must be auto, rectangle, or polygon")
    rotate_raw = option_value(args.rotate_deg, "rotate_deg", 0)
    try:
        rotate_deg = int(rotate_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("rotate_deg must be one of 0, 90, 180, 270") from exc
    if rotate_deg not in (0, 90, 180, 270):
        raise ValueError("rotate_deg must be one of 0, 90, 180, 270")
    min_r = float(option_value(args.min_hole_radius_mm, "min_hole_radius_mm", 1.0))
    max_r = float(option_value(args.max_hole_radius_mm, "max_hole_radius_mm", 4.0))
    hough = float(option_value(args.hough_threshold, "hough_threshold", 30.0))
    if not all(math.isfinite(v) for v in (min_r, max_r, hough)) or min_r <= 0 or max_r < min_r or hough <= 0:
        raise ValueError("hole detection ranges/threshold must be positive and min radius must not exceed max radius")
    hole_params = HoleParams(min_radius_mm=min_r, max_radius_mm=max_r, hough_threshold=hough)
    out_dir = Path(args.out).expanduser() if args.out else Path("outputs") / image_path.stem
    result = reconstruct(
        image,
        measurements,
        corners=corners,
        px_per_mm=ppm,
        rotate_deg=rotate_deg,
        shape_mode=shape_mode,
        hole_params=hole_params,
        detect_holes_enabled=not args.no_holes,
        out_dir=out_dir,
    )
    report = result.to_report()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Board: {report['board']['width_mm']:.3f} x {report['board']['height_mm']:.3f} mm")
        print(f"Corners: {report['board']['corners_source']}  |  rectified: {report['board']['rectified_px_per_mm'][0]:.2f} px/mm")
        cal = report["calibration"]
        print(
            f"Calibration: {cal['n_measurements']} measurement(s), RMS {cal['rms_mm']:.4f} mm, "
            f"max |residual| {cal['max_abs_residual_mm']:.4f} mm, condition {cal['condition_number']:.2f}"
        )
        for m, res in zip(report["measurements"], cal["residuals_mm"]):
            print(f"  - {m['label']}: {m['length_mm']:.3f} mm (residual {res:+.3f} mm)")
        edges = report["board"].get("edge_support", [])
        if edges:
            print("Edges: " + ", ".join(f"{e['side'].split()[0]} {e['support'] * 100:.0f}%" for e in edges))
        print(f"Holes: {len(report['holes'])}")
        for h in report["holes"]:
            print(f"  {h['id']}: x={h['x_mm']:.3f}, y={h['y_mm']:.3f} mm, D={h['diameter_mm']:.3f} mm, confidence={h['confidence']:.2f}")
        proc = report.get("image_processing", {})
        if proc:
            geom = proc.get("geometry", {})
            rectq = proc.get("rectangularity", {})
            enh = proc.get("enhancement", {})
            shape = proc.get("shape", {})
            if shape:
                print(
                    f"Shape: {shape.get('outline_kind')} ({shape.get('vertex_count')} vertices, "
                    f"{float(shape.get('area_ratio', 1.0)) * 100:.1f}% of envelope; {shape.get('note')})"
                )
            print(
                f"Preprocess: source rotation {geom.get('source_rotation_applied_deg')}° rectified; "
                f"enhanced sharpness {enh.get('sharpness_laplacian_before')} -> {enh.get('sharpness_laplacian_after')}; "
                f"residual skew {rectq.get('skew_deg')}°"
            )
        for w in report["warnings"]:
            print(f"Warning: {w}")
        print(f"Outputs: {out_dir}/ (outline.svg, board.dxf, report.json, rectified.png, rectified_enhanced.png, rectified_edges.png, analysis_sheet.jpg, straightening_proof.jpg, hole_candidates_sheet.jpg)")
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    summary = generate_all(Path(args.out), args.cases)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_guide(args: argparse.Namespace) -> int:
    from .guide import analyze_guide, write_guide

    image_path = Path(args.photo).expanduser()
    if not image_path.exists():
        raise FileNotFoundError(f"photo not found: {image_path}")
    image = load_image_rgb(image_path)
    corners = parse_points(args.corners) if args.corners else None
    guide = analyze_guide(image, corners)
    out_dir = Path(args.out).expanduser() if args.out else Path("outputs/guide") / image_path.stem
    files = write_guide(image, guide, out_dir)
    if args.json:
        print(json.dumps({"guide": guide, "files": files}, indent=2))
    else:
        b = guide["board"]; q = guide["quality"]
        if b.get("found"):
            print(f"Board: {b['source']} — covers {b['coverage'] * 100:.1f}% of frame, longest edge {b['longest_edge_px']:.0f} px, perspective ratio {b['perspective_ratio']:.2f}")
            print("Edge support: " + ", ".join(f"{e['side'].split()[0]} {e['support'] * 100:.0f}%" for e in guide["edge_support"]))
            print("Suggested spans:")
            for s in guide["suggested_spans"]:
                print(f"  - [{s['role']}] {s['label']}: ({s['p1'][0]:.1f},{s['p1'][1]:.1f}) -> ({s['p2'][0]:.1f},{s['p2'][1]:.1f}) | {s['instruction']}")
        else:
            print("Board outline: not found automatically")
        print(f"Image quality: sharpness {q['sharpness_laplacian_var']:.1f}, clipped highlights {q['highlight_clipped_fraction'] * 100:.1f}%, dark pixels {q['dark_pixel_fraction'] * 100:.1f}%")
        print("Advice:")
        for a in guide["advice"]:
            print(f"  - [{a['severity']}] {a['message']}")
        print(f"Outputs: {files['guide']}, {files['overlay']}, {files['endpoints']}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from .benchmark import run_benchmark

    result = run_benchmark(Path(args.out), cases=args.cases, ppm=args.ppm, include_real=not getattr(args, "no_real", False))
    print(json.dumps(result["summary"], indent=2))
    if result["summary"].get("acceptance_passed") is not True:
        return 1
    return 0


def _project_root() -> Path:
    """Repository root for source checkouts (src/pcbrebuild/cli.py -> root)."""
    return Path(__file__).resolve().parents[2]


def _desktop_artifact(root: Path) -> Path:
    if sys.platform == "darwin":
        return root / "dist" / "PCB Rebuild.app"
    if sys.platform.startswith("win"):
        return root / "dist" / "PCB Rebuild" / "PCB Rebuild.exe"
    return root / "dist" / "PCB Rebuild" / "PCB Rebuild"


def _desktop_main(argv: list[str] | None = None) -> int:
    try:
        from .qtapp.app import main as desktop_main
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("PySide6"):
            raise ValueError("PySide6 is not installed; install the desktop extra: pip install -e '.[desktop]'") from exc
        raise
    return int(desktop_main(argv))


def _cmd_app(args: argparse.Namespace) -> int:
    """Open the native PySide6 desktop app (portable Qt widgets)."""
    root = _project_root()
    smoke = getattr(args, "smoke", None)
    if smoke:
        return _desktop_main(["--smoke", str(smoke)])
    if args.build:
        script = root / "scripts" / "build_desktop_app.py"
        if not script.is_file():
            raise FileNotFoundError(f"desktop app build script not found: {script}")
        completed = subprocess.run([sys.executable, str(script)], cwd=str(root))
        if completed.returncode != 0:
            raise ValueError(f"desktop app build failed with exit code {completed.returncode}")
        target = _desktop_artifact(root)
        if not target.exists():
            raise FileNotFoundError(f"built desktop app not found at {target}")
        if sys.platform == "darwin":
            completed = subprocess.run(["open", str(target)])
            if completed.returncode != 0:
                raise ValueError(f"could not open {target}")
        else:
            subprocess.Popen([str(target)])
        print(f"Opened {target}")
        return 0
    # Launch the Qt app directly from the current environment.
    return _desktop_main([])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pcbrebuild", description="Reconstruct calibrated PCB geometry from a photo and caliper measurements.")
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("reconstruct", help="Reconstruct board outline and holes from a photo")
    rec.add_argument("photo", nargs="?", help="Input photo (JPEG/PNG); optional when --spec is used")
    rec.add_argument("--measure", "-m", action="append", help="Measurement: [label=]x1,y1,x2,y2,length_mm (repeat for each caliper reading)")
    rec.add_argument("--spec", help="JSON manifest with image, measurements, optional corners_px and options")
    rec.add_argument("--corners", help="Manual corners 'x1,y1; x2,y2; x3,y3; x4,y4' (TL, TR, BR, BL photo pixels)")
    rec.add_argument("--corners-file", help="JSON file with four [x, y] corner pairs")
    rec.add_argument("--out", "-o", default=None, help="Output directory (default: outputs/<photo stem>)")
    rec.add_argument("--ppm", type=float, default=None, help="Rectification output resolution in pixels/mm (default 20)")
    rec.add_argument("--rotate", dest="rotate_deg", type=int, choices=[0, 90, 180, 270], default=None, help="Clockwise quarter-turn of the rectified output frame (default 0)")
    rec.add_argument("--shape", dest="shape_mode", choices=["auto", "rectangle", "polygon"], default=None, help="Board outline: auto-trace real green-PCB shape when non-rectangular (default), rectangle envelope, or request polygon tracing")
    rec.add_argument("--min-hole-radius-mm", type=float, default=None, help="Smallest hole radius to detect (default 1.0)")
    rec.add_argument("--max-hole-radius-mm", type=float, default=None, help="Largest hole radius to detect (default 4.0)")
    rec.add_argument("--hough-threshold", type=float, default=None, help="Hough accumulator threshold (default 30)")
    rec.add_argument("--no-holes", action="store_true", help="Skip hole detection and export the outline only")
    rec.add_argument("--json", action="store_true", help="Print the full JSON report instead of a summary")
    rec.set_defaults(func=_cmd_reconstruct)

    guide = sub.add_parser("guide", help="Measurement guide: capture checks, edge evidence, suggested caliper spans + zoomed endpoints")
    guide.add_argument("photo", help="Input photo (JPEG/PNG/...)")
    guide.add_argument("--out", "-o", default=None, help="Output directory (default: outputs/guide/<photo stem>)")
    guide.add_argument("--corners", help="Optional manual corners 'x1,y1; x2,y2; x3,y3; x4,y4' (TL, TR, BR, BL)")
    guide.add_argument("--json", action="store_true", help="Print the full guide JSON")
    guide.set_defaults(func=_cmd_guide)

    syn = sub.add_parser("synth", help="Generate synthetic PCB photos with exact ground truth")
    syn.add_argument("--out", default="outputs/synth", help="Output directory")
    syn.add_argument("--cases", nargs="*", default=None, help="Case names (default: all)")
    syn.set_defaults(func=_cmd_synth)

    bench = sub.add_parser("benchmark", help="Run the synthetic accuracy benchmark with acceptance gates")
    bench.add_argument("--out", default="outputs/benchmark", help="Benchmark output directory")
    bench.add_argument("--cases", nargs="*", default=None, help="Case names (default: all)")
    bench.add_argument("--ppm", type=float, default=20.0, help="Rectification output resolution (px/mm; hole detection stays at canonical 10 px/mm)")
    bench.add_argument("--no-real", action="store_true", help="Skip the real-photo validation fixture checks")
    bench.set_defaults(func=_cmd_benchmark)

    native = sub.add_parser("app", help="Open the native PySide6 desktop app (portable Qt widgets)")
    native.add_argument("--build", action="store_true", help="Build a standalone app bundle for this OS with PyInstaller, then open it")
    native.add_argument("--smoke", default=None, metavar="DIR", help=argparse.SUPPRESS)
    native.set_defaults(func=_cmd_app)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (CalibrationError, BoardDetectionError, ValueError, FileNotFoundError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
