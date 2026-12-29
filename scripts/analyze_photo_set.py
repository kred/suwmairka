#!/usr/bin/env python3
"""Classify a multi-angle board photo set and reconstruct top-down plan views.

Plan views (green PCB silhouette inside the frame) are auto-aligned and
reconstructed with the supplied envelope dimensions, producing detected part
planes plus an overlay sheet. Side/edge views are classified as
"profile/edge" and excluded from plan corner detection so they can inform
height review without affecting the 2D calibration.

Example:
  .venv/bin/python scripts/analyze_photo_set.py \
    --out .tmp/photo_set --width 55 --height 18 photos/*.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageDraw

from pcbrebuild.models import Measurement
from pcbrebuild.outline import BoardDetectionError, detect_board_quad
from pcbrebuild.pipeline import load_image_rgb, reconstruct


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--out", default=".tmp/photo_set")
    ap.add_argument("--width", type=float, default=55.0)
    ap.add_argument("--height", type=float, default=18.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"board_mm": [args.width, args.height], "photos": []}
    for raw in args.photos:
        path = Path(raw)
        entry = {"photo": path.name, "role": "profile/edge"}
        try:
            img = load_image_rgb(path)
            quad = detect_board_quad(img)
        except BoardDetectionError as exc:
            entry["reason"] = str(exc)
            summary["photos"].append(entry)
            continue
        entry["role"] = "plan"
        entry["quad_px"] = [[round(float(x), 1), round(float(y), 1)] for x, y in quad]
        ms = [
            Measurement("width", tuple(quad[0]), tuple(quad[1]), args.width),
            Measurement("height", tuple(quad[0]), tuple(quad[3]), args.height),
        ]
        work = out / path.stem
        rec = reconstruct(img, ms, corners=quad, out_dir=work)
        report = rec.to_report()
        board = report["board"]
        entry.update(
            {
                "outline_kind": board.get("outline_kind"),
                "outline_points": len(board.get("outline_mm") or []),
                "outline_area_ratio": board.get("outline_area_ratio"),
                "holes": len(report.get("holes") or []),
                "hole_candidates": len(report.get("hole_candidates") or []),
                "planes": [
                    {
                        "id": p["id"], "kind": p["kind"], "label": p["label"],
                        "box_mm": [p["x_mm"], p["y_mm"], p["w_mm"], p["h_mm"]],
                        "height_mm": p["height_mm"],
                    }
                    for p in report.get("planes") or []
                ],
                "rectified": str(work / "rectified_enhanced.png"),
                "obj": str(work / "enclosure.obj"),
            }
        )
        # Overlay detected planes on the rectified image for quick review.
        sx, sy = (float(v) for v in board["rectified_px_per_mm"])
        vis = Image.open(work / "rectified_enhanced.png").convert("RGB")
        draw = ImageDraw.Draw(vis)
        for p in report.get("planes") or []:
            x0, y0 = p["x_mm"] * sx, p["y_mm"] * sy
            x1, y1 = x0 + p["w_mm"] * sx, y0 + p["h_mm"] * sy
            draw.rectangle([x0, y0, x1, y1], outline=(255, 120, 0), width=4)
            draw.text((x0 + 4, y0 + 4), f'{p["id"]} {p["label"]} H{p["height_mm"]:g}', fill=(255, 255, 0))
        sheet = work / "planes_overlay.jpg"
        vis.save(sheet, quality=90)
        entry["planes_overlay"] = str(sheet)
        summary["photos"].append(entry)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
