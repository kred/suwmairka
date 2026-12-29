"""Core data structures for the reconstruction pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

Point = tuple[float, float]


@dataclass
class Measurement:
    """A distance the user measured with calipers and drew on the photo."""

    label: str
    p1: Point
    p2: Point
    length_mm: float

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "p1": list(self.p1), "p2": list(self.p2), "length_mm": self.length_mm}


@dataclass
class Calibration:
    width_mm: float
    height_mm: float
    residuals_mm: list[float]
    rms_mm: float
    max_abs_residual_mm: float
    condition_number: float
    rank_indicator: float
    n_measurements: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Hole:
    id: str
    x_mm: float
    y_mm: float
    diameter_mm: float
    confidence: float
    source: str = "hough+radial"
    kind: str = "hole"
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def radius_mm(self) -> float:
        return self.diameter_mm / 2.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Board:
    width_mm: float
    height_mm: float
    corners_px: list[Point]
    corners_source: str
    rectified_px_per_mm: tuple[float, float]
    edge_support: list[dict[str, Any]] = field(default_factory=list)
    outline_mm: list[list[float]] = field(default_factory=list)
    outline_kind: str = "rectangle"
    outline_source: str = "envelope"
    outline_area_mm2: float | None = None
    outline_area_ratio: float | None = None


@dataclass
class Reconstruction:
    board: Board
    holes: list[Hole]
    measurements: list[Measurement]
    calibration: Calibration
    warnings: list[str] = field(default_factory=list)
    pipeline_version: str = "0.1.0"
    hole_candidates: list[dict[str, Any]] = field(default_factory=list)
    image_processing: dict[str, Any] = field(default_factory=dict)
    planes: list[dict[str, Any]] = field(default_factory=list)
    board_thickness_mm: float = 1.6

    def to_report(self) -> dict[str, Any]:
        candidates = [dict(c) for c in self.hole_candidates] if self.hole_candidates else [
            dict(h.to_dict(), accepted=True) for h in self.holes
        ]
        for cand in candidates:
            cand.setdefault("accepted", True)
        W, H = float(self.board.width_mm), float(self.board.height_mm)
        outline = self.board.outline_mm or [[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]]
        if self.board.outline_area_mm2 is None:
            x = np.asarray([p[0] for p in outline], dtype=np.float64)
            y = np.asarray([p[1] for p in outline], dtype=np.float64)
            area = abs(0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) if len(outline) >= 3 else W * H
        else:
            area = float(self.board.outline_area_mm2)
        area_ratio = self.board.outline_area_ratio if self.board.outline_area_ratio is not None else area / max(1e-9, W * H)
        report: dict[str, Any] = {
            "pipeline_version": self.pipeline_version,
            "board": {
                "width_mm": self.board.width_mm,
                "height_mm": self.board.height_mm,
                "corners_px": [list(p) for p in self.board.corners_px],
                "corners_source": self.board.corners_source,
                "rectified_px_per_mm": list(self.board.rectified_px_per_mm),
                "coordinate_frame": "origin at board top-left (TL); x right, y down; millimetres",
                "outline_kind": self.board.outline_kind,
                "outline_source": self.board.outline_source,
                "outline_mm": [[float(x), float(y)] for x, y in outline],
                "outline_area_mm2": round(area, 3),
                "outline_area_ratio": round(float(area_ratio), 4),
                "edge_support": self.board.edge_support,
            },
            "calibration": self.calibration.to_dict(),
            "measurements": [m.to_dict() for m in self.measurements],
            "holes": [h.to_dict() for h in self.holes],
            "hole_candidates": candidates,
            "hole_review": {
                "accepted": len(self.holes),
                "rejected": max(0, len(candidates) - len(self.holes)),
                "total": len(candidates),
            },
            "warnings": self.warnings,
            "board_thickness_mm": float(self.board_thickness_mm),
            "z_reference": "board top surface z=0, +z up; PCB slab extends to -board_thickness_mm",
            "planes": [dict(p) for p in self.planes],
        }
        if self.image_processing:
            report["image_processing"] = self.image_processing
        return report
