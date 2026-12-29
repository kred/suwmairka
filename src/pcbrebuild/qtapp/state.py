"""Small UI-independent helpers shared by the Qt canvases and editor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def fmt(value: Any, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


@dataclass
class HoleDraft:
    id: str
    x_mm: float
    y_mm: float
    diameter_mm: float
    source: str = "detected"

    @classmethod
    def from_mapping(cls, item: Any) -> "HoleDraft":
        if isinstance(item, HoleDraft):
            return HoleDraft(item.id, item.x_mm, item.y_mm, item.diameter_mm, item.source)
        return cls(
            id=str(item["id"]),
            x_mm=float(item["x_mm"]),
            y_mm=float(item["y_mm"]),
            diameter_mm=float(item["diameter_mm"]),
            source=str(item.get("source") or "detected"),
        )

    def as_payload(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "x_mm": round(float(self.x_mm), 6),
            "y_mm": round(float(self.y_mm), 6),
            "diameter_mm": round(float(self.diameter_mm), 6),
        }
