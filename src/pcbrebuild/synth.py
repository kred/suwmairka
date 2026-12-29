"""Generate synthetic top-down PCB photographs with exact ground truth.

The generator exists so the reconstruction pipeline can be measured against a
known answer.  It renders an orthographic board, projects it through a
perspective camera-like transform, composites it onto a textured table with a
shadow, and writes ``truth.json`` in board millimetres.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

RENDER_PX_PER_MM = 12.0


@dataclass
class SynthCase:
    name: str
    width_mm: float
    height_mm: float
    seed: int
    canvas: tuple[int, int] = (1600, 1100)
    tilt_deg: float = 20.0
    yaw_deg: float = 8.0
    roll_deg: float = -10.0
    board_fill: float = 0.72
    background: str = "beige"
    light_interior: bool = False
    noise_sigma: float = 2.2
    blur_sigma: float = 0.45
    jpeg_quality: int = 93
    mount_radius_mm: float = 1.6
    extra_holes: list[tuple[float, float, float]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Camera-like projection of the board plane
# ---------------------------------------------------------------------------


def _rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rot_z @ rot_y @ rot_x


def project_board(
    width_mm: float,
    height_mm: float,
    canvas: tuple[int, int],
    tilt_deg: float,
    yaw_deg: float,
    roll_deg: float,
    fill: float,
) -> np.ndarray:
    """Return image-pixel coordinates of TL, TR, BR, BL after a 3D tilt."""
    w_px, h_px = canvas
    local = np.array(
        [
            [-width_mm / 2, -height_mm / 2, 0.0],
            [width_mm / 2, -height_mm / 2, 0.0],
            [width_mm / 2, height_mm / 2, 0.0],
            [-width_mm / 2, height_mm / 2, 0.0],
        ]
    )
    rot = _rotation(math.radians(tilt_deg), math.radians(yaw_deg), math.radians(roll_deg))
    pts = local @ rot.T
    depth = 2.6 * max(width_mm, height_mm)
    focal = depth * 1.15
    z_cam = depth - pts[:, 2]
    if np.any(z_cam <= 1.0):
        raise ValueError("camera is inside the board plane")
    proj = np.column_stack([focal * pts[:, 0] / z_cam, focal * pts[:, 1] / z_cam])
    bbox = np.ptp(proj, axis=0)
    scale = fill * min(w_px / bbox[0], h_px / bbox[1])
    proj = proj * scale
    # centre the projected bounding box on the canvas, with a tiny deterministic offset
    cx = 0.5 * (proj[:, 0].min() + proj[:, 0].max())
    cy = 0.5 * (proj[:, 1].min() + proj[:, 1].max())
    proj[:, 0] += w_px / 2 - cx
    proj[:, 1] += h_px / 2 - cy
    return proj.astype(np.float64)


# ---------------------------------------------------------------------------
# Board texture rendering
# ---------------------------------------------------------------------------


def _mm_to_px(points: np.ndarray | list[tuple[float, float]], ppm: float) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    return np.round(arr * ppm).astype(np.int32)


def _draw_text(
    img: np.ndarray,
    text: str,
    org_mm: tuple[float, float],
    ppm: float,
    size_mm: float = 1.8,
    color: tuple[int, int, int] = (232, 232, 222),
) -> None:
    scale = size_mm * ppm / 30.0
    org = (int(org_mm[0] * ppm), int(org_mm[1] * ppm))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _table_background(width: int, height: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    palettes = {
        "beige": (186, 176, 158),
        "dark": (58, 62, 68),
        "warm": (152, 132, 112),
        "grey": (150, 152, 154),
    }
    base = np.array(palettes.get(kind, palettes["beige"]), dtype=np.float32)
    low = cv2.resize(
        rng.normal(0, 1, (12, 16)).astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    low = cv2.GaussianBlur(low, (0, 0), 12)
    low = low / (low.std() + 1e-6)
    fine = rng.normal(0, 1, (height, width)).astype(np.float32)
    # faint directional grain
    xx = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    yy = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
    grain = 4.0 * np.sin(9.0 * yy + 2.0 * low) + 2.0 * np.cos(17.0 * yy + 3.5 * xx)
    tex = base[None, None, :] + (low * 8.0 + fine * 2.8 + grain)[..., None]
    # Slight vignette so the table is not perfectly flat.
    vignette = 1.0 - 0.10 * (xx**2 + yy**2)
    tex *= vignette[..., None]
    return np.clip(tex, 0, 255).astype(np.uint8)


def render_board(case: SynthCase) -> tuple[np.ndarray, list[dict[str, float]], list[dict[str, Any]]]:
    """Render an orthographic PCB texture and return holes + their truth.

    Drawing happens at 2x supersampling so circle centres, radii and text are
    anti-aliased accurately at the final 12 px/mm texture resolution.
    """
    out_ppm = RENDER_PX_PER_MM
    ppm = 2.0 * out_ppm
    w_mm, h_mm = case.width_mm, case.height_mm
    w_px, h_px = int(round(w_mm * ppm)), int(round(h_mm * ppm))
    rng = np.random.default_rng(case.seed)

    # --- solder mask base with soft lighting variation ---------------------
    yy, xx = np.mgrid[0:h_px, 0:w_px].astype(np.float32)
    base_rgb = np.array([26, 112, 76], dtype=np.float32) * np.array([0.95, 0.98, 0.92])
    grad = 1.0 + 0.07 * (0.5 - yy / h_px) + 0.04 * (0.5 - xx / w_px)
    mottling = cv2.resize(
        rng.normal(0, 1, (max(2, int(h_mm / 7)), max(2, int(w_mm / 7)))).astype(np.float32),
        (w_px, h_px),
        interpolation=cv2.INTER_CUBIC,
    )
    img = base_rgb[None, None, :] * grad[..., None] + mottling[..., None] * 3.0
    # faint woven-glass texture
    img += (np.sin(xx * 1.7) * np.sin(yy * 1.7) * 1.6)[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)

    def P(points: list[tuple[float, float]]) -> np.ndarray:
        return _mm_to_px(points, ppm)

    def line(points: list[tuple[float, float]], color: tuple[int, int, int], width_mm: float) -> None:
        pts = P(points).reshape(-1, 1, 2)
        th = max(1, int(round(width_mm * ppm)))
        cv2.polylines(img, [pts], False, color, th, cv2.LINE_AA)
        for p in (pts[0, 0], pts[-1, 0]):
            cv2.circle(img, (int(p[0]), int(p[1])), max(1, th // 2), color, -1, cv2.LINE_AA)

    def circle(center_mm: tuple[float, float], radius_mm: float, color: tuple[int, int, int], thickness: int = -1) -> None:
        c = (int(round(center_mm[0] * ppm)), int(round(center_mm[1] * ppm)))
        r = int(round(radius_mm * ppm))
        cv2.circle(img, c, r, color, thickness, cv2.LINE_AA)

    def rect(x0: float, y0: float, x1: float, y1: float, color: tuple[int, int, int], thickness: int = -1, radius_px: int = 0) -> None:
        p0 = (int(round(x0 * ppm)), int(round(y0 * ppm)))
        p1 = (int(round(x1 * ppm)), int(round(y1 * ppm)))
        if radius_px > 0 and thickness < 0:
            cv2.rectangle(img, p0, p1, color, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, p0, p1, color, thickness, cv2.LINE_AA)

    copper = (44, 148, 100)
    copper_dark = (30, 108, 78)
    silk = (232, 232, 222)
    gold = (206, 170, 86)
    gold_hi = (232, 202, 120)
    black_ic = (30, 31, 34)
    pin = (185, 188, 190)

    # --- ground pour outline and routed traces ----------------------------
    pour_margin = 3.0
    cv2.rectangle(
        img,
        (int(pour_margin * ppm), int(pour_margin * ppm)),
        (int((w_mm - pour_margin) * ppm), int((h_mm - pour_margin) * ppm)),
        (31, 124, 86),
        1,
        cv2.LINE_AA,
    )
    trace_paths: list[list[tuple[float, float]]] = []
    for i in range(24):
        y0 = 9.0 + i * (h_mm - 18.0) / 23.0
        jitter = float(rng.uniform(-1.2, 1.2))
        x_start = float(rng.uniform(6.0, w_mm * 0.30))
        x_jog = float(rng.uniform(w_mm * 0.33, w_mm * 0.62))
        x_end = float(rng.uniform(w_mm * 0.72, w_mm - 7.0))
        jog = float(rng.uniform(-3.5, 3.5))
        jog = math.copysign(min(abs(jog), h_mm * 0.08), jog)
        path = [
            (x_start, y0 + jitter),
            (x_jog, y0 + jitter),
            (x_jog + abs(jog), y0 + jitter + jog),
            (x_end, y0 + jitter + jog),
        ]
        trace_paths.append(path)
        line(path, copper, 0.32 if i % 3 else 0.48)
    # a few vertical / diagonal buses
    for i in range(6):
        x0 = 8.0 + i * (w_mm - 16.0) / 5.0
        y_start = float(rng.uniform(8.0, h_mm * 0.3))
        y_end = float(rng.uniform(h_mm * 0.65, h_mm - 8.0))
        x_mid = x0 + float(rng.uniform(-5.0, 5.0))
        path = [(x0, y_start), (x0, 0.5 * (y_start + y_end) - 4.0), (x_mid, 0.5 * (y_start + y_end) + 1.0), (x_mid, y_end)]
        line(path, copper_dark, 0.30)
        for px, py in (path[0], path[-1]):
            circle((px, py), 0.55, gold, -1)
            circle((px, py), 0.23, (30, 34, 34), -1)

    # --- IC packages -------------------------------------------------------
    def draw_ic(x: float, y: float, w: float, h: float, label: str, pins_per_side: int = 8) -> None:
        rect(x - 0.5, y - 0.5, x + w + 0.5, y + h + 0.5, (18, 56, 42), -1)
        rect(x, y, x + w, y + h, black_ic, -1)
        rect(x + 0.25, y + 0.25, x + w - 0.25, y + h - 0.25, (45, 47, 52), 1)
        pitch = (w - 1.6) / max(1, pins_per_side - 1)
        for i in range(pins_per_side):
            px = x + 0.8 + i * pitch
            rect(px - 0.16, y - 0.35, px + 0.16, y + 0.4, pin, -1)
            rect(px - 0.16, y + h - 0.4, px + 0.16, y + h + 0.35, pin, -1)
            rect(px - 0.20, y + 0.45, px + 0.20, y + 0.9, (62, 64, 68), -1)
            rect(px - 0.20, y + h - 0.9, px + 0.20, y + h - 0.45, (62, 64, 68), -1)
        circle((x + 0.75, y + 0.75), 0.26, (115, 115, 118), -1)
        _draw_text(img, label, (x + w * 0.18, y + h * 0.62), ppm, size_mm=min(2.2, w / 4.5))

    def draw_passive(x: float, y: float, w: float, h: float, label: str, color: tuple[int, int, int]) -> None:
        rect(x - 0.2, y - 0.2, x + w + 0.2, y + h + 0.2, (35, 120, 84), -1)
        rect(x, y, x + w, y + h, color, -1)
        rect(x, y, x + 0.18 * w, y + h, (190, 192, 196), -1)
        rect(x + 0.82 * w, y, x + w, y + h, (190, 192, 196), -1)
        _draw_text(img, label, (x, y - 0.6), ppm, size_mm=1.2, color=(220, 220, 212))

    def draw_header(x: float, y: float, cols: int, rows: int, label: str) -> None:
        pitch = 2.54
        w = (cols - 1) * pitch + 2.0
        h = (rows - 1) * pitch + 2.0
        rect(x, y, x + w, y + h, (27, 28, 31), -1)
        for r in range(rows):
            for c in range(cols):
                cx = x + 1.0 + c * pitch
                cy = y + 1.0 + r * pitch
                rect(cx - 0.35, cy - 0.35, cx + 0.35, cy + 0.35, gold, -1)
                rect(cx - 0.14, cy - 0.14, cx + 0.14, cy + 0.14, (48, 48, 50), -1)
        _draw_text(img, label, (x, y - 0.7), ppm, size_mm=1.8)

    def draw_usb(x: float, y: float, label: str) -> None:
        w, h = 9.0, 7.5
        rect(x, y, x + w, y + h, (176, 180, 184), -1)
        rect(x + 0.6, y + 0.6, x + w - 0.6, y + h - 0.6, (205, 208, 210), 1)
        rect(x + 2.6, y + 2.2, x + w - 2.6, y + h - 2.2, (110, 114, 116), -1)
        _draw_text(img, label, (x + 0.5, y - 0.7), ppm, size_mm=1.6)

    # Layout is a pure function of board size so any board size looks populated.
    sx, sy = w_mm / 100.0, h_mm / 65.0
    draw_ic(0.30 * w_mm, 0.24 * h_mm, min(18.0 * sx, 26.0), min(16.0 * sy, 20.0), "U1", pins_per_side=8)
    draw_ic(0.66 * w_mm, 0.20 * h_mm, min(10.0 * sx, 16.0), min(10.0 * sy, 13.0), "U2", pins_per_side=6)
    draw_usb(0.77 * w_mm, 0.58 * h_mm, "J1")
    draw_header(0.46 * w_mm, 0.70 * h_mm, cols=5, rows=2, label="J2")
    draw_ic(0.10 * w_mm, 0.66 * h_mm, min(9.0 * sx, 14.0), min(9.0 * sy, 12.0), "U3", pins_per_side=5)
    for i in range(8):
        px = 0.25 * w_mm + i * 0.055 * w_mm
        py = 0.56 * h_mm + (0.03 * h_mm if i % 2 else 0.0)
        draw_passive(px, py, 2.2, 1.2, f"R{i + 1}", (48, 46, 44) if i % 2 else (176, 148, 104))
    # silkscreen outlines and decorative labels
    cv2.rectangle(img, (int(0.30 * w_mm * ppm) - 36, int(0.24 * h_mm * ppm) - 36), (int((0.30 * w_mm + 18.0 * sx) * ppm) + 36, int((0.24 * h_mm + 16.0 * sy) * ppm) + 36), silk, 2, cv2.LINE_AA)
    _draw_text(img, "PCB-REV A", (w_mm - 24.0, h_mm - 3.4), ppm, size_mm=2.0)
    _draw_text(img, f"{w_mm:.0f} x {h_mm:.0f} mm", (w_mm - 24.0, h_mm - 1.6), ppm, size_mm=1.25)
    for px, py in ((0.04 * w_mm + 3, 0.5 * h_mm), (0.5 * w_mm, 0.06 * h_mm)):
        # test points (small gold discs, below hole radius range)
        circle((px, py), 0.75, gold, -1)
        circle((px, py), 0.25, (28, 116, 82), -1)

    # --- drilled holes: annular gold pad + contrasting hole interior --------
    hole_truth: list[dict[str, Any]] = []
    hole_specs: list[tuple[float, float, float]] = []
    m = 5.2
    r = case.mount_radius_mm
    for hx, hy in ((m, m), (w_mm - m, m), (w_mm - m, h_mm - m), (m, h_mm - m)):
        hole_specs.append((hx, hy, r))
    hole_specs.extend(case.extra_holes)
    for idx, (hx, hy, hr) in enumerate(hole_specs):
        # keep holes away from the board edge
        hx = float(np.clip(hx, hr + 2.2, w_mm - hr - 2.2))
        hy = float(np.clip(hy, hr + 2.2, h_mm - hr - 2.2))
        ring = hr + 0.55
        circle((hx, hy), ring + 0.12, (22, 86, 62), -1)
        circle((hx, hy), ring, gold, -1)
        circle((hx, hy), ring - 0.08, gold_hi, 1)
        if case.light_interior:
            circle((hx, hy), hr, (196, 192, 180), -1)
            # subtle inner shadow crescent
            cv2.ellipse(
                img,
                (int(round((hx - 0.18 * hr) * ppm)), int(round((hy - 0.18 * hr) * ppm))),
                (int(round(hr * 0.82 * ppm)), int(round(hr * 0.82 * ppm))),
                0, 0, 360, (208, 204, 194), -1, cv2.LINE_AA,
            )
        else:
            circle((hx, hy), hr, (15, 16, 18), -1)
        hole_truth.append(
            {
                "id": f"H{idx + 1}",
                "x_mm": hx,
                "y_mm": hy,
                "diameter_mm": 2.0 * hr,
                "radius_mm": hr,
                "kind": "mounting" if idx < 4 else "drill",
            }
        )

    # Downsample from the supersampled drawing buffer, then add texture noise.
    img = cv2.resize(img, (int(round(w_mm * out_ppm)), int(round(h_mm * out_ppm))), interpolation=cv2.INTER_AREA)
    noise = rng.normal(0, 1.6, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, hole_truth, hole_truth


# ---------------------------------------------------------------------------
# Photo synthesis
# ---------------------------------------------------------------------------


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(a, dtype=np.float64))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def make_case(case: SynthCase, out_dir: Path, write_annotated: bool = True) -> dict[str, Any]:
    """Render one synthetic photo and write photo.jpg, truth.json, preview.png."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(case.seed + 10_000)
    canvas_w, canvas_h = case.canvas
    corners_px = project_board(
        case.width_mm, case.height_mm, case.canvas, case.tilt_deg, case.yaw_deg, case.roll_deg, case.board_fill
    )
    board_img, holes, _ = render_board(case)
    bh, bw = board_img.shape[:2]
    # The texture's outer boundary lies half a pixel outside the first/last
    # pixel centre; map that outer boundary onto the ground-truth corners.
    board_corners_px = np.array(
        [[-0.5, -0.5], [bw - 0.5, -0.5], [bw - 0.5, bh - 0.5], [-0.5, bh - 0.5]], dtype=np.float64
    )
    H_board_to_photo = _homography(board_corners_px, corners_px)

    table = _table_background(canvas_w, canvas_h, case.background, rng).astype(np.float32)

    # shadow
    mask_src = np.full((bh, bw), 255, dtype=np.uint8)
    shadow_mask = cv2.warpPerspective(mask_src, H_board_to_photo, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    shift = np.float32([[1, 0, 10], [0, 1, 14]])
    shadow_shift = cv2.warpAffine(shadow_mask, shift, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderValue=0)
    shadow = cv2.GaussianBlur(shadow_shift, (0, 0), 16.0)
    table *= (1.0 - 0.36 * shadow[..., None])

    warped = cv2.warpPerspective(board_img, H_board_to_photo, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)).astype(np.float32)
    alpha = cv2.warpPerspective(mask_src, H_board_to_photo, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    photo = warped * alpha[..., None] + table * (1.0 - alpha[..., None])

    # gentle lighting gradient and vignette
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    gx = float(rng.uniform(-0.07, 0.07))
    gy = float(rng.uniform(-0.05, 0.05))
    light = 1.0 + gx * (xx / canvas_w - 0.5) + gy * (yy / canvas_h - 0.5)
    rad = ((xx / canvas_w - 0.5) ** 2 + (yy / canvas_h - 0.5) ** 2) * 2.0
    photo *= (light * (1.0 - 0.06 * rad))[..., None]
    photo = cv2.GaussianBlur(photo, (0, 0), case.blur_sigma)
    photo += rng.normal(0, case.noise_sigma, photo.shape).astype(np.float32)
    photo_u8 = np.clip(photo, 0, 255).astype(np.uint8)
    Image.fromarray(photo_u8).save(out_dir / "photo.jpg", quality=case.jpeg_quality, subsampling=0)

    # Measurement lines the user would draw after caliper readings: board width
    # and board height (the two independent values required for rectification).
    tl, tr, br, bl = corners_px
    truth = {
        "case": case.name,
        "seed": case.seed,
        "image": {"file": "photo.jpg", "width": canvas_w, "height": canvas_h},
        "board": {"width_mm": case.width_mm, "height_mm": case.height_mm},
        "corners_px": corners_px.tolist(),
        "measurements": [
            {"label": "width", "p1": tl.tolist(), "p2": tr.tolist(), "length_mm": case.width_mm},
            {"label": "height", "p1": tl.tolist(), "p2": bl.tolist(), "length_mm": case.height_mm},
        ],
        "holes": holes,
        "px_per_mm_board_texture": RENDER_PX_PER_MM,
        "photo_homography_board_px_to_photo": H_board_to_photo.tolist(),
        "conditions": {
            "tilt_deg": case.tilt_deg,
            "yaw_deg": case.yaw_deg,
            "roll_deg": case.roll_deg,
            "background": case.background,
            "light_interior": case.light_interior,
            "noise_sigma": case.noise_sigma,
            "blur_sigma": case.blur_sigma,
        },
    }
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=2) + "\n")

    if write_annotated:
        preview = photo_u8.copy()
        pts = np.round(corners_px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(preview, [pts], True, (255, 60, 60), 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(corners_px):
            cv2.circle(preview, (int(round(x)), int(round(y))), 8, (255, 255, 0), -1, cv2.LINE_AA)
            cv2.putText(preview, "TL TR BR BL".split()[i], (int(x) + 10, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
        for h in holes:
            hx_mm, hy_mm = h["x_mm"], h["y_mm"]
            p = H_board_to_photo @ np.array([hx_mm * RENDER_PX_PER_MM, hy_mm * RENDER_PX_PER_MM, 1.0])
            p = p[:2] / p[2]
            cv2.circle(preview, (int(round(p[0])), int(round(p[1]))), 6, (0, 255, 255), 1, cv2.LINE_AA)
        Image.fromarray(preview).save(out_dir / "truth_preview.png")
    return truth


CASES: dict[str, SynthCase] = {
    "standard_100x65": SynthCase(
        name="standard_100x65", width_mm=100.0, height_mm=65.0, seed=11,
        tilt_deg=20.0, yaw_deg=8.0, roll_deg=-10.0, background="beige",
        extra_holes=[(36.0, 48.0, 2.2), (62.0, 46.0, 1.3)],
    ),
    "landscape_160x100": SynthCase(
        name="landscape_160x100", width_mm=160.0, height_mm=100.0, seed=23,
        canvas=(1700, 1150), tilt_deg=-23.0, yaw_deg=-9.0, roll_deg=14.0, background="dark", board_fill=0.74,
        extra_holes=[(44.0, 56.0, 3.0), (74.0, 36.0, 1.8), (112.0, 68.0, 2.4), (136.0, 72.0, 1.5)],
    ),
    "compact_60x45": SynthCase(
        name="compact_60x45", width_mm=60.0, height_mm=45.0, seed=37,
        canvas=(1400, 1100), tilt_deg=17.0, yaw_deg=6.0, roll_deg=28.0, background="warm", board_fill=0.68,
        extra_holes=[(22.0, 28.0, 1.8), (41.0, 26.0, 1.35)], mount_radius_mm=1.35,
    ),
    "steep_120x80": SynthCase(
        name="steep_120x80", width_mm=120.0, height_mm=80.0, seed=41,
        canvas=(1700, 1200), tilt_deg=31.0, yaw_deg=13.0, roll_deg=-22.0, background="beige", board_fill=0.72,
        light_interior=True,
        extra_holes=[(38.0, 48.0, 2.5), (77.0, 35.0, 1.7), (95.0, 58.0, 2.0)],
    ),
    "noisy_90x55": SynthCase(
        name="noisy_90x55", width_mm=90.0, height_mm=55.0, seed=53,
        canvas=(1600, 1050), tilt_deg=21.0, yaw_deg=-12.0, roll_deg=8.0, background="grey", board_fill=0.69,
        noise_sigma=5.0, blur_sigma=0.7, jpeg_quality=86,
        extra_holes=[(32.0, 40.0, 2.0), (61.0, 31.0, 1.5)],
    ),
}


def generate_all(out_root: Path, names: list[str] | None = None) -> dict[str, Any]:
    summary: dict[str, Any] = {"cases": []}
    for name in names or list(CASES):
        case = CASES[name]
        out_dir = out_root / name
        truth = make_case(case, out_dir)
        summary["cases"].append({"name": name, "dir": str(out_dir), "holes": len(truth["holes"])})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic PCB photo test cases with ground truth.")
    parser.add_argument("--out", type=Path, default=Path("outputs/synth"))
    parser.add_argument("--cases", nargs="*", default=None, help="Case names (default: all)")
    args = parser.parse_args()
    summary = generate_all(args.out, args.cases)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
