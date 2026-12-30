"""Projective geometry and the metric calibration solver.

Mathematical model
------------------
The four ordered board corners TL, TR, BR, BL define a unique homography
``H_unit`` from the unit square to the image.  For a rectangular board of
unknown physical size ``(W, H)``, the image of a board point ``(x_mm, y_mm)`` is

    H_board_to_image(W, H) = H_unit @ diag(1 / W, 1 / H, 1)

Therefore the *normalised* board coordinates of an image point are

    (u, v) = H_unit^-1 @ image_point,   u = x_mm / W,  v = y_mm / H

and a measured span with normalised deltas ``(du, dv)`` and true length ``L``
obeys

    (du * W)^2 + (dv * H)^2 = L^2
    (du^2) * A + (dv^2) * B = L^2,     A = W^2, B = H^2.

This is *linear* in ``(A, B)``.  Two spans with independent directions are the
minimum needed to identify a general rectangle.  A single span (or several
parallel spans) leaves one degree of freedom: a single caliper reading cannot
resolve both scale and aspect ratio / perspective.  This is a property of
projective geometry, not a limitation of the implementation.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from .models import Calibration, Measurement

# Below this singular-value ratio (of the column-normalised design matrix) the
# measurements are considered too parallel to identify W and H reliably.
MIN_RANK_INDICATOR = 0.02


class CalibrationError(ValueError):
    """Raised when the measurements cannot identify the board dimensions."""


def apply_homography(H: np.ndarray, points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Map Nx2 points through a 3x3 homography."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    hom = np.column_stack([pts, np.ones(len(pts))])
    mapped = hom @ H.T
    denom = mapped[:, 2:3]
    if np.any(np.abs(denom) < 1e-12):
        raise ValueError("point maps to infinity under the homography")
    return mapped[:, :2] / denom


def homography_4pt(src: np.ndarray | Sequence[Sequence[float]], dst: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Exact 4-point homography with Hartley normalisation for conditioning."""
    src = np.asarray(src, dtype=np.float64).reshape(4, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(4, 2)

    def normalize(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = p.mean(axis=0)
        d = np.sqrt(((p - mean) ** 2).sum(axis=1)).mean()
        if d < 1e-12:
            raise ValueError("degenerate point set")
        s = np.sqrt(2.0) / d
        T = np.array([[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1.0]])
        return T, (p - mean) * s

    T_src, ps = normalize(src)
    T_dst, pd = normalize(dst)
    rows = []
    for (x, y), (u, v) in zip(ps, pd):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ Hn @ T_src
    if abs(H[2, 2]) < 1e-15:
        raise ValueError("degenerate homography")
    return H / H[2, 2]


def inverted_homography(H: np.ndarray) -> np.ndarray:
    """Invert a homography; raises ValueError for degenerate matrices."""
    try:
        return np.linalg.inv(H)
    except np.linalg.LinAlgError as exc:
        raise ValueError("homography is degenerate and cannot be inverted") from exc


def signed_area(points: np.ndarray | Sequence[Sequence[float]]) -> float:
    """Shoelace area; positive for clockwise order in image coordinates (y down)."""
    p = np.asarray(points, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def order_quad(points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Order four corners as TL, TR, BR, BL (clockwise with y pointing down)."""
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(angles)]
    if signed_area(pts) < 0:
        pts = pts[::-1].copy()
    # Rotate so TL = smallest x + y.  Iterate over all cyclic starts and choose
    # the one with the smallest x+y, which is robust to mild board rotation.
    sums = pts[:, 0] + pts[:, 1]
    k = int(np.argmin(sums))
    return np.roll(pts, -k, axis=0)


def is_convex_quad(points: np.ndarray) -> bool:
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (4, 2):
        return False
    crosses = []
    for i in range(4):
        a, b, c = p[i], p[(i + 1) % 4], p[(i + 2) % 4]
        crosses.append(float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])))
    return all(v > 0 for v in crosses) or all(v < 0 for v in crosses)


def unit_square_homography(corners: np.ndarray) -> np.ndarray:
    unit = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    return homography_4pt(unit, corners)


def board_to_image_homography(corners: np.ndarray, width_mm: float, height_mm: float) -> np.ndarray:
    """Homography mapping board millimetres (x, y) to photo pixels."""
    H_unit = unit_square_homography(corners)
    return H_unit @ np.diag([1.0 / width_mm, 1.0 / height_mm, 1.0])


def image_to_board_homography(corners: np.ndarray, width_mm: float, height_mm: float) -> np.ndarray:
    """Homography mapping photo pixels to board millimetres (origin TL, y down)."""
    return np.linalg.inv(board_to_image_homography(corners, width_mm, height_mm))


def normalized_span(
    H_img_to_unit: np.ndarray, p1: Sequence[float], p2: Sequence[float]
) -> tuple[float, float]:
    """Return (du, dv) of a span in the unit-square board frame."""
    uv = apply_homography(H_img_to_unit, [p1, p2])
    return float(uv[1, 0] - uv[0, 0]), float(uv[1, 1] - uv[0, 1])


def solve_board_dimensions(
    corners: np.ndarray | Sequence[Sequence[float]],
    measurements: Iterable[Measurement],
) -> tuple[Calibration, np.ndarray]:
    """Solve board width/height from ordered corners and caliper measurements.

    Returns the calibration summary and the 3x3 image->board(mm) homography.
    """
    corners_arr = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    if not is_convex_quad(corners_arr):
        raise CalibrationError("board corners do not form a convex quadrilateral (ordered TL, TR, BR, BL)")
    if signed_area(corners_arr) <= 0:
        raise CalibrationError("board corners must be ordered clockwise as TL, TR, BR, BL")
    ms = list(measurements)
    if len(ms) < 2:
        raise CalibrationError(
            "at least two independent caliper measurements are required to determine board width and "
            "height from an uncalibrated perspective photo (e.g. outer width and outer height)"
        )
    for m in ms:
        if not np.isfinite(m.length_mm) or m.length_mm <= 0:
            raise CalibrationError(f"measurement {m.label!r} must have a positive length in millimetres")
        if np.allclose(np.asarray(m.p1, float), np.asarray(m.p2, float), atol=1e-9):
            raise CalibrationError(f"measurement {m.label!r} has identical endpoints")

    H_unit = unit_square_homography(corners_arr)
    H_img_to_unit = np.linalg.inv(H_unit)
    uv = apply_homography(H_img_to_unit, [p for m in ms for p in (m.p1, m.p2)]).reshape(len(ms), 2, 2)

    warnings: list[str] = []
    rows = []
    lengths = []
    for i, m in enumerate(ms):
        du = uv[i, 1, 0] - uv[i, 0, 0]
        dv = uv[i, 1, 1] - uv[i, 0, 1]
        rows.append([du * du, dv * dv])
        lengths.append(m.length_mm)
        for j, p in enumerate((uv[i, 0], uv[i, 1])):
            if not (-0.05 <= p[0] <= 1.05 and -0.05 <= p[1] <= 1.05):
                warnings.append(
                    f"measurement {m.label!r} endpoint {j + 1} lies outside the board outline; check corner order"
                )
    G = np.asarray(rows, dtype=np.float64)
    y = np.asarray(lengths, dtype=np.float64) ** 2
    # Normalise each measurement's equation by its own norm so every span has
    # equal leverage regardless of its absolute length.  A span's row is
    # proportional to (du^2, dv^2); near-parallel rows mean the two spans
    # cannot separate W from H.
    row_norms = np.linalg.norm(G, axis=1)
    if np.any(row_norms < 1e-12):
        raise CalibrationError("a measurement has zero length in board coordinates; check its endpoints")
    Gn = G / row_norms[:, None]
    y_norm = y / row_norms
    sv = np.linalg.svd(Gn, compute_uv=False)
    rank_indicator = float(sv[1] / sv[0]) if len(sv) > 1 and sv[0] > 0 else 0.0
    condition = float(1.0 / rank_indicator) if rank_indicator > 0 else float("inf")
    if rank_indicator < MIN_RANK_INDICATOR:
        raise CalibrationError(
            "the measurement directions are too parallel to determine both board dimensions reliably "
            f"(rank indicator {rank_indicator:.4f}, need >= {MIN_RANK_INDICATOR}). Add a measurement "
            "that runs across the other board axis instead of parallel to the existing ones."
        )
    if condition > 15.0:
        warnings.append(
            f"measurement geometry is ill-conditioned (condition number {condition:.1f}); "
            "add a more orthogonal or diagonal caliper measurement to improve accuracy"
        )

    # Linear least squares in A=W^2, B=H^2 with positivity, then refine in the
    # physically meaningful distance-residual space.
    lin = lsq_linear(Gn, y_norm, bounds=(0.0, np.inf), lsmr_tol="auto")
    A = max(float(lin.x[0]), 1e-9)
    B = max(float(lin.x[1]), 1e-9)
    W0, H0 = float(np.sqrt(A)), float(np.sqrt(B))

    def residuals(theta: np.ndarray) -> np.ndarray:
        W, H = np.exp(theta[0]), np.exp(theta[1])
        dist = np.sqrt((uv[:, 1, 0] - uv[:, 0, 0]) ** 2 * W * W + (uv[:, 1, 1] - uv[:, 0, 1]) ** 2 * H * H)
        return dist - np.asarray(lengths)

    loss = "soft_l1" if len(ms) >= 4 else "linear"
    opt = least_squares(
        residuals,
        x0=np.log([W0, H0]),
        bounds=(np.log([1e-3, 1e-3]), np.log([1e5, 1e5])),
        loss=loss,
        f_scale=0.25,
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-14,
        max_nfev=200,
    )
    W, H = (float(v) for v in np.exp(opt.x))
    res = residuals(opt.x)
    rms = float(np.sqrt(np.mean(res**2)))
    if len(ms) > 2:
        warnings.append(
            "residuals are only non-zero with redundant measurements; 2 measurements fit exactly and "
            "give no independent check"
        )
    if rms > 0.5:
        warnings.append(f"measurement residual RMS is {rms:.2f} mm; re-check caliper readings and endpoints")

    cal = Calibration(
        width_mm=W,
        height_mm=H,
        residuals_mm=[float(v) for v in res],
        rms_mm=rms,
        max_abs_residual_mm=float(np.max(np.abs(res))),
        condition_number=condition,
        rank_indicator=rank_indicator,
        n_measurements=len(ms),
        warnings=warnings,
    )
    H_img_to_board = np.diag([W, H, 1.0]) @ H_img_to_unit
    return cal, H_img_to_board


def image_to_board(points: np.ndarray | Sequence[Sequence[float]], H_img_to_board: np.ndarray) -> np.ndarray:
    """Map photo pixels -> board millimetres using the solver's returned homography."""
    return apply_homography(H_img_to_board, points)


def board_to_image(points_mm: np.ndarray | Sequence[Sequence[float]], H_img_to_board: np.ndarray) -> np.ndarray:
    """Map board millimetres -> photo pixels using the solver's returned homography."""
    return apply_homography(inverted_homography(H_img_to_board), points_mm)
