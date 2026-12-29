"""Rectify the photo into an orthographic millimetre grid."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RectifiedImage:
    image_rgb: np.ndarray
    scale_x: float  # rectified pixels per millimetre along x
    scale_y: float  # rectified pixels per millimetre along y
    width_mm: float
    height_mm: float

    def mm_to_px(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        return x_mm * self.scale_x, y_mm * self.scale_y

    @property
    def px_per_mm(self) -> tuple[float, float]:
        return self.scale_x, self.scale_y


def quarter_turn_homography(
    H_img_to_board: np.ndarray,
    width_mm: float,
    height_mm: float,
    rotate_deg: int = 0,
) -> tuple[np.ndarray, float, float]:
    """Return an image->board homography with a clockwise quarter-turn applied.

    ``rotate_deg`` is restricted to 0/90/180/270 and rotates the *output board
    frame* clockwise (0 = keep the solved TL->TR->BR->BL orientation).  The
    returned ``(H, width_mm, height_mm)`` describe the rotated frame, so a 90°
    turn swaps width and height and all board-mm features inherit the same
    rotation.  This is a rigid orientation choice, not a geometric correction:
    rotation/perspective removal is still done by the homography itself.
    """
    q = int(rotate_deg) % 360
    if q % 90 != 0:
        raise ValueError("rotate_deg must be one of 0, 90, 180 or 270 degrees")
    H = np.asarray(H_img_to_board, dtype=np.float64)
    W, Hh = float(width_mm), float(height_mm)
    if q == 0:
        return H.copy(), W, Hh
    if q == 90:
        # (x, y) -> (H - y, x), new size = (H, W)
        R = np.array([[0.0, -1.0, Hh], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        return R @ H, Hh, W
    if q == 180:
        # (x, y) -> (W - x, H - y), new size = (W, H)
        R = np.array([[-1.0, 0.0, W], [0.0, -1.0, Hh], [0.0, 0.0, 1.0]])
        return R @ H, W, Hh
    # q == 270 clockwise: (x, y) -> (y, W - x), new size = (H, W)
    R = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, W], [0.0, 0.0, 1.0]])
    return R @ H, Hh, W


def rectify_image(
    image_rgb: np.ndarray,
    H_img_to_board: np.ndarray,
    width_mm: float,
    height_mm: float,
    px_per_mm: float = 10.0,
    max_pixels: int = 6000,
) -> RectifiedImage:
    """Warp the board plane to an axis-aligned image at ``px_per_mm``.

    The destination pixel grid samples board millimetres at pixel centres:
    rectified pixel coordinate ``(u, v)`` corresponds to board
    ``(u / scale_x, v / scale_y)`` mm.  Together the pixel centres span
    ``[0, width_mm - 1/scale_x]``; the full physical width maps to
    ``[0, out_w]`` continuously.
    """
    if width_mm <= 0 or height_mm <= 0:
        raise ValueError("board dimensions must be positive")
    ppm = float(px_per_mm)
    longest_mm = max(width_mm, height_mm)
    if longest_mm * ppm > max_pixels:
        ppm = max_pixels / longest_mm
    out_w = max(1, int(round(width_mm * ppm)))
    out_h = max(1, int(round(height_mm * ppm)))
    scale_x = out_w / width_mm
    scale_y = out_h / height_mm
    H_board_to_rect = np.diag([scale_x, scale_y, 1.0])
    H_img_to_rect = H_board_to_rect @ H_img_to_board
    rect = cv2.warpPerspective(
        image_rgb,
        H_img_to_rect,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return RectifiedImage(
        image_rgb=rect,
        scale_x=float(scale_x),
        scale_y=float(scale_y),
        width_mm=float(width_mm),
        height_mm=float(height_mm),
    )
