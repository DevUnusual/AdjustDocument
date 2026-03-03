from __future__ import annotations

import math
from typing import Iterable

import cv2
import numpy as np


def _as_quad(points: Iterable[Iterable[float]]) -> np.ndarray:
    quad = np.asarray(points, dtype=np.float32)
    if quad.shape != (4, 2):
        raise ValueError("Expected 4 points with shape (4, 2).")
    return quad


def order_points(points: Iterable[Iterable[float]]) -> np.ndarray:
    quad = _as_quad(points)
    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = quad.sum(axis=1)
    diffs = np.diff(quad, axis=1).reshape(-1)

    ordered[0] = quad[np.argmin(sums)]  # top-left
    ordered[2] = quad[np.argmax(sums)]  # bottom-right
    ordered[1] = quad[np.argmin(diffs)]  # top-right
    ordered[3] = quad[np.argmax(diffs)]  # bottom-left

    return ordered


def destination_size(points: Iterable[Iterable[float]]) -> tuple[int, int]:
    tl, tr, br, bl = order_points(points)

    width_bottom = np.linalg.norm(br - bl)
    width_top = np.linalg.norm(tr - tl)
    height_right = np.linalg.norm(tr - br)
    height_left = np.linalg.norm(tl - bl)

    width = max(int(round(max(width_bottom, width_top))), 1)
    height = max(int(round(max(height_right, height_left))), 1)
    return width, height


def is_convex_quad(points: Iterable[Iterable[float]]) -> bool:
    quad = _as_quad(points)
    contour = quad.astype(np.float32).reshape(4, 1, 2)
    area = abs(cv2.contourArea(contour))
    return bool(cv2.isContourConvex(contour) and area > 1.0)


def estimate_top_edge_angle_degrees(points: Iterable[Iterable[float]]) -> float:
    tl, tr, _, _ = order_points(points)
    radians = math.atan2(float(tr[1] - tl[1]), float(tr[0] - tl[0]))
    return math.degrees(radians)


def warp_perspective(
    image: np.ndarray,
    points: Iterable[Iterable[float]],
    interpolation: int = cv2.INTER_CUBIC,
) -> np.ndarray:
    ordered = order_points(points)
    width, height = destination_size(ordered)

    destination = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered.astype(np.float32), destination)
    return cv2.warpPerspective(image, matrix, (width, height), flags=interpolation)
