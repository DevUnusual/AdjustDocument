from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import destination_size, is_convex_quad, order_points


@dataclass(frozen=True)
class DocumentCandidate:
    points: np.ndarray
    area_ratio: float
    aspect_ratio: float
    confidence: float


def _area_score(area_ratio: float) -> float:
    # Typical handheld framing keeps the document away from tiny and full-frame extremes.
    target = 0.38
    spread = 0.38
    score = 1.0 - min(abs(area_ratio - target) / spread, 1.0)
    if area_ratio > 0.9:
        score *= 0.10
    return float(max(0.0, min(score, 1.0)))


def _frame_border_score(points: np.ndarray, *, width: int, height: int) -> float:
    margin_x = max(8, int(round(width * 0.02)))
    margin_y = max(8, int(round(height * 0.02)))

    touches = 0
    for x, y in points:
        if x <= margin_x or x >= (width - 1 - margin_x) or y <= margin_y or y >= (height - 1 - margin_y):
            touches += 1
    return float(max(0.0, 1.0 - (touches / 4.0)))


def _score_candidate(area_ratio: float, aspect_ratio: float, rectangularity: float, border_score: float) -> float:
    # A4 document ratio is ~1.414; allow broader values with gradual penalty.
    aspect_target = 1.414
    aspect_penalty = min(abs(aspect_ratio - aspect_target) / aspect_target, 1.0)
    aspect_score = 1.0 - aspect_penalty

    area_score = _area_score(area_ratio)
    rect_score = min(max(rectangularity, 0.0), 1.0)
    border_score = min(max(border_score, 0.0), 1.0)

    base_score = (0.35 * area_score) + (0.35 * rect_score) + (0.20 * aspect_score) + (0.10 * border_score)
    confidence = base_score * (0.35 + 0.65 * border_score)
    return float(max(0.0, min(confidence, 1.0)))


def detect_document_candidate(
    binary_mask: np.ndarray,
    image_shape: tuple[int, int, int],
    *,
    min_area_ratio: float = 0.08,
) -> DocumentCandidate | None:
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_height, image_width = image_shape[:2]
    image_area = float(image_height * image_width)
    if image_area <= 0:
        return None

    best: DocumentCandidate | None = None

    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        if perimeter < 20.0:
            continue

        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) != 4:
            continue

        points = approx.reshape(4, 2).astype(np.float32)
        if not is_convex_quad(points):
            continue

        area = float(abs(cv2.contourArea(approx)))
        area_ratio = area / image_area
        if area_ratio < min_area_ratio:
            continue

        ordered = order_points(points)
        width, height = destination_size(ordered)
        if width <= 0 or height <= 0:
            continue

        border_score = _frame_border_score(ordered, width=image_width, height=image_height)
        if border_score <= 0.0 and area_ratio > 0.9:
            # Avoid selecting the entire frame as a "document" false positive.
            continue

        aspect_ratio = float(width / height)
        if not (0.4 <= aspect_ratio <= 2.6):
            continue

        rectangularity = area / float(width * height)
        confidence = _score_candidate(area_ratio, aspect_ratio, rectangularity, border_score)

        candidate = DocumentCandidate(
            points=ordered,
            area_ratio=area_ratio,
            aspect_ratio=aspect_ratio,
            confidence=confidence,
        )
        if best is None or candidate.confidence > best.confidence:
            best = candidate

    return best
