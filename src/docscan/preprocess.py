from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessArtifacts:
    gray: np.ndarray
    denoised: np.ndarray
    blurred: np.ndarray
    thresholded: np.ndarray
    otsu: np.ndarray
    otsu_opened: np.ndarray
    edges: np.ndarray
    closed: np.ndarray


def _invert_if_almost_white(binary: np.ndarray, *, limit: float = 0.92) -> np.ndarray:
    white_ratio = float(np.count_nonzero(binary)) / float(binary.size)
    if white_ratio > limit:
        return cv2.bitwise_not(binary)
    return binary


def preprocess_for_detection(image: np.ndarray) -> PreprocessArtifacts:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 9, 60, 60)
    blurred = cv2.GaussianBlur(denoised, (7, 7), 0)

    thresholded = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        11,
    )
    thresholded = _invert_if_almost_white(thresholded)

    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = _invert_if_almost_white(otsu)

    # Removes thin reflections that can connect document and background.
    separation_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    otsu_opened = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, separation_kernel, iterations=1)

    median = float(np.median(blurred))
    canny_low = int(max(0.0, 0.66 * median))
    canny_high = int(min(255.0, 1.33 * median))
    edges = cv2.Canny(blurred, canny_low, canny_high)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    combined = cv2.bitwise_or(thresholded, otsu)
    combined = cv2.bitwise_or(combined, edges)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    return PreprocessArtifacts(
        gray=gray,
        denoised=denoised,
        blurred=blurred,
        thresholded=thresholded,
        otsu=otsu,
        otsu_opened=otsu_opened,
        edges=edges,
        closed=closed,
    )
