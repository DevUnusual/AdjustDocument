from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .detect import DocumentCandidate, detect_document_candidate
from .geometry import estimate_top_edge_angle_degrees, order_points, warp_perspective
from .io import convert_input_image, draw_document_overlay, read_image, save_image
from .preprocess import PreprocessArtifacts, preprocess_for_detection


class DocumentDetectionError(RuntimeError):
    """Raised when the pipeline cannot confidently detect a document."""


@dataclass(frozen=True)
class ProcessResult:
    annotated_path: Path
    warped_path: Path
    cropped_path: Path
    metrics: dict[str, Any]
    metrics_path: Path | None = None


def _validate_input_image(image: np.ndarray) -> None:
    if image is None or image.size == 0:
        raise ValueError("Imagem de entrada inválida.")
    h, w = image.shape[:2]
    if h < 200 or w < 200:
        raise ValueError(
            f"Imagem muito pequena para processamento confiável: {w}x{h}. Mínimo recomendado 200x200."
        )


def _build_metrics(
    *,
    points: np.ndarray,
    area_ratio: float,
    aspect_ratio: float,
    confidence: float,
    elapsed_ms: float,
) -> dict[str, Any]:
    angle = estimate_top_edge_angle_degrees(points)
    return {
        "detected_points": [[float(x), float(y)] for x, y in points.tolist()],
        "area_ratio": float(area_ratio),
        "aspect_ratio": float(aspect_ratio),
        "confidence": float(confidence),
        "angle_degrees": float(angle),
        "processing_ms": float(round(elapsed_ms, 2)),
    }


def _read_or_convert_input(
    *,
    input_path: Path,
    output_dir: Path,
) -> tuple[np.ndarray, Path | None, str | None]:
    try:
        return read_image(input_path), None, None
    except Exception as initial_exc:
        converted_dir = output_dir / "_converted_inputs"
        conversion_attempt_errors: list[str] = []

        for candidate_format in ("png", "jpg"):
            try:
                converted_path = convert_input_image(
                    input_path,
                    converted_dir,
                    target_format=candidate_format,
                )
                converted_image = read_image(converted_path)
                return converted_image, converted_path, candidate_format
            except Exception as conv_exc:
                conversion_attempt_errors.append(f"{candidate_format}: {conv_exc}")

        details = "; ".join(conversion_attempt_errors)
        raise RuntimeError(
            f"Falha ao ler imagem e também ao converter entrada automaticamente ({input_path}): {details}"
        ) from initial_exc


def _select_document_candidate(
    *,
    artifacts: PreprocessArtifacts,
    image_shape: tuple[int, int, int],
    min_area_ratio: float = 0.08,
) -> tuple[DocumentCandidate | None, str | None]:
    candidate_masks = [
        ("otsu_opened", artifacts.otsu_opened),
        ("otsu", artifacts.otsu),
        ("closed", artifacts.closed),
        ("edges", artifacts.edges),
        ("thresholded", artifacts.thresholded),
    ]

    best_candidate: DocumentCandidate | None = None
    best_mask_name: str | None = None

    for mask_name, mask in candidate_masks:
        candidate = detect_document_candidate(mask, image_shape, min_area_ratio=min_area_ratio)
        if candidate is None:
            continue
        if best_candidate is None or candidate.confidence > best_candidate.confidence:
            best_candidate = candidate
            best_mask_name = mask_name

    return best_candidate, best_mask_name


def orient_warped_upright(warped: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, str]:
    height, width = warped.shape[:2]
    if height >= width:
        return warped, "none"

    tl, tr, br, bl = order_points(points)
    left_mid_y = float((tl[1] + bl[1]) / 2.0)
    right_mid_y = float((tr[1] + br[1]) / 2.0)

    if left_mid_y <= right_mid_y:
        return cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE), "cw"

    return cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE), "ccw"


def _process_document_array(
    *,
    image: np.ndarray,
    min_confidence: float,
    include_overlay: bool,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    _validate_input_image(image)

    artifacts = preprocess_for_detection(image)
    candidate, detection_mask = _select_document_candidate(
        artifacts=artifacts,
        image_shape=image.shape,
        min_area_ratio=0.08,
    )

    if candidate is None or candidate.confidence < min_confidence:
        score = "0.00" if candidate is None else f"{candidate.confidence:.2f}"
        raise DocumentDetectionError(
            f"Não foi possível detectar 4 cantos com confiança suficiente (score={score}, mínimo={min_confidence:.2f})."
        )

    points = order_points(candidate.points)
    warped = warp_perspective(image, points)
    warped, rotation_applied = orient_warped_upright(warped, points)
    cropped = warped.copy()

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    metrics = _build_metrics(
        points=points,
        area_ratio=candidate.area_ratio,
        aspect_ratio=float(warped.shape[1] / max(warped.shape[0], 1)),
        confidence=candidate.confidence,
        elapsed_ms=elapsed_ms,
    )
    if detection_mask is not None:
        metrics["detection_mask"] = detection_mask
    metrics["rotation_applied"] = rotation_applied

    annotated = None
    if include_overlay:
        annotated = draw_document_overlay(image, points, confidence=candidate.confidence)

    return annotated, warped, cropped, metrics


def process_document_image(
    *,
    image: np.ndarray,
    min_confidence: float = 0.55,
    grayscale: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    _, _, cropped, metrics = _process_document_array(
        image=image,
        min_confidence=min_confidence,
        include_overlay=False,
    )

    if grayscale:
        return cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY), metrics

    return cropped, metrics


def process_document(
    *,
    input_path: str | Path,
    output_dir: str | Path,
    prefix: str | None = None,
    image_format: str = "jpg",
    write_metrics_json: bool = False,
    min_confidence: float = 0.55,
) -> ProcessResult:
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    if prefix is None or not prefix.strip():
        prefix = input_path.stem

    original, converted_input_path, converted_input_format = _read_or_convert_input(
        input_path=input_path,
        output_dir=output_dir,
    )
    annotated, warped, cropped, metrics = _process_document_array(
        image=original,
        min_confidence=min_confidence,
        include_overlay=True,
    )
    if annotated is None:
        raise RuntimeError("Falha interna ao gerar anotação de saída.")

    if converted_input_path is not None:
        metrics["converted_input"] = str(converted_input_path)
        metrics["converted_input_format"] = converted_input_format

    annotated_path = save_image(
        annotated,
        output_dir,
        prefix=prefix,
        suffix="annotated",
        image_format=image_format,
    )
    warped_path = save_image(
        warped,
        output_dir,
        prefix=prefix,
        suffix="warped",
        image_format=image_format,
    )
    cropped_path = save_image(
        cropped,
        output_dir,
        prefix=prefix,
        suffix="cropped",
        image_format=image_format,
    )

    metrics_path: Path | None = None
    if write_metrics_json:
        metrics_path = output_dir / f"{prefix}_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    return ProcessResult(
        annotated_path=annotated_path,
        warped_path=warped_path,
        cropped_path=cropped_path,
        metrics=metrics,
        metrics_path=metrics_path,
    )
