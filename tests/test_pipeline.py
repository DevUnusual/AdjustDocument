from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from docscan.detect import detect_document_candidate
from docscan.detect import DocumentCandidate
from docscan import pipeline as pipeline_module
from docscan.pipeline import DocumentDetectionError, orient_warped_upright, process_document, process_document_image


def _make_document_like_image(path: Path, strong_perspective: bool = False) -> None:
    image = np.full((900, 1200, 3), 20, dtype=np.uint8)

    if strong_perspective:
        points = np.array([[420, 80], [1080, 210], [900, 860], [160, 740]], dtype=np.int32)
    else:
        points = np.array([[250, 140], [980, 210], [910, 780], [170, 700]], dtype=np.int32)

    cv2.fillConvexPoly(image, points, color=(235, 235, 235))
    cv2.polylines(image, [points], isClosed=True, color=(255, 255, 255), thickness=8)

    for idx in range(10):
        y = 250 + idx * 45
        cv2.line(image, (320, y), (860, y), (150, 150, 150), 2)

    cv2.imwrite(str(path), image)


def _make_no_document_image(path: Path) -> None:
    image = np.full((900, 1200, 3), 35, dtype=np.uint8)
    cv2.circle(image, (600, 450), 180, (60, 60, 60), -1)
    cv2.imwrite(str(path), image)


def test_pipeline_success_generates_outputs_and_metrics(tmp_path: Path) -> None:
    input_image = tmp_path / "input.png"
    out_dir = tmp_path / "out"
    _make_document_like_image(input_image)

    result = process_document(
        input_path=input_image,
        output_dir=out_dir,
        prefix="sample",
        image_format="jpg",
        write_metrics_json=True,
    )

    assert result.annotated_path.exists()
    assert result.warped_path.exists()
    assert result.cropped_path.exists()
    assert result.metrics_path is not None and result.metrics_path.exists()

    assert result.metrics["confidence"] >= 0.55
    assert result.metrics["area_ratio"] > 0.1
    assert len(result.metrics["detected_points"]) == 4

    saved_metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["confidence"] == pytest.approx(result.metrics["confidence"])


def test_process_document_image_returns_grayscale_crop(tmp_path: Path) -> None:
    input_image = tmp_path / "input.png"
    _make_document_like_image(input_image)
    image = cv2.imread(str(input_image), cv2.IMREAD_COLOR)
    assert image is not None

    cropped_gray, metrics = process_document_image(image=image, min_confidence=0.55, grayscale=True)

    assert len(cropped_gray.shape) == 2
    assert cropped_gray.shape[0] > 0
    assert cropped_gray.shape[1] > 0
    assert metrics["confidence"] >= 0.55
    assert metrics["rotation_applied"] in {"none", "cw", "ccw"}


def test_pipeline_raises_clear_error_when_document_missing(tmp_path: Path) -> None:
    input_image = tmp_path / "none.png"
    out_dir = tmp_path / "out"
    _make_no_document_image(input_image)

    with pytest.raises(DocumentDetectionError, match="4 cantos"):
        process_document(
            input_path=input_image,
            output_dir=out_dir,
            prefix="missing",
            image_format="png",
            write_metrics_json=False,
        )


def test_pipeline_keeps_consistent_document_aspect_ratio(tmp_path: Path) -> None:
    input_image = tmp_path / "perspective.png"
    out_dir = tmp_path / "out"
    _make_document_like_image(input_image, strong_perspective=True)

    result = process_document(
        input_path=input_image,
        output_dir=out_dir,
        prefix="perspective",
        image_format="png",
        write_metrics_json=False,
    )

    warped = cv2.imread(str(result.warped_path))
    assert warped is not None
    h, w = warped.shape[:2]

    ratio = w / h
    assert 0.9 <= ratio <= 1.9
    assert result.metrics["aspect_ratio"] == pytest.approx(ratio, abs=0.2)


def test_pipeline_falls_back_to_jpeg_when_png_conversion_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_image = tmp_path / "input.png"
    out_dir = tmp_path / "out"
    _make_document_like_image(input_image)

    read_image_real = pipeline_module.read_image
    convert_real = pipeline_module.convert_input_image
    conversion_attempts: list[str] = []

    def fake_read_image(path: str | Path) -> np.ndarray:
        if Path(path) == input_image:
            raise RuntimeError("falha de leitura simulada")
        return read_image_real(path)

    def fake_convert_input_image(
        input_path: str | Path,
        output_dir: str | Path,
        *,
        target_format: str = "jpg",
    ) -> Path:
        conversion_attempts.append(target_format)
        if target_format == "png":
            raise RuntimeError("falha ao converter para png")
        return convert_real(input_path, output_dir, target_format=target_format)

    monkeypatch.setattr(pipeline_module, "read_image", fake_read_image)
    monkeypatch.setattr(pipeline_module, "convert_input_image", fake_convert_input_image)

    result = process_document(
        input_path=input_image,
        output_dir=out_dir,
        prefix="fallback",
        image_format="jpg",
        write_metrics_json=False,
    )

    assert conversion_attempts == ["png", "jpg"]
    assert result.metrics["converted_input_format"] == "jpg"
    assert result.metrics["converted_input"].endswith(".jpg")


def test_detector_avoids_selecting_the_full_image_frame() -> None:
    height, width = 700, 1000
    binary_mask = np.zeros((height, width), dtype=np.uint8)

    # Simulate a large contour touching the frame and a valid internal document candidate.
    frame_like = np.array([[0, 0], [600, 0], [560, height - 1], [0, height - 1]], dtype=np.int32)
    cv2.fillConvexPoly(binary_mask, frame_like, 255)
    cv2.rectangle(binary_mask, (640, 120), (960, 620), 255, thickness=-1)

    candidate = detect_document_candidate(binary_mask, (height, width, 3), min_area_ratio=0.01)
    assert candidate is not None

    xs = candidate.points[:, 0]
    ys = candidate.points[:, 1]
    assert xs.min() > 20
    assert ys.min() > 20
    assert xs.max() < width - 20
    assert ys.max() < height - 20


def test_pipeline_prefers_best_candidate_across_preprocess_masks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_image = tmp_path / "input.png"
    out_dir = tmp_path / "out"
    _make_document_like_image(input_image)

    low_mask = np.zeros((12, 12), dtype=np.uint8)
    high_mask = np.ones((12, 12), dtype=np.uint8)

    fake_artifacts = SimpleNamespace(
        gray=low_mask,
        denoised=low_mask,
        blurred=low_mask,
        thresholded=low_mask,
        otsu=low_mask,
        otsu_opened=high_mask,
        edges=low_mask,
        closed=low_mask,
    )

    monkeypatch.setattr(pipeline_module, "preprocess_for_detection", lambda _img: fake_artifacts)

    def fake_detect_document_candidate(
        binary_mask: np.ndarray,
        image_shape: tuple[int, int, int],
        *,
        min_area_ratio: float = 0.08,
    ) -> DocumentCandidate | None:
        del image_shape, min_area_ratio
        if binary_mask is high_mask:
            return DocumentCandidate(
                points=np.array(
                    [[200.0, 140.0], [980.0, 220.0], [910.0, 780.0], [170.0, 700.0]],
                    dtype=np.float32,
                ),
                area_ratio=0.30,
                aspect_ratio=1.20,
                confidence=0.91,
            )
        return DocumentCandidate(
            points=np.array(
                [[250.0, 140.0], [980.0, 210.0], [910.0, 780.0], [170.0, 700.0]],
                dtype=np.float32,
            ),
            area_ratio=0.25,
            aspect_ratio=1.10,
            confidence=0.62,
        )

    monkeypatch.setattr(pipeline_module, "detect_document_candidate", fake_detect_document_candidate)

    result = process_document(
        input_path=input_image,
        output_dir=out_dir,
        prefix="mask_choice",
        image_format="jpg",
        write_metrics_json=False,
    )

    assert result.metrics["detection_mask"] == "otsu_opened"
    assert result.metrics["confidence"] == pytest.approx(0.91)


def test_pipeline_detects_hard_asset_case_img_1547(tmp_path: Path) -> None:
    asset_path = Path(__file__).resolve().parents[1] / "asset_test" / "IMG_1547.HEIC"
    if not asset_path.exists():
        pytest.skip("asset_test/IMG_1547.HEIC não disponível neste ambiente.")

    out_dir = tmp_path / "out"
    result = process_document(
        input_path=asset_path,
        output_dir=out_dir,
        prefix="img1547",
        image_format="jpg",
        write_metrics_json=False,
        min_confidence=0.55,
    )

    assert result.metrics["confidence"] >= 0.55
    assert len(result.metrics["detected_points"]) == 4


def test_orient_warped_upright_keeps_portrait_unchanged() -> None:
    warped = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.uint8)
    points = np.array([[10.0, 10.0], [50.0, 10.0], [50.0, 80.0], [10.0, 80.0]], dtype=np.float32)

    oriented, rotation = orient_warped_upright(warped, points)

    assert rotation == "none"
    assert np.array_equal(oriented, warped)


def test_orient_warped_upright_rotates_clockwise_when_left_edge_is_higher() -> None:
    warped = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.uint8)
    points = np.array([[10.0, 20.0], [80.0, 40.0], [85.0, 90.0], [12.0, 70.0]], dtype=np.float32)

    oriented, rotation = orient_warped_upright(warped, points)

    expected = np.array([[5, 1], [6, 2], [7, 3], [8, 4]], dtype=np.uint8)
    assert rotation == "cw"
    assert np.array_equal(oriented, expected)


def test_orient_warped_upright_rotates_counterclockwise_when_right_edge_is_higher() -> None:
    warped = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.uint8)
    points = np.array([[10.0, 40.0], [80.0, 20.0], [85.0, 70.0], [12.0, 90.0]], dtype=np.float32)

    oriented, rotation = orient_warped_upright(warped, points)

    expected = np.array([[4, 8], [3, 7], [2, 6], [1, 5]], dtype=np.uint8)
    assert rotation == "ccw"
    assert np.array_equal(oriented, expected)


def test_pipeline_outputs_portrait_orientation_for_asset_img_1551(tmp_path: Path) -> None:
    asset_path = Path(__file__).resolve().parents[1] / "asset_test" / "IMG_1551.HEIC"
    if not asset_path.exists():
        pytest.skip("asset_test/IMG_1551.HEIC não disponível neste ambiente.")

    out_dir = tmp_path / "out"
    result = process_document(
        input_path=asset_path,
        output_dir=out_dir,
        prefix="img1551",
        image_format="jpg",
        write_metrics_json=False,
        min_confidence=0.55,
    )

    warped = cv2.imread(str(result.warped_path), cv2.IMREAD_COLOR)
    assert warped is not None
    h, w = warped.shape[:2]
    assert h >= w
    assert result.metrics["rotation_applied"] in {"none", "cw", "ccw"}
