from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from docscan.api import app


def _make_document_like_image() -> np.ndarray:
    image = np.full((900, 1200, 3), 20, dtype=np.uint8)
    points = np.array([[250, 140], [980, 210], [910, 780], [170, 700]], dtype=np.int32)
    cv2.fillConvexPoly(image, points, color=(235, 235, 235))
    cv2.polylines(image, [points], isClosed=True, color=(255, 255, 255), thickness=8)

    for idx in range(10):
        y = 250 + idx * 45
        cv2.line(image, (320, y), (860, y), (150, 150, 150), 2)

    return image


def test_healthcheck_returns_ok() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_process_endpoint_returns_grayscale_image() -> None:
    client = TestClient(app)
    image = _make_document_like_image()
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok

    response = client.post(
        "/v1/process",
        files={"file": ("input.jpg", encoded.tobytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"

    payload = np.frombuffer(response.content, dtype=np.uint8)
    decoded = cv2.imdecode(payload, cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert len(decoded.shape) == 2


def test_process_endpoint_rejects_invalid_image() -> None:
    client = TestClient(app)
    response = client.post(
        "/v1/process",
        files={"file": ("input.jpg", b"not-an-image", "image/jpeg")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Arquivo enviado não é uma imagem válida."


def test_process_endpoint_rejects_invalid_output_format() -> None:
    client = TestClient(app)
    image = _make_document_like_image()
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok

    response = client.post(
        "/v1/process?format=gif",
        files={"file": ("input.jpg", encoded.tobytes(), "image/jpeg")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Formato de saída inválido. Use 'jpg' ou 'png'."
