from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def _make_document_like_image(path: Path) -> None:
    image = np.full((800, 1200, 3), 25, dtype=np.uint8)
    points = np.array([[220, 120], [980, 180], [920, 700], [170, 640]], dtype=np.int32)
    cv2.fillConvexPoly(image, points, color=(245, 245, 245))
    cv2.polylines(image, [points], isClosed=True, color=(255, 255, 255), thickness=6)
    cv2.imwrite(str(path), image)


def _make_no_document_image(path: Path) -> None:
    image = np.full((800, 1200, 3), 30, dtype=np.uint8)
    cv2.circle(image, (600, 400), 220, (80, 80, 80), -1)
    cv2.imwrite(str(path), image)


def test_cli_runs_and_returns_json_metrics(tmp_path: Path) -> None:
    input_image = tmp_path / "input.png"
    output_dir = tmp_path / "out"
    _make_document_like_image(input_image)

    cmd = [
        sys.executable,
        "-m",
        "docscan.cli",
        "--input",
        str(input_image),
        "--output-dir",
        str(output_dir),
        "--prefix",
        "cli",
        "--json",
        "--format",
        "jpg",
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["status"] == "ok"
    assert Path(payload["outputs"]["warped"]).exists()


def test_cli_returns_non_zero_on_detection_failure(tmp_path: Path) -> None:
    input_image = tmp_path / "no_doc.png"
    output_dir = tmp_path / "out"
    _make_no_document_image(input_image)

    cmd = [
        sys.executable,
        "-m",
        "docscan.cli",
        "--input",
        str(input_image),
        "--output-dir",
        str(output_dir),
        "--prefix",
        "nodoc",
        "--format",
        "png",
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

    assert proc.returncode == 2
    assert "4 cantos" in proc.stderr
