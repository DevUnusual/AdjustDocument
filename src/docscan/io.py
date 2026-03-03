from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image

try:
    from pillow_heif import register_heif_opener
except ImportError:  # pragma: no cover - optional import safety
    register_heif_opener = None

if register_heif_opener is not None:
    register_heif_opener()


SUPPORTED_OUTPUT_FORMATS = {"jpg", "jpeg", "png"}
HEIF_EXTENSIONS = {".heic", ".heif"}
SUPPORTED_INPUT_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".heic",
    ".heif",
}


def normalize_output_format(image_format: str) -> str:
    fmt = image_format.strip().lower()
    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError("Formato de saída inválido. Use 'jpg' ou 'png'.")
    return "jpg" if fmt == "jpeg" else fmt


def read_image(image_path: str | Path) -> np.ndarray:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    if path.suffix.lower() in HEIF_EXTENSIONS:
        return _read_with_pillow(path, context="Falha ao ler HEIF/HEIC")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is not None:
        return image

    # Fallback for formats that OpenCV cannot decode in this environment.
    return _read_with_pillow(path, context="Falha de leitura com OpenCV e PIL")


def read_image_bytes(payload: bytes) -> np.ndarray:
    if not payload:
        raise ValueError("Arquivo de imagem vazio.")

    buffer = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is not None:
        return image

    try:
        with Image.open(BytesIO(payload)) as img:
            rgb = img.convert("RGB")
            arr = np.array(rgb)
    except Exception as exc:
        raise ValueError("Arquivo enviado não é uma imagem válida.") from exc

    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _read_with_pillow(path: Path, *, context: str) -> np.ndarray:
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            arr = np.array(rgb)
    except Exception as exc:
        raise RuntimeError(f"{context}: {path} ({exc})") from exc
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def convert_input_image(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    target_format: str = "jpg",
) -> Path:
    src = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = normalize_output_format(target_format)
    extension = ".png" if fmt == "png" else ".jpg"
    converted_path = out_dir / f"{src.stem}_converted{extension}"

    with Image.open(src) as img:
        rgb = img.convert("RGB")
        save_format = "PNG" if fmt == "png" else "JPEG"
        save_kwargs: dict[str, int] = {}
        if save_format == "JPEG":
            save_kwargs = {"quality": 95}
        rgb.save(converted_path, format=save_format, **save_kwargs)
    return converted_path


def list_images_in_directory(directory: str | Path) -> list[Path]:
    base_dir = Path(directory)
    if not base_dir.exists():
        return []

    files = [
        path
        for path in sorted(base_dir.iterdir())
        if path.is_file() and path.suffix.lower() in SUPPORTED_INPUT_EXTENSIONS
    ]
    return files


def save_image(
    image: np.ndarray,
    output_dir: str | Path,
    *,
    prefix: str,
    suffix: str,
    image_format: str,
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fmt = normalize_output_format(image_format)
    extension = ".png" if fmt == "png" else ".jpg"
    out_path = out_dir / f"{prefix}_{suffix}{extension}"

    params: list[int] = []
    if fmt == "jpg":
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif fmt == "png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]

    ok = cv2.imwrite(str(out_path), image, params)
    if not ok:
        raise RuntimeError(f"Falha ao salvar imagem: {out_path}")
    return out_path


def draw_document_overlay(
    original: np.ndarray,
    points: Iterable[Iterable[float]],
    *,
    confidence: float,
) -> np.ndarray:
    overlay = original.copy()
    quad = np.asarray(points, dtype=np.int32).reshape(4, 2)

    cv2.polylines(overlay, [quad], isClosed=True, color=(0, 255, 0), thickness=4)
    for idx, (x, y) in enumerate(quad):
        cv2.circle(overlay, (int(x), int(y)), 8, (0, 128, 255), thickness=-1)
        cv2.putText(
            overlay,
            str(idx + 1),
            (int(x) + 8, int(y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        overlay,
        f"confidence={confidence:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (50, 220, 50),
        2,
        cv2.LINE_AA,
    )
    return overlay
