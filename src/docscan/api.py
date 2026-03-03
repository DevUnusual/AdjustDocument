from __future__ import annotations

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from .io import normalize_output_format, read_image_bytes
from .pipeline import DocumentDetectionError, process_document_image


app = FastAPI(
    title="docscan API",
    version="1.0.0",
    description="Serviço REST para detectar documento, corrigir perspectiva e retornar recorte em escala de cinza.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/process")
async def process_image(
    file: UploadFile = File(...),
    image_format: str = Query(default="jpg", alias="format"),
    min_confidence: float = Query(default=0.55, ge=0.0, le=1.0),
) -> Response:
    try:
        payload = await file.read()
        image = read_image_bytes(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        cropped_gray, metrics = process_document_image(image=image, min_confidence=min_confidence, grayscale=True)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DocumentDetectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        fmt = normalize_output_format(image_format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    extension = ".png" if fmt == "png" else ".jpg"
    media_type = "image/png" if fmt == "png" else "image/jpeg"
    params = [cv2.IMWRITE_PNG_COMPRESSION, 3] if fmt == "png" else [cv2.IMWRITE_JPEG_QUALITY, 95]

    ok, encoded = cv2.imencode(extension, cropped_gray, params)
    if not ok:
        raise HTTPException(status_code=500, detail="Falha ao codificar imagem de saída.")

    headers = {
        "X-Docscan-Confidence": f"{metrics['confidence']:.4f}",
        "X-Docscan-Area-Ratio": f"{metrics['area_ratio']:.4f}",
    }
    return Response(content=encoded.tobytes(), media_type=media_type, headers=headers)


def run() -> None:
    import uvicorn

    uvicorn.run("docscan.api:app", host="0.0.0.0", port=8000)
