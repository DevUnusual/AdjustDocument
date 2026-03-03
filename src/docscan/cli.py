from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import DocumentDetectionError, process_document


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docscan",
        description="Detecta documento principal, corrige perspectiva e recorta.",
    )
    parser.add_argument("--input", required=True, help="Caminho da foto de entrada (inclui HEIC).")
    parser.add_argument("--output-dir", required=True, help="Diretório para salvar artefatos.")
    parser.add_argument("--prefix", default=None, help="Prefixo dos arquivos de saída.")
    parser.add_argument(
        "--format",
        default="jpg",
        choices=["jpg", "png"],
        help="Formato de saída para as imagens geradas.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Imprime resultado em JSON e também salva arquivo de métricas.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.55,
        help="Confiança mínima de detecção para aceitar o quadrilátero.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        result = process_document(
            input_path=Path(args.input),
            output_dir=Path(args.output_dir),
            prefix=args.prefix,
            image_format=args.format,
            write_metrics_json=args.json,
            min_confidence=float(args.min_confidence),
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return 1
    except DocumentDetectionError as exc:
        print(f"Erro de detecção: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover
        print(f"Erro inesperado: {exc}", file=sys.stderr)
        return 3

    if args.json:
        payload = {
            "status": "ok",
            "outputs": {
                "annotated": str(result.annotated_path),
                "warped": str(result.warped_path),
                "cropped": str(result.cropped_path),
                "metrics": str(result.metrics_path) if result.metrics_path else None,
            },
            "metrics": result.metrics,
        }
        print(json.dumps(payload, ensure_ascii=False))
        return 0

    metrics = result.metrics
    print(
        "Log técnico: "
        f"confidence={metrics['confidence']:.3f}, "
        f"area_ratio={metrics['area_ratio']:.3f}, "
        f"aspect_ratio={metrics['aspect_ratio']:.3f}, "
        f"angle_degrees={metrics['angle_degrees']:.2f}, "
        f"processing_ms={metrics['processing_ms']:.2f}",
        file=sys.stderr,
    )
    print(f"Sucesso. Annotated: {result.annotated_path}")
    print(f"Sucesso. Warped: {result.warped_path}")
    print(f"Sucesso. Cropped: {result.cropped_path}")
    if result.metrics_path:
        print(f"Métricas: {result.metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
