# docscan

Serviço de processamento de imagem em Python + OpenCV para detectar 1 documento principal, corrigir perspectiva e gerar recorte final.

## Instalação

```bash
python -m venv env
source env/bin/activate
pip install -e '.[dev]'
```

## Uso via CLI (artefatos em disco)

```bash
python -m docscan.cli --input /caminho/foto.heic --output-dir ./out --prefix doc1 --format jpg --json
```

Argumentos principais:
- `--input`: imagem de entrada (`.heic`, `.heif`, `.jpg`, `.jpeg`, `.png`, etc.).
- `--output-dir`: pasta de saída.
- `--prefix`: prefixo dos arquivos (opcional, padrão: nome do arquivo de entrada).
- `--format`: `jpg` ou `png` para todas as imagens de saída.
- `--json`: imprime JSON no stdout e salva `*_metrics.json`.
- `--min-confidence`: confiança mínima para aceitar a detecção.

Saídas:
- `*_annotated.jpg|png`
- `*_warped.jpg|png`
- `*_cropped.jpg|png`
- `*_metrics.json` (quando `--json`)

Sem `--json`, a CLI imprime um log técnico no `stderr` com `confidence`, `area_ratio`, `aspect_ratio`, `angle_degrees` e `processing_ms`.

## Uso via API REST (retorno em escala de cinza)

```bash
uvicorn docscan.api:app --host 0.0.0.0 --port 8000
```

### Endpoint

- `GET /health`
- `POST /v1/process?format=jpg&min_confidence=0.55`

`POST /v1/process` recebe `multipart/form-data` com o campo `file` e retorna diretamente a imagem final em grayscale (`image/jpeg` ou `image/png`).

Exemplo com `curl`:

```bash
curl -X POST "http://localhost:8000/v1/process?format=jpg&min_confidence=0.55" \
  -F "file=@/caminho/imagem_colorida.jpg" \
  --output saida_grayscale.jpg
```

## Container

### Docker build/run

```bash
docker build -t docscan-api .
docker run --rm -p 8000:8000 docscan-api
```

### Docker Compose

```bash
docker compose up --build
```

## Testes

```bash
python -m pytest -q
```
