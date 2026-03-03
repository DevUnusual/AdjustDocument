# docscan

Ferramenta em Python + OpenCV para detectar 1 documento principal na imagem, corrigir perspectiva e gerar recorte.

## Instalação

```bash
python -m venv env
source env/bin/activate
pip install -e '.[dev]'
```

## Uso via CLI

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

## Uso via GUI (Tkinter)

```bash
python -m docscan.gui
```

A GUI permite:
- selecionar imagem de entrada (incluindo HEIC),
- listar e selecionar imagens da pasta `asset_test`,
- escolher pasta de saída,
- salvar saídas em `jpg` na GUI (sem seletor manual de formato),
- converter entrada automaticamente (tentativa `png` e fallback para `jpg` em caso de falha),
- aplicar rotação automática após a correção de perspectiva para manter o documento em orientação vertical,
- ampliar a visualização com zoom e rolagem, com `Ajustar a janela` para ver a imagem inteira por padrão,
- visualizar abas com `Cantos`, `Area de Recorte` e etapas de pre-processamento (`threshold`, `otsu`, `otsu+abertura`, `bordas`, `mascara final`),
- executar o mesmo pipeline usado na CLI.

## Testes

```bash
pytest -q
```
