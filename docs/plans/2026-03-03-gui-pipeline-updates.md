# GUI and Pipeline Updates Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Update GUI and processing pipeline to list `asset_test` images, remove manual conversion format from GUI, add automatic PNG->JPEG input-conversion fallback, and improve document preprocessing/detection for better perspective crop.

**Architecture:** Keep CLI behavior stable and apply GUI-only UI changes. Improve detection reliability by strengthening preprocessing masks and penalizing frame-edge quadrilaterals so full-frame false positives are less likely. Maintain 4-point detection + perspective warp + crop flow.

**Tech Stack:** Python 3.11+, Tkinter, OpenCV, NumPy, Pillow, pytest.

---

### Task 1: Add failing tests for conversion fallback and border-penalty detection

**Files:**
- Modify: `tests/test_pipeline.py`

**Step 1: Write failing tests**
- Add test ensuring `process_document` falls back to JPEG conversion when PNG conversion path fails.
- Add test ensuring detector rejects/penalizes frame-border quadrilateral when a strong internal document candidate exists.

**Step 2: Run test to verify it fails**
Run: `source env/bin/activate && pytest -q tests/test_pipeline.py -k "fallback or border"`
Expected: FAIL due missing fallback logic and border-penalty handling.

### Task 2: Implement conversion fallback and detection improvements

**Files:**
- Modify: `src/docscan/pipeline.py`
- Modify: `src/docscan/preprocess.py`
- Modify: `src/docscan/detect.py`

**Step 1: Implement minimal code to pass tests**
- In `process_document`, on read failure, attempt conversion to PNG first and fallback to JPEG on PNG failure.
- Track conversion format/path in metrics.
- Expand preprocessing outputs and strengthen binary mask generation.
- Update candidate scoring to penalize border-touching quads and use mask-quality cues.

**Step 2: Run targeted tests**
Run: `source env/bin/activate && pytest -q tests/test_pipeline.py -k "fallback or border"`
Expected: PASS.

### Task 3: Update GUI for asset list and remove format selector

**Files:**
- Modify: `src/docscan/gui.py`

**Step 1: Write/adjust behavior**
- Add a list widget populated from `asset_test` images.
- Selecting an item sets input path and updates preview.
- Remove GUI output-format combobox and always call pipeline with `image_format="jpg"`.

**Step 2: Run tests to ensure no regressions**
Run: `source env/bin/activate && pytest -q`
Expected: PASS.

### Task 4: Update docs and verify end-to-end

**Files:**
- Modify: `README.md`

**Step 1: Update usage docs**
- Document new GUI behavior (asset list + automatic conversion fallback semantics).

**Step 2: Verify complete suite and sample run**
Run:
- `source env/bin/activate && pytest -q`
- `source env/bin/activate && python -m docscan.cli --input asset_test/IMG_1545.HEIC --output-dir /tmp/docscan_verify --prefix verify --json`
Expected: tests pass and CLI returns valid JSON outputs.
