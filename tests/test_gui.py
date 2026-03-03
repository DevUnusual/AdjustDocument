from __future__ import annotations

import pytest

from docscan.gui import compute_preview_scale


def test_compute_preview_scale_fits_large_image_to_viewport() -> None:
    scale = compute_preview_scale(
        image_width=4000,
        image_height=3000,
        viewport_width=1000,
        viewport_height=800,
        zoom_percent=100,
        fit_to_window=True,
    )
    assert scale == pytest.approx(0.25)


def test_compute_preview_scale_applies_zoom_over_fit_scale() -> None:
    scale = compute_preview_scale(
        image_width=4000,
        image_height=3000,
        viewport_width=1000,
        viewport_height=800,
        zoom_percent=150,
        fit_to_window=True,
    )
    assert scale == pytest.approx(0.375)


def test_compute_preview_scale_without_fit_uses_raw_zoom() -> None:
    scale = compute_preview_scale(
        image_width=4000,
        image_height=3000,
        viewport_width=1000,
        viewport_height=800,
        zoom_percent=75,
        fit_to_window=False,
    )
    assert scale == pytest.approx(0.75)


def test_compute_preview_scale_does_not_upscale_when_fit_enabled() -> None:
    scale = compute_preview_scale(
        image_width=500,
        image_height=400,
        viewport_width=1000,
        viewport_height=800,
        zoom_percent=100,
        fit_to_window=True,
    )
    assert scale == pytest.approx(1.0)
