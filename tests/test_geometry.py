from itertools import permutations

import numpy as np

from docscan.geometry import destination_size, is_convex_quad, order_points


def test_order_points_normalizes_any_permutation() -> None:
    points = np.array(
        [
            [100.0, 100.0],  # top-left
            [300.0, 120.0],  # top-right
            [280.0, 420.0],  # bottom-right
            [80.0, 400.0],   # bottom-left
        ],
        dtype=np.float32,
    )

    for perm in permutations(points):
        ordered = order_points(np.array(perm, dtype=np.float32))
        assert ordered.shape == (4, 2)
        np.testing.assert_allclose(ordered[0], [100.0, 100.0], atol=1.0)
        np.testing.assert_allclose(ordered[1], [300.0, 120.0], atol=1.0)
        np.testing.assert_allclose(ordered[2], [280.0, 420.0], atol=1.0)
        np.testing.assert_allclose(ordered[3], [80.0, 400.0], atol=1.0)


def test_destination_size_returns_positive_dimensions() -> None:
    points = np.array(
        [[100.0, 100.0], [500.0, 100.0], [500.0, 400.0], [100.0, 400.0]],
        dtype=np.float32,
    )

    width, height = destination_size(points)

    assert width == 400
    assert height == 300


def test_is_convex_quad_rejects_self_intersection() -> None:
    bow_tie = np.array(
        [[100.0, 100.0], [300.0, 300.0], [100.0, 300.0], [300.0, 100.0]],
        dtype=np.float32,
    )

    assert is_convex_quad(bow_tie) is False
