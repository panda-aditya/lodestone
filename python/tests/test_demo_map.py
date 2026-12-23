"""The grid under the report site's 3D field."""

import numpy as np
import pytest

from lodestone.demo_map import to_grid


def test_every_point_has_one_cell() -> None:
    xy = np.random.default_rng(1).normal(size=(35, 2))
    assert sorted(to_grid(xy, 7, 5).tolist()) == list(range(35))


def test_a_shuffled_grid_is_put_back() -> None:
    cols, rows = 6, 4
    x, y = np.meshgrid(np.arange(cols), np.arange(rows))
    xy = np.column_stack([x.ravel(), y.ravel()]).astype(np.float64)
    order = np.random.default_rng(2).permutation(cols * rows)
    grid = to_grid(xy[order], cols, rows)
    assert order[grid].tolist() == list(range(cols * rows))


def test_equal_points_do_not_depend_on_chance() -> None:
    assert to_grid(np.zeros((6, 2)), 3, 2).tolist() == to_grid(np.zeros((6, 2)), 3, 2).tolist()


def test_the_grid_must_be_full() -> None:
    with pytest.raises(ValueError, match="do not fill"):
        to_grid(np.zeros((5, 2)), 3, 2)
