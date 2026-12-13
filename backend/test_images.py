"""The LiDAR images of the fork's corrected rasteriser, against a loop over the points:
every pixel keeps the last point in point order, pixels by flooring, call after call.

Run from the fork's root: ``python -m pytest backend/test_images.py``.
"""

import numpy as np
import pytest
import torch

from lidar_image_align import generate_lidar_depth, generate_lidar_intensity

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels are CUDA")

_HEIGHT, _WIDTH = 48, 64
_POINTS = 4000
_MIN_DEPTH = 0.02
_REPEATS = 20
_SEED = 2026


def test_every_pixel_keeps_the_last_point_in_order() -> None:
    """Depth and intensity images equal a loop over the points in order, call after call:
    more points than pixels, coordinates on pixel corners and in (-1, 0), depths at and
    below the near limit."""
    rng = np.random.default_rng(_SEED)
    u = rng.uniform(-2.0, _WIDTH + 1.0, _POINTS)
    v = rng.uniform(-2.0, _HEIGHT + 1.0, _POINTS)
    z = rng.uniform(0.0, 5.0, _POINTS)
    u[:100] = np.floor(u[:100])
    z[100:110] = _MIN_DEPTH
    uvd = np.stack([u, v, z], axis=1).astype(np.float32)
    intensity = rng.uniform(0.01, 1.0, _POINTS).astype(np.float32)
    depth, image = _drawn_in_order(uvd, intensity)
    uvd_gpu = torch.from_numpy(uvd)[None].cuda()
    intensity_gpu = torch.from_numpy(intensity).cuda()
    for _ in range(_REPEATS):
        drawn = generate_lidar_depth(uvd_gpu, _POINTS, 1, _HEIGHT, _WIDTH, True)
        np.testing.assert_array_equal(drawn[0].cpu().numpy(), depth)
        drawn = generate_lidar_intensity(uvd_gpu, intensity_gpu, _POINTS, 1, _HEIGHT, _WIDTH)
        np.testing.assert_array_equal(drawn[0].cpu().numpy(), image)


def _drawn_in_order(uvd: np.ndarray, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse depth and intensity images left by drawing the points one after another;
    the depth limit is compared in double, as the kernel compares it.

    Args:
        uvd: Pixel coordinates and depth of every point, N x 3.
        intensity: Their intensities, N.
    """
    depth = np.zeros((_HEIGHT, _WIDTH), np.float32)
    image = np.zeros((_HEIGHT, _WIDTH), np.float32)
    for (u, v, z), value in zip(uvd, intensity):
        if np.float64(z) < _MIN_DEPTH:
            continue
        column, row = np.floor(u), np.floor(v)
        if 0 <= column < _WIDTH and 0 <= row < _HEIGHT:
            depth[int(row), int(column)] = np.float32(1.0 / np.float64(z))
            image[int(row), int(column)] = value
    return depth, image
