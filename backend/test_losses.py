"""The fork's corrected loss terms, against independent references: the patch loss is one
minus the Pearson coefficient computed in float64, and its centroid test treats a patch and
its mirror images alike; NID has exact entropies.

Run from the fork's root: ``python -m pytest backend/test_losses.py``.
"""

import numpy as np
import pytest
import torch

from lidar_image_align import depth_sim_loss
from utils.loss_utils import NID_loss

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels are CUDA")

_HEIGHT, _WIDTH = 48, 64
_PATCH = 40
_MIN_HITS = 15
_NID_BINS = 16
_SEED = 2026


def test_patch_loss_is_the_float64_pearson() -> None:
    """Far, nearly flat patches, where float32 sums lose the variance: the kernel's loss is
    the float64 coefficient's to float32 rounding. A perfectly correlated patch stays valid
    at no more than 1e-4; a sparse and an off-centre patch are invalid, at 0."""
    rng = np.random.default_rng(_SEED)
    height, width = 2 * _PATCH, 3 * _PATCH
    inverse = (1.0 / rng.uniform(20.0, 20.5, (height, width))).astype(np.float32)
    depth = np.where(rng.random((height, width)) < 0.05, inverse, 0.0).astype(np.float32)
    mono = (500.0 + 4000.0 * inverse + rng.normal(0.0, 0.05, (height, width))).astype(np.float32)
    levels = rng.choice([0.25, 0.5, 0.75], size=(_PATCH, _PATCH)).astype(np.float32)
    grid = np.zeros((_PATCH, _PATCH), bool)
    grid[::4, ::4] = True
    depth[:_PATCH, :_PATCH] = np.where(grid, levels, 0.0)
    mono[:_PATCH, :_PATCH] = 2.0 * levels + 1.0
    depth[_PATCH:, :_PATCH] = 0.0
    depth[_PATCH : _PATCH + 2, :_PATCH] = inverse[_PATCH : _PATCH + 2, :_PATCH]
    depth[_PATCH:, 2 * _PATCH :] = 0.0
    depth[_PATCH + 18 : _PATCH + 21, 2 * _PATCH + 18 : 2 * _PATCH + 21] = 0.05
    drawn, monodepth = torch.from_numpy(depth)[None].cuda(), torch.from_numpy(mono).cuda()
    losses = depth_sim_loss(drawn, monodepth, 1, height, width, 0, _PATCH)[0].cpu().numpy()
    expected, valid = _patch_losses(depth, mono)
    np.testing.assert_array_equal(losses != 0.0, valid)
    assert valid.tolist() == [True, False, True, True, True, False]
    assert 0.0 < losses[0] <= np.float32(1e-4)
    noisy = valid.copy()
    noisy[0] = False
    error = np.abs(losses[noisy] - expected[noisy].astype(np.float32)).max()
    assert error <= np.spacing(np.float32(2.0))


@pytest.mark.parametrize("counts, passes", [((15, 5), True), ((5, 15), False)])
def test_centroid_test_is_mirror_symmetric(counts: tuple[int, int], passes: bool) -> None:
    """A patch and its mirror images get one verdict: drawn pixels centred 9.75 px off the
    centre of the patch's pixel indices pass on every side, 10.25 px off fail on every side
    (a quarter of the 40-px patch is 10 px).

    Args:
        counts: Drawn pixels in the columns 29 and 30 of the patch.
        passes: Whether the patch is valid.
    """
    rng = np.random.default_rng(_SEED)
    mono = torch.from_numpy(rng.uniform(1.0, 2.0, (_PATCH, _PATCH))).float().cuda()
    depth = np.zeros((_PATCH, _PATCH), np.float32)
    depth[10 : 10 + counts[0], 29] = np.linspace(0.02, 0.05, counts[0])
    depth[10 : 10 + counts[1], 30] = np.linspace(0.03, 0.06, counts[1])
    for image in (depth, depth[:, ::-1], depth.T, depth.T[::-1, :]):
        drawn = torch.from_numpy(np.ascontiguousarray(image))[None].cuda()
        loss = depth_sim_loss(drawn, mono, 1, _PATCH, _PATCH, 0, _PATCH)[0, 0].item()
        assert (loss != 0.0) == passes


def test_nid_has_exact_entropies() -> None:
    """NID of the kernel's histogram equals the float64 NID with exact entropies; all pixels
    in one joint bin, where NID is undefined, score 1."""
    rng = np.random.default_rng(_SEED)
    hit = rng.random((_HEIGHT, _WIDTH)) < 0.5
    lidar = np.where(hit, rng.uniform(0.01, 1.0, (_HEIGHT, _WIDTH)), 0.0).astype(np.float32)
    grey = rng.random((_HEIGHT, _WIDTH)).astype(np.float32)
    value = float(NID_loss(torch.from_numpy(lidar)[None].cuda(), torch.from_numpy(grey).cuda()))
    assert abs(value - _nid(lidar, grey)) < 1e-6
    single = np.zeros_like(lidar)
    single[:4, :4] = 0.5
    flat = torch.from_numpy(np.full_like(grey, 0.2)).cuda()
    assert float(NID_loss(torch.from_numpy(single)[None].cuda(), flat)) == 1.0


def _patch_losses(depth: np.ndarray, mono: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One minus the float64 Pearson coefficient of every patch, centred two-pass form, in
    the kernel's order (column-major over the patch grid), and whether the patch is valid:
    at least 15 pixels with depth whose centroid lies within a quarter patch of the centre
    of the patch's pixel indices.

    Args:
        depth: LiDAR inverse depth, 0 where no point is drawn.
        mono: Monodepth of the same pixels.
    """
    rows, columns = depth.shape[0] // _PATCH, depth.shape[1] // _PATCH
    losses = np.zeros(rows * columns)
    valid = np.zeros(rows * columns, bool)
    centre = (_PATCH - 1) / 2
    for column in range(columns):
        for row in range(rows):
            block = np.s_[
                row * _PATCH : (row + 1) * _PATCH, column * _PATCH : (column + 1) * _PATCH
            ]
            v, u = np.nonzero(depth[block] > 0)
            if len(v) < _MIN_HITS:
                continue
            if max(abs(np.mean(u) - centre), abs(np.mean(v) - centre)) > _PATCH / 4:
                continue
            x = depth[block][v, u].astype(np.float64)
            y = mono[block][v, u].astype(np.float64)
            dx, dy = x - x.mean(), y - y.mean()
            coefficient = (dx * dy).sum() / np.sqrt((dx * dx).sum() * (dy * dy).sum())
            losses[column * rows + row] = 1.0 - coefficient
            valid[column * rows + row] = True
    return losses, valid


def _nid(lidar: np.ndarray, grey: np.ndarray) -> float:
    """NID = 1 - MI / H(X, Y) of the 16-bin joint histogram over the LiDAR pixels, float64.

    Args:
        lidar: LiDAR intensity, 0 where no point is drawn.
        grey: Grey value of the same pixels.
    """
    hit = lidar > 0
    rows = np.minimum((lidar[hit] * _NID_BINS).astype(int), _NID_BINS - 1)
    columns = np.minimum((grey[hit] * _NID_BINS).astype(int), _NID_BINS - 1)
    joint = np.zeros((_NID_BINS, _NID_BINS))
    np.add.at(joint, (rows, columns), 1.0)
    joint /= joint.sum()
    information = _entropy(joint.sum(1)) + _entropy(joint.sum(0)) - _entropy(joint)
    nid = 1.0 - information / _entropy(joint)
    return nid


def _entropy(p: np.ndarray) -> float:
    """-sum p log p over the occupied bins.

    Args:
        p: Probabilities.
    """
    occupied = p[p > 0]
    entropy = float(-(occupied * np.log(occupied)).sum())
    return entropy
