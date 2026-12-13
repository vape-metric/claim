"""The fork's intensity equalization and its scorer, against independent references: equal
intensities equalize to one value, and without ties every point keeps the value of the
rank-by-order loop; the scorer returns the loss the default pipeline's random searches
compute for a candidate pose.

Run from the fork's root: ``python -m pytest backend/test_score_frame.py``.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

from dataset import FrameData
from dataset.private_dataset import PrivateDataset
from lidar_image_align import generate_lidar_depth, generate_lidar_intensity
from score_frame import FrameScorer, load_monodepth
from utils.intensity_utils import equalize_intensity
from utils.loss_utils import NID_loss, batch_project_points_to_image, pearson_loss

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels are CUDA")

_BACKEND = Path(__file__).parent
_KITTI = _BACKEND.parent / "example_dataset" / "KITTI"
_KITTI_GT = _BACKEND / "config" / "default_kitti_gt.json"
_POINTS = 5000
_LEVELS = 20
_BINS = 256
_PATCH = 40
_SEED = 2026


@pytest.fixture
def ieee_float32() -> Iterator[None]:
    """Float32 matmuls and convolutions in IEEE precision during the test, as the scorer
    computes them, and the process's settings restored after it."""
    matmuls, convolutions = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.set_float32_matmul_precision(matmuls)
    torch.backends.cudnn.allow_tf32 = convolutions


def test_equal_intensities_equalize_to_one_value() -> None:
    """Ties share the value of their mid-rank; without ties each point keeps the value of
    the rank-by-order loop the dataset used."""
    rng = np.random.default_rng(_SEED)
    tied = rng.integers(0, _LEVELS, _POINTS).astype(np.float32)
    equalized = equalize_intensity(tied)
    ranks = rankdata(tied, method="average") - 1.0
    np.testing.assert_array_equal(equalized, np.floor(ranks / len(tied) * _BINS) / _BINS)
    assert all(len(np.unique(equalized[tied == level])) == 1 for level in np.unique(tied))
    distinct = rng.permutation(_POINTS).astype(np.float32) / 7.0
    looped = distinct.copy()
    for count, index in enumerate(sorted(range(len(distinct)), key=lambda x: distinct[x])):
        looped[index] = int(count / len(distinct) * _BINS) / _BINS
    np.testing.assert_array_equal(equalize_intensity(distinct), looped)


def test_scorer_returns_the_pipeline_loss(ieee_float32: None) -> None:
    """KITTI's example frame at its ground truth, IEEE float32 throughout: the scorer's loss
    equals the random searches' loss of that pose to the bit."""
    config = json.loads(_KITTI_GT.read_text())
    extrinsics, intrinsics = config["extrinsics"], config["intrinsics"]
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(extrinsics["rotation"], scalar_first=True).as_matrix()
    pose[:3, 3] = extrinsics["translation"]
    dataset = PrivateDataset(
        base_dir=str(_KITTI),
        K=np.array(intrinsics["K"]),
        D=intrinsics["D"],
        **config["data_params"],
    )
    frame = dataset[0]
    expected = _pipeline_loss(frame, torch.from_numpy(pose).float().cuda()[None])
    k = frame.K.double().cpu().numpy()
    scorer = FrameScorer(load_monodepth(), frame.image, k, pose, _PATCH)
    assert scorer(frame.pointcloud.cpu().numpy(), frame.intensity.cpu().numpy()) == expected


def _pipeline_loss(frame: FrameData, pose: torch.Tensor) -> float:
    """The loss the default pipeline's random searches give one candidate pose.

    Args:
        frame: A frame of the dataset.
        pose: The candidate pose on the GPU, 1 x 4 x 4.
    """
    height, width, _ = frame.image.shape
    count = frame.pointcloud.shape[0]
    uvd, _ = batch_project_points_to_image(
        frame.pointcloud, frame.image, pose, frame.K, return_mask=False
    )
    depths = generate_lidar_depth(uvd, count, 1, height, width, frame.is_mono_inv_depth)
    mono = frame.mono_depth
    total = 0.0
    total += pearson_loss(depths, mono, _PATCH, shift=0, weight=None, set_zero_to=-1.0) / 5.0
    total += (
        pearson_loss(depths, mono, _PATCH, shift=_PATCH // 2, weight=None, set_zero_to=-1.0) / 5.0
    )
    lidar_intensity = generate_lidar_intensity(uvd, frame.intensity, count, 1, height, width)
    total += NID_loss(lidar_intensity, frame.image_gray)
    return float(total)
