"""CLAIM's loss of one camera frame, as one function of a cloud in memory: loss (8) of the
paper as the coarse and fine random searches of the default pipeline compute it for a
candidate pose,

    loss = pearson_loss(shift 0) / 5 + pearson_loss(shift S/2) / 5 + NID,

over the LiDAR inverse-depth and intensity images of the cloud at one pose, against the
frame's monodepth (Depth Anything V2) and its equalized grey image, both read as the
dataset reads them. load_monodepth loads the monodepth model for its caller to hold;
FrameScorer reads one image with it and scores any cloud at its pose; prepare_intensity
equalizes the cloud's intensities as the dataset does. Clouds and intensities are numpy
arrays, and everything runs on the current CUDA device, as the kernels do.

Float32 matmuls and convolutions run in IEEE precision whatever the caller has set, so
the loss does not depend on the process it is computed in (TF32 moves the monodepth and
the projection).
"""

from collections.abc import Iterator
from contextlib import contextmanager

import cv2
import numpy as np
import torch
from torch import Tensor

from claim_modules import INTENSITIES, LOSSES, MODELS
from lidar_image_align import generate_lidar_depth, generate_lidar_intensity, generate_lidar_winner

MONO_DEPTH_MODEL = "depth_anything_v2"
# The default pipeline divides each structure term by 5: lambda_1 = 0.2 of the paper.
STRUCTURE_DIVISOR = 5.0
# pearson_loss leaves blocks without a valid correlation out of the mean, as the pipeline.
EXCLUDE_MISSES = -1.0


def load_monodepth() -> dict:
    """Depth Anything V2 Large on the GPU, as the default pipeline loads it, but freed with
    its last holder: get_model keeps it for the life of the process."""
    model = MODELS.build_model(MONO_DEPTH_MODEL)
    return model


def prepare_intensity(intensity: np.ndarray) -> np.ndarray:
    """Point intensities as the dataset prepares them with equalization on.

    Args:
        intensity: Raw intensities of the points, any shape.
    """
    prepared = INTENSITIES.lift_zero_intensity(INTENSITIES.equalize_intensity(intensity))
    return prepared


class FrameScorer:
    """CLAIM's loss of one frame at one LiDAR-to-camera pose."""

    def __init__(
        self, monodepth: dict, image: np.ndarray, k: np.ndarray, pose: np.ndarray, patch_size: int
    ) -> None:
        """Read the frame's monodepth and equalized grey image.

        Args:
            monodepth: Depth Anything V2, as load_monodepth returns it.
            image: The camera image, BGR, as cv2.imread reads it.
            k: Its intrinsics, 3 x 3.
            pose: The LiDAR-to-camera transform every cloud is scored at, 4 x 4.
            patch_size: Patch size S of the structure loss, in pixels.
        """
        with _ieee_float32():
            mono = monodepth["forward"](image)
        gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        self._image = image
        self._mono = torch.from_numpy(mono).float().cuda()
        self._gray = torch.from_numpy(gray).float().cuda() / 255.0
        self._inverse_depth = monodepth["inv_depth"]
        self._k = torch.from_numpy(k).float().cuda()
        self._pose = torch.from_numpy(pose).float().cuda()[None]
        self._patch = patch_size
        self._height, self._width = image.shape[:2]

    def __call__(self, points: np.ndarray, intensity: np.ndarray) -> float:
        """The loss of a cloud at the pose.

        Args:
            points: Coordinates, N x 3.
            intensity: Their prepared intensities, N.
        """
        uvd = self._project(points)
        count = len(points)
        depths = generate_lidar_depth(uvd, count, 1, self._height, self._width, self._inverse_depth)
        torch.cuda.synchronize()
        structure = [
            LOSSES.pearson_loss(depths, self._mono, self._patch, shift, set_zero_to=EXCLUDE_MISSES)
            / STRUCTURE_DIVISOR
            for shift in (0, self._patch // 2)
        ]
        values = torch.from_numpy(intensity).float().cuda()
        lidar_intensity = generate_lidar_intensity(uvd, values, count, 1, self._height, self._width)
        torch.cuda.synchronize()
        loss = structure[0] + structure[1] + LOSSES.NID_loss(lidar_intensity, self._gray)
        return float(loss)

    def kept_points(self, points: np.ndarray) -> np.ndarray:
        """Index of the point every pixel the cloud reaches shows, one per such pixel.

        Args:
            points: Coordinates, N x 3.
        """
        uvd = self._project(points)
        winner = generate_lidar_winner(uvd, len(points), 1, self._height, self._width)
        kept = winner[winner >= 0].cpu().numpy()
        return kept

    def _project(self, points: np.ndarray) -> Tensor:
        """Pixel coordinates and depth of every point at the pose, 1 x N x 3.

        Args:
            points: Coordinates, N x 3.
        """
        cloud = torch.from_numpy(points).float().cuda()
        with _ieee_float32():
            uvd, _ = LOSSES.batch_project_points_to_image(
                cloud, self._image, self._pose, self._k, return_mask=False
            )
        return uvd


@contextmanager
def _ieee_float32() -> Iterator[None]:
    """Float32 matmuls and convolutions in IEEE precision for the block, restoring the
    caller's settings after it."""
    matmuls = torch.get_float32_matmul_precision()
    convolutions = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(matmuls)
        torch.backends.cudnn.allow_tf32 = convolutions
